"""llama-cpp-turboquant inference engine integration."""

import subprocess
import time
from typing import Optional

import httpx

from toolkit.engines.base import Engine, EngineStatus, HealthInfo
from toolkit.model.detector import ModelFormat, detect_format

_BINARY = "/home/huydq/llama-cpp-turboquant/build/bin/llama-server"
_LOG_FILE = "/tmp/toolkit-turboquant-bench.log"
_HEALTH_POLL_INTERVAL = 2.0
_HEALTH_POLL_TIMEOUT = 120.0


class TurboquantEngine(Engine):
    """llama-cpp-turboquant inference engine.

    An enhanced llama.cpp fork with turboquant INT4/INT8 quantization kernels
    optimized for NVIDIA GPUs. Preferred for all GGUF models as a superset of
    llama.cpp — serves GGUF models with turboquant quantized weights.
    Runs on the remote host local-llm-01 via SSH subprocess management.

    Attributes:
        default_port: Default HTTP port for turboquant server (8081).
        _pid: PID of the running server process on the remote host, if started.
        _port: Active port the server is listening on.
        _version: Cached version string.
    """

    default_port: int = 8081

    def __init__(self, host: str = "local-llm-01") -> None:
        """Initialize the turboquant engine.

        Args:
            host: SSH alias or hostname for the remote inference server.
        """
        super().__init__(host=host)
        self._version: Optional[str] = None
        self._pid: Optional[int] = None
        self._port: int = self.default_port

    @property
    def name(self) -> str:
        """Return the engine name."""
        return "llama-cpp-turboquant"

    @property
    def version(self) -> Optional[str]:
        """Return the detected turboquant version, or None if not installed."""
        return self._version

    def start(self, model_path: str, **kwargs: object) -> bool:
        """Start the turboquant server on the remote host.

        Launches the server via SSH using nohup with turboquant-specific cache
        flags (q8_0 KV cache, turbo3 V cache). Captures the PID from stdout,
        then polls the /health endpoint until ready or timeout is reached.

        Args:
            model_path: Absolute path to a turboquant-compatible GGUF model.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default: 8081).
                - ctx_len (int): Context window size (default: 4096).

        Returns:
            True if the server started and passed a health check, False otherwise.
        """
        port = int(kwargs.get("port", self.default_port))
        ctx_len = int(kwargs.get("ctx_len", 4096))
        self._port = port

        cmd = (
            f"nohup {_BINARY} "
            f"--host 0.0.0.0 --port {port} "
            f"--model {model_path} "
            f"--ctx-size {ctx_len} "
            f"--gpu-layers 99 "
            f"--flash-attn on "
            f"--jinja "
            f"--cache-type-k q8_0 "
            f"--cache-type-v turbo3 "
            f"--parallel 1 "
            f"> {_LOG_FILE} 2>&1 & echo $!"
        )

        try:
            result = subprocess.run(
                ["ssh", self.host, cmd],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False

        pid_str = result.stdout.strip()
        if not pid_str.isdigit():
            return False
        self._pid = int(pid_str)

        # Poll health endpoint until ready or timeout
        deadline = time.monotonic() + _HEALTH_POLL_TIMEOUT
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(
                    f"http://{self.host}:{self._port}/health",
                    timeout=3,
                )
                if resp.status_code == 200:
                    return True
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.TimeoutException):
                pass
            time.sleep(_HEALTH_POLL_INTERVAL)

        return False

    def stop(self) -> bool:
        """Stop the running turboquant server process on the remote host.

        Sends SIGTERM then SIGKILL to the stored PID via SSH.

        Returns:
            True if a PID was known and the kill was attempted, False otherwise.
        """
        if self._pid is None:
            return False

        cmd = (
            f"kill {self._pid} 2>/dev/null; "
            f"sleep 1; "
            f"kill -9 {self._pid} 2>/dev/null; "
            f"true"
        )
        try:
            subprocess.run(
                ["ssh", self.host, cmd],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (subprocess.TimeoutExpired, OSError):
            pass

        self._pid = None
        return True

    def health(self) -> HealthInfo:
        """Query the turboquant server health endpoint (GET /health).

        Returns:
            HealthInfo with status RUNNING if /health returns 200,
            STOPPED if connection refused, or ERROR otherwise.
        """
        try:
            resp = httpx.get(
                f"http://{self.host}:{self._port}/health",
                timeout=3,
            )
            if resp.status_code == 200:
                return HealthInfo(
                    status=EngineStatus.RUNNING,
                    pid=self._pid,
                    port=self._port,
                )
            return HealthInfo(
                status=EngineStatus.ERROR,
                pid=self._pid,
                port=self._port,
                error_message=f"HTTP {resp.status_code}",
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return HealthInfo(status=EngineStatus.STOPPED, port=self._port)
        except Exception as exc:
            return HealthInfo(
                status=EngineStatus.ERROR,
                port=self._port,
                error_message=str(exc),
            )

    def is_compatible(self, model_path: str) -> bool:
        """Check whether the model is compatible with turboquant.

        Turboquant is a superset of llama.cpp and supports all GGUF files.
        It is the preferred engine for GGUF models.

        Args:
            model_path: Path to the model file.

        Returns:
            True if the model format is GGUF, False otherwise.
        """
        fmt = detect_format(model_path, remote=self.host)
        return fmt == ModelFormat.GGUF
