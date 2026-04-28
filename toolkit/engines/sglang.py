"""SGLang inference engine integration."""

import subprocess
import time
from typing import Optional

import httpx

from toolkit.engines.base import Engine, EngineStatus, HealthInfo
from toolkit.model.detector import ModelFormat, detect_format

_PYTHON = "/home/huydq/.venv/bin/python"
_LOG_FILE = "/tmp/toolkit-sglang-bench.log"
_HEALTH_POLL_INTERVAL = 2.0
_HEALTH_POLL_TIMEOUT = 120.0

SGLANG_VERSION = "0.5.10"

# SGLang does NOT support AWQ_COMPRESSED_TENSORS — this is a known limitation.
# The compressed-tensors quantization format used by AutoAWQ is incompatible
# with SGLang's AWQ kernel, which expects a different tensor layout.
_COMPATIBLE_FORMATS = frozenset([ModelFormat.FP8, ModelFormat.BF16_SAFETENSORS])


class SGLangEngine(Engine):
    """SGLang inference engine (structured generation language runtime).

    SGLang provides high-throughput LLM inference with RadixAttention and
    continuous batching. Serves HF safetensors models and supports FP8 /
    BF16 quantization.

    Note:
        AWQ_COMPRESSED_TENSORS format is NOT supported — this is a known
        limitation. Use VLLMEngine(VLLMVariant.NIGHTLY) for AWQ models instead.

    Attributes:
        default_port: Default HTTP port for SGLang server (30000).
        _pid: PID of the running server process on the remote host, if started.
        _port: Active port the server is listening on.
        _version: Configured version string (0.5.10).
    """

    default_port: int = 30000

    def __init__(self, host: str = "local-llm-01") -> None:
        """Initialize the SGLang engine.

        Args:
            host: SSH alias or hostname for the remote inference server.
        """
        super().__init__(host=host)
        self._version: Optional[str] = SGLANG_VERSION
        self._pid: Optional[int] = None
        self._port: int = self.default_port

    @property
    def name(self) -> str:
        """Return the engine name."""
        return "SGLang"

    @property
    def version(self) -> Optional[str]:
        """Return the configured SGLang version string."""
        return self._version

    def start(self, model_path: str, **kwargs: object) -> bool:
        """Start the SGLang server on the remote host.

        Launches the server via SSH using nohup with tensor parallelism
        across both GPUs. Captures the PID from stdout, then polls the
        /health endpoint until ready or timeout is reached.

        Args:
            model_path: HuggingFace model ID or local safetensors directory path.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default: 30000).
                - ctx_len (int): Maximum context length (default: 32768).

        Returns:
            True if the SGLang server started and passed a health check.
        """
        port = int(kwargs.get("port", self.default_port))
        ctx_len = int(kwargs.get("ctx_len", 32768))
        self._port = port

        cmd = (
            f"nohup {_PYTHON} -m sglang.launch_server "
            f"--model-path {model_path} "
            f"--host 0.0.0.0 --port {port} "
            f"--tp-size 2 "
            f"--context-length {ctx_len} "
            f"--mem-fraction-static 0.85 "
            f"--trust-remote-code "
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
        """Stop the running SGLang server process on the remote host.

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
        """Query the SGLang server health endpoint (GET /health).

        Returns:
            HealthInfo with RUNNING status if the server responds 200,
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
        """Check whether the model format is compatible with SGLang.

        SGLang supports FP8 and BF16 safetensors models.
        AWQ_COMPRESSED_TENSORS is explicitly excluded — use vLLM nightly instead.
        GGUF files are not supported.

        Args:
            model_path: Path to a model directory or HF repo ID.

        Returns:
            True if the model is FP8 or BF16 safetensors, False otherwise.
        """
        try:
            fmt = detect_format(model_path, remote=self.host)
        except RuntimeError:
            return False
        return fmt in _COMPATIBLE_FORMATS
