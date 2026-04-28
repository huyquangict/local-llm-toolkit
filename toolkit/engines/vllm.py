"""vLLM inference engine integration (stable + nightly variants)."""

import subprocess
import time
from enum import Enum
from typing import Optional

import httpx

from toolkit.engines.base import Engine, EngineStatus, HealthInfo
from toolkit.model.detector import ModelFormat, detect_format

_STABLE_PYTHON = "/home/huydq/vllm/.venv/bin/python"
_NIGHTLY_PYTHON = "/home/huydq/vllm-dflash/bin/python"
_LOG_FILE = "/tmp/toolkit-vllm-bench.log"
_HEALTH_POLL_INTERVAL = 2.0
_HEALTH_POLL_TIMEOUT = 120.0

VLLM_STABLE_VERSION = "0.17.1"
VLLM_NIGHTLY_VERSION = "0.19.1rc1"

_COMPATIBLE_FORMATS = frozenset(
    [ModelFormat.AWQ_COMPRESSED_TENSORS, ModelFormat.FP8, ModelFormat.BF16_SAFETENSORS]
)


class VLLMVariant(str, Enum):
    """vLLM deployment variant."""

    STABLE = "stable"
    NIGHTLY = "nightly"


# Default ports for each variant
_VARIANT_PORTS: dict[VLLMVariant, int] = {
    VLLMVariant.STABLE: 8000,
    VLLMVariant.NIGHTLY: 8001,
}


class VLLMEngine(Engine):
    """vLLM inference engine (OpenAI-compatible API server).

    Supports both the stable release (0.17.1) and the nightly pre-release
    (0.19.1rc1), selectable via the ``variant`` parameter. Serves HF-format
    models including AWQ, FP8, and BF16 safetensors.

    Attributes:
        variant: Whether this instance targets the stable or nightly vLLM install.
        default_port: Default HTTP port derived from variant.
        _pid: PID of the running server process on the remote host, if started.
        _port: Active port the server is listening on.
        _version: Cached version string.
    """

    def __init__(
        self,
        variant: VLLMVariant = VLLMVariant.STABLE,
        host: str = "local-llm-01",
    ) -> None:
        """Initialize the vLLM engine for a specific variant.

        Args:
            variant: VLLMVariant.STABLE (0.17.1) or VLLMVariant.NIGHTLY (0.19.1rc1).
            host: SSH alias or hostname for the remote inference server.
        """
        super().__init__(host=host)
        self.variant = variant
        self.default_port = _VARIANT_PORTS[variant]
        self._version: Optional[str] = (
            VLLM_STABLE_VERSION if variant == VLLMVariant.STABLE else VLLM_NIGHTLY_VERSION
        )
        self._pid: Optional[int] = None
        self._port: int = self.default_port

    @property
    def name(self) -> str:
        """Return the engine name including variant."""
        return f"vLLM ({self.variant.value})"

    @property
    def version(self) -> Optional[str]:
        """Return the configured vLLM version string."""
        return self._version

    def start(self, model_path: str, **kwargs: object) -> bool:
        """Start the vLLM OpenAI-compatible server on the remote host.

        Launches the server via SSH using nohup. Detects model format to
        automatically add AWQ quantization flag when needed. Captures the
        PID from stdout, then polls the /health endpoint until ready or
        timeout is reached.

        Args:
            model_path: HuggingFace model ID or local safetensors directory path.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default from variant).
                - max_model_len (int): Maximum context length (default: 32768).
                - gpu_mem_util (float): Fraction of VRAM to allocate (default: 0.90).
                - quantization (str): Explicit quantization override ('awq', 'fp8', None).

        Returns:
            True if vLLM server started and /health returned 200, False otherwise.
        """
        port = int(kwargs.get("port", self.default_port))
        max_model_len = int(kwargs.get("max_model_len", 32768))
        gpu_mem_util = float(kwargs.get("gpu_mem_util", 0.90))
        self._port = port

        # Select python binary based on variant
        python_bin = _STABLE_PYTHON if self.variant == VLLMVariant.STABLE else _NIGHTLY_PYTHON

        # Detect model format to determine quantization flag
        _quant_kwarg = kwargs.get("quantization")
        quantization: Optional[str] = str(_quant_kwarg) if _quant_kwarg else None
        if quantization is None:
            try:
                fmt = detect_format(model_path, remote=self.host)
                if fmt == ModelFormat.AWQ_COMPRESSED_TENSORS:
                    quantization = "awq"
            except RuntimeError:
                pass

        quant_flag = f"--quantization {quantization}" if quantization else ""

        cmd = (
            f"nohup {python_bin} -m vllm.entrypoints.openai.api_server "
            f"--model {model_path} --host 0.0.0.0 --port {port} "
            f"--tensor-parallel-size 2 "
            f"--max-model-len {max_model_len} "
            f"--gpu-memory-utilization {gpu_mem_util} "
            f"{quant_flag} "
            f"> {_LOG_FILE} 2>&1 & echo $!"
        ).strip()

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
        """Stop the running vLLM server process on the remote host.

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
        """Query the vLLM server health endpoint (GET /health).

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
        """Check whether the model format is compatible with vLLM.

        vLLM supports HF safetensors (BF16, FP8, AWQ compressed-tensors) but
        does NOT support raw GGUF files.

        Args:
            model_path: Path to a model directory or HF repo ID.

        Returns:
            True if the model is a safetensors-based format, False for GGUF.
        """
        try:
            fmt = detect_format(model_path, remote=self.host)
        except RuntimeError:
            return False
        return fmt in _COMPATIBLE_FORMATS
