"""vLLM inference engine integration (stable + nightly variants)."""

from enum import Enum
from typing import Optional

from toolkit.engines.base import Engine, EngineStatus, HealthInfo


class VLLMVariant(str, Enum):
    """vLLM deployment variant."""

    STABLE = "stable"
    NIGHTLY = "nightly"


VLLM_STABLE_VERSION = "0.17.1"
VLLM_NIGHTLY_VERSION = "0.19.1rc1"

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

        Args:
            model_path: HuggingFace model ID or local safetensors directory path.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default from variant).
                - tensor_parallel_size (int): TP degree across GPUs.
                - max_model_len (int): Maximum context length.
                - gpu_memory_utilization (float): Fraction of VRAM to allocate.
                - quantization (str): Quantization scheme ('awq', 'fp8', None).
                - dtype (str): Compute dtype ('bfloat16', 'float16', 'auto').

        Returns:
            True if vLLM server started and /health returned 200, False otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("VLLMEngine.start() is not yet implemented.")

    def stop(self) -> bool:
        """Stop the running vLLM server process on the remote host.

        Returns:
            True if the process was terminated, False if it was not running.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("VLLMEngine.stop() is not yet implemented.")

    def health(self) -> HealthInfo:
        """Query the vLLM server health endpoint (GET /health).

        Returns:
            HealthInfo with RUNNING status if the server responds, STOPPED otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("VLLMEngine.health() is not yet implemented.")

    def is_compatible(self, model_path: str) -> bool:
        """Check whether the model format is compatible with vLLM.

        vLLM supports HF safetensors (BF16, FP8, AWQ compressed-tensors) but
        does NOT support raw GGUF files.

        Args:
            model_path: Path to a model directory or HF repo ID.

        Returns:
            True if the model is a safetensors-based format, False for GGUF.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("VLLMEngine.is_compatible() is not yet implemented.")
