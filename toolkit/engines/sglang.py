"""SGLang inference engine integration."""

from typing import Optional

from toolkit.engines.base import Engine, EngineStatus, HealthInfo

SGLANG_VERSION = "0.5.10"


class SGLangEngine(Engine):
    """SGLang inference engine (structured generation language runtime).

    SGLang provides high-throughput LLM inference with RadixAttention and
    continuous batching. Serves HF safetensors models and supports FP8 / AWQ
    quantization. Runs on the remote host local-llm-01 via SSH subprocess.

    Attributes:
        default_port: Default HTTP port for SGLang server (30000).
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

        Args:
            model_path: HuggingFace model ID or local safetensors directory path.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default: 30000).
                - tp_size (int): Tensor parallel size.
                - mem_fraction_static (float): Fraction of VRAM for static KV cache.
                - quantization (str): Quantization type ('fp8', 'awq', None).
                - dtype (str): Compute dtype ('bfloat16', 'float16', 'auto').
                - max_total_tokens (int): Maximum total tokens across all requests.

        Returns:
            True if the SGLang server started and passed a health check.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("SGLangEngine.start() is not yet implemented.")

    def stop(self) -> bool:
        """Stop the running SGLang server process on the remote host.

        Returns:
            True if the process was terminated, False if it was not running.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("SGLangEngine.stop() is not yet implemented.")

    def health(self) -> HealthInfo:
        """Query the SGLang server health endpoint (GET /health).

        Returns:
            HealthInfo with RUNNING status if the server responds, STOPPED otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("SGLangEngine.health() is not yet implemented.")

    def is_compatible(self, model_path: str) -> bool:
        """Check whether the model format is compatible with SGLang.

        SGLang supports HF safetensors models (BF16, FP8, AWQ) but does NOT
        support GGUF files.

        Args:
            model_path: Path to a model directory or HF repo ID.

        Returns:
            True if the model is a safetensors-based directory, False for GGUF.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("SGLangEngine.is_compatible() is not yet implemented.")
