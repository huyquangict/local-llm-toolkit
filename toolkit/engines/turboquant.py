"""llama-cpp-turboquant inference engine integration."""

from typing import Optional

from toolkit.engines.base import Engine, EngineStatus, HealthInfo


class TurboquantEngine(Engine):
    """llama-cpp-turboquant inference engine.

    An enhanced llama.cpp fork with turboquant INT4/INT8 quantization kernels
    optimized for NVIDIA GPUs. Serves GGUF models with turboquant quantized weights.
    Runs on the remote host local-llm-01 via SSH subprocess management.

    Attributes:
        default_port: Default HTTP port for turboquant server (8081).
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

        Args:
            model_path: Absolute path to a turboquant-compatible GGUF model.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default: 8081).
                - ctx_len (int): Context window size (default: 4096).
                - n_gpu_layers (int): GPU layers to offload (-1 = all).
                - quant_type (str): Turboquant kernel variant ('int4', 'int8').

        Returns:
            True if the server started and passed a health check, False otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("TurboquantEngine.start() is not yet implemented.")

    def stop(self) -> bool:
        """Stop the running turboquant server process on the remote host.

        Returns:
            True if the process was terminated, False if it was not running.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("TurboquantEngine.stop() is not yet implemented.")

    def health(self) -> HealthInfo:
        """Query the turboquant server health endpoint.

        Returns:
            HealthInfo with the current operational status.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("TurboquantEngine.health() is not yet implemented.")

    def is_compatible(self, model_path: str) -> bool:
        """Check whether the model is compatible with turboquant.

        A model is compatible if it is a GGUF file quantized with turboquant
        INT4/INT8 kernels (detected via GGUF metadata quantization type key).

        Args:
            model_path: Path to the model file.

        Returns:
            True if the model uses a turboquant-compatible quantization.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("TurboquantEngine.is_compatible() is not yet implemented.")
