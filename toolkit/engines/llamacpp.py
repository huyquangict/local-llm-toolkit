"""llama.cpp inference engine integration."""

from typing import Optional

from toolkit.engines.base import Engine, EngineStatus, HealthInfo


class LlamaCppEngine(Engine):
    """llama.cpp inference engine (llama-server / llama-cli).

    Serves GGUF-format models via the llama.cpp HTTP server.
    Runs on the remote host local-llm-01 via SSH subprocess management.

    Attributes:
        default_port: Default HTTP port for llama-server (8080).
        _version: Cached version string from llama-server --version.
    """

    default_port: int = 8080

    def __init__(self, host: str = "local-llm-01") -> None:
        """Initialize the llama.cpp engine.

        Args:
            host: SSH alias or hostname for the remote inference server.
        """
        super().__init__(host=host)
        self._version: Optional[str] = None

    @property
    def name(self) -> str:
        """Return the engine name."""
        return "llama.cpp"

    @property
    def version(self) -> Optional[str]:
        """Return the detected llama.cpp version, or None if not installed."""
        return self._version

    def start(self, model_path: str, **kwargs: object) -> bool:
        """Start llama-server on the remote host with the given GGUF model.

        Args:
            model_path: Absolute path to a GGUF model file on the remote host.
            **kwargs: Supported overrides:
                - port (int): HTTP port (default: 8080).
                - ctx_len (int): Context window size (default: 4096).
                - n_gpu_layers (int): GPU layers to offload (-1 = all).
                - n_parallel (int): Number of parallel slots.

        Returns:
            True if llama-server started and passed a health check, False otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaCppEngine.start() is not yet implemented.")

    def stop(self) -> bool:
        """Stop the running llama-server process on the remote host.

        Returns:
            True if the process was terminated, False if it was not running.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaCppEngine.stop() is not yet implemented.")

    def health(self) -> HealthInfo:
        """Query the llama-server health endpoint (GET /health).

        Returns:
            HealthInfo with status RUNNING if /health returns 200,
            STOPPED if connection refused, or ERROR otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaCppEngine.health() is not yet implemented.")

    def is_compatible(self, model_path: str) -> bool:
        """Check whether the model is a GGUF file compatible with llama.cpp.

        Args:
            model_path: Path to the model file.

        Returns:
            True if the file ends with .gguf, False otherwise.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaCppEngine.is_compatible() is not yet implemented.")
