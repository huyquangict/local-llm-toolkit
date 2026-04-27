"""Abstract base class for inference engines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EngineStatus(str, Enum):
    """Operational status of an inference engine."""

    RUNNING = "running"
    STOPPED = "stopped"
    STARTING = "starting"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass
class HealthInfo:
    """Health and runtime information for a running engine."""

    status: EngineStatus
    pid: Optional[int] = None
    port: Optional[int] = None
    model_loaded: Optional[str] = None
    uptime_seconds: Optional[float] = None
    error_message: Optional[str] = None
    extra: dict[str, object] = field(default_factory=dict)


class Engine(ABC):
    """Abstract base class for all inference engine integrations.

    Each concrete subclass represents a specific inference backend
    (llama.cpp, vLLM, SGLang, etc.) and provides a uniform interface
    for lifecycle management and compatibility checking.

    Attributes:
        name: Human-readable engine identifier.
        version: Installed version string (populated at init if detectable).
        host: SSH hostname where the engine runs (default: 'local-llm-01').
    """

    def __init__(self, host: str = "local-llm-01") -> None:
        """Initialize the engine with the remote host.

        Args:
            host: SSH alias or hostname for the remote inference server.
        """
        self.host = host

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the human-readable name of this engine."""
        ...

    @property
    @abstractmethod
    def version(self) -> Optional[str]:
        """Return the installed version string, or None if not detectable."""
        ...

    @abstractmethod
    def start(self, model_path: str, **kwargs: object) -> bool:
        """Start the inference engine with the given model.

        Args:
            model_path: Path to the model file or directory on the remote host.
            **kwargs: Engine-specific startup parameters (port, ctx_len, etc.).

        Returns:
            True if the engine started successfully, False otherwise.
        """
        ...

    @abstractmethod
    def stop(self) -> bool:
        """Stop the running inference engine.

        Returns:
            True if the engine was stopped successfully, False otherwise.
        """
        ...

    @abstractmethod
    def health(self) -> HealthInfo:
        """Query the current health and status of the engine.

        Returns:
            A HealthInfo dataclass with status, PID, loaded model, etc.
        """
        ...

    @abstractmethod
    def is_compatible(self, model_path: str) -> bool:
        """Check whether the given model is compatible with this engine.

        Args:
            model_path: Path to the model file or directory.

        Returns:
            True if this engine can serve the given model, False otherwise.
        """
        ...

    def __repr__(self) -> str:
        """Return a developer-friendly string representation."""
        return f"{self.__class__.__name__}(name={self.name!r}, host={self.host!r})"
