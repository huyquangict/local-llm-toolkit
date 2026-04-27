"""llama-swap configuration management and API client."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pydantic models for llama-swap YAML schema
# ---------------------------------------------------------------------------


class LlamaSwapModelConfig(BaseModel):
    """Configuration for a single model entry in llama-swap.

    Attributes:
        cmd: Shell command (with arguments) to launch the inference backend.
        proxy: URL to proxy requests to once the backend is running.
        aliases: Optional list of alternative names that route to this model.
        ttl: Time-to-live in seconds before an idle model is unloaded (0 = never).
        use_once: If True, unload the model after a single request.
        env: Environment variables to inject when launching the backend process.
    """

    cmd: str
    proxy: str
    aliases: list[str] = Field(default_factory=list)
    ttl: int = 0
    use_once: bool = False
    env: dict[str, str] = Field(default_factory=dict)


class LlamaSwapHealthConfig(BaseModel):
    """Health check configuration for llama-swap.

    Attributes:
        path: HTTP path for the health probe (e.g. ``"/health"``).
        timeout: Per-attempt timeout in seconds.
        retries: Number of retry attempts before declaring unhealthy.
    """

    path: str = "/health"
    timeout: int = 5
    retries: int = 3


class LlamaSwapRootConfig(BaseModel):
    """Root llama-swap YAML configuration schema.

    Attributes:
        host: Interface and port for llama-swap to listen on (e.g. ``":8888"``).
        healthCheckTimeout: Seconds to wait for a backend to become healthy.
        models: Mapping from model name to its :class:`LlamaSwapModelConfig`.
        log_level: Logging verbosity (``"debug"``, ``"info"``, ``"warn"``, ``"error"``).
    """

    host: str = ":8888"
    healthCheckTimeout: int = 120
    models: dict[str, LlamaSwapModelConfig] = Field(default_factory=dict)
    log_level: str = "info"


# ---------------------------------------------------------------------------
# Config manager
# ---------------------------------------------------------------------------


class LlamaSwapConfig:
    """Read/write manager for the llama-swap YAML configuration.

    Handles loading, modifying, validating, and saving the llama-swap config
    file, as well as calling the llama-swap HTTP API for hot-reloads.

    Attributes:
        config_path: Filesystem path to the YAML configuration file.
        api_base_url: Base URL for the llama-swap HTTP API (default: http://local-llm-01:8888).
        _config: In-memory parsed config; None until :meth:`load` is called.
    """

    def __init__(
        self,
        config_path: str | Path,
        api_base_url: str = "http://local-llm-01:8888",
    ) -> None:
        """Initialize the config manager.

        Args:
            config_path: Path to the llama-swap YAML configuration file.
            api_base_url: Base URL for the llama-swap management API.
        """
        self.config_path = Path(config_path)
        self.api_base_url = api_base_url.rstrip("/")
        self._config: Optional[LlamaSwapRootConfig] = None

    def load(self) -> LlamaSwapRootConfig:
        """Load and parse the YAML configuration from disk.

        Returns:
            The parsed :class:`LlamaSwapRootConfig`.

        Raises:
            FileNotFoundError: If the config file does not exist.
            yaml.YAMLError: If the file is not valid YAML.
            pydantic.ValidationError: If the YAML structure fails schema validation.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.load() is not yet implemented.")

    def save(self, config: Optional[LlamaSwapRootConfig] = None) -> None:
        """Serialise and write the configuration back to disk.

        Args:
            config: Config to save. Defaults to the in-memory ``_config``.

        Raises:
            ValueError: If no config has been loaded and none is provided.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.save() is not yet implemented.")

    def add_model(
        self,
        name: str,
        model_config: LlamaSwapModelConfig,
        overwrite: bool = False,
    ) -> None:
        """Add or update a model entry in the in-memory config.

        Does NOT write to disk — call :meth:`save` afterwards.

        Args:
            name: Logical model name (routing key in llama-swap).
            model_config: Model configuration to add.
            overwrite: If False and the name already exists, raise ValueError.

        Raises:
            ValueError: If ``name`` already exists and ``overwrite`` is False.
            RuntimeError: If config has not been loaded via :meth:`load`.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.add_model() is not yet implemented.")

    def remove_model(self, name: str) -> None:
        """Remove a model entry from the in-memory config.

        Does NOT write to disk — call :meth:`save` afterwards.

        Args:
            name: Logical model name to remove.

        Raises:
            KeyError: If the model name does not exist in the config.
            RuntimeError: If config has not been loaded via :meth:`load`.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.remove_model() is not yet implemented.")

    def validate(self, strict: bool = False) -> list[str]:
        """Validate the in-memory config and return a list of error/warning strings.

        Args:
            strict: If True, also check that every model file referenced by
                ``cmd`` actually exists on the filesystem.

        Returns:
            List of validation error messages. Empty list means the config is valid.

        Raises:
            RuntimeError: If config has not been loaded via :meth:`load`.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.validate() is not yet implemented.")

    async def reload(self, timeout: float = 30.0) -> bool:
        """Send a reload request to the running llama-swap process via its API.

        Calls ``POST {api_base_url}/reload`` and waits for a 200 response.

        Args:
            timeout: Seconds to wait for the reload to complete.

        Returns:
            True if llama-swap acknowledged the reload, False otherwise.

        Raises:
            httpx.HTTPStatusError: If the API returns a non-2xx status.
            httpx.TimeoutException: If the request exceeds ``timeout`` seconds.
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError("LlamaSwapConfig.reload() is not yet implemented.")

    @property
    def config(self) -> LlamaSwapRootConfig:
        """Return the loaded config, raising RuntimeError if not yet loaded.

        Raises:
            RuntimeError: If :meth:`load` has not been called.
        """
        if self._config is None:
            raise RuntimeError(
                "Config has not been loaded. Call LlamaSwapConfig.load() first."
            )
        return self._config
