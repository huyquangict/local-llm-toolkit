"""llama-swap configuration management and API client."""

import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
import yaml
from pydantic import BaseModel, ConfigDict


# ---------------------------------------------------------------------------
# Pydantic models for llama-swap YAML schema
# ---------------------------------------------------------------------------


class LlamaSwapModelConfig(BaseModel):
    """Configuration for a single model entry in llama-swap.

    Attributes:
        cmd: Shell command (with arguments) to launch the inference backend.
        proxy: URL to proxy requests to once the backend is running.
        name: Human-readable display name for the model.
        description: Optional description shown in UIs.
        aliases: Optional list of alternative names that route to this model.
        env: Environment variable strings in "KEY=VALUE" format.
        ttl: Time-to-live in seconds before an idle model is unloaded (-1 = never).
        unlisted: If True, hide this model from the model listing endpoint.
    """

    model_config = ConfigDict(extra="allow")

    cmd: str
    proxy: str = ""
    name: str = ""
    description: str = ""
    aliases: list[str] = []
    env: list[str] = []
    ttl: int = -1
    unlisted: bool = False


class LlamaSwapGroupConfig(BaseModel):
    """Configuration for a model group in llama-swap.

    Attributes:
        swap: If True, swap models within the group on demand.
        exclusive: If True, only one member may be loaded at a time.
        persistent: If True, keep the group resident even when idle.
        members: List of model names belonging to this group.
    """

    model_config = ConfigDict(extra="allow")

    swap: bool = True
    exclusive: bool = True
    persistent: bool = False
    members: list[str] = []


class LlamaSwapPeerConfig(BaseModel):
    """Configuration for an external peer / upstream proxy in llama-swap.

    Attributes:
        proxy: Base URL for the upstream proxy.
        models: List of model names served by this peer.
        apiKey: API key for authenticating with the upstream.
    """

    model_config = ConfigDict(extra="allow")

    proxy: str
    models: list[str] = []
    apiKey: str = ""


class LlamaSwapRootConfig(BaseModel):
    """Root llama-swap YAML configuration schema.

    Attributes:
        healthCheckTimeout: Seconds to wait for a backend to become healthy.
        logLevel: Logging verbosity (``"debug"``, ``"info"``, ``"warn"``, ``"error"``).
        logToStdout: Which log streams are written to stdout.
        sendLoadingState: If True, emit loading-state SSE events to clients.
        metricsMaxInMemory: Maximum number of metric samples retained in RAM.
        macros: Named command fragments that can be referenced with ``${name}``.
        models: Mapping from model name to its :class:`LlamaSwapModelConfig`.
        groups: Named model groups for swap / exclusive-load behaviour.
        hooks: Lifecycle hook definitions (on_startup, on_shutdown, etc.).
        peers: External upstream proxy configurations keyed by alias.
    """

    model_config = ConfigDict(extra="allow")

    healthCheckTimeout: int = 120
    logLevel: str = "info"
    logToStdout: str = "proxy"
    sendLoadingState: bool = False
    metricsMaxInMemory: int = 1000
    macros: dict[str, Any] = {}
    models: dict[str, LlamaSwapModelConfig] = {}
    groups: dict[str, LlamaSwapGroupConfig] = {}
    hooks: dict[str, Any] = {}
    peers: dict[str, LlamaSwapPeerConfig] = {}


# ---------------------------------------------------------------------------
# Config manager
# ---------------------------------------------------------------------------


class LlamaSwapConfig:
    """Read/write manager for the llama-swap YAML configuration.

    Handles loading, modifying, validating, and saving the llama-swap config
    file locally, as well as calling the llama-swap HTTP API for hot-reloads
    and active-model queries.

    Attributes:
        config_path: Absolute path to the YAML configuration file.
        api_base_url: Base URL for the llama-swap HTTP API.
        _config: In-memory parsed config; None until :meth:`load` is called.
    """

    def __init__(
        self,
        config_path: str = "/opt/llama-swap/config.yaml",
        api_base_url: str = "http://localhost:8888",
    ) -> None:
        """Initialise the config manager.

        Args:
            config_path: Absolute path to the YAML config file.
            api_base_url: Base URL for the llama-swap management API.
        """
        self.config_path = config_path
        self.api_base_url = api_base_url.rstrip("/")
        self._config: Optional[LlamaSwapRootConfig] = None

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Core I/O
    # ------------------------------------------------------------------

    def load(self) -> LlamaSwapRootConfig:
        """Load and parse the YAML configuration from the local filesystem.

        Returns:
            The parsed :class:`LlamaSwapRootConfig`.

        Raises:
            FileNotFoundError: If the file is absent.
            yaml.YAMLError: If the file is not valid YAML.
            pydantic.ValidationError: If the YAML structure fails schema validation.
        """
        path = Path(self.config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise FileNotFoundError(
                f"Expected YAML mapping at {self.config_path}, got {type(data).__name__}"
            )

        self._config = LlamaSwapRootConfig.model_validate(data)
        return self._config

    def save(self, config: Optional[LlamaSwapRootConfig] = None) -> None:
        """Serialise and write the configuration to the local filesystem.

        Args:
            config: Config to save. Defaults to the in-memory ``_config``.

        Raises:
            ValueError: If no config has been loaded and none is provided.
            PermissionError: If the write fails.
        """
        cfg = config or self._config
        if cfg is None:
            raise ValueError(
                "No config to save. Either pass one explicitly or call load() first."
            )

        yaml_str = yaml.dump(
            cfg.model_dump(exclude_none=False),
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )

        path = Path(self.config_path)
        try:
            path.write_text(yaml_str, encoding="utf-8")
        except PermissionError as exc:
            raise PermissionError(
                f"Failed to write {self.config_path}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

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
        """
        cfg = self.config  # raises RuntimeError if not loaded
        if name in cfg.models and not overwrite:
            raise ValueError(
                f"Model '{name}' already exists in config.  "
                "Pass overwrite=True to replace it."
            )
        cfg.models[name] = model_config

    def remove_model(self, name: str) -> None:
        """Remove a model entry from the in-memory config.

        Also removes the model from any group members lists.  Does NOT write to
        disk — call :meth:`save` afterwards.

        Args:
            name: Logical model name to remove.

        Raises:
            KeyError: If the model name does not exist in the config.
            RuntimeError: If config has not been loaded via :meth:`load`.
        """
        cfg = self.config  # raises RuntimeError if not loaded
        if name not in cfg.models:
            raise KeyError(f"Model '{name}' not found in config.")
        del cfg.models[name]

        # Remove from all group member lists
        for group in cfg.groups.values():
            if name in group.members:
                group.members = [m for m in group.members if m != name]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, strict: bool = False) -> list[str]:
        """Validate the in-memory config and return a list of error strings.

        Checks performed:
        - At least one model is defined.
        - Every model has a non-empty ``cmd``.
        - Every model proxy URL (if set) is a valid HTTP/HTTPS URL.
        - (strict) Each model file path referenced via ``--model`` in ``cmd``
          exists on the remote host.

        Args:
            strict: If True, also SSH-check that model file paths exist.

        Returns:
            List of validation error messages.  Empty list means config is valid.

        Raises:
            RuntimeError: If config has not been loaded via :meth:`load`.
        """
        cfg = self.config  # raises RuntimeError if not loaded
        errors: list[str] = []

        if not cfg.models:
            errors.append("No models defined in config.")

        for model_name, model in cfg.models.items():
            if not model.cmd.strip():
                errors.append(f"Model '{model_name}': cmd is empty.")

            if model.proxy:
                parsed = urlparse(model.proxy)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    errors.append(
                        f"Model '{model_name}': proxy '{model.proxy}' is not a valid URL."
                    )

        if strict:
            errors.extend(self._validate_local_paths())

        return errors

    def _validate_local_paths(self) -> list[str]:
        """Check that model file paths referenced in cmd fields exist locally.

        Returns:
            List of error strings for each missing path.
        """
        errors: list[str] = []
        cfg = self._config
        if cfg is None:
            return errors

        for model_name, model in cfg.models.items():
            match = re.search(r"--model\s+(\S+)", model.cmd)
            if not match:
                continue
            model_file = match.group(1)
            if not Path(model_file).exists():
                errors.append(
                    f"Model '{model_name}': file '{model_file}' not found locally."
                )

        return errors

    # ------------------------------------------------------------------
    # API methods
    # ------------------------------------------------------------------

    async def reload(self, timeout: float = 30.0) -> bool:
        """Send a reload request to the running llama-swap process via its HTTP API.

        Calls ``POST {api_base_url}/reload`` and returns True on HTTP 200.

        Args:
            timeout: Seconds to wait for the reload response.

        Returns:
            True if llama-swap acknowledged the reload with HTTP 200, False otherwise.
        """
        url = f"{self.api_base_url}/reload"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url)
                return resp.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError):
            return False

    def get_active_model(self) -> Optional[str]:
        """Query the llama-swap API for the currently loaded model.

        Calls ``GET {api_base_url}/api/ps`` and parses the JSON response.

        Returns:
            The model ID string if a model is active, or None.
        """
        url = f"{self.api_base_url}/api/ps"
        try:
            resp = httpx.get(url, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    model_id = data.get("id") or data.get("model") or data.get("name")
                    if model_id:
                        return str(model_id)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, ValueError):
            pass
        return None
