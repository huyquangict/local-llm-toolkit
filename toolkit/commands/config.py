"""Config command: manage llama-swap YAML configuration (sub-app)."""

import asyncio
import re
import subprocess
import time
from pathlib import Path
from typing import Annotated, Optional

import httpx
import typer
import yaml
from rich.console import Console
from rich.table import Table

from toolkit.model.detector import ModelFormat, detect_format
from toolkit.util.llamaswap import LlamaSwapConfig, LlamaSwapModelConfig

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REMOTE = "local-llm-01"
_DEFAULT_CONFIG_PATH = "/opt/llama-swap/config.yaml"
_DEFAULT_API_URL = "http://100.114.246.68:8888"
_DEFAULT_PROXY = "http://100.114.246.68:8080"
_DEFAULT_ENV = ["CUDA_VISIBLE_DEVICES=0,1"]

MACRO_MAP: dict[str, str] = {
    "llamacpp": "llama-server",
    "turboquant": "turboquant-server",
}

# ---------------------------------------------------------------------------
# Typer sub-app
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="config",
    help="Manage the llama-swap configuration file and runtime.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctx_from_cmd(cmd: str) -> str:
    """Extract --ctx-size value from a command string.

    Args:
        cmd: Raw command string potentially containing --ctx-size.

    Returns:
        Context size as a string, or empty string if not found.
    """
    match = re.search(r"--ctx-size\s+(\d+)", cmd)
    return match.group(1) if match else ""


def _build_cmd(
    model_path: str,
    engine: str,
    ctx_len: int,
    mmproj_path: Optional[str],
    extra_args: Optional[str],
) -> str:
    """Build the llama-swap cmd string for a model entry.

    Args:
        model_path: Absolute path to the model file on the remote host.
        engine: Engine key (``"llamacpp"`` or ``"turboquant"``).
        ctx_len: Context window size.
        mmproj_path: Optional path to a multimodal projector file.
        extra_args: Extra CLI arguments to append verbatim.

    Returns:
        A multi-line cmd string using the appropriate macro variable.
    """
    macro = MACRO_MAP.get(engine, "llama-server")
    lines = [f"${{{macro}}}"]
    lines.append(f"--model {model_path}")
    if mmproj_path:
        lines.append(f"--mmproj {mmproj_path}")
    lines.append(f"--ctx-size {ctx_len}")
    if extra_args:
        lines.append(extra_args.strip())
    return "\n".join(lines) + "\n"


def _find_mmproj(model_path: str, remote: str) -> Optional[str]:
    """Check if a mmproj-*.gguf file exists alongside the model on the remote host.

    Args:
        model_path: Absolute path to the model file on the remote.
        remote: SSH host alias.

    Returns:
        Absolute path to the mmproj file, or None if not found.
    """
    model_dir = str(Path(model_path).parent)
    result = subprocess.run(
        ["ssh", remote, f"ls {model_dir}/mmproj-*.gguf 2>/dev/null | head -1"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def _default_ctx_len(fmt: ModelFormat, model_path: str) -> int:
    """Derive a sensible default context length for a given model format/path.

    MoE models get 262144; dense GGUF gets 131072.

    Args:
        fmt: Detected model format.
        model_path: Model file path (used to detect MoE heuristically).

    Returns:
        Default context length integer.
    """
    if fmt == ModelFormat.GGUF:
        # Heuristic: MoE models often have "moe" or "a\d+b" in their names
        lower = model_path.lower()
        if "moe" in lower or re.search(r"-a\d+b", lower):
            return 262144
        return 131072
    return 131072


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command("list")
def config_list(
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: 'table' or 'yaml'."),
    ] = "table",
) -> None:
    """List all models defined in the llama-swap config."""
    cfg = LlamaSwapConfig(
        remote=_REMOTE,
        config_path=_DEFAULT_CONFIG_PATH,
        api_base_url=_DEFAULT_API_URL,
    )
    try:
        cfg.load()
    except (FileNotFoundError, Exception) as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    active_model = cfg.get_active_model()

    if format == "yaml":
        models_only = {"models": {k: v.model_dump() for k, v in cfg.config.models.items()}}
        console.print(
            yaml.dump(models_only, default_flow_style=False, sort_keys=False, allow_unicode=True)
        )
        return

    # Table format
    table = Table(
        show_header=True,
        header_style="bold blue",
        border_style="dim",
        expand=False,
    )
    table.add_column("Model ID", style="bold", no_wrap=True)
    table.add_column("Name", style="cyan")
    table.add_column("Aliases", style="dim")
    table.add_column("Proxy", style="dim", no_wrap=True)
    table.add_column("Context", justify="right")
    table.add_column("Env", style="dim")
    table.add_column("Active?", justify="center")

    for model_id, model in cfg.config.models.items():
        is_active = active_model == model_id
        active_marker = "[green]●[/green]" if is_active else ""
        ctx = _ctx_from_cmd(model.cmd)
        aliases_str = ", ".join(model.aliases) if model.aliases else ""
        env_str = ", ".join(model.env) if model.env else ""
        table.add_row(
            model_id,
            model.name or "",
            aliases_str,
            model.proxy,
            ctx,
            env_str,
            active_marker,
        )

    model_count = len(cfg.config.models)
    active_label = f"  Active: [green]{active_model}[/green]" if active_model else "  No model active"
    console.print(table)
    console.print(f"\n  {model_count} model(s) defined.{active_label}")


@app.command("add")
def config_add(
    model_name: Annotated[
        str,
        typer.Argument(help="Logical name for the model in llama-swap routing."),
    ],
    model_path: Annotated[
        str,
        typer.Option("--path", "-p", help="Path to model file on local-llm-01."),
    ],
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            "-e",
            help="Inference engine: 'llamacpp', 'turboquant', 'vllm', 'sglang'.",
        ),
    ] = "llamacpp",
    ctx_len: Annotated[
        Optional[int],
        typer.Option("--ctx-len", "-c", help="Context length override for this model."),
    ] = None,
    extra_args: Annotated[
        Optional[str],
        typer.Option("--args", help="Extra engine CLI arguments as a quoted string."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be written without modifying the file."),
    ] = False,
) -> None:
    """Add a model entry to the llama-swap config."""
    cfg = LlamaSwapConfig(
        remote=_REMOTE,
        config_path=_DEFAULT_CONFIG_PATH,
        api_base_url=_DEFAULT_API_URL,
    )
    try:
        cfg.load()
    except (FileNotFoundError, Exception) as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    # Detect model format via SSH
    console.print(f"[dim]Detecting model format at {model_path} on {_REMOTE}...[/dim]")
    try:
        fmt = detect_format(model_path, remote=_REMOTE)
    except RuntimeError as exc:
        console.print(f"[yellow]Warning:[/yellow] Could not detect model format: {exc}")
        fmt = ModelFormat.UNKNOWN

    console.print(f"[dim]Format detected:[/dim] {fmt.value}")

    # Resolve context length
    resolved_ctx = ctx_len if ctx_len is not None else _default_ctx_len(fmt, model_path)

    # Look for an mmproj file alongside the model
    mmproj_path: Optional[str] = None
    if fmt == ModelFormat.GGUF:
        mmproj_path = _find_mmproj(model_path, _REMOTE)
        if mmproj_path:
            console.print(f"[dim]Found mmproj:[/dim] {mmproj_path}")

    # Build the cmd string
    cmd = _build_cmd(
        model_path=model_path,
        engine=engine,
        ctx_len=resolved_ctx,
        mmproj_path=mmproj_path,
        extra_args=extra_args,
    )

    model_config = LlamaSwapModelConfig(
        cmd=cmd,
        proxy=_DEFAULT_PROXY,
        env=list(_DEFAULT_ENV),
    )

    if dry_run:
        preview: dict[str, object] = {
            model_name: model_config.model_dump(exclude_none=False)
        }
        yaml_block = yaml.dump(
            preview,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )
        console.print("\n[bold blue]Dry run — generated YAML block:[/bold blue]")
        console.print(yaml_block)
        return

    try:
        cfg.add_model(model_name, model_config)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    try:
        cfg.save()
    except PermissionError as exc:
        console.print(f"[red]Failed to save config:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(
        f"[green]Model '[bold]{model_name}[/bold]' added successfully.[/green]\n"
        f"  Path:    {model_path}\n"
        f"  Engine:  {engine}\n"
        f"  Context: {resolved_ctx}\n"
        f"  Proxy:   {_DEFAULT_PROXY}"
    )


@app.command("remove")
def config_remove(
    model_name: Annotated[
        str,
        typer.Argument(help="Logical name of the model to remove from llama-swap config."),
    ],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip confirmation prompt."),
    ] = False,
) -> None:
    """Remove a model entry from the llama-swap config."""
    cfg = LlamaSwapConfig(
        remote=_REMOTE,
        config_path=_DEFAULT_CONFIG_PATH,
        api_base_url=_DEFAULT_API_URL,
    )
    try:
        cfg.load()
    except (FileNotFoundError, Exception) as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    if model_name not in cfg.config.models:
        console.print(f"[red]Model '[bold]{model_name}[/bold]' not found in config.[/red]")
        raise typer.Exit(code=1)

    # Warn if the model is currently active
    active_model = cfg.get_active_model()
    if active_model == model_name:
        console.print(
            f"[yellow]Warning:[/yellow] '[bold]{model_name}[/bold]' is currently active. "
            "Removing it while loaded may cause errors."
        )
        if not yes:
            confirmed = typer.confirm(
                f"Remove '{model_name}'? This cannot be undone.", default=False
            )
            if not confirmed:
                console.print("[dim]Aborted.[/dim]")
                raise typer.Exit(code=0)
    elif not yes:
        confirmed = typer.confirm(
            f"Remove '{model_name}'? This cannot be undone.", default=False
        )
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(code=0)

    try:
        cfg.remove_model(model_name)
    except KeyError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    try:
        cfg.save()
    except PermissionError as exc:
        console.print(f"[red]Failed to save config:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[green]Model '[bold]{model_name}[/bold]' removed successfully.[/green]")


@app.command("validate")
def config_validate(
    config_path: Annotated[
        Optional[str],
        typer.Option(
            "--config",
            "-c",
            help="Path to llama-swap YAML config (default: auto-detected from remote host).",
        ),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Fail if any referenced model file does not exist."),
    ] = False,
) -> None:
    """Validate the llama-swap YAML configuration for schema correctness."""
    resolved_path = config_path or _DEFAULT_CONFIG_PATH
    cfg = LlamaSwapConfig(
        remote=_REMOTE,
        config_path=resolved_path,
        api_base_url=_DEFAULT_API_URL,
    )
    try:
        cfg.load()
    except (FileNotFoundError, Exception) as exc:
        console.print(f"[red]Failed to load config from {resolved_path}:[/red] {exc}")
        raise typer.Exit(code=1)

    errors = cfg.validate(strict=strict)

    model_count = len(cfg.config.models)
    if not errors:
        console.print(
            f"[green]Config is valid[/green]  "
            f"({model_count} model{'s' if model_count != 1 else ''} defined)"
        )
        return

    for error in errors:
        console.print(f"[red]{error}[/red]")
    raise typer.Exit(code=1)


@app.command("reload")
def config_reload(
    wait: Annotated[
        bool,
        typer.Option("--wait", "-w", help="Wait for llama-swap to confirm successful reload."),
    ] = True,
    timeout: Annotated[
        int,
        typer.Option("--timeout", help="Seconds to wait for reload confirmation."),
    ] = 30,
) -> None:
    """Send a reload signal to the running llama-swap process."""
    cfg = LlamaSwapConfig(
        remote=_REMOTE,
        config_path=_DEFAULT_CONFIG_PATH,
        api_base_url=_DEFAULT_API_URL,
    )

    console.print("[dim]Sending reload signal to llama-swap...[/dim]")

    success = asyncio.run(cfg.reload(timeout=float(timeout)))

    if not success:
        console.print(
            f"[red]Reload request to {_DEFAULT_API_URL}/reload failed.[/red]\n"
            "[dim]Check that llama-swap is running and reachable.[/dim]"
        )
        raise typer.Exit(code=1)

    if not wait:
        console.print("[green]Reload signal sent.[/green]")
        return

    # Poll /health until 200 or timeout
    health_url = f"{_DEFAULT_API_URL}/health"
    deadline = time.monotonic() + timeout
    console.print(f"[dim]Waiting for llama-swap to become healthy ({timeout}s timeout)...[/dim]")

    while time.monotonic() < deadline:
        try:
            resp = httpx.get(health_url, timeout=3.0)
            if resp.status_code == 200:
                console.print("[green]llama-swap reloaded successfully[/green]")
                return
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError):
            pass
        time.sleep(2)

    console.print("[red]Reload timed out[/red]")
    raise typer.Exit(code=1)
