"""Models command: manage local model files on remote host (sub-app)."""

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Optional

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table, box
from rich.text import Text

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SSH_HOST = "local-llm-01"
MODELS_DIR = "/home/huydq/models"
LLAMA_SWAP_API = "http://100.114.246.68:8888"

app = typer.Typer(
    name="models",
    help="Manage model files stored on local-llm-01:/home/huydq/models/.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ModelEntry:
    """A single model entry discovered on the remote host.

    Attributes:
        name: Display name (basename of path).
        path: Full remote path.
        size_bytes: Size in bytes (0 for directories before du lookup).
        mtime_epoch: Modification time as Unix epoch float.
        fmt: Human-readable format string (GGUF, AWQ compressed-tensors, etc.).
        is_dir: True when the entry is a directory.
        active: True when this model is currently loaded in llama-swap.
    """

    name: str
    path: str
    size_bytes: int
    mtime_epoch: float
    fmt: str
    is_dir: bool
    active: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_ssh(cmd: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    """Execute a shell command on the remote host and return the result.

    Args:
        cmd: Shell command to run on the remote.
        timeout: Maximum seconds to wait.

    Returns:
        Completed process with stdout/stderr captured as text.

    Raises:
        typer.Exit: On SSH binary not found or connection timeout.
    """
    try:
        return subprocess.run(
            ["ssh", SSH_HOST, cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        console.print(
            Panel(
                f"[red]SSH connection to [bold]{SSH_HOST}[/bold] timed out after {timeout:.0f}s.[/red]\n"
                "[dim]Verify: ssh local-llm-01[/dim]",
                title="[bold red]Connection Timeout[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    except FileNotFoundError:
        console.print(
            Panel(
                "[red]'ssh' binary not found in PATH.[/red]",
                title="[bold red]SSH Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)


def _fmt_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable size string.

    Args:
        size_bytes: Size in bytes.

    Returns:
        String like ``60.8 G`` or ``512 M``.
    """
    gib = size_bytes / (1024 ** 3)
    if gib >= 1.0:
        return f"{gib:.1f} G"
    mib = size_bytes / (1024 ** 2)
    return f"{mib:.0f} M"


def _fmt_modified(epoch: float) -> str:
    """Format a Unix epoch as a ``YYYY-MM-DD`` date string.

    Args:
        epoch: Unix timestamp.

    Returns:
        ISO date string.
    """
    if epoch <= 0:
        return "—"
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")


def _heuristic_format(path: str, is_dir: bool) -> str:
    """Determine model format from path heuristics without making SSH calls.

    Args:
        path: Remote path string.
        is_dir: True when the path is a directory.

    Returns:
        Human-readable format label.
    """
    name_upper = path.upper()
    if path.endswith(".gguf"):
        return "GGUF"
    if is_dir:
        if "AWQ" in name_upper:
            return "AWQ compressed-tensors"
        if "FP8" in name_upper:
            return "FP8"
        if "BF16" in name_upper:
            return "BF16 safetensors"
    return "UNKNOWN"


def _get_active_model() -> Optional[str]:
    """Query llama-swap for the currently loaded model path.

    Returns:
        The model path string if a model is loaded, or None on any error.
    """
    try:
        resp = httpx.get(f"{LLAMA_SWAP_API}/api/ps", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        # llama-swap /api/ps response mirrors the Ollama API:
        # {"models": [{"name": "...", "model": "/path/to/model", ...}]}
        models_list = data.get("models") or []
        if models_list:
            first = models_list[0]
            return str(first.get("model") or first.get("name") or "")
        return None
    except Exception:
        return None


def _get_dir_size(path: str) -> int:
    """Retrieve the total disk usage of a remote directory in bytes.

    Args:
        path: Absolute remote directory path.

    Returns:
        Size in bytes, or 0 if the command fails.
    """
    result = _run_ssh(f"du -sb {path} 2>/dev/null | cut -f1", timeout=30.0)
    if result.returncode != 0 or not result.stdout.strip():
        return 0
    try:
        return int(result.stdout.strip())
    except ValueError:
        return 0


def _fetch_models(remote: str) -> list[ModelEntry]:
    """SSH to the remote and enumerate GGUF files and model directories.

    Args:
        remote: SSH host alias (currently unused — always uses SSH_HOST constant,
            kept for API consistency).

    Returns:
        List of :class:`ModelEntry` instances discovered under ``MODELS_DIR``.
    """
    # Single SSH call: list GGUF files and top-level directories
    find_cmd = (
        f"find {MODELS_DIR} -maxdepth 2 -name '*.gguf' -printf '%p\\t%s\\t%T@\\n' 2>/dev/null; "
        f"find {MODELS_DIR} -maxdepth 1 -mindepth 1 -type d -printf '%p\\t0\\t%T@\\n' 2>/dev/null"
    )
    result = _run_ssh(find_cmd, timeout=30.0)
    if result.returncode not in (0, 1):
        console.print(
            Panel(
                f"[red]Failed to list models on {SSH_HOST}.[/red]\n"
                f"[dim]{result.stderr.strip()}[/dim]",
                title="[bold red]SSH Error[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    entries: list[ModelEntry] = []
    seen_paths: set[str] = set()

    for raw_line in result.stdout.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        parts = raw_line.split("\t")
        if len(parts) < 3:
            continue
        path, size_str, mtime_str = parts[0], parts[1], parts[2]

        # Skip hidden paths
        if "/." in path:
            continue

        if path in seen_paths:
            continue
        seen_paths.add(path)

        is_dir = not path.endswith(".gguf")

        try:
            size_bytes = int(size_str)
        except ValueError:
            size_bytes = 0

        try:
            mtime = float(mtime_str)
        except ValueError:
            mtime = 0.0

        fmt = _heuristic_format(path, is_dir)
        name = path.split("/")[-1]

        entries.append(
            ModelEntry(
                name=name,
                path=path,
                size_bytes=size_bytes,
                mtime_epoch=mtime,
                fmt=fmt,
                is_dir=is_dir,
            )
        )

    # Resolve directory sizes that came back as 0 from find -printf
    for entry in entries:
        if entry.is_dir and entry.size_bytes == 0:
            entry.size_bytes = _get_dir_size(entry.path)

    return entries


def _get_free_space() -> int:
    """Return free bytes at the models directory on the remote host.

    Returns:
        Free space in bytes, or 0 on failure.
    """
    result = _run_ssh(
        f"df -B1 {MODELS_DIR} 2>/dev/null | tail -1 | awk '{{print $4}}'",
        timeout=10.0,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return 0
    try:
        return int(result.stdout.strip())
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


@app.command("list")
def models_list(
    pattern: Annotated[
        Optional[str],
        typer.Argument(help="Optional glob/substring filter for model names."),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: 'table', 'json', or 'plain'."),
    ] = "table",
    sort_by: Annotated[
        str,
        typer.Option("--sort-by", help="Sort column: 'name', 'size', 'modified'."),
    ] = "name",
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host to list models from (default: local-llm-01)."),
    ] = None,
) -> None:
    """List all model files on the remote model storage."""
    valid_formats = {"table", "json", "plain"}
    if format not in valid_formats:
        console.print(f"[red]Invalid --format '{format}'. Must be one of: {', '.join(sorted(valid_formats))}[/red]")
        raise typer.Exit(code=1)

    valid_sorts = {"name", "size", "modified"}
    if sort_by not in valid_sorts:
        console.print(f"[red]Invalid --sort-by '{sort_by}'. Must be one of: {', '.join(sorted(valid_sorts))}[/red]")
        raise typer.Exit(code=1)

    host = remote or SSH_HOST
    console.print(f"[dim]Fetching model list from {host}...[/dim]")

    entries = _fetch_models(host)
    active_path = _get_active_model()

    # Mark active model
    if active_path:
        for entry in entries:
            if active_path in entry.path or entry.path in active_path or entry.name in active_path:
                entry.active = True

    # Apply pattern filter
    if pattern:
        pat_lower = pattern.lower()
        entries = [e for e in entries if pat_lower in e.name.lower()]

    # Sort
    if sort_by == "size":
        entries.sort(key=lambda e: e.size_bytes, reverse=True)
    elif sort_by == "modified":
        entries.sort(key=lambda e: e.mtime_epoch, reverse=True)
    else:
        entries.sort(key=lambda e: e.name.lower())

    # JSON output
    if format == "json":
        output = [
            {
                "name": e.name,
                "path": e.path,
                "size_bytes": e.size_bytes,
                "format": e.fmt,
                "modified": _fmt_modified(e.mtime_epoch),
                "active": e.active,
            }
            for e in entries
        ]
        console.print_json(json.dumps(output, indent=2))
        return

    # Plain output
    if format == "plain":
        for e in entries:
            console.print(e.path)
        return

    # Table output
    table = Table(
        box=box.HEAVY_HEAD,
        show_header=True,
        header_style="bold",
        border_style="dim",
    )
    table.add_column("Model", style="white", no_wrap=False, min_width=30)
    table.add_column("Size", justify="right", style="cyan", min_width=8)
    table.add_column("Format", style="green", min_width=24)
    table.add_column("Modified", justify="center", style="dim", min_width=12)
    table.add_column("Status", justify="center", min_width=8)

    for entry in entries:
        name_text = entry.name
        status_text = Text()
        if entry.active:
            status_text.append("● active", style="bold green")
        else:
            status_text.append("")

        table.add_row(
            name_text,
            _fmt_size(entry.size_bytes),
            entry.fmt,
            _fmt_modified(entry.mtime_epoch),
            status_text,
        )

    total_bytes = sum(e.size_bytes for e in entries)
    free_bytes = _get_free_space()
    free_str = _fmt_size(free_bytes) if free_bytes > 0 else "unknown"

    console.print()
    console.print(table)
    console.print()
    console.print(
        f"[dim]{len(entries)} model{'s' if len(entries) != 1 else ''}"
        f" · {_fmt_size(total_bytes)} total"
        f" · {free_str} free[/dim]"
    )
    console.print()


@app.command("rm")
def models_rm(
    model_name: Annotated[
        str,
        typer.Argument(help="Model filename or directory name to remove."),
    ],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip confirmation prompt."),
    ] = False,
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host (default: local-llm-01)."),
    ] = None,
) -> None:
    """Remove a model file or directory from the remote model storage."""
    # Step 1: Find the model on the remote
    find_cmd = (
        f"find {MODELS_DIR} -maxdepth 2 "
        f"\\( -name '{model_name}' -o -name '{model_name}*' \\) 2>/dev/null | head -3"
    )
    result = _run_ssh(find_cmd, timeout=15.0)

    matches = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not matches:
        console.print(
            Panel(
                f"[red]Model [bold]{model_name}[/bold] not found under {MODELS_DIR}.[/red]\n"
                "[dim]Run [bold]toolkit models list[/bold] to see available models.[/dim]",
                title="[bold red]Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # Use the first match
    target_path = matches[0]

    # Step 2: Get size for display
    size_result = _run_ssh(f"du -sh {target_path} 2>/dev/null | cut -f1", timeout=15.0)
    size_display = size_result.stdout.strip() or "unknown"

    # Step 3: Check if active
    active_path = _get_active_model()
    if active_path and (active_path in target_path or target_path in active_path or model_name in active_path):
        console.print(
            f"[red]Cannot remove: model is currently loaded in llama-swap[/red]"
        )
        raise typer.Exit(code=1)

    # Step 4: Confirmation
    if not yes:
        console.print(f"\n[bold]Path:[/bold]  {target_path}")
        console.print(f"[bold]Size:[/bold]  {size_display}\n")
        confirmed = typer.confirm("Delete this model? This cannot be undone.")
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(code=0)

    # Step 5: Delete
    is_dir_result = _run_ssh(f"test -d {target_path} && echo dir || echo file", timeout=5.0)
    if is_dir_result.stdout.strip() == "dir":
        del_cmd = f"rm -rf {target_path}"
    else:
        del_cmd = f"rm {target_path}"

    del_result = _run_ssh(del_cmd, timeout=60.0)
    if del_result.returncode != 0:
        console.print(
            Panel(
                f"[red]Delete command failed (exit {del_result.returncode}).[/red]\n"
                f"[dim]{del_result.stderr.strip()}[/dim]",
                title="[bold red]Delete Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # Step 6: Verify gone
    verify_result = _run_ssh(f"test -e {target_path}", timeout=5.0)
    if verify_result.returncode == 0:
        console.print(
            Panel(
                f"[red]Model still exists at {target_path} after deletion attempt.[/red]",
                title="[bold red]Delete Verification Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    console.print(f"[green]Removed {model_name} ({size_display})[/green]")


@app.command("verify")
def models_verify(
    model_name: Annotated[
        Optional[str],
        typer.Argument(help="Model to verify. If omitted, verifies all models."),
    ] = None,
    checksum: Annotated[
        bool,
        typer.Option("--checksum", help="Compute SHA256 checksums (slow for large files)."),
    ] = False,
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host (default: local-llm-01)."),
    ] = None,
) -> None:
    """Verify integrity of model files on the remote host."""
    # Gather models to verify
    if model_name:
        find_cmd = (
            f"find {MODELS_DIR} -maxdepth 2 "
            f"\\( -name '{model_name}' -o -name '{model_name}*' \\) 2>/dev/null | head -5"
        )
        result = _run_ssh(find_cmd, timeout=15.0)
        paths = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not paths:
            console.print(
                Panel(
                    f"[red]Model [bold]{model_name}[/bold] not found under {MODELS_DIR}.[/red]",
                    title="[bold red]Not Found[/bold red]",
                    border_style="red",
                )
            )
            raise typer.Exit(code=1)
    else:
        # All models
        find_cmd = (
            f"find {MODELS_DIR} -maxdepth 2 -name '*.gguf' 2>/dev/null; "
            f"find {MODELS_DIR} -maxdepth 1 -mindepth 1 -type d 2>/dev/null"
        )
        result = _run_ssh(find_cmd, timeout=30.0)
        paths = [line.strip() for line in result.stdout.splitlines() if line.strip() and "/." not in line]

    if checksum:
        console.print(
            "[yellow]Warning: SHA256 checksum verification may take several minutes for large files.[/yellow]\n"
        )
        if not typer.confirm("Continue with checksum verification?"):
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(code=0)

    table = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold",
    )
    table.add_column("Model", style="white", no_wrap=False, min_width=35)
    table.add_column("Size", justify="right", style="cyan", min_width=8)
    table.add_column("Checks", style="dim", min_width=30)
    table.add_column("Status", justify="center", min_width=8)

    all_ok = True
    for path in sorted(paths):
        name = path.split("/")[-1]
        is_gguf = path.endswith(".gguf")
        checks_done: list[str] = []
        ok = True

        # Get size
        size_result = _run_ssh(f"du -sb {path} 2>/dev/null | cut -f1", timeout=10.0)
        try:
            size_bytes = int(size_result.stdout.strip())
            size_str = _fmt_size(size_bytes)
        except (ValueError, AttributeError):
            size_str = "—"

        # Existence check
        exist_result = _run_ssh(f"test -e {path} && echo exists", timeout=5.0)
        if "exists" not in exist_result.stdout:
            checks_done.append("missing")
            ok = False
        else:
            checks_done.append("exists")

            if is_gguf:
                # GGUF magic bytes check
                magic_cmd = (
                    f"python3 -c \"f=open('{path}','rb'); "
                    f"magic=f.read(4); "
                    f"print('ok' if magic==b'GGUF' else 'bad magic: '+repr(magic))\""
                )
                magic_result = _run_ssh(magic_cmd, timeout=10.0)
                magic_output = magic_result.stdout.strip()
                if magic_output == "ok":
                    checks_done.append("magic ok")
                else:
                    checks_done.append(f"magic FAIL ({magic_output})")
                    ok = False

                # Optional SHA256
                if checksum:
                    sha_result = _run_ssh(f"sha256sum {path} 2>/dev/null | cut -d' ' -f1", timeout=600.0)
                    sha = sha_result.stdout.strip()
                    if sha and len(sha) == 64:
                        checks_done.append(f"sha256: {sha[:12]}…")
                    else:
                        checks_done.append("sha256 FAIL")
                        ok = False
            else:
                # Directory: check for safetensors or config.json
                dir_check = _run_ssh(
                    f"ls {path}/*.safetensors 2>/dev/null | wc -l; "
                    f"test -f {path}/config.json && echo has_config || echo no_config",
                    timeout=10.0,
                )
                lines = dir_check.stdout.strip().splitlines()
                sf_count = int(lines[0].strip()) if lines else 0
                has_config = lines[1].strip() == "has_config" if len(lines) > 1 else False

                if sf_count > 0:
                    checks_done.append(f"{sf_count} safetensors")
                if has_config:
                    checks_done.append("config.json")
                if sf_count == 0 and not has_config:
                    checks_done.append("no model files found")
                    ok = False

        if not ok:
            all_ok = False

        status_text = Text()
        if ok:
            status_text.append("✓ ok", style="bold green")
        else:
            status_text.append("✗ FAIL", style="bold red")

        table.add_row(name, size_str, ", ".join(checks_done), status_text)

    console.print()
    console.print(table)
    console.print()
    if all_ok:
        console.print(f"[green]All {len(paths)} model(s) verified successfully.[/green]")
    else:
        console.print(f"[red]Verification failures detected.[/red]")
        raise typer.Exit(code=1)


@app.command("search")
def models_search(
    query: Annotated[
        str,
        typer.Argument(help="Search query for HuggingFace model search."),
    ],
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum number of results to display."),
    ] = 20,
    filter_gguf: Annotated[
        bool,
        typer.Option("--gguf", help="Filter results to GGUF-format models only."),
    ] = False,
    filter_task: Annotated[
        Optional[str],
        typer.Option("--task", "-t", help="Filter by pipeline tag (e.g. 'text-generation')."),
    ] = None,
    sort: Annotated[
        str,
        typer.Option("--sort", help="Sort results by: 'downloads', 'likes', 'lastModified'."),
    ] = "downloads",
) -> None:
    """Search HuggingFace Hub for available models."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        console.print("[red]huggingface_hub is not installed. Run: pip install huggingface-hub[/red]")
        raise typer.Exit(code=1)

    valid_sorts = {"downloads", "likes", "lastModified"}
    if sort not in valid_sorts:
        console.print(
            f"[red]Invalid --sort '{sort}'. Must be one of: {', '.join(sorted(valid_sorts))}[/red]"
        )
        raise typer.Exit(code=1)

    console.print(f"[dim]Searching HuggingFace Hub for '{query}'...[/dim]")

    api = HfApi()
    try:
        model_iter = api.list_models(
            search=query,
            filter=["gguf"] if filter_gguf else None,
            task=filter_task,
            sort=sort,
            limit=limit,
            direction=-1,
        )
        results = list(model_iter)
    except Exception as exc:
        console.print(
            Panel(
                f"[red]HuggingFace API error:[/red] {exc}",
                title="[bold red]Search Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    if not results:
        console.print(f"[yellow]No results found for '{query}'.[/yellow]")
        return

    table = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold",
    )
    table.add_column("Model ID", style="white", no_wrap=False, min_width=40)
    table.add_column("Downloads", justify="right", style="cyan", min_width=12)
    table.add_column("Likes", justify="right", style="green", min_width=8)
    table.add_column("Last Modified", justify="center", style="dim", min_width=14)
    table.add_column("Tags", style="dim", no_wrap=False, min_width=30)

    for model in results:
        model_id = model.modelId or model.id or "—"
        downloads_val = getattr(model, "downloads", None)
        downloads_str = f"{downloads_val:,}" if downloads_val is not None else "—"
        likes_val = getattr(model, "likes", None)
        likes_str = str(likes_val) if likes_val is not None else "—"

        last_modified = getattr(model, "lastModified", None) or getattr(model, "last_modified", None)
        if last_modified:
            if hasattr(last_modified, "strftime"):
                mod_str = last_modified.strftime("%Y-%m-%d")
            else:
                mod_str = str(last_modified)[:10]
        else:
            mod_str = "—"

        raw_tags = getattr(model, "tags", []) or []
        # Filter noise, truncate to keep the row readable
        tags_filtered = [t for t in raw_tags if not t.startswith("arxiv:") and len(t) < 40]
        tags_str = ", ".join(tags_filtered[:6])
        if len(tags_filtered) > 6:
            tags_str += f" +{len(tags_filtered) - 6}"

        table.add_row(model_id, downloads_str, likes_str, mod_str, tags_str)

    console.print()
    console.print(table)
    console.print()
    console.print(f"[dim]{len(results)} result(s) for '{query}'[/dim]")
    console.print()
