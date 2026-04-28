"""Download command: download a model from HuggingFace Hub locally."""

import shutil
import subprocess
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from toolkit.util.config import get_downloads_dir

console = Console()

HF_CLI_VENV = "~/.hf-cli/venv/bin/huggingface-cli"
DISK_WARN_GB = 20
DISK_ABORT_GB = 5


def _find_hf_cli() -> str:
    """Detect the huggingface-cli binary path locally.

    Tries in order:
    1. ``~/.hf-cli/venv/bin/huggingface-cli``
    2. ``huggingface-cli`` (PATH)
    3. ``python -m huggingface_hub.cli``

    Returns:
        Shell command string that invokes huggingface-cli.

    Raises:
        typer.Exit: If no working invocation is found.
    """
    candidates = [
        HF_CLI_VENV,
        "huggingface-cli",
        "python -m huggingface_hub.cli",
    ]

    for candidate in candidates:
        result = subprocess.run(
            f"{candidate} --version 2>/dev/null && echo OK",
            shell=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and "OK" in result.stdout:
            return candidate

    console.print(
        Panel(
            "[red]huggingface-cli not found.[/red]\n\n"
            "[dim]Tried:[/dim]\n"
            f"  • {candidates[0]}\n"
            f"  • {candidates[1]}\n"
            f"  • {candidates[2]}\n\n"
            "[dim]Install it with:[/dim]\n"
            "  python3 -m venv ~/.hf-cli/venv\n"
            "  ~/.hf-cli/venv/bin/pip install huggingface_hub[cli]",
            title="[bold red]huggingface-cli Not Found[/bold red]",
            border_style="red",
        )
    )
    raise typer.Exit(code=1)


def _check_disk_space(dest_dir: str) -> int:
    """Query available disk space for the destination directory.

    Args:
        dest_dir: Absolute path to check.

    Returns:
        Available gigabytes as an integer. Returns -1 if the check failed.
    """
    result = subprocess.run(
        f"df -BG {dest_dir} 2>/dev/null | tail -1 | awk '{{print $4}}'",
        shell=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return -1
    raw = result.stdout.strip().rstrip("G")
    try:
        return int(raw)
    except ValueError:
        return -1


def download(
    repo_id: Annotated[
        str,
        typer.Argument(help="HuggingFace repository ID (e.g. 'TheBloke/Mistral-7B-GGUF')."),
    ],
    filename: Annotated[
        Optional[str],
        typer.Option("--filename", "-f", help="Specific filename to download within the repo."),
    ] = None,
    revision: Annotated[
        Optional[str],
        typer.Option("--revision", "-r", help="Git revision (branch, tag, or commit hash)."),
    ] = None,
    dest: Annotated[
        Optional[str],
        typer.Option(
            "--dest",
            "-d",
            help="Destination directory. Defaults to /home/huydq/models/.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print what would be downloaded without actually downloading."),
    ] = False,
    filter_pattern: Annotated[
        Optional[str],
        typer.Option(
            "--filter",
            help="Glob pattern to filter files (e.g. '*Q4_K_M*'). Passed as --include to huggingface-cli.",
        ),
    ] = None,
) -> None:
    """Download a model from HuggingFace Hub to local model storage.

    Downloads models to the local filesystem using huggingface-cli,
    streaming stdout/stderr back to the terminal in real time.
    """
    dest_dir = dest or get_downloads_dir()
    repo_name = repo_id.split("/")[-1]
    local_dir = f"{dest_dir.rstrip('/')}/{repo_name}"

    console.print("[dim]Locating huggingface-cli...[/dim]")
    hf_cli = _find_hf_cli()

    console.print(f"[dim]Checking disk space at {dest_dir}...[/dim]")
    free_gb = _check_disk_space(dest_dir)

    if free_gb == -1:
        console.print(f"[yellow]Warning:[/yellow] Could not determine free disk space at {dest_dir}.")
    elif free_gb < DISK_ABORT_GB:
        console.print(
            Panel(
                f"[red]Only [bold]{free_gb} GB[/bold] free at {dest_dir}.[/red]\n"
                "[red]Aborting to avoid a failed / partial download.[/red]\n\n"
                "[dim]Free at least 5 GB and retry.[/dim]",
                title="[bold red]Insufficient Disk Space[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    elif free_gb < DISK_WARN_GB:
        console.print(
            f"[yellow]Warning:[/yellow] Only [bold]{free_gb} GB[/bold] free at {dest_dir} "
            f"(recommended: >{DISK_WARN_GB} GB)."
        )

    parts = [hf_cli, "download", repo_id]
    parts += ["--local-dir", local_dir]
    parts += ["--repo-type", "model"]

    if revision:
        parts += ["--revision", revision]

    include_pattern = filter_pattern or filename
    if include_pattern:
        parts += ["--include", f'"{include_pattern}"']

    cmd_str = " ".join(parts)

    if dry_run:
        disk_line = f"\n[dim]Free space:[/dim]  {free_gb} GB" if free_gb != -1 else ""
        console.print(
            Panel(
                f"[bold]Command:[/bold]\n\n  {cmd_str}\n\n"
                f"[dim]Destination:[/dim] {local_dir}"
                f"{disk_line}",
                title="[bold blue]Dry Run — toolkit download[/bold blue]",
                border_style="blue",
            )
        )
        return

    output_lines: list[str] = []
    start_time = time.monotonic()
    status_label = "connecting"
    exit_code = -1

    def _make_panel(lines: list[str], label: str, elapsed: float) -> Panel:
        elapsed_str = f"{elapsed:.0f}s"
        header = (
            f"[bold]Repo:[/bold]   {repo_id}\n"
            f"[bold]Dest:[/bold]   {local_dir}\n"
            f"[bold]Status:[/bold] {label}   [dim]elapsed {elapsed_str}[/dim]\n"
        )
        last_lines = lines[-10:] if len(lines) > 10 else lines
        body = Text("\n".join(last_lines), overflow="fold")
        return Panel(
            Text.assemble(header, "\n", body),
            title="[bold blue]toolkit download[/bold blue]",
            border_style="blue",
        )

    try:
        proc = subprocess.Popen(
            cmd_str,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError:
        console.print(
            Panel(
                "[red]huggingface-cli not found in PATH.[/red]",
                title="[bold red]Error[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    status_label = "downloading"

    with Live(
        _make_panel(output_lines, status_label, 0.0),
        console=console,
        refresh_per_second=4,
        transient=False,
    ) as live:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n\r")
            output_lines.append(line)
            elapsed = time.monotonic() - start_time
            live.update(_make_panel(output_lines, status_label, elapsed))

        proc.wait()
        exit_code = proc.returncode
        elapsed = time.monotonic() - start_time

        if exit_code == 0:
            status_label = "complete"
        else:
            status_label = f"error (exit {exit_code})"

        live.update(_make_panel(output_lines, status_label, elapsed))

    if exit_code == 0:
        console.print(
            Panel(
                f"[green]Download complete.[/green]\n\n"
                f"[bold]Repo:[/bold]        {repo_id}\n"
                f"[bold]Destination:[/bold] {local_dir}\n"
                f"[bold]Elapsed:[/bold]     {elapsed:.1f}s",
                title="[bold green]Success[/bold green]",
                border_style="green",
            )
        )
    else:
        tail = output_lines[-20:] if len(output_lines) > 20 else output_lines
        tail_text = "\n".join(tail) if tail else "(no output captured)"
        console.print(
            Panel(
                f"[red]Download failed with exit code [bold]{exit_code}[/bold].[/red]\n\n"
                f"[bold]Repo:[/bold]        {repo_id}\n"
                f"[bold]Destination:[/bold] {local_dir}\n"
                f"[bold]Elapsed:[/bold]     {elapsed:.1f}s\n\n"
                f"[dim]Last output:[/dim]\n{tail_text}",
                title="[bold red]Download Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)