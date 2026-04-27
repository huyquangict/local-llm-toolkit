"""Download command: download a model from HuggingFace Hub on the remote host."""

import subprocess
import time
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

console = Console()

# Remote host constants
SSH_HOST = "local-llm-01"
DEFAULT_MODELS_DIR = "/home/huydq/models/"
HF_CLI_VENV = "~/.hf-cli/venv/bin/huggingface-cli"
DISK_WARN_GB = 20
DISK_ABORT_GB = 5


def _run_ssh(cmd: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    """Run a command on the remote host via SSH and return the result.

    Args:
        cmd: Shell command to execute on the remote host.
        timeout: Timeout in seconds for the SSH call.

    Returns:
        Completed process with stdout and stderr captured.

    Raises:
        typer.Exit: If the SSH connection fails.
    """
    try:
        result = subprocess.run(
            ["ssh", SSH_HOST, cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result
    except subprocess.TimeoutExpired:
        console.print(
            Panel(
                f"[red]SSH connection to [bold]{SSH_HOST}[/bold] timed out after {timeout:.0f}s.[/red]\n"
                "[dim]Verify the host is reachable: ssh local-llm-01[/dim]",
                title="[bold red]Connection Timeout[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
    except FileNotFoundError:
        console.print(
            Panel(
                "[red]'ssh' binary not found in PATH.[/red]\n"
                "[dim]Install OpenSSH or add it to your PATH.[/dim]",
                title="[bold red]SSH Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)


def _find_hf_cli() -> str:
    """Detect the huggingface-cli binary path on the remote host.

    Tries in order:
    1. ``~/.hf-cli/venv/bin/huggingface-cli``
    2. ``huggingface-cli`` (PATH)
    3. ``python -m huggingface_hub.cli``

    Returns:
        Shell command string that invokes huggingface-cli on the remote.

    Raises:
        typer.Exit: If no working invocation is found.
    """
    candidates = [
        HF_CLI_VENV,
        "huggingface-cli",
        "python -m huggingface_hub.cli",
    ]

    for candidate in candidates:
        result = _run_ssh(f"{candidate} --version 2>/dev/null && echo OK")
        if result.returncode == 0 and "OK" in result.stdout:
            return candidate

    console.print(
        Panel(
            "[red]huggingface-cli not found on the remote host.[/red]\n\n"
            "[dim]Tried:[/dim]\n"
            f"  • {candidates[0]}\n"
            f"  • {candidates[1]}\n"
            f"  • {candidates[2]}\n\n"
            "[dim]Install it on the remote with:[/dim]\n"
            "  python3 -m venv ~/.hf-cli/venv\n"
            "  ~/.hf-cli/venv/bin/pip install huggingface_hub[cli]",
            title="[bold red]huggingface-cli Not Found[/bold red]",
            border_style="red",
        )
    )
    raise typer.Exit(code=1)


def _check_disk_space(dest_dir: str) -> int:
    """Query available disk space on the remote host for the destination directory.

    Args:
        dest_dir: Absolute path on the remote host to check.

    Returns:
        Available gigabytes as an integer. Returns -1 if the check failed.
    """
    result = _run_ssh(f"df -BG {dest_dir} 2>/dev/null | tail -1 | awk '{{print $4}}'")
    if result.returncode != 0 or not result.stdout.strip():
        return -1
    raw = result.stdout.strip().rstrip("G")
    try:
        return int(raw)
    except ValueError:
        return -1


def _build_remote_command(
    hf_cli: str,
    repo_id: str,
    dest_dir: str,
    revision: Optional[str],
    filename: Optional[str],
    filter_pattern: Optional[str],
) -> str:
    """Construct the huggingface-cli download command to run on the remote.

    Args:
        hf_cli: Path/invocation for huggingface-cli on the remote.
        repo_id: HuggingFace repository ID (e.g. ``"Qwen/Qwen3-27B-GGUF"``).
        dest_dir: Absolute destination directory on the remote.
        revision: Optional git revision (branch/tag/commit).
        filename: Optional exact filename to download.
        filter_pattern: Optional glob pattern passed as ``--include``.

    Returns:
        A single-line shell command string suitable for remote execution.
    """
    repo_name = repo_id.split("/")[-1]
    local_dir = f"{dest_dir.rstrip('/')}/{repo_name}"

    parts = [hf_cli, "download", repo_id]
    parts += ["--local-dir", local_dir]
    parts += ["--repo-type", "model"]

    if revision:
        parts += ["--revision", revision]

    # --include accepts glob patterns; prefer filter_pattern over filename when both given
    include_pattern = filter_pattern or filename
    if include_pattern:
        parts += ["--include", f'"{include_pattern}"']

    return " ".join(parts)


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
            help="Destination directory on local-llm-01. Defaults to /home/huydq/models/.",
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
    """Download a model from HuggingFace Hub to the remote model storage on local-llm-01.

    SSHes into local-llm-01 and runs huggingface-cli download there, streaming
    stdout/stderr back to the terminal in real time. The model lands in
    /home/huydq/models/<repo_name>/ by default.
    """
    dest_dir = dest or DEFAULT_MODELS_DIR
    repo_name = repo_id.split("/")[-1]
    local_dir = f"{dest_dir.rstrip('/')}/{repo_name}"

    # --- Pre-flight: verify SSH connectivity --------------------------------
    console.print(f"[dim]Checking SSH connectivity to {SSH_HOST}...[/dim]")
    ping = _run_ssh("echo pong", timeout=10.0)
    if ping.returncode != 0 or "pong" not in ping.stdout:
        console.print(
            Panel(
                f"[red]Cannot reach [bold]{SSH_HOST}[/bold] via SSH.[/red]\n\n"
                f"[dim]stdout:[/dim] {ping.stdout.strip() or '(empty)'}\n"
                f"[dim]stderr:[/dim] {ping.stderr.strip() or '(empty)'}\n\n"
                f"[dim]Verify with:[/dim] ssh {SSH_HOST}",
                title="[bold red]SSH Connection Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # --- Pre-flight: locate huggingface-cli ---------------------------------
    console.print("[dim]Locating huggingface-cli on remote...[/dim]")
    hf_cli = _find_hf_cli()

    # --- Disk space check ----------------------------------------------------
    console.print(f"[dim]Checking disk space at {dest_dir} on {SSH_HOST}...[/dim]")
    free_gb = _check_disk_space(dest_dir)

    if free_gb == -1:
        console.print(
            f"[yellow]Warning:[/yellow] Could not determine free disk space at {dest_dir}."
        )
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

    # --- Build remote command -----------------------------------------------
    remote_cmd = _build_remote_command(
        hf_cli=hf_cli,
        repo_id=repo_id,
        dest_dir=dest_dir,
        revision=revision,
        filename=filename,
        filter_pattern=filter_pattern,
    )

    # --- Dry run mode -------------------------------------------------------
    if dry_run:
        disk_line = f"\n[dim]Free space:[/dim]  {free_gb} GB" if free_gb != -1 else ""
        console.print(
            Panel(
                f"[bold]SSH host:[/bold]   {SSH_HOST}\n"
                f"[bold]Remote command:[/bold]\n\n"
                f"  {remote_cmd}\n\n"
                f"[dim]Destination:[/dim] {local_dir}"
                f"{disk_line}",
                title="[bold blue]Dry Run — toolkit download[/bold blue]",
                border_style="blue",
            )
        )
        return

    # --- Execute via SSH with real-time streaming ----------------------------
    ssh_argv = ["ssh", "-tt", SSH_HOST, remote_cmd]

    output_lines: list[str] = []
    start_time = time.monotonic()
    status_label = "connecting"
    exit_code = -1

    def _make_panel(lines: list[str], label: str, elapsed: float) -> Panel:
        """Compose the Live display panel."""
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
            ssh_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError:
        console.print(
            Panel(
                "[red]'ssh' binary not found in PATH.[/red]",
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
        assert proc.stdout is not None  # always set when PIPE is used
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

    # --- Result reporting ----------------------------------------------------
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
