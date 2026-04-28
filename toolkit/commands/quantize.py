"""Quantize command: quantize a model using llama.cpp or llama-cpp-turboquant."""

import subprocess
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table, box
from rich.text import Text

from toolkit.model.detector import ModelFormat, detect_format

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SSH_HOST = "local-llm-01"

BINARIES: dict[str, str] = {
    "llamacpp": "/home/huydq/llama.cpp/build/bin/llama-quantize",
    "turboquant": "/home/huydq/llama-cpp-turboquant/build/bin/llama-quantize",
}

# (bits-per-weight, quality description)
QUANT_INFO: dict[str, tuple[float, str]] = {
    "Q8_0":   (8.0,  "Near-lossless"),
    "Q6_K":   (6.6,  "Very high"),
    "Q5_K_M": (5.7,  "High"),
    "Q5_K_S": (5.5,  "High"),
    "Q4_K_M": (4.8,  "Good (recommended)"),
    "Q4_K_S": (4.6,  "Good"),
    "Q3_K_M": (3.9,  "Moderate"),
    "Q3_K_S": (3.7,  "Moderate"),
    "Q2_K":   (3.4,  "Low"),
    "IQ4_XS": (4.3,  "Good (imatrix)"),
    "IQ3_M":  (3.7,  "Moderate (imatrix)"),
    "IQ2_M":  (2.9,  "Low (imatrix)"),
}

# BPW of common source formats used for size estimation
_SOURCE_BPW: dict[str, float] = {
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "Q8_0": 8.5,   # slight overhead vs exactly 8
    "Q6_K": 6.6,
    "Q5_K_M": 5.7,
    "Q4_K_M": 4.8,
}

# Quantization types that are already quantized (not raw F16/BF16)
_QUANTIZED_TYPES = frozenset(QUANT_INFO.keys()) - {"Q8_0"}  # Q8_0 is near-lossless; still warn


def _run_ssh(cmd: str, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    """Execute a command on the remote host and return the result.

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


def _fmt_size_bytes(size_bytes: int) -> str:
    """Format bytes as a human-readable GiB/MiB string.

    Args:
        size_bytes: File size in bytes.

    Returns:
        String like ``27.3 GB`` or ``512 MB``.
    """
    gib = size_bytes / (1024 ** 3)
    if gib >= 1.0:
        return f"~{gib:.0f} GB"
    mib = size_bytes / (1024 ** 2)
    return f"~{mib:.0f} MB"


def _get_source_bpw(path: str) -> float:
    """Infer the bits-per-weight of the source GGUF from its filename.

    Falls back to 16.0 (F16) when the type cannot be determined from the name.

    Args:
        path: Remote path to the GGUF file.

    Returns:
        Estimated bits-per-weight as a float.
    """
    name_upper = Path(path).stem.upper()
    for quant_type, bpw in _SOURCE_BPW.items():
        if quant_type in name_upper:
            return bpw
    return 16.0  # assume F16


def _build_quant_table(
    source_path: str,
    source_size_bytes: int,
    selected_type: str,
) -> Table:
    """Build the Rich table showing quantization options with size estimates.

    Args:
        source_path: Remote path to the source model (used for BPW inference).
        source_size_bytes: Size of the source file in bytes.
        selected_type: The quant type the user chose (marked with ◄).

    Returns:
        A :class:`rich.table.Table` with all quant options.
    """
    source_bpw = _get_source_bpw(source_path)

    table = Table(
        box=box.DOUBLE_EDGE,
        show_header=True,
        header_style="bold",
        border_style="dim",
        title="[bold]Quantization Options[/bold]",
    )
    table.add_column("Type", style="bold white", min_width=10)
    table.add_column("BPW", justify="right", style="cyan", min_width=8)
    table.add_column("Est. Size", justify="right", style="green", min_width=14)
    table.add_column("Quality", style="dim", min_width=26)

    for quant_type, (bpw, quality) in QUANT_INFO.items():
        if source_size_bytes > 0 and source_bpw > 0:
            ratio = bpw / source_bpw
            est_bytes = int(source_size_bytes * ratio)
            est_str = _fmt_size_bytes(est_bytes)
        else:
            est_str = "—"

        is_selected = quant_type.upper() == selected_type.upper()
        marker = " ◄ you" if is_selected else ""
        type_text = Text(quant_type)
        if is_selected:
            type_text.stylize("bold yellow")
        est_with_marker = f"{est_str}{marker}"

        table.add_row(
            type_text,
            f"{bpw:.1f}",
            est_with_marker,
            quality,
        )

    return table


def quantize(
    model_path: Annotated[
        str,
        typer.Argument(help="Path to source model (GGUF F16/BF16 or safetensors directory)."),
    ],
    quant_type: Annotated[
        str,
        typer.Option(
            "--type",
            "-t",
            help=(
                "Quantization type: 'Q4_K_M', 'Q5_K_M', 'Q8_0', 'IQ3_M', "
                "'turboquant-int4', 'turboquant-int8', etc."
            ),
        ),
    ] = "Q4_K_M",
    output: Annotated[
        Optional[str],
        typer.Option(
            "--output",
            "-o",
            help="Output path for quantized model. Defaults to source directory with type suffix.",
        ),
    ] = None,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            "-e",
            help="Quantization backend: 'llamacpp' or 'turboquant'.",
        ),
    ] = "llamacpp",
    importance_matrix: Annotated[
        Optional[str],
        typer.Option(
            "--imatrix",
            "-i",
            help="Path to importance matrix file for imatrix-guided quantization.",
        ),
    ] = None,
    nthreads: Annotated[
        int,
        typer.Option("--threads", help="Number of CPU threads to use."),
    ] = 8,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show command that would run without executing."),
    ] = False,
) -> None:
    """Quantize a model using llama.cpp quantize or llama-cpp-turboquant.

    Supports all llama.cpp quantization types (Q4_K_M, Q5_K_M, Q8_0, IQ variants)
    as well as turboquant INT4/INT8 quantization. Operations run on the remote
    host local-llm-01 via SSH.
    """
    # ------------------------------------------------------------------
    # Step 1: Validate engine
    # ------------------------------------------------------------------
    if engine not in BINARIES:
        console.print(
            f"[red]Invalid --engine '{engine}'. Must be one of: {', '.join(sorted(BINARIES))}[/red]"
        )
        raise typer.Exit(code=1)

    binary_path = BINARIES[engine]

    # ------------------------------------------------------------------
    # Step 2: Validate quant type
    # ------------------------------------------------------------------
    qt_upper = quant_type.upper()
    known_types = set(QUANT_INFO.keys())
    if qt_upper not in known_types:
        console.print(
            f"[red]Unknown quantization type '{quant_type}'.[/red]\n"
            f"[dim]Known types: {', '.join(sorted(known_types))}[/dim]"
        )
        raise typer.Exit(code=1)

    # ------------------------------------------------------------------
    # Step 3: Warn about imatrix quant without --imatrix
    # ------------------------------------------------------------------
    if qt_upper.startswith("IQ") and importance_matrix is None:
        console.print(
            f"[yellow]Warning: imatrix quantization type '{qt_upper}' works best with an "
            f"importance matrix (--imatrix). Without it, quality will be significantly lower.[/yellow]"
        )
        if not typer.confirm("Continue without importance matrix?"):
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(code=0)

    # ------------------------------------------------------------------
    # Step 4: Validate source path exists on remote
    # ------------------------------------------------------------------
    console.print(f"[dim]Checking source model on {SSH_HOST}...[/dim]")
    exist_result = _run_ssh(f"test -e '{model_path}' && echo exists", timeout=10.0)
    if "exists" not in exist_result.stdout:
        console.print(
            Panel(
                f"[red]Source model not found on {SSH_HOST}:[/red]\n  {model_path}",
                title="[bold red]Source Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # ------------------------------------------------------------------
    # Step 5: Detect source format
    # ------------------------------------------------------------------
    console.print(f"[dim]Detecting source format...[/dim]")
    try:
        source_fmt = detect_format(model_path, remote=SSH_HOST)
    except Exception as exc:
        console.print(f"[yellow]Warning: format detection failed ({exc}). Proceeding.[/yellow]")
        source_fmt = ModelFormat.UNKNOWN

    # Safetensors directories are not supported — llama-quantize needs GGUF input
    if source_fmt in (ModelFormat.AWQ_COMPRESSED_TENSORS, ModelFormat.FP8, ModelFormat.BF16_SAFETENSORS):
        console.print(
            Panel(
                f"[red]Source model is in [bold]{source_fmt.value.upper()}[/bold] format.[/red]\n\n"
                "[yellow]llama-quantize only accepts GGUF input.[/yellow]\n\n"
                "[dim]Hint: Convert safetensors to GGUF F16 first using:[/dim]\n"
                "  [bold]python3 llama.cpp/convert_hf_to_gguf.py {model_dir} --outtype f16[/bold]\n"
                "[dim]then re-run toolkit quantize on the resulting .gguf file.[/dim]",
                title="[bold red]Unsupported Source Format[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # Warn if source is already quantized GGUF (not raw F16/BF16)
    if source_fmt == ModelFormat.GGUF:
        source_stem = Path(model_path).stem.upper()
        # Heuristic: if stem contains a quant type other than F16/F32/BF16, it's pre-quantized
        already_quantized = any(
            qt in source_stem
            for qt in QUANT_INFO.keys()
            if qt not in ("Q8_0",)  # Q8_0 is near-lossless — still allow but warn
        )
        if already_quantized:
            console.print(
                f"[yellow]Warning: source model appears to be already quantized "
                f"(detected from filename: {Path(model_path).name}).[/yellow]\n"
                "[yellow]Re-quantizing a quantized model will degrade quality.[/yellow]"
            )
            if not typer.confirm("Continue anyway?"):
                console.print("[dim]Aborted.[/dim]")
                raise typer.Exit(code=0)

    # ------------------------------------------------------------------
    # Step 6: Get source file size for estimates
    # ------------------------------------------------------------------
    size_result = _run_ssh(f"du -sb '{model_path}' 2>/dev/null | cut -f1", timeout=15.0)
    try:
        source_size_bytes = int(size_result.stdout.strip())
    except (ValueError, AttributeError):
        source_size_bytes = 0

    # ------------------------------------------------------------------
    # Step 7: Build output path
    # ------------------------------------------------------------------
    if output:
        output_path = output
    else:
        source_p = Path(model_path)
        # Strip any existing quant suffix and append new one
        stem = source_p.stem
        # Remove known quant suffixes from stem
        for qt in QUANT_INFO.keys():
            if stem.upper().endswith(f"-{qt}") or stem.upper().endswith(f"_{qt}"):
                stem = stem[: -(len(qt) + 1)]
                break
        output_path = str(source_p.parent / f"{stem}-{qt_upper}.gguf")

    # ------------------------------------------------------------------
    # Step 8: Show quant options table (always, even in dry-run)
    # ------------------------------------------------------------------
    console.print()
    table = _build_quant_table(model_path, source_size_bytes, qt_upper)
    console.print(table)
    console.print()

    # ------------------------------------------------------------------
    # Step 9: Build the remote command
    # ------------------------------------------------------------------
    parts = [binary_path]
    if importance_matrix:
        parts += ["--imatrix", importance_matrix]
    parts += [f"--nthread", str(nthreads)]
    parts += [model_path, output_path, qt_upper]

    remote_cmd = " ".join(parts)

    # ------------------------------------------------------------------
    # Step 10: Dry run
    # ------------------------------------------------------------------
    if dry_run:
        console.print(
            Panel(
                f"[bold]SSH host:[/bold]      {SSH_HOST}\n"
                f"[bold]Engine:[/bold]        {engine}\n"
                f"[bold]Binary:[/bold]        {binary_path}\n"
                f"[bold]Source:[/bold]        {model_path}\n"
                f"[bold]Output:[/bold]        {output_path}\n"
                f"[bold]Quant type:[/bold]    {qt_upper}\n"
                f"[bold]Threads:[/bold]       {nthreads}\n\n"
                f"[bold]Remote command:[/bold]\n\n"
                f"  {remote_cmd}",
                title="[bold blue]Dry Run — toolkit quantize[/bold blue]",
                border_style="blue",
            )
        )
        return

    # ------------------------------------------------------------------
    # Step 11: Execute with real-time streaming
    # ------------------------------------------------------------------
    ssh_argv = ["ssh", "-tt", SSH_HOST, remote_cmd]

    output_lines: list[str] = []
    start_time = time.monotonic()
    status_label = "connecting"
    exit_code = -1

    def _make_panel(lines: list[str], label: str, elapsed: float) -> Panel:
        """Compose the live display panel during quantization.

        Args:
            lines: Accumulated output lines from llama-quantize.
            label: Current status label string.
            elapsed: Seconds elapsed since start.

        Returns:
            A :class:`rich.panel.Panel` with the live progress view.
        """
        elapsed_str = f"{elapsed:.0f}s"
        header = (
            f"[bold]Source:[/bold]  {model_path}\n"
            f"[bold]Output:[/bold]  {output_path}\n"
            f"[bold]Type:[/bold]    {qt_upper}   "
            f"[bold]Engine:[/bold]  {engine}\n"
            f"[bold]Status:[/bold] {label}   [dim]elapsed {elapsed_str}[/dim]\n"
        )
        last_lines = lines[-10:] if len(lines) > 10 else lines
        body = Text("\n".join(last_lines), overflow="fold")
        return Panel(
            Text.assemble(header, "\n", body),
            title="[bold blue]toolkit quantize[/bold blue]",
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

    status_label = "quantizing"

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

    # ------------------------------------------------------------------
    # Step 12: Result reporting
    # ------------------------------------------------------------------
    if exit_code == 0:
        # Get output file size
        out_size_result = _run_ssh(f"du -sb '{output_path}' 2>/dev/null | cut -f1", timeout=10.0)
        try:
            out_size_bytes = int(out_size_result.stdout.strip())
            out_size_str = _fmt_size_bytes(out_size_bytes)
        except (ValueError, AttributeError):
            out_size_str = "unknown"

        console.print(
            Panel(
                f"[green]Quantization complete.[/green]\n\n"
                f"[bold]Output:[/bold]   {output_path}\n"
                f"[bold]Size:[/bold]     {out_size_str}\n"
                f"[bold]Type:[/bold]     {qt_upper}\n"
                f"[bold]Elapsed:[/bold]  {elapsed:.1f}s",
                title="[bold green]Success[/bold green]",
                border_style="green",
            )
        )
    else:
        tail = output_lines[-20:] if len(output_lines) > 20 else output_lines
        tail_text = "\n".join(tail) if tail else "(no output captured)"
        console.print(
            Panel(
                f"[red]Quantization failed with exit code [bold]{exit_code}[/bold].[/red]\n\n"
                f"[bold]Source:[/bold]  {model_path}\n"
                f"[bold]Output:[/bold]  {output_path}\n"
                f"[bold]Elapsed:[/bold] {elapsed:.1f}s\n\n"
                f"[dim]Last output:[/dim]\n{tail_text}",
                title="[bold red]Quantization Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)
