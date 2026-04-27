"""Quantize command: quantize a model using llama.cpp or llama-cpp-turboquant."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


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
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit quantize[/bold]\n"
            f"[dim]Source model:[/dim] {model_path}\n"
            f"[dim]Quant type:[/dim] {quant_type}\n"
            f"[dim]Output:[/dim] {output or '(auto-named)'}\n"
            f"[dim]Engine:[/dim] {engine}\n"
            f"[dim]Importance matrix:[/dim] {importance_matrix or '(none)'}\n"
            f"[dim]Threads:[/dim] {nthreads}\n"
            f"[dim]Dry run:[/dim] {dry_run}",
            title="[bold blue]toolkit quantize[/bold blue]",
            border_style="yellow",
        )
    )
