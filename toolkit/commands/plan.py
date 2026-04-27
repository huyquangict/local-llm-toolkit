"""Plan command: VRAM budget planner for multi-model / multi-GPU setups."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


def plan(
    models: Annotated[
        Optional[str],
        typer.Option(
            "--models",
            "-m",
            help=(
                "Comma-separated model names/paths to plan for. "
                "If omitted, reads from llama-swap config."
            ),
        ),
    ] = None,
    total_vram: Annotated[
        int,
        typer.Option(
            "--total-vram",
            help="Total available VRAM in GiB (default: 48 for 2x RTX 3090).",
        ),
    ] = 48,
    gpus: Annotated[
        int,
        typer.Option("--gpus", "-g", help="Number of GPUs to plan across."),
    ] = 2,
    ctx_len: Annotated[
        int,
        typer.Option("--ctx-len", "-c", help="Target context length per model."),
    ] = 4096,
    kv_dtype: Annotated[
        str,
        typer.Option(
            "--kv-dtype",
            help="KV cache dtype for estimation: 'fp16', 'fp8', 'int8', 'int4'.",
        ),
    ] = "fp16",
    concurrent: Annotated[
        int,
        typer.Option(
            "--concurrent",
            help="Number of models to keep loaded concurrently.",
        ),
    ] = 1,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output plan as JSON."),
    ] = False,
) -> None:
    """Plan VRAM budget for running models across available GPUs.

    Given a set of models (or the active llama-swap config), estimates VRAM
    requirements per model and proposes an optimal loading strategy that fits
    within the 48 GiB budget across 2x RTX 3090 GPUs. Highlights models that
    require tensor-parallelism or quantization to fit.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit plan[/bold]\n"
            f"[dim]Models:[/dim] {models or '(from llama-swap config)'}\n"
            f"[dim]Total VRAM:[/dim] {total_vram} GiB across {gpus} GPU(s)\n"
            f"[dim]Context length:[/dim] {ctx_len:,} tokens\n"
            f"[dim]KV dtype:[/dim] {kv_dtype}\n"
            f"[dim]Concurrent models:[/dim] {concurrent}\n"
            f"[dim]JSON output:[/dim] {json_output}",
            title="[bold blue]toolkit plan[/bold blue]",
            border_style="yellow",
        )
    )
