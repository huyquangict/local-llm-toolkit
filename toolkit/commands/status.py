"""Status command: live dashboard of running engines and GPU stats."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


def status(
    watch: Annotated[
        bool,
        typer.Option("--watch", "-w", help="Continuously refresh the dashboard (like watch -n2)."),
    ] = False,
    interval: Annotated[
        float,
        typer.Option("--interval", "-i", help="Refresh interval in seconds when --watch is set."),
    ] = 2.0,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output status snapshot as JSON (implies no watch)."),
    ] = False,
) -> None:
    """Show a live dashboard of running inference engines and GPU statistics.

    Displays a Rich table with per-engine health status (llama-swap on :8888,
    vLLM stable/nightly, SGLang, llama.cpp), alongside per-GPU VRAM usage,
    temperature, power draw, and utilization queried via nvidia-smi from
    the remote host local-llm-01.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit status[/bold]\n"
            f"[dim]Watch mode:[/dim] {watch}\n"
            f"[dim]Refresh interval:[/dim] {interval}s\n"
            f"[dim]JSON output:[/dim] {json_output}\n\n"
            "[dim]Will show:[/dim]\n"
            "  • llama-swap health  (:8888)\n"
            "  • vLLM stable  (0.17.1)\n"
            "  • vLLM nightly  (0.19.1rc1)\n"
            "  • SGLang  (0.5.10)\n"
            "  • llama.cpp / turboquant\n"
            "  • RTX 3090 ×2 GPU stats",
            title="[bold blue]toolkit status[/bold blue]",
            border_style="yellow",
        )
    )
