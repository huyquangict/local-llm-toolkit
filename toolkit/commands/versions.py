"""Versions command: check inference engine versions vs latest GitHub releases."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


def versions(
    engine: Annotated[
        str,
        typer.Argument(
            help="Engine to check: 'all', 'llamacpp', 'turboquant', 'vllm', 'sglang', 'llama-swap'."
        ),
    ] = "all",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output results as JSON."),
    ] = False,
) -> None:
    """Check installed inference engine versions against the latest GitHub releases.

    Compares locally installed versions of llama.cpp, llama-cpp-turboquant, vLLM
    (stable 0.17.1 + nightly 0.19.1rc1), SGLang (0.5.10), and llama-swap against
    their respective GitHub repositories and highlights outdated components.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit versions[/bold]\n"
            f"[dim]Engine filter:[/dim] {engine}\n"
            f"[dim]JSON output:[/dim] {json_output}\n\n"
            "[dim]Will query GitHub releases for:[/dim]\n"
            "  • ggerganov/llama.cpp\n"
            "  • Mozilla-Ocho/llama-cpp-turboquant\n"
            "  • vllm-project/vllm  (stable + nightly)\n"
            "  • sgl-project/sglang\n"
            "  • ggerganov/llama-swap",
            title="[bold blue]toolkit versions[/bold blue]",
            border_style="yellow",
        )
    )
