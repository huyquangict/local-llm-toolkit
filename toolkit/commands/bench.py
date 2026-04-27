"""Bench command: benchmark models across inference engines."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


def bench(
    model: Annotated[
        str,
        typer.Argument(help="Model name or path to benchmark."),
    ],
    engines: Annotated[
        Optional[str],
        typer.Option(
            "--engines",
            "-e",
            help="Comma-separated list of engines to test (default: all compatible engines).",
        ),
    ] = None,
    prompt: Annotated[
        Optional[str],
        typer.Option("--prompt", "-p", help="Prompt text to use for benchmarking."),
    ] = None,
    prompt_tokens: Annotated[
        int,
        typer.Option("--prompt-tokens", help="Number of prompt tokens to generate synthetically."),
    ] = 512,
    output_tokens: Annotated[
        int,
        typer.Option("--output-tokens", "-n", help="Number of output tokens to generate."),
    ] = 256,
    runs: Annotated[
        int,
        typer.Option("--runs", "-r", help="Number of benchmark runs to average over."),
    ] = 3,
    warmup: Annotated[
        int,
        typer.Option("--warmup", help="Number of warmup runs before measuring."),
    ] = 1,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output results as JSON."),
    ] = False,
) -> None:
    """Benchmark a model across one or more inference engines.

    Measures tokens-per-second (TPS) for prefill and decode phases, time-to-first-token
    (TTFT), and peak VRAM usage. Results are displayed in a comparative table.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit bench[/bold]\n"
            f"[dim]Model:[/dim] {model}\n"
            f"[dim]Engines:[/dim] {engines or '(all compatible)'}\n"
            f"[dim]Prompt tokens:[/dim] {prompt_tokens}\n"
            f"[dim]Output tokens:[/dim] {output_tokens}\n"
            f"[dim]Runs:[/dim] {runs}  [dim]Warmup:[/dim] {warmup}\n"
            f"[dim]JSON output:[/dim] {json_output}",
            title="[bold blue]toolkit bench[/bold blue]",
            border_style="yellow",
        )
    )
