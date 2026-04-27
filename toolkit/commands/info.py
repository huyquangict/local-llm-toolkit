"""Info command: inspect model metadata and VRAM estimates."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


def info(
    model_path: Annotated[
        str,
        typer.Argument(
            help="Path to model file or directory (local path or remote path on local-llm-01)."
        ),
    ],
    ctx_len: Annotated[
        int,
        typer.Option("--ctx-len", "-c", help="Context length for VRAM estimation."),
    ] = 4096,
    kv_dtype: Annotated[
        str,
        typer.Option(
            "--kv-dtype",
            help="KV cache dtype for VRAM estimation: 'fp16', 'fp8', 'int8', 'int4'.",
        ),
    ] = "fp16",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output results as JSON."),
    ] = False,
    remote: Annotated[
        Optional[str],
        typer.Option(
            "--remote",
            help="SSH host to resolve model path on (default: local-llm-01).",
        ),
    ] = None,
) -> None:
    """Inspect model metadata and estimate VRAM requirements.

    Parses GGUF metadata (architecture, quantization, context length, tensor info)
    or safetensors headers for HF models. Estimates VRAM usage for the given context
    length and KV cache dtype, broken down by weights vs KV cache.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit info[/bold]\n"
            f"[dim]Model path:[/dim] {model_path}\n"
            f"[dim]Context length:[/dim] {ctx_len:,} tokens\n"
            f"[dim]KV dtype:[/dim] {kv_dtype}\n"
            f"[dim]Remote host:[/dim] {remote or 'local-llm-01'}\n"
            f"[dim]JSON output:[/dim] {json_output}",
            title="[bold blue]toolkit info[/bold blue]",
            border_style="yellow",
        )
    )
