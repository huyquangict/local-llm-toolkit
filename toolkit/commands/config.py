"""Config command: manage llama-swap YAML configuration (sub-app)."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()

app = typer.Typer(
    name="config",
    help="Manage the llama-swap configuration file and runtime.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


@app.command("list")
def config_list(
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: 'table' or 'yaml'."),
    ] = "table",
) -> None:
    """List all models defined in the llama-swap config."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit config list[/bold]\n"
            f"[dim]Format:[/dim] {format}\n\n"
            "[dim]Will parse llama-swap config YAML and display model entries.[/dim]",
            title="[bold blue]toolkit config list[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("add")
def config_add(
    model_name: Annotated[
        str,
        typer.Argument(help="Logical name for the model in llama-swap routing."),
    ],
    model_path: Annotated[
        str,
        typer.Option("--path", "-p", help="Path to model file on local-llm-01."),
    ],
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            "-e",
            help="Inference engine: 'llamacpp', 'turboquant', 'vllm', 'sglang'.",
        ),
    ] = "llamacpp",
    ctx_len: Annotated[
        Optional[int],
        typer.Option("--ctx-len", "-c", help="Context length override for this model."),
    ] = None,
    extra_args: Annotated[
        Optional[str],
        typer.Option("--args", help="Extra engine CLI arguments as a quoted string."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Show what would be written without modifying the file."),
    ] = False,
) -> None:
    """Add a model entry to the llama-swap config."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit config add[/bold]\n"
            f"[dim]Model name:[/dim] {model_name}\n"
            f"[dim]Model path:[/dim] {model_path}\n"
            f"[dim]Engine:[/dim] {engine}\n"
            f"[dim]Context length:[/dim] {ctx_len or '(default)'}\n"
            f"[dim]Extra args:[/dim] {extra_args or '(none)'}\n"
            f"[dim]Dry run:[/dim] {dry_run}",
            title="[bold blue]toolkit config add[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("remove")
def config_remove(
    model_name: Annotated[
        str,
        typer.Argument(help="Logical name of the model to remove from llama-swap config."),
    ],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip confirmation prompt."),
    ] = False,
) -> None:
    """Remove a model entry from the llama-swap config."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit config remove[/bold]\n"
            f"[dim]Model name:[/dim] {model_name}\n"
            f"[dim]Skip confirm:[/dim] {yes}",
            title="[bold blue]toolkit config remove[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("validate")
def config_validate(
    config_path: Annotated[
        Optional[str],
        typer.Option(
            "--config",
            "-c",
            help="Path to llama-swap YAML config (default: auto-detected from remote host).",
        ),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Fail if any referenced model file does not exist."),
    ] = False,
) -> None:
    """Validate the llama-swap YAML configuration for schema correctness."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit config validate[/bold]\n"
            f"[dim]Config path:[/dim] {config_path or '(auto-detect on local-llm-01)'}\n"
            f"[dim]Strict mode:[/dim] {strict}",
            title="[bold blue]toolkit config validate[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("reload")
def config_reload(
    wait: Annotated[
        bool,
        typer.Option("--wait", "-w", help="Wait for llama-swap to confirm successful reload."),
    ] = True,
    timeout: Annotated[
        int,
        typer.Option("--timeout", help="Seconds to wait for reload confirmation."),
    ] = 30,
) -> None:
    """Send a reload signal to the running llama-swap process."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit config reload[/bold]\n"
            f"[dim]Wait for confirm:[/dim] {wait}\n"
            f"[dim]Timeout:[/dim] {timeout}s\n\n"
            "[dim]Will POST to llama-swap reload endpoint on :8888[/dim]",
            title="[bold blue]toolkit config reload[/bold blue]",
            border_style="yellow",
        )
    )
