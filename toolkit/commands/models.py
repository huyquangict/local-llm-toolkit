"""Models command: manage local model files on remote host (sub-app)."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()

app = typer.Typer(
    name="models",
    help="Manage model files stored on local-llm-01:/home/huydq/models/.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


@app.command("list")
def models_list(
    pattern: Annotated[
        Optional[str],
        typer.Argument(help="Optional glob/substring filter for model names."),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: 'table', 'json', or 'plain'."),
    ] = "table",
    sort_by: Annotated[
        str,
        typer.Option("--sort-by", help="Sort column: 'name', 'size', 'modified'."),
    ] = "name",
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host to list models from (default: local-llm-01)."),
    ] = None,
) -> None:
    """List all model files on the remote model storage."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit models list[/bold]\n"
            f"[dim]Pattern filter:[/dim] {pattern or '(none)'}\n"
            f"[dim]Format:[/dim] {format}\n"
            f"[dim]Sort by:[/dim] {sort_by}\n"
            f"[dim]Remote:[/dim] {remote or 'local-llm-01'}\n"
            f"[dim]Models dir:[/dim] /home/huydq/models/",
            title="[bold blue]toolkit models list[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("rm")
def models_rm(
    model_name: Annotated[
        str,
        typer.Argument(help="Model filename or directory name to remove."),
    ],
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip confirmation prompt."),
    ] = False,
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host (default: local-llm-01)."),
    ] = None,
) -> None:
    """Remove a model file or directory from the remote model storage."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit models rm[/bold]\n"
            f"[dim]Model:[/dim] {model_name}\n"
            f"[dim]Skip confirm:[/dim] {yes}\n"
            f"[dim]Remote:[/dim] {remote or 'local-llm-01'}",
            title="[bold blue]toolkit models rm[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("verify")
def models_verify(
    model_name: Annotated[
        Optional[str],
        typer.Argument(help="Model to verify. If omitted, verifies all models."),
    ] = None,
    checksum: Annotated[
        bool,
        typer.Option("--checksum", help="Verify SHA256 checksums against HuggingFace metadata."),
    ] = True,
    remote: Annotated[
        Optional[str],
        typer.Option("--remote", help="SSH host (default: local-llm-01)."),
    ] = None,
) -> None:
    """Verify integrity of model files on the remote host."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit models verify[/bold]\n"
            f"[dim]Model:[/dim] {model_name or '(all models)'}\n"
            f"[dim]Verify checksums:[/dim] {checksum}\n"
            f"[dim]Remote:[/dim] {remote or 'local-llm-01'}",
            title="[bold blue]toolkit models verify[/bold blue]",
            border_style="yellow",
        )
    )


@app.command("search")
def models_search(
    query: Annotated[
        str,
        typer.Argument(help="Search query for HuggingFace model search."),
    ],
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum number of results to display."),
    ] = 20,
    filter_gguf: Annotated[
        bool,
        typer.Option("--gguf", help="Filter results to GGUF-format models only."),
    ] = False,
    filter_task: Annotated[
        Optional[str],
        typer.Option("--task", "-t", help="Filter by pipeline tag (e.g. 'text-generation')."),
    ] = None,
    sort: Annotated[
        str,
        typer.Option("--sort", help="Sort results by: 'downloads', 'likes', 'lastModified'."),
    ] = "downloads",
) -> None:
    """Search HuggingFace Hub for available models."""
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit models search[/bold]\n"
            f"[dim]Query:[/dim] {query}\n"
            f"[dim]Limit:[/dim] {limit}\n"
            f"[dim]GGUF only:[/dim] {filter_gguf}\n"
            f"[dim]Task filter:[/dim] {filter_task or '(none)'}\n"
            f"[dim]Sort by:[/dim] {sort}",
            title="[bold blue]toolkit models search[/bold blue]",
            border_style="yellow",
        )
    )
