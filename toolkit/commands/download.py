"""Download command: download a model from HuggingFace Hub."""

from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel

console = Console()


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
            help="Local destination directory. Defaults to /home/huydq/models/ on local-llm-01.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print what would be downloaded without actually downloading."),
    ] = False,
) -> None:
    """Download a model from HuggingFace Hub to the local model storage.

    Transfers the downloaded model to local-llm-01:/home/huydq/models/ via SSH
    after verifying the remote host is reachable.
    """
    console.print(
        Panel(
            f"[yellow]Not implemented yet[/yellow]\n\n"
            f"[dim]Command:[/dim] [bold]toolkit download[/bold]\n"
            f"[dim]Repo ID:[/dim] {repo_id}\n"
            f"[dim]Filename:[/dim] {filename or '(all files)'}\n"
            f"[dim]Revision:[/dim] {revision or 'main'}\n"
            f"[dim]Destination:[/dim] {dest or '/home/huydq/models/'}\n"
            f"[dim]Dry run:[/dim] {dry_run}",
            title="[bold blue]toolkit download[/bold blue]",
            border_style="yellow",
        )
    )
