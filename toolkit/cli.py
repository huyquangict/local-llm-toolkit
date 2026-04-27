"""Root Typer application for the local-llm-toolkit CLI."""

import typer

from toolkit.commands import (
    bench,
    config,
    download,
    info,
    models,
    plan,
    quantize,
    status,
    versions,
)

app = typer.Typer(
    name="toolkit",
    help="CLI toolkit for managing local LLM inference servers (llama.cpp, vLLM, SGLang).",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

# Simple commands
app.command("download")(download.download)
app.command("versions")(versions.versions)
app.command("bench")(bench.bench)
app.command("info")(info.info)
app.command("plan")(plan.plan)
app.command("status")(status.status)
app.command("quantize")(quantize.quantize)

# Sub-apps with their own subcommands
app.add_typer(config.app, name="config")
app.add_typer(models.app, name="models")


def main() -> None:
    """Entry point for the toolkit CLI."""
    app()


if __name__ == "__main__":
    main()
