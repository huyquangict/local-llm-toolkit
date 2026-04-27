"""Versions command: check inference engine versions vs latest GitHub releases."""

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Annotated, Optional

import typer
from packaging.version import InvalidVersion, Version
from rich import box as rich_box
from rich.console import Console
from rich.table import Table

from toolkit.util.github import ReleaseInfo, get_latest_release

console = Console()


@dataclass
class EngineInfo:
    """Registry entry describing a single inference engine.

    Attributes:
        name: Display name shown in the table.
        github: Tuple of (owner, repo) for the GitHub releases API.
        install_cmd: Shell command to retrieve the installed version/commit.
        semver: True if the installed value is a semver string; False for
            commit-hash-based builds.
        include_prereleases: Whether to include pre-release GitHub tags when
            fetching the latest version.
    """

    name: str
    github: tuple[str, str]
    install_cmd: str
    semver: bool = True
    include_prereleases: bool = False


@dataclass
class VersionRow:
    """Result row for a single engine version check.

    Attributes:
        name: Engine display name.
        installed: Installed version string or commit hash; empty on error.
        latest: Latest GitHub release tag; empty when unavailable.
        status: Rich-markup status string for the Status column.
        error: Error message if any step failed; empty on success.
    """

    name: str
    installed: str = ""
    latest: str = ""
    status: str = ""
    error: str = ""


ENGINES: list[EngineInfo] = [
    EngineInfo(
        name="llama-swap",
        github=("mostlygeek", "llama-swap"),
        install_cmd="ssh local-llm-01 '/usr/local/bin/llama-swap --version 2>&1'",
        semver=True,
    ),
    EngineInfo(
        name="llama.cpp",
        github=("ggerganov", "llama.cpp"),
        install_cmd="ssh local-llm-01 'git -C ~/llama.cpp rev-parse --short HEAD'",
        semver=False,
    ),
    EngineInfo(
        name="llama-cpp-turboquant",
        github=("Mozilla-Ocho", "llama-cpp-turboquant"),
        install_cmd="ssh local-llm-01 'git -C ~/llama-cpp-turboquant rev-parse --short HEAD'",
        semver=False,
    ),
    EngineInfo(
        name="vllm (stable)",
        github=("vllm-project", "vllm"),
        install_cmd=(
            "ssh local-llm-01 "
            "'~/vllm/.venv/bin/python -c \"import vllm; print(vllm.__version__)\"'"
        ),
        semver=True,
    ),
    EngineInfo(
        name="vllm (nightly)",
        github=("vllm-project", "vllm"),
        install_cmd=(
            "ssh local-llm-01 "
            "'~/vllm-dflash/bin/python -c \"import vllm; print(vllm.__version__)\"'"
        ),
        semver=True,
        include_prereleases=True,
    ),
    EngineInfo(
        name="sglang",
        github=("sgl-project", "sglang"),
        install_cmd=(
            "ssh local-llm-01 "
            "'~/.venv/bin/python -c \"import sglang; print(sglang.__version__)\"'"
        ),
        semver=True,
    ),
]


def _parse_llama_swap_version(raw: str) -> str:
    """Extract a version token from llama-swap --version output.

    Args:
        raw: Raw stdout/stderr string from the binary.

    Returns:
        The version string if found, otherwise the stripped raw output.
    """
    match = re.search(r"v?\d+\.\d+[\.\d]*", raw)
    if match:
        return match.group(0)
    return raw.strip()


def _determine_status(engine: EngineInfo, installed: str, latest_tag: str) -> str:
    """Compute a Rich-markup status string for a semver engine row.

    Args:
        engine: The engine registry entry.
        installed: Installed version string.
        latest_tag: Latest GitHub release tag (may include leading 'v').

    Returns:
        Rich-markup status string.
    """
    if not engine.semver:
        return "[dim]commit-based[/dim]"

    latest_clean = latest_tag.lstrip("vbVB")
    try:
        v_installed = Version(installed)
        v_latest = Version(latest_clean)
    except InvalidVersion:
        return "[dim]unknown[/dim]"

    if v_installed >= v_latest:
        return "[green]✓ up to date[/green]"

    if v_latest.major > v_installed.major:
        return "[red]↑↑ major update[/red]"

    return "[yellow]↑ update available[/yellow]"


async def _run_ssh(cmd: str) -> str:
    """Run a shell command asynchronously and return trimmed stdout.

    Args:
        cmd: Shell command string to execute via /bin/sh.

    Returns:
        Stripped stdout from the command.

    Raises:
        RuntimeError: If the command exits with a non-zero return code.
    """
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_text = stderr.decode().strip() or stdout.decode().strip()
        raise RuntimeError(f"exit {proc.returncode}: {err_text}")
    return stdout.decode().strip()


async def _check_engine(engine: EngineInfo) -> VersionRow:
    """Fetch the installed version and latest GitHub release for one engine.

    Args:
        engine: The engine registry entry to check.

    Returns:
        A fully populated :class:`VersionRow`.
    """
    row = VersionRow(name=engine.name)

    # Gather SSH + GitHub concurrently for this engine
    ssh_task = asyncio.create_task(_run_ssh(engine.install_cmd))
    github_task = asyncio.create_task(
        get_latest_release(
            engine.github[0],
            engine.github[1],
            include_prereleases=engine.include_prereleases,
        )
    )

    # Installed version
    try:
        raw_installed = await ssh_task
        if engine.name == "llama-swap":
            row.installed = _parse_llama_swap_version(raw_installed)
        else:
            row.installed = raw_installed
    except Exception as exc:  # noqa: BLE001
        row.installed = ""
        row.error = str(exc)

    # Latest GitHub release
    release: Optional[ReleaseInfo] = None
    try:
        release = await github_task
        row.latest = release.tag_name
    except Exception as exc:  # noqa: BLE001
        row.latest = ""
        if row.error:
            row.error += f" | github: {exc}"
        else:
            row.error = f"github: {exc}"

    if row.error:
        row.status = f"[red]✗ error[/red]"
        return row

    if not engine.semver:
        row.status = "[dim]commit-based[/dim]"
    else:
        row.status = _determine_status(engine, row.installed, row.latest)

    return row


async def _check_all_engines(selected_engines: list[EngineInfo]) -> list[VersionRow]:
    """Run all engine checks concurrently.

    Args:
        selected_engines: Subset of :data:`ENGINES` to check.

    Returns:
        List of :class:`VersionRow` in the same order as *selected_engines*.
    """
    tasks = [asyncio.create_task(_check_engine(eng)) for eng in selected_engines]
    return list(await asyncio.gather(*tasks))


def _filter_engines(engine_filter: str) -> list[EngineInfo]:
    """Return the engines matching the given filter string.

    Args:
        engine_filter: One of ``'all'`` or a partial engine name to match
            against :attr:`EngineInfo.name` (case-insensitive substring).

    Returns:
        Filtered list of :class:`EngineInfo` entries.
    """
    if engine_filter.lower() == "all":
        return ENGINES
    needle = engine_filter.lower()
    return [e for e in ENGINES if needle in e.name.lower()]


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
    selected = _filter_engines(engine)
    if not selected:
        console.print(f"[red]No engines matched filter: {engine!r}[/red]")
        raise typer.Exit(1)

    rows = asyncio.run(_check_all_engines(selected))

    if json_output:
        output = [
            {
                "engine": r.name,
                "installed": r.installed,
                "latest": r.latest,
                "status": re.sub(r"\[/?[^\]]+\]", "", r.status),  # strip Rich markup
                "error": r.error,
            }
            for r in rows
        ]
        console.print_json(json.dumps(output))
        return

    table = Table(
        show_header=True,
        header_style="bold",
        box=rich_box.ROUNDED,
        border_style="dim",
    )
    table.add_column("Engine", style="bold cyan", no_wrap=True)
    table.add_column("Installed", no_wrap=True)
    table.add_column("Latest", no_wrap=True)
    table.add_column("Status")

    for row in rows:
        installed_display = row.installed if row.installed else "[dim]-[/dim]"
        latest_display = row.latest if row.latest else "[dim]-[/dim]"

        if row.error and not row.installed and not row.latest:
            status_display = f"[red]✗ {row.error}[/red]"
        else:
            status_display = row.status

        table.add_row(row.name, installed_display, latest_display, status_display)

    console.print(table)
