"""Status command: live dashboard of running engines and GPU stats."""

import asyncio
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, Optional

import httpx
import typer
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from toolkit.util.gpu import GPUStats, get_gpu_stats

console = Console()

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

_ENGINES: list[dict[str, Any]] = [
    {"name": "llama-swap", "url": "http://localhost:8888/health", "port": 8888},
    {"name": "llama-server", "url": "http://localhost:8080/health", "port": 8080},
    {"name": "vLLM stable", "url": "http://localhost:8000/health", "port": 8000},
    {"name": "vLLM nightly", "url": "http://localhost:8001/health", "port": 8001},
    {"name": "SGLang", "url": "http://localhost:30000/health", "port": 30000},
]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class EngineStatus:
    """Health status for a single inference engine.

    Attributes:
        name: Human-readable engine name.
        up: True if the health endpoint returned HTTP 200.
        port: TCP port the engine listens on.
    """

    name: str
    up: bool
    port: int


@dataclass
class ActiveModel:
    """Information about the currently loaded model in llama-swap.

    Attributes:
        model_id: Model identifier string.
        ram_bytes: VRAM/RAM consumed in bytes (0 if unknown).
        uptime_seconds: Seconds the model has been loaded (0 if unknown).
    """

    model_id: str = ""
    ram_bytes: int = 0
    uptime_seconds: int = 0


@dataclass
class SystemStats:
    """Remote host system statistics.

    Attributes:
        ram_total_mib: Total RAM in MiB.
        ram_used_mib: Used RAM in MiB.
        disk_total_gib: Total root disk size in GiB.
        disk_free_gib: Free root disk space in GiB.
    """

    ram_total_mib: int = 0
    ram_used_mib: int = 0
    disk_total_gib: int = 0
    disk_free_gib: int = 0


@dataclass
class StatusSnapshot:
    """Full status snapshot collected at one point in time.

    Attributes:
        engines: Health status for each configured inference engine.
        active_model: Currently loaded model info (may be empty).
        gpus: Per-GPU statistics list.
        system: Remote host system stats.
        timestamp: When the snapshot was taken.
    """

    engines: list[EngineStatus] = field(default_factory=list)
    active_model: ActiveModel = field(default_factory=ActiveModel)
    gpus: list[GPUStats] = field(default_factory=list)
    system: SystemStats = field(default_factory=SystemStats)
    timestamp: datetime = field(default_factory=datetime.now)


# ---------------------------------------------------------------------------
# Async data-collection helpers
# ---------------------------------------------------------------------------


async def _check_engine(client: httpx.AsyncClient, engine: dict[str, Any]) -> EngineStatus:
    """Probe a single engine health endpoint.

    Args:
        client: Shared async HTTP client.
        engine: Engine descriptor dict from ``_ENGINES``.

    Returns:
        :class:`EngineStatus` with ``up`` reflecting the HTTP result.
    """
    try:
        resp = await client.get(engine["url"])
        up = resp.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError):
        up = False
    return EngineStatus(name=engine["name"], up=up, port=engine["port"])


async def _fetch_active_model(client: httpx.AsyncClient) -> ActiveModel:
    """Fetch the currently active model from the inference backend.

    Tries the backend llama-server (port 8080) first since llama-swap's
    /v1/models returns all configured models (local + remote) rather than
    the currently loaded one.

    Args:
        client: Shared async HTTP client.

    Returns:
        :class:`ActiveModel` (empty strings/zeros if no model is loaded).
    """
    # Try backend llama-server at port 8080 (actual loaded model)
    for backend_port in [8080, 8081]:
        try:
            resp = await client.get(f"http://localhost:{backend_port}/v1/models")
            if resp.status_code == 200:
                data = resp.json()
                models_list = data.get("data", []) if isinstance(data, dict) else data.get("models", [])
                if models_list:
                    first = models_list[0]
                    model_id = first.get("id") or first.get("name") or first.get("model") or ""
                    if model_id:
                        return ActiveModel(model_id=str(model_id))
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, ValueError, KeyError):
            pass

    # Fallback: try llama-swap /api/ps (may not exist on all versions)
    try:
        resp = await client.get("http://localhost:8888/api/ps")
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                model_id = data.get("id", data.get("model", ""))
                ram_bytes = int(data.get("ram", data.get("size", 0)) or 0)
                uptime = int(data.get("uptime", data.get("duration", 0)) or 0)
                if model_id:
                    return ActiveModel(
                        model_id=str(model_id),
                        ram_bytes=ram_bytes,
                        uptime_seconds=uptime,
                    )
    except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, ValueError, KeyError):
        pass

    return ActiveModel()


async def _fetch_system_stats() -> SystemStats:
    """Collect RAM and disk statistics locally.

    Returns:
        :class:`SystemStats` populated from ``free -m`` and ``df -BG`` output.
        Returns zero-filled stats on any failure.
    """
    cmd = (
        "free -m | awk '/Mem:/{print $2,$3}'; "
        "df -BG / | tail -1 | awk '{print $2,$4}'"
    )
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
        stats = SystemStats()
        if len(lines) >= 1:
            ram_parts = lines[0].split()
            if len(ram_parts) >= 2:
                stats.ram_total_mib = int(ram_parts[0])
                stats.ram_used_mib = int(ram_parts[1])
        if len(lines) >= 2:
            disk_parts = lines[1].split()
            if len(disk_parts) >= 2:
                stats.disk_total_gib = int(disk_parts[0].rstrip("G"))
                stats.disk_free_gib = int(disk_parts[1].rstrip("G"))
        return stats
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return SystemStats()


async def _collect_snapshot() -> StatusSnapshot:
    """Gather all status data concurrently and return a :class:`StatusSnapshot`.

    Returns:
        Populated :class:`StatusSnapshot`.
    """
    async with httpx.AsyncClient(timeout=2.0) as client:
        engine_checks = [_check_engine(client, eng) for eng in _ENGINES]
        (
            *engine_results,
            active_model,
            gpus,
            system,
        ) = await asyncio.gather(
            *engine_checks,
            _fetch_active_model(client),
            asyncio.to_thread(get_gpu_stats, timeout=10.0),
            _fetch_system_stats(),
            return_exceptions=True,
        )

    # Normalise any exceptions into safe defaults
    engines: list[EngineStatus] = []
    for res in engine_results:
        if isinstance(res, EngineStatus):
            engines.append(res)
        else:
            engines.append(EngineStatus(name="unknown", up=False, port=0))

    if not isinstance(active_model, ActiveModel):
        active_model = ActiveModel()

    if not isinstance(gpus, list):
        gpus = []

    if not isinstance(system, SystemStats):
        system = SystemStats()

    return StatusSnapshot(
        engines=engines,
        active_model=active_model,
        gpus=gpus,
        system=system,
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def vram_bar(used_mib: int, total_mib: int, width: int = 12) -> str:
    """Build a Rich markup VRAM progress bar.

    Args:
        used_mib: Used VRAM in MiB.
        total_mib: Total VRAM in MiB.
        width: Number of bar characters.

    Returns:
        Rich markup string containing a coloured block bar.
    """
    pct = used_mib / total_mib if total_mib > 0 else 0.0
    filled = int(pct * width)
    bar = "█" * filled + "░" * (width - filled)
    color = "green" if pct < 0.6 else "yellow" if pct < 0.85 else "red"
    return f"[{color}]{bar}[/{color}]"


def _format_uptime(seconds: int) -> str:
    """Format a duration in seconds as a human-readable string.

    Args:
        seconds: Duration in seconds.

    Returns:
        Formatted string such as ``"1h 35m"`` or ``"45s"``.
    """
    if seconds <= 0:
        return "--"
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _engine_dot(up: bool) -> str:
    """Return a Rich coloured bullet for engine up/down state.

    Args:
        up: True if the engine is healthy.

    Returns:
        Rich markup bullet character.
    """
    return "[green]●[/green]" if up else "[dim]○[/dim]"


def _build_engines_table(engines: list[EngineStatus]) -> Table:
    """Construct the inference-engines Rich table panel.

    Args:
        engines: List of engine health statuses.

    Returns:
        Configured :class:`rich.table.Table` instance.
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)

    for eng in engines:
        dot = _engine_dot(eng.up)
        state = "[green]UP[/green]" if eng.up else "[dim]--[/dim]"
        table.add_row(f"  {eng.name}", dot, state)

    return table


def _build_gpu_table(gpus: list[GPUStats]) -> Table:
    """Construct the GPU stats Rich table panel.

    Args:
        gpus: List of GPU statistics dataclasses.

    Returns:
        Configured :class:`rich.table.Table` instance.
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)

    if not gpus:
        table.add_row("  [dim]No GPU data available[/dim]")
        return table

    for gpu in gpus:
        short_name = gpu.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        header = (
            f"  [bold]GPU {gpu.index}[/bold]  {short_name}  "
            f"[cyan]{gpu.temperature_c:.0f}°C[/cyan]  "
            f"[yellow]{gpu.power_draw_w:.0f}W[/yellow]  "
            f"{gpu.utilization_pct:.0f}%"
        )
        table.add_row(header)
        bar = vram_bar(gpu.vram_used_mib, gpu.vram_total_mib)
        vram_line = (
            f"  VRAM: {bar}  "
            f"[bold]{gpu.vram_used_gib:.1f}[/bold]/{gpu.vram_total_gib:.0f} GiB"
        )
        table.add_row(vram_line)
        table.add_row("")

    return table


def _build_model_table(active_model: ActiveModel) -> Table:
    """Construct the active-model Rich table panel.

    Args:
        active_model: Currently loaded model metadata.

    Returns:
        Configured :class:`rich.table.Table` instance.
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)

    if active_model.model_id:
        table.add_row(f"  [bold cyan]{active_model.model_id}[/bold cyan]")
        if active_model.ram_bytes:
            gib = active_model.ram_bytes / (1024**3)
            table.add_row(f"  {gib:.1f} GiB loaded")
        if active_model.uptime_seconds:
            table.add_row(f"  uptime: {_format_uptime(active_model.uptime_seconds)}")
    else:
        table.add_row("  [dim]No model loaded[/dim]")

    return table


def _build_system_table(system: SystemStats, timestamp: datetime) -> Table:
    """Construct the system stats Rich table panel.

    Args:
        system: Remote host RAM and disk statistics.
        timestamp: When the snapshot was collected.

    Returns:
        Configured :class:`rich.table.Table` instance.
    """
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)

    if system.ram_total_mib:
        ram_used_gib = system.ram_used_mib / 1024.0
        ram_total_gib = system.ram_total_mib / 1024.0
        table.add_row(f"  RAM:   {ram_used_gib:.1f}/{ram_total_gib:.0f} GiB")
    else:
        table.add_row("  RAM:   [dim]N/A[/dim]")

    if system.disk_total_gib:
        used_pct = int(
            (system.disk_total_gib - system.disk_free_gib) / system.disk_total_gib * 100
        )
        table.add_row(
            f"  Disk:  {system.disk_free_gib} GiB free  ({used_pct}% used)"
        )
    else:
        table.add_row("  Disk:  [dim]N/A[/dim]")

    table.add_row(f"  Host:  localhost")

    return table


def _build_dashboard(snapshot: StatusSnapshot) -> Panel:
    """Assemble the full status dashboard as a Rich renderable.

    Args:
        snapshot: Current status snapshot.

    Returns:
        A :class:`rich.panel.Panel` containing the full dashboard layout.
    """
    ts = snapshot.timestamp.strftime("%Y-%m-%d %H:%M:%S")

    # Build individual section panels
    engines_panel = Panel(
        _build_engines_table(snapshot.engines),
        title="[bold]INFERENCE ENGINES[/bold]",
        border_style="blue",
        expand=True,
    )
    gpu_panel = Panel(
        _build_gpu_table(snapshot.gpus),
        title="[bold]GPU STATS[/bold]",
        border_style="blue",
        expand=True,
    )
    model_panel = Panel(
        _build_model_table(snapshot.active_model),
        title="[bold]ACTIVE MODEL[/bold]",
        border_style="blue",
        expand=True,
    )
    system_panel = Panel(
        _build_system_table(snapshot.system, snapshot.timestamp),
        title="[bold]SYSTEM[/bold]",
        border_style="blue",
        expand=True,
    )

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=1),
        Layout(name="top", ratio=2),
        Layout(name="bottom", ratio=1),
    )
    layout["top"].split_row(
        Layout(engines_panel, name="engines"),
        Layout(gpu_panel, name="gpus"),
    )
    layout["bottom"].split_row(
        Layout(model_panel, name="model"),
        Layout(system_panel, name="system"),
    )
    layout["header"].update(
        Text(
            f"  local-llm-toolkit  •  localhost  •  {ts}",
            style="bold white",
            justify="left",
        )
    )

    return Panel(layout, border_style="bright_blue", padding=(0, 0))


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------


def _snapshot_to_dict(snapshot: StatusSnapshot) -> dict[str, Any]:
    """Serialise a :class:`StatusSnapshot` to a plain dictionary.

    Args:
        snapshot: Status snapshot to convert.

    Returns:
        Dictionary suitable for ``json.dumps``.
    """
    return {
        "timestamp": snapshot.timestamp.isoformat(),
        "engines": [
            {"name": e.name, "up": e.up, "port": e.port}
            for e in snapshot.engines
        ],
        "active_model": {
            "model_id": snapshot.active_model.model_id,
            "ram_bytes": snapshot.active_model.ram_bytes,
            "uptime_seconds": snapshot.active_model.uptime_seconds,
        },
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "uuid": g.uuid,
                "vram_total_mib": g.vram_total_mib,
                "vram_used_mib": g.vram_used_mib,
                "vram_free_mib": g.vram_free_mib,
                "utilization_pct": g.utilization_pct,
                "memory_utilization_pct": g.memory_utilization_pct,
                "temperature_c": g.temperature_c,
                "power_draw_w": g.power_draw_w,
                "power_limit_w": g.power_limit_w,
                "fan_speed_pct": g.fan_speed_pct,
                "clocks_graphics_mhz": g.clocks_graphics_mhz,
                "clocks_memory_mhz": g.clocks_memory_mhz,
                "driver_version": g.driver_version,
                "cuda_version": g.cuda_version,
            }
            for g in snapshot.gpus
        ],
        "system": {
            "ram_total_mib": snapshot.system.ram_total_mib,
            "ram_used_mib": snapshot.system.ram_used_mib,
            "disk_total_gib": snapshot.system.disk_total_gib,
            "disk_free_gib": snapshot.system.disk_free_gib,
        },
    }


# ---------------------------------------------------------------------------
# Async entrypoint
# ---------------------------------------------------------------------------


async def _run_status(watch: bool, interval: float, json_output: bool) -> None:
    """Async implementation of the status command.

    Args:
        watch: If True, continuously refresh the dashboard.
        interval: Seconds between refreshes when in watch mode.
        json_output: If True, emit JSON and exit immediately.
    """
    if json_output:
        snapshot = await _collect_snapshot()
        typer.echo(json.dumps(_snapshot_to_dict(snapshot), indent=2))
        return

    if watch:
        with Live(console=console, refresh_per_second=1, screen=False) as live:
            try:
                while True:
                    snapshot = await _collect_snapshot()
                    live.update(_build_dashboard(snapshot))
                    await asyncio.sleep(interval)
            except KeyboardInterrupt:
                pass
    else:
        snapshot = await _collect_snapshot()
        console.print(_build_dashboard(snapshot))


# ---------------------------------------------------------------------------
# Typer command
# ---------------------------------------------------------------------------


def status(
    watch: Annotated[
        bool,
        typer.Option(
            "--watch",
            "-w",
            help="Continuously refresh the dashboard (like watch -n2).",
        ),
    ] = False,
    interval: Annotated[
        float,
        typer.Option(
            "--interval",
            "-i",
            help="Refresh interval in seconds when --watch is set.",
        ),
    ] = 2.0,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output status snapshot as JSON (implies no watch)."),
    ] = False,
) -> None:
    """Show a live dashboard of running inference engines and GPU statistics.

    Displays a Rich table with per-engine health status (llama-swap on :8888,
    vLLM stable/nightly, SGLang, llama.cpp), alongside per-GPU VRAM usage,
    temperature, power draw, and utilization queried via nvidia-smi locally.
    """
    asyncio.run(_run_status(watch=watch, interval=interval, json_output=json_output))
