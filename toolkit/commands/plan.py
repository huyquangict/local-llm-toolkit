"""Plan command: VRAM budget planner for multi-model / multi-GPU setups."""

from __future__ import annotations

import json as _json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from toolkit.model.detector import ModelFormat, detect_format
from toolkit.model.gguf_meta import GGUFMetadata, parse_gguf_metadata
from toolkit.model.vram import KVDtype, VRAMEstimate, estimate_vram

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REMOTE = "local-llm-01"
_MODELS_DIR = "/home/huydq/models"
_NVME_SPEED_GBS: float = 2.0  # ~2 GB/s NVMe sequential read

# Thresholds for colour-coding (fraction of total VRAM)
_GREEN_THRESHOLD = 0.75
_YELLOW_THRESHOLD = 0.95


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class NonGGUFEstimate:
    """Rough VRAM estimate for non-GGUF (safetensors/AWQ/FP8) models.

    Attributes:
        weight_gib: Approximate weight size from directory size on disk.
        overhead_gib: Fixed runtime overhead allowance.
        total_gib: Sum of weight and overhead.
        kv_cache_note: Human-readable note explaining absent KV estimate.
    """

    weight_gib: float
    overhead_gib: float = 1.5
    total_gib: float = 0.0
    kv_cache_note: str = "N/A — requires GGUF for KV estimate"

    def __post_init__(self) -> None:
        if self.total_gib == 0.0:
            self.total_gib = self.weight_gib + self.overhead_gib

    def fits_in(self, vram_gib: float) -> bool:
        """Check whether this estimate fits within a given VRAM budget."""
        return self.total_gib <= vram_gib


@dataclass
class ModelPlan:
    """Full planning result for a single model.

    Attributes:
        path: Resolved remote path to the model.
        name: Short display name derived from the path.
        fmt: Detected model format.
        file_size_gib: On-disk size in GiB.
        gguf_meta: Parsed GGUF metadata (None for non-GGUF).
        estimate: VRAMEstimate for GGUF models at the base ctx_len.
        non_gguf_estimate: NonGGUFEstimate for non-GGUF models.
        fits_single: Whether the model fits on one 24 GiB GPU.
        fits_dual: Whether the model fits across 48 GiB total VRAM.
        strategy: Recommended loading strategy string.
        max_context: Maximum feasible context length within total VRAM.
        swap_seconds: Estimated swap-in time from NVMe.
        error: Non-empty string if analysis failed.
    """

    path: str
    name: str
    fmt: ModelFormat = ModelFormat.UNKNOWN
    file_size_gib: float = 0.0
    gguf_meta: Optional[GGUFMetadata] = None
    estimate: Optional[VRAMEstimate] = None
    non_gguf_estimate: Optional[NonGGUFEstimate] = None
    fits_single: bool = False
    fits_dual: bool = False
    strategy: str = "unknown"
    max_context: Optional[int] = None
    swap_seconds: float = 0.0
    error: str = ""
    ctx_estimates: list[tuple[int, VRAMEstimate]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Step 1: Resolve model list
# ---------------------------------------------------------------------------


def _resolve_model_paths_from_arg(models_arg: str) -> list[str]:
    """Resolve a comma-separated list of model names/paths to full remote paths.

    Each token is treated as an absolute path if it starts with ``/``.
    Otherwise a ``find`` command is issued to locate it under the models dir.

    Args:
        models_arg: Comma-separated model names or absolute paths.

    Returns:
        List of resolved absolute paths on the remote host.
    """
    paths: list[str] = []
    for token in models_arg.split(","):
        token = token.strip()
        if not token:
            continue
        if token.startswith("/"):
            paths.append(token)
        else:
            cmd = [
                "ssh",
                _REMOTE,
                f"find {_MODELS_DIR} -maxdepth 2 -name '*{token}*' | head -1",
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                found = result.stdout.strip()
                if found:
                    paths.append(found)
                else:
                    console.print(f"[yellow]Warning: no match found for '{token}' under {_MODELS_DIR}[/yellow]")
            except (subprocess.TimeoutExpired, OSError) as exc:
                console.print(f"[red]SSH find failed for '{token}': {exc}[/red]")
    return paths


def _resolve_model_paths_from_llama_swap() -> list[str]:
    """Fetch model paths from the llama-swap config on the remote host.

    Tries to extract ``--model`` argument values from each model's command.
    Falls back to ``find`` for all ``.gguf`` files on failure.

    Returns:
        List of absolute paths on the remote host.
    """
    yaml_script = (
        "python3 -c \""
        "import yaml; c=yaml.safe_load(open('/opt/llama-swap/config.yaml')); "
        "[print(m['cmd'].split('--model')[1].split()[0].strip()) "
        "for m in c.get('models',{}).values() if '--model' in m.get('cmd','')]\""
    )
    cmd = ["ssh", _REMOTE, yaml_script]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip():
            paths = [p.strip() for p in result.stdout.splitlines() if p.strip()]
            if paths:
                return paths
    except (subprocess.TimeoutExpired, OSError):
        pass

    # Fallback: find all .gguf files
    console.print("[dim]llama-swap config unavailable; falling back to find *.gguf[/dim]")
    fallback_cmd = [
        "ssh",
        _REMOTE,
        f'find {_MODELS_DIR} -maxdepth 2 -name "*.gguf"',
    ]
    try:
        result = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=20)
        if result.returncode == 0 and result.stdout.strip():
            return [p.strip() for p in result.stdout.splitlines() if p.strip()]
    except (subprocess.TimeoutExpired, OSError):
        pass

    return []


# ---------------------------------------------------------------------------
# Step 2: Remote directory size helper
# ---------------------------------------------------------------------------


def _remote_dir_size_bytes(path: str) -> Optional[int]:
    """Return total size in bytes of a remote file or directory via SSH du.

    Args:
        path: Absolute path on the remote host.

    Returns:
        Size in bytes, or None on failure.
    """
    cmd = ["ssh", _REMOTE, f"du -sb '{path}' 2>/dev/null | awk '{{print $1}}'"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        raw = result.stdout.strip()
        if raw.isdigit():
            return int(raw)
    except (subprocess.TimeoutExpired, OSError):
        pass
    return None


# ---------------------------------------------------------------------------
# Step 3: Context ceiling binary search
# ---------------------------------------------------------------------------


def _find_max_context(meta: GGUFMetadata, kv_dtype: KVDtype, total_vram: int) -> Optional[int]:
    """Binary-search the maximum context length that fits within the VRAM budget.

    Starts at 4096 tokens, doubles until it no longer fits, then bisects.

    Args:
        meta: Parsed GGUF metadata.
        kv_dtype: KV cache element dtype.
        total_vram: VRAM budget in GiB.

    Returns:
        Maximum feasible context length in tokens, or None on estimation error.
    """
    native_ctx = meta.context_length

    def _fits(ctx: int) -> bool:
        try:
            est = estimate_vram(meta, ctx_len=ctx, kv_dtype=kv_dtype)
            return est.fits_in(float(total_vram))
        except ValueError:
            return False

    # Quick check: base case
    lo = 512
    if not _fits(lo):
        return None

    # Double until it doesn't fit or we hit the native context
    hi = 4096
    while True:
        cap = min(hi, native_ctx) if native_ctx else hi
        if not _fits(cap):
            break
        if native_ctx and cap >= native_ctx:
            return native_ctx
        hi *= 2

    # Bisect between lo (fits) and hi (doesn't fit)
    hi = min(hi, native_ctx) if native_ctx else hi
    for _ in range(24):  # up to 24 iterations → precision of ~1 token at large ctx
        mid = (lo + hi) // 2
        if mid == lo:
            break
        if _fits(mid):
            lo = mid
        else:
            hi = mid

    return lo


# ---------------------------------------------------------------------------
# Step 4: Analyse a single model
# ---------------------------------------------------------------------------


def _analyse_model(path: str, ctx_len: int, kv_dtype: KVDtype, total_vram: int) -> ModelPlan:
    """Perform full VRAM analysis for one model.

    Args:
        path: Absolute path on the remote host.
        ctx_len: Base context length for estimation.
        kv_dtype: KV cache dtype.
        total_vram: Total VRAM budget in GiB.

    Returns:
        Populated :class:`ModelPlan`.
    """
    name = Path(path).name
    plan = ModelPlan(path=path, name=name)

    # --- Format detection ---
    try:
        fmt = detect_format(path, remote=_REMOTE)
    except Exception as exc:
        plan.error = f"format detection failed: {exc}"
        return plan
    plan.fmt = fmt

    # --- File size ---
    size_bytes = _remote_dir_size_bytes(path)
    plan.file_size_gib = (size_bytes / (1024**3)) if size_bytes else 0.0
    plan.swap_seconds = plan.file_size_gib / _NVME_SPEED_GBS

    # --- GGUF branch ---
    if fmt == ModelFormat.GGUF:
        try:
            meta = parse_gguf_metadata(path, remote=_REMOTE)
        except Exception as exc:
            plan.error = f"GGUF parse failed: {exc}"
            return plan
        plan.gguf_meta = meta

        # Estimate at the primary context length
        try:
            base_est = estimate_vram(meta, ctx_len=ctx_len, kv_dtype=kv_dtype)
        except ValueError as exc:
            plan.error = f"VRAM estimate failed: {exc}"
            return plan
        plan.estimate = base_est

        # Multi-context estimates (ctx_len, ctx_len*8, ctx_len*32, capped at native)
        native_ctx = meta.context_length or (ctx_len * 32)
        ctx_targets = [ctx_len, ctx_len * 8, ctx_len * 32]
        for ctx in ctx_targets:
            capped = min(ctx, native_ctx)
            try:
                est = estimate_vram(meta, ctx_len=capped, kv_dtype=kv_dtype)
                plan.ctx_estimates.append((capped, est))
            except ValueError:
                pass

        # Fit checks
        plan.fits_single = base_est.fits_in(24.0)
        plan.fits_dual = base_est.fits_in(float(total_vram))

        # Context ceiling
        plan.max_context = _find_max_context(meta, kv_dtype, total_vram)

    else:
        # Non-GGUF branch: size-based estimate only
        weight_gib = plan.file_size_gib if plan.file_size_gib > 0 else 0.0
        non_est = NonGGUFEstimate(weight_gib=weight_gib)
        plan.non_gguf_estimate = non_est
        plan.fits_single = non_est.fits_in(24.0)
        plan.fits_dual = non_est.fits_in(float(total_vram))

    # --- Strategy ---
    plan.strategy = _determine_strategy(plan)
    return plan


def _determine_strategy(plan: ModelPlan) -> str:
    """Map fit booleans to a human-readable strategy label.

    Args:
        plan: Partially-populated :class:`ModelPlan`.

    Returns:
        Strategy string.
    """
    if plan.fits_single:
        return "single-GPU"
    if plan.fits_dual:
        return "tensor-parallel-2"
    return "requires quantization"


# ---------------------------------------------------------------------------
# Step 5: Colour helpers
# ---------------------------------------------------------------------------


def _vram_colour(total_gib: float, budget_gib: float) -> str:
    """Return a Rich colour name based on VRAM utilisation fraction.

    Args:
        total_gib: Estimated total GiB required.
        budget_gib: Available VRAM budget in GiB.

    Returns:
        ``"green"``, ``"yellow"``, or ``"red"``.
    """
    if budget_gib <= 0:
        return "red"
    ratio = total_gib / budget_gib
    if ratio < _GREEN_THRESHOLD:
        return "green"
    if ratio < _YELLOW_THRESHOLD:
        return "yellow"
    return "red"


def _strategy_markup(plan: ModelPlan) -> str:
    """Build Rich markup for the strategy cell.

    Args:
        plan: Analysed model plan.

    Returns:
        Rich markup string.
    """
    s = plan.strategy
    if s == "single-GPU":
        return "[green]single-GPU ok[/green]"
    if s == "tensor-parallel-2":
        return "[yellow]tensor-parallel[/yellow]"
    if s == "requires quantization":
        return "[red]requires quantization[/red]"
    return f"[dim]{s}[/dim]"


# ---------------------------------------------------------------------------
# Step 6: Rich rendering
# ---------------------------------------------------------------------------


def _build_header_panel(total_vram: int, gpus: int, ctx_len: int, kv_dtype: str, concurrent: int) -> Panel:
    """Render the top-level configuration header panel.

    Args:
        total_vram: Total VRAM budget in GiB.
        gpus: Number of GPUs.
        ctx_len: Base context length.
        kv_dtype: KV cache dtype string.
        concurrent: Number of concurrently loaded models.

    Returns:
        :class:`rich.panel.Panel` header.
    """
    content = (
        f"[dim]Context:[/dim] [bold]{ctx_len:,}[/bold] tokens  "
        f"[dim]KV dtype:[/dim] [bold]{kv_dtype}[/bold]  "
        f"[dim]Concurrent:[/dim] [bold]{concurrent}[/bold]"
    )
    return Panel(
        Text.from_markup(content),
        title=f"[bold blue]VRAM Budget Plan[/bold blue] [dim]— {gpus}× RTX 3090 ({total_vram} GiB)[/dim]",
        border_style="blue",
    )


def _build_model_table(plans: list[ModelPlan], total_vram: int) -> Table:
    """Build the per-model VRAM analysis table.

    Args:
        plans: List of analysed model plans.
        total_vram: Total VRAM budget in GiB for colour coding.

    Returns:
        Configured :class:`rich.table.Table`.
    """
    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    table.add_column("Model", style="bold", no_wrap=False, min_width=32)
    table.add_column("Size", justify="right", min_width=6)
    table.add_column("Weights", justify="right", min_width=9)
    table.add_column("KV Cache", justify="right", min_width=9)
    table.add_column("Total", justify="right", min_width=9)
    table.add_column("Strategy", min_width=20)

    for plan in plans:
        size_str = f"{plan.file_size_gib:.0f} G" if plan.file_size_gib else "?"

        if plan.error:
            table.add_row(
                plan.name,
                size_str,
                "[red]error[/red]",
                "[red]error[/red]",
                "[red]error[/red]",
                f"[red]{plan.error[:30]}[/red]",
            )
            continue

        if plan.estimate is not None:
            colour = _vram_colour(plan.estimate.total_gib, float(total_vram))
            weights_str = f"{plan.estimate.weight_gib:.1f} GiB"
            kv_str = f"{plan.estimate.kv_cache_gib:.1f} GiB"
            total_str = f"[{colour}]{plan.estimate.total_gib:.1f} GiB[/{colour}]"
        elif plan.non_gguf_estimate is not None:
            ne = plan.non_gguf_estimate
            colour = _vram_colour(ne.total_gib, float(total_vram))
            weights_str = f"{ne.weight_gib:.1f} GiB"
            kv_str = "[dim]N/A[/dim]"
            total_str = f"[{colour}]~{ne.total_gib:.0f} GiB[/{colour}]"
        else:
            weights_str = kv_str = total_str = "[dim]—[/dim]"

        table.add_row(
            plan.name,
            size_str,
            weights_str,
            kv_str,
            total_str,
            _strategy_markup(plan),
        )

    return table


def _build_context_ceiling_table(plans: list[ModelPlan]) -> Optional[Table]:
    """Build the context-ceiling table for GGUF models.

    Args:
        plans: List of analysed model plans.

    Returns:
        Table, or None if no GGUF models with valid ceilings exist.
    """
    gguf_with_ceiling = [p for p in plans if p.fmt == ModelFormat.GGUF and p.max_context is not None]
    if not gguf_with_ceiling:
        return None

    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    table.add_column("Model", style="bold", min_width=32)
    table.add_column("Max Context", min_width=45)

    for plan in gguf_with_ceiling:
        # Determine budget label from the plan context
        ctx = plan.max_context
        if ctx is None:
            continue
        if ctx >= 1_000_000:
            ctx_str = f"~{ctx // 1_000_000}M tokens"
        elif ctx >= 1_000:
            ctx_str = f"~{ctx // 1_000}k tokens"
        else:
            ctx_str = f"{ctx} tokens"
        table.add_row(plan.name, f"[cyan]{ctx_str}[/cyan]")

    return table


def _build_swap_lines(plans: list[ModelPlan]) -> list[str]:
    """Generate swap-time estimate lines.

    Args:
        plans: List of analysed model plans.

    Returns:
        Lines for display (excluding header line).
    """
    lines: list[str] = []
    for plan in plans:
        if plan.file_size_gib > 0:
            secs = plan.swap_seconds
            lines.append(
                f"  [bold]{plan.name}[/bold]  →  "
                f"[yellow]~{secs:.0f} seconds[/yellow]  "
                f"[dim]({plan.file_size_gib:.0f} GiB)[/dim]"
            )
    return lines


def _build_concurrent_analysis(
    plans: list[ModelPlan], concurrent: int, total_vram: int
) -> Optional[Text]:
    """Build concurrent-loading analysis text.

    Args:
        plans: List of analysed model plans.
        concurrent: Number of models to load simultaneously.
        total_vram: Total VRAM budget in GiB.

    Returns:
        Rich :class:`Text` object, or None if concurrent <= 1.
    """
    if concurrent <= 1:
        return None

    valid = [p for p in plans if not p.error and (p.estimate or p.non_gguf_estimate)]
    subset = valid[:concurrent]
    if not subset:
        return None

    total_gib = sum(
        p.estimate.total_gib if p.estimate else (p.non_gguf_estimate.total_gib if p.non_gguf_estimate else 0.0)
        for p in subset
    )

    parts = " + ".join(
        (
            f"{p.name} ({p.estimate.total_gib:.1f} GiB)"
            if p.estimate
            else f"{p.name} (~{p.non_gguf_estimate.total_gib:.0f} GiB)"  # type: ignore[union-attr]
        )
        for p in subset
    )

    fits = total_gib <= float(total_vram)
    colour = "green" if fits else "red"
    result_str = "fits" if fits else f"exceeds {total_vram} GiB"
    recommendation = "" if fits else "\n  [dim]Recommendation: use llama-swap sequential loading[/dim]"

    txt = Text.from_markup(
        f"  {parts} = [{colour}]{total_gib:.1f} GiB[/{colour}]  "
        f"[{colour}]{'✓' if fits else '✗'} {result_str}[/{colour}]"
        + recommendation
    )
    return txt


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------


def _plans_to_json(
    plans: list[ModelPlan],
    total_vram: int,
    gpus: int,
    ctx_len: int,
    kv_dtype: str,
    concurrent: int,
) -> dict[str, object]:
    """Serialise planning results to a JSON-serialisable dictionary.

    Args:
        plans: List of analysed model plans.
        total_vram: Total VRAM budget in GiB.
        gpus: Number of GPUs.
        ctx_len: Base context length.
        kv_dtype: KV cache dtype string.
        concurrent: Concurrent model count.

    Returns:
        Dictionary with keys ``hardware``, ``models``, ``context_ceilings``,
        ``swap_costs``, and ``concurrent_analysis``.
    """
    hardware: dict[str, object] = {
        "total_vram_gib": total_vram,
        "gpus": gpus,
        "per_gpu_gib": total_vram // gpus,
        "nvme_speed_gbs": _NVME_SPEED_GBS,
    }

    models_out: list[dict[str, object]] = []
    for plan in plans:
        entry: dict[str, object] = {
            "path": plan.path,
            "name": plan.name,
            "format": plan.fmt.value,
            "file_size_gib": round(plan.file_size_gib, 2),
            "fits_single_gpu_24gib": plan.fits_single,
            "fits_dual_gpu": plan.fits_dual,
            "strategy": plan.strategy,
            "error": plan.error or None,
        }
        if plan.estimate:
            entry["vram"] = {
                "weight_gib": round(plan.estimate.weight_gib, 2),
                "kv_cache_gib": round(plan.estimate.kv_cache_gib, 2),
                "overhead_gib": round(plan.estimate.overhead_gib, 2),
                "total_gib": round(plan.estimate.total_gib, 2),
                "ctx_len": plan.estimate.ctx_len,
                "kv_dtype": plan.estimate.kv_dtype,
            }
            if plan.ctx_estimates:
                entry["ctx_estimates"] = [
                    {
                        "ctx_len": c,
                        "total_gib": round(e.total_gib, 2),
                        "kv_cache_gib": round(e.kv_cache_gib, 2),
                        "fits": e.fits_in(float(total_vram)),
                    }
                    for c, e in plan.ctx_estimates
                ]
        elif plan.non_gguf_estimate:
            ne = plan.non_gguf_estimate
            entry["vram"] = {
                "weight_gib": round(ne.weight_gib, 2),
                "kv_cache_gib": None,
                "total_gib": round(ne.total_gib, 2),
                "note": ne.kv_cache_note,
            }
        models_out.append(entry)

    context_ceilings = [
        {"name": p.name, "max_context_tokens": p.max_context}
        for p in plans
        if p.fmt == ModelFormat.GGUF and p.max_context is not None
    ]

    swap_costs = [
        {
            "name": p.name,
            "file_size_gib": round(p.file_size_gib, 2),
            "swap_seconds": round(p.swap_seconds, 1),
        }
        for p in plans
        if p.file_size_gib > 0
    ]

    valid = [p for p in plans if not p.error and (p.estimate or p.non_gguf_estimate)]
    subset = valid[:concurrent]
    total_concurrent_gib = sum(
        p.estimate.total_gib if p.estimate else (p.non_gguf_estimate.total_gib if p.non_gguf_estimate else 0.0)
        for p in subset
    )
    concurrent_analysis: dict[str, object] = {
        "requested": concurrent,
        "models_considered": [p.name for p in subset],
        "total_gib": round(total_concurrent_gib, 2),
        "fits": total_concurrent_gib <= float(total_vram),
    }

    return {
        "hardware": hardware,
        "models": models_out,
        "context_ceilings": context_ceilings,
        "swap_costs": swap_costs,
        "concurrent_analysis": concurrent_analysis,
    }


# ---------------------------------------------------------------------------
# Typer command
# ---------------------------------------------------------------------------


def plan(
    models: Annotated[
        Optional[str],
        typer.Option(
            "--models",
            "-m",
            help=(
                "Comma-separated model names/paths to plan for. "
                "If omitted, reads from llama-swap config."
            ),
        ),
    ] = None,
    total_vram: Annotated[
        int,
        typer.Option(
            "--total-vram",
            help="Total available VRAM in GiB (default: 48 for 2x RTX 3090).",
        ),
    ] = 48,
    gpus: Annotated[
        int,
        typer.Option("--gpus", "-g", help="Number of GPUs to plan across."),
    ] = 2,
    ctx_len: Annotated[
        int,
        typer.Option("--ctx-len", "-c", help="Target context length per model."),
    ] = 4096,
    kv_dtype: Annotated[
        str,
        typer.Option(
            "--kv-dtype",
            help="KV cache dtype for estimation: 'fp16', 'fp8', 'int8', 'int4'.",
        ),
    ] = "fp16",
    concurrent: Annotated[
        int,
        typer.Option(
            "--concurrent",
            help="Number of models to keep loaded concurrently.",
        ),
    ] = 1,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output plan as JSON."),
    ] = False,
) -> None:
    """Plan VRAM budget for running models across available GPUs.

    Given a set of models (or the active llama-swap config), estimates VRAM
    requirements per model and proposes an optimal loading strategy that fits
    within the 48 GiB budget across 2x RTX 3090 GPUs. Highlights models that
    require tensor-parallelism or quantization to fit.
    """
    # --- Validate kv_dtype ---
    valid_dtypes = {"fp16", "fp8", "int8", "int4"}
    if kv_dtype not in valid_dtypes:
        console.print(
            f"[red]Invalid --kv-dtype '{kv_dtype}'. "
            f"Must be one of: {', '.join(sorted(valid_dtypes))}[/red]"
        )
        raise typer.Exit(code=1)

    typed_kv_dtype: KVDtype = kv_dtype  # type: ignore[assignment]

    # --- Step 1: Resolve model paths ---
    with console.status("[dim]Resolving model list...[/dim]"):
        if models:
            paths = _resolve_model_paths_from_arg(models)
        else:
            paths = _resolve_model_paths_from_llama_swap()

    if not paths:
        console.print("[red]No models found. Use --models to specify paths explicitly.[/red]")
        raise typer.Exit(code=1)

    # --- Step 2: Analyse each model ---
    plans: list[ModelPlan] = []
    for path in paths:
        model_name = Path(path).name
        with console.status(f"[dim]Analysing {model_name}...[/dim]"):
            mp = _analyse_model(path, ctx_len, typed_kv_dtype, total_vram)
        plans.append(mp)

    # --- Step 3: JSON output ---
    if json_output:
        out = _plans_to_json(plans, total_vram, gpus, ctx_len, kv_dtype, concurrent)
        print(_json.dumps(out, indent=2, default=str))
        return

    # --- Step 4: Rich output ---
    console.print()

    # Header panel
    console.print(_build_header_panel(total_vram, gpus, ctx_len, kv_dtype, concurrent))
    console.print()

    # Section 1: per-model analysis
    model_table = _build_model_table(plans, total_vram)
    console.print(
        Panel(
            model_table,
            title="[bold cyan]Per-Model VRAM Analysis[/bold cyan]",
            border_style="cyan",
        )
    )
    console.print()

    # Section 2: context ceilings
    ctx_table = _build_context_ceiling_table(plans)
    if ctx_table is not None:
        console.print(
            Panel(
                ctx_table,
                title=f"[bold cyan]Max Context ({total_vram} GiB budget, {kv_dtype} KV)[/bold cyan]",
                border_style="cyan",
            )
        )
        console.print()

    # Section 3: swap cost (only if >1 model)
    if len(plans) > 1:
        swap_lines = _build_swap_lines(plans)
        if swap_lines:
            swap_content = Text.from_markup(
                "\n".join(swap_lines)
            )
            console.print(
                Panel(
                    swap_content,
                    title="[bold cyan]Swap Time Estimates[/bold cyan] [dim](@ ~2 GB/s NVMe)[/dim]",
                    border_style="cyan",
                )
            )
            console.print()

    # Section 4: concurrent loading
    if concurrent > 1:
        concurrent_text = _build_concurrent_analysis(plans, concurrent, total_vram)
        if concurrent_text is not None:
            console.print(
                Panel(
                    Group(
                        Text.from_markup(
                            f"  [dim]Loading {concurrent} models concurrently:[/dim]"
                        ),
                        concurrent_text,
                    ),
                    title="[bold cyan]Concurrent Loading Analysis[/bold cyan]",
                    border_style="cyan",
                )
            )
            console.print()
