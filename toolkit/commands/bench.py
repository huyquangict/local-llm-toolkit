"""Bench command: benchmark models across inference engines."""

import dataclasses
import json
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Optional

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from toolkit.engines.llamacpp import LlamaCppEngine
from toolkit.engines.sglang import SGLangEngine
from toolkit.engines.turboquant import TurboquantEngine
from toolkit.engines.vllm import VLLMEngine, VLLMVariant
from toolkit.model.detector import ModelFormat, detect_format

console = Console()

_SSH_HOST = "local-llm-01"
_MODELS_DIR = "/home/huydq/models"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RunMetrics:
    """Metrics captured from a single benchmark run.

    Attributes:
        ttft_ms: Time-to-first-token in milliseconds.
        decode_tps: Decode phase tokens per second (after first token).
        total_tps: Total tokens per second over the full generation.
        output_tokens: Number of output tokens generated.
    """

    ttft_ms: float
    decode_tps: float
    total_tps: float
    output_tokens: int


@dataclass
class CtxResult:
    """Aggregated results for a single context length sweep.

    Attributes:
        ctx_len: Context length used for this sweep.
        runs: Raw metrics from each individual run.
        ttft_p50_ms: Median TTFT in milliseconds.
        ttft_p95_ms: 95th-percentile TTFT in milliseconds.
        decode_tps_p50: Median decode tokens per second.
        decode_tps_p95: 95th-percentile decode tokens per second.
    """

    ctx_len: int
    runs: list[RunMetrics]
    ttft_p50_ms: float
    ttft_p95_ms: float
    decode_tps_p50: float
    decode_tps_p95: float


@dataclass
class BenchResult:
    """Full benchmark result for one engine over all context lengths.

    Attributes:
        engine: Engine name string.
        model_path: Absolute path to the model on the remote host.
        model_format: Detected model format string.
        ctx_results: Per-context-length results.
        timestamp: ISO-8601 timestamp when the benchmark ran.
        error: Error message if the engine failed to start, None otherwise.
    """

    engine: str
    model_path: str
    model_format: str
    ctx_results: list[CtxResult]
    timestamp: str
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_prompt(n_tokens: int) -> str:
    """Generate a synthetic prompt of approximately n_tokens tokens.

    Args:
        n_tokens: Desired approximate token count (4 chars per token heuristic).

    Returns:
        A string of repeated technical content approximating the token count.
    """
    words = "Write a detailed technical explanation of artificial intelligence and machine learning systems."
    return (words * (n_tokens // 15 + 1))[: n_tokens * 4]


def _resolve_model_path(model: str) -> str:
    """Resolve a model name or path to an absolute remote path.

    If model contains a '/', treat it as an explicit path and return as-is.
    Otherwise, search for the model under /home/huydq/models on the remote.

    Args:
        model: Model name (e.g. 'Qwen3-27B') or full remote path.

    Returns:
        Absolute path to the model on the remote host.

    Raises:
        typer.Exit: If the model cannot be resolved.
    """
    if "/" in model:
        return model

    console.print(f"[dim]Searching for model '{model}' on {_SSH_HOST}...[/dim]")

    # Search for .gguf files matching the name
    find_cmd = (
        f"find {_MODELS_DIR} -maxdepth 2 \\( -name '*.gguf' -o -maxdepth 1 -type d \\) "
        f"2>/dev/null"
    )
    try:
        result = subprocess.run(
            ["ssh", _SSH_HOST, find_cmd],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        console.print(f"[red]SSH failed while resolving model: {exc}[/red]")
        raise typer.Exit(code=1)

    candidates = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    model_lower = model.lower()

    # Match against model name (basename, case-insensitive)
    matches = [p for p in candidates if model_lower in os.path.basename(p).lower()]

    if not matches:
        console.print(
            Panel(
                f"[red]No model found matching '[bold]{model}[/bold]' on {_SSH_HOST}.[/red]\n\n"
                f"[dim]Searched:[/dim] {_MODELS_DIR}\n"
                "[dim]Provide the full path (e.g. /home/huydq/models/Qwen3-27B-Q8.gguf)[/dim]",
                title="[bold red]Model Not Found[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    if len(matches) > 1:
        listed = "\n".join(f"  • {m}" for m in matches[:10])
        console.print(
            Panel(
                f"[yellow]Multiple models matched '[bold]{model}[/bold]'. Using first match.[/yellow]\n\n"
                f"{listed}",
                title="[bold yellow]Ambiguous Model[/bold yellow]",
                border_style="yellow",
            )
        )

    return matches[0]


def _get_compatible_engines(
    fmt: ModelFormat,
    requested: Optional[list[str]] = None,
) -> list[LlamaCppEngine | TurboquantEngine | VLLMEngine | SGLangEngine]:
    """Return the list of engine instances compatible with the given model format.

    Selection priority:
    - GGUF: TurboquantEngine first (superset), then LlamaCppEngine.
    - AWQ_COMPRESSED_TENSORS: VLLMEngine(NIGHTLY) only — nightly has better AWQ support.
    - FP8 / BF16_SAFETENSORS: VLLMEngine(NIGHTLY), then SGLangEngine.

    Args:
        fmt: Detected model format.
        requested: Optional list of engine names to filter to (e.g. ['turboquant', 'vllm']).

    Returns:
        Ordered list of compatible engine instances.
    """
    if fmt == ModelFormat.GGUF:
        engines: list[LlamaCppEngine | TurboquantEngine | VLLMEngine | SGLangEngine] = [
            TurboquantEngine(),
            LlamaCppEngine(),
        ]
    elif fmt == ModelFormat.AWQ_COMPRESSED_TENSORS:
        engines = [VLLMEngine(VLLMVariant.NIGHTLY)]
    elif fmt in (ModelFormat.FP8, ModelFormat.BF16_SAFETENSORS):
        engines = [VLLMEngine(VLLMVariant.NIGHTLY), SGLangEngine()]
    else:
        engines = []

    if not requested:
        return engines

    # Normalize requested names for matching
    requested_lower = {r.lower().replace("-", "").replace("_", "") for r in requested}

    def _matches(engine: LlamaCppEngine | TurboquantEngine | VLLMEngine | SGLangEngine) -> bool:
        normalized = engine.name.lower().replace("-", "").replace("_", "").replace(" ", "")
        return any(r in normalized for r in requested_lower)

    return [e for e in engines if _matches(e)]


def _run_single(
    host: str,
    port: int,
    model_name: str,
    prompt: str,
    max_tokens: int,
) -> RunMetrics:
    """Send one streaming chat completion request and return timing metrics.

    Args:
        host: Remote host alias or IP.
        port: Port the inference server is listening on.
        model_name: Model identifier to send in the request body.
        prompt: User message content.
        max_tokens: Maximum number of output tokens to generate.

    Returns:
        RunMetrics with TTFT, decode TPS, total TPS, and output token count.
    """
    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0,
    }

    t_start = time.monotonic()
    t_first_token: Optional[float] = None
    n_tokens = 0

    with httpx.stream("POST", url, json=payload, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            content = delta.get("content", "")
            if content:
                if t_first_token is None:
                    t_first_token = time.monotonic()
                # Rough token count: split on whitespace as a proxy
                n_tokens += max(1, len(content.split()))

    t_end = time.monotonic()

    if t_first_token is None:
        t_first_token = t_end

    ttft_ms = (t_first_token - t_start) * 1000.0
    decode_elapsed = t_end - t_first_token
    decode_tps = n_tokens / decode_elapsed if decode_elapsed > 0 else 0.0
    total_elapsed = t_end - t_start
    total_tps = n_tokens / total_elapsed if total_elapsed > 0 else 0.0

    return RunMetrics(
        ttft_ms=ttft_ms,
        decode_tps=decode_tps,
        total_tps=total_tps,
        output_tokens=n_tokens,
    )


def _compute_ctx_result(ctx_len: int, run_metrics: list[RunMetrics]) -> CtxResult:
    """Aggregate a list of run metrics into percentile statistics.

    Args:
        ctx_len: Context length these runs were run at.
        run_metrics: List of individual run measurements.

    Returns:
        CtxResult with p50/p95 statistics computed.
    """
    ttfts = [r.ttft_ms for r in run_metrics]
    tps_values = [r.decode_tps for r in run_metrics]

    def _p50(vals: list[float]) -> float:
        return statistics.median(vals)

    def _p95(vals: list[float]) -> float:
        if len(vals) < 2:
            return vals[0] if vals else 0.0
        # statistics.quantiles requires n >= 2 data points and returns (n-1) cut points
        # For p95 we need at least 20 data points for exact calculation; interpolate otherwise
        if len(vals) >= 20:
            return statistics.quantiles(vals, n=100)[94]
        sorted_vals = sorted(vals)
        idx = int(len(sorted_vals) * 0.95)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]

    return CtxResult(
        ctx_len=ctx_len,
        runs=run_metrics,
        ttft_p50_ms=_p50(ttfts),
        ttft_p95_ms=_p95(ttfts),
        decode_tps_p50=_p50(tps_values),
        decode_tps_p95=_p95(tps_values),
    )


def _bench_engine(
    engine: LlamaCppEngine | TurboquantEngine | VLLMEngine | SGLangEngine,
    model_path: str,
    model_format: ModelFormat,
    ctx_lens: list[int],
    prompt: str,
    output_tokens: int,
    runs: int,
    warmup: int,
) -> BenchResult:
    """Run the full benchmark for one engine across all context lengths.

    Args:
        engine: Engine instance to benchmark.
        model_path: Absolute remote path to the model.
        model_format: Detected format of the model.
        ctx_lens: List of context lengths to sweep.
        prompt: Prompt text to use for each request.
        output_tokens: Maximum tokens per request.
        runs: Number of timed runs per context length.
        warmup: Number of warmup requests (not recorded).

    Returns:
        BenchResult with all CtxResult entries populated, or error set.
    """
    timestamp = datetime.now(tz=timezone.utc).isoformat()
    model_name = os.path.basename(model_path)
    max_ctx = max(ctx_lens)
    port = engine.default_port

    console.print(f"\n[bold]Starting {engine.name}...[/bold]")

    started = engine.start(model_path, ctx_len=max_ctx, port=port)
    if not started:
        console.print(f"[red]Failed to start {engine.name}. Skipping.[/red]")
        return BenchResult(
            engine=engine.name,
            model_path=model_path,
            model_format=model_format.value,
            ctx_results=[],
            timestamp=timestamp,
            error=f"Engine failed to start within timeout",
        )

    console.print(f"[green]{engine.name} started on port {port}.[/green]")

    ctx_results: list[CtxResult] = []

    try:
        # Warmup requests (not recorded)
        if warmup > 0:
            console.print(f"[dim]Running {warmup} warmup request(s)...[/dim]")
            for _ in range(warmup):
                try:
                    _run_single(
                        host=_SSH_HOST,
                        port=port,
                        model_name=model_name,
                        prompt=prompt,
                        max_tokens=output_tokens,
                    )
                except Exception:
                    pass

        # Timed benchmark runs per context length
        for ctx_len in ctx_lens:
            console.print(f"[dim]  Benchmarking ctx_len={ctx_len:,} ({runs} runs)...[/dim]")
            run_metrics: list[RunMetrics] = []

            for run_idx in range(runs):
                try:
                    metrics = _run_single(
                        host=_SSH_HOST,
                        port=port,
                        model_name=model_name,
                        prompt=prompt,
                        max_tokens=output_tokens,
                    )
                    run_metrics.append(metrics)
                    console.print(
                        f"[dim]    run {run_idx + 1}/{runs}: "
                        f"TTFT={metrics.ttft_ms:.0f}ms, "
                        f"decode={metrics.decode_tps:.1f} tok/s[/dim]"
                    )
                except Exception as exc:
                    console.print(f"[yellow]    run {run_idx + 1} failed: {exc}[/yellow]")

            if run_metrics:
                ctx_results.append(_compute_ctx_result(ctx_len, run_metrics))

    finally:
        engine.stop()
        console.print(f"[dim]{engine.name} stopped.[/dim]")

    return BenchResult(
        engine=engine.name,
        model_path=model_path,
        model_format=model_format.value,
        ctx_results=ctx_results,
        timestamp=timestamp,
    )


# ---------------------------------------------------------------------------
# Rich display
# ---------------------------------------------------------------------------


def _display_engine_table(result: BenchResult) -> None:
    """Render a Rich table for a single engine's benchmark results.

    Args:
        result: BenchResult to display.
    """
    model_name = os.path.basename(result.model_path)
    title = f"Benchmark: {result.engine} — {model_name}"

    if result.error:
        console.print(
            Panel(
                f"[red]{result.error}[/red]",
                title=f"[bold red]{title}[/bold red]",
                border_style="red",
            )
        )
        return

    if not result.ctx_results:
        console.print(
            Panel(
                "[yellow]No results collected.[/yellow]",
                title=f"[bold yellow]{title}[/bold yellow]",
                border_style="yellow",
            )
        )
        return

    table = Table(
        "Context",
        "TTFT p50",
        "TTFT p95",
        "Decode TPS p50",
        "Decode TPS p95",
        title=title,
        border_style="blue",
        show_lines=False,
        title_style="bold",
    )

    for cr in result.ctx_results:
        table.add_row(
            f"{cr.ctx_len:,}",
            f"{cr.ttft_p50_ms:.0f} ms",
            f"{cr.ttft_p95_ms:.0f} ms",
            f"{cr.decode_tps_p50:.1f} tok/s",
            f"{cr.decode_tps_p95:.1f} tok/s",
        )

    console.print(table)


def _display_comparison_table(results: list[BenchResult]) -> None:
    """Render a multi-engine comparison summary table.

    Shows the first (and typically only) context length's p50 metrics
    side-by-side for each engine.

    Args:
        results: List of BenchResult objects, one per engine.
    """
    if len(results) <= 1:
        return

    # Gather all ctx_lens across results
    all_ctx_lens: set[int] = set()
    for r in results:
        for cr in r.ctx_results:
            all_ctx_lens.add(cr.ctx_len)

    for ctx_len in sorted(all_ctx_lens):
        table = Table(
            "Engine",
            "TTFT p50",
            "TTFT p95",
            "Decode TPS p50",
            "Decode TPS p95",
            title=f"Comparison @ ctx={ctx_len:,}",
            border_style="bright_blue",
            title_style="bold",
        )
        for result in results:
            cr_match = next(
                (cr for cr in result.ctx_results if cr.ctx_len == ctx_len), None
            )
            if cr_match:
                table.add_row(
                    result.engine,
                    f"{cr_match.ttft_p50_ms:.0f} ms",
                    f"{cr_match.ttft_p95_ms:.0f} ms",
                    f"{cr_match.decode_tps_p50:.1f} tok/s",
                    f"{cr_match.decode_tps_p95:.1f} tok/s",
                )
            else:
                table.add_row(result.engine, "--", "--", "--", "--")
        console.print(table)


def _display_compare_files(path_a: str, path_b: str) -> None:
    """Load two saved JSON result files and render a diff table.

    Args:
        path_a: Path to the baseline JSON result file.
        path_b: Path to the comparison JSON result file.
    """

    def _load(path: str) -> list[BenchResult]:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        results = []
        for item in raw if isinstance(raw, list) else [raw]:
            ctx_results = []
            for cr in item.get("ctx_results", []):
                runs = [
                    RunMetrics(**rm) for rm in cr.get("runs", [])
                ]
                ctx_results.append(
                    CtxResult(
                        ctx_len=cr["ctx_len"],
                        runs=runs,
                        ttft_p50_ms=cr["ttft_p50_ms"],
                        ttft_p95_ms=cr["ttft_p95_ms"],
                        decode_tps_p50=cr["decode_tps_p50"],
                        decode_tps_p95=cr["decode_tps_p95"],
                    )
                )
            results.append(
                BenchResult(
                    engine=item["engine"],
                    model_path=item["model_path"],
                    model_format=item["model_format"],
                    ctx_results=ctx_results,
                    timestamp=item["timestamp"],
                    error=item.get("error"),
                )
            )
        return results

    try:
        results_a = _load(path_a)
        results_b = _load(path_b)
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        console.print(f"[red]Failed to load comparison files: {exc}[/red]")
        raise typer.Exit(code=1)

    def _delta(old: float, new: float) -> Text:
        if old == 0:
            return Text("N/A", style="dim")
        pct = (new - old) / old * 100
        if pct >= 0:
            return Text(f"+{pct:.1f}%", style="green")
        return Text(f"{pct:.1f}%", style="red")

    # Build comparison keyed by (engine, ctx_len)
    index_a: dict[tuple[str, int], CtxResult] = {}
    for r in results_a:
        for cr in r.ctx_results:
            index_a[(r.engine, cr.ctx_len)] = cr

    for r_b in results_b:
        for cr_b in r_b.ctx_results:
            key = (r_b.engine, cr_b.ctx_len)
            cr_a = index_a.get(key)
            label = f"{r_b.engine} @ ctx={cr_b.ctx_len:,}"

            table = Table(
                "Metric",
                f"A ({os.path.basename(path_a)})",
                f"B ({os.path.basename(path_b)})",
                "Delta",
                title=label,
                border_style="cyan",
                title_style="bold",
            )

            if cr_a is None:
                table.add_row("(no baseline)", "--", "--", "--")
            else:
                table.add_row(
                    "TTFT p50 (ms)",
                    f"{cr_a.ttft_p50_ms:.0f}",
                    f"{cr_b.ttft_p50_ms:.0f}",
                    _delta(cr_a.ttft_p50_ms, cr_b.ttft_p50_ms),
                )
                table.add_row(
                    "TTFT p95 (ms)",
                    f"{cr_a.ttft_p95_ms:.0f}",
                    f"{cr_b.ttft_p95_ms:.0f}",
                    _delta(cr_a.ttft_p95_ms, cr_b.ttft_p95_ms),
                )
                table.add_row(
                    "Decode TPS p50",
                    f"{cr_a.decode_tps_p50:.1f}",
                    f"{cr_b.decode_tps_p50:.1f}",
                    _delta(cr_a.decode_tps_p50, cr_b.decode_tps_p50),
                )
                table.add_row(
                    "Decode TPS p95",
                    f"{cr_a.decode_tps_p95:.1f}",
                    f"{cr_b.decode_tps_p95:.1f}",
                    _delta(cr_a.decode_tps_p95, cr_b.decode_tps_p95),
                )

            console.print(table)


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------


def _results_to_dict(results: list[BenchResult]) -> list[dict]:  # type: ignore[type-arg]
    """Convert BenchResult list to JSON-serialisable dicts.

    Args:
        results: List of BenchResult objects.

    Returns:
        List of nested plain dicts.
    """
    return [dataclasses.asdict(r) for r in results]


# ---------------------------------------------------------------------------
# Typer command
# ---------------------------------------------------------------------------


def bench(
    model: Annotated[
        str,
        typer.Argument(help="Model name (matches remote basename) or full remote path."),
    ],
    engines: Annotated[
        Optional[str],
        typer.Option(
            "--engines",
            "-e",
            help="Comma-separated list of engines to test (default: all compatible). "
            "Choices: llamacpp, turboquant, vllm, sglang.",
        ),
    ] = None,
    prompt: Annotated[
        Optional[str],
        typer.Option("--prompt", "-p", help="Prompt text to use for benchmarking."),
    ] = None,
    prompt_tokens: Annotated[
        int,
        typer.Option(
            "--prompt-tokens", help="Synthetic prompt token count (when --prompt not given)."
        ),
    ] = 512,
    output_tokens: Annotated[
        int,
        typer.Option("--output-tokens", "-n", help="Maximum output tokens per request."),
    ] = 256,
    runs: Annotated[
        int,
        typer.Option("--runs", "-r", help="Number of timed runs per context length."),
    ] = 3,
    warmup: Annotated[
        int,
        typer.Option("--warmup", help="Number of warmup requests before measuring."),
    ] = 1,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print results as JSON to stdout instead of rich tables."),
    ] = False,
    ctx_lens: Annotated[
        str,
        typer.Option("--ctx", help="Comma-separated context lengths to sweep, e.g. '4096,32768'."),
    ] = "4096",
    compare: Annotated[
        Optional[str],
        typer.Option(
            "--compare",
            help="Compare two saved JSON result files: 'a.json,b.json'.",
        ),
    ] = None,
    output_file: Annotated[
        Optional[str],
        typer.Option("--output", "-o", help="Save results to this JSON file."),
    ] = None,
) -> None:
    """Benchmark a model across one or more inference engines.

    Measures time-to-first-token (TTFT) and decode tokens-per-second for each
    engine and context length combination. Results are displayed in Rich tables
    or emitted as JSON when --json is given.

    Examples::

        toolkit bench Qwen3-27B-Q8.gguf
        toolkit bench /home/huydq/models/Qwen3.gguf --engines turboquant --runs 5
        toolkit bench mymodel --ctx 4096,32768 --output results.json
        toolkit bench mymodel --compare before.json,after.json
    """
    # --compare mode: load and diff two files, then exit
    if compare:
        parts = compare.split(",", 1)
        if len(parts) != 2:
            console.print("[red]--compare requires exactly two comma-separated file paths.[/red]")
            raise typer.Exit(code=1)
        _display_compare_files(parts[0].strip(), parts[1].strip())
        return

    # Parse ctx_lens
    try:
        ctx_lens_list = [int(c.strip()) for c in ctx_lens.split(",") if c.strip()]
    except ValueError:
        console.print(f"[red]Invalid --ctx value: '{ctx_lens}'. Expected comma-separated ints.[/red]")
        raise typer.Exit(code=1)

    if not ctx_lens_list:
        ctx_lens_list = [4096]

    # Parse engines filter
    requested_engines: Optional[list[str]] = None
    if engines and engines.lower() != "all":
        requested_engines = [e.strip() for e in engines.split(",") if e.strip()]

    # Step 1: Resolve model path
    model_path = _resolve_model_path(model)
    console.print(f"[dim]Model path: {model_path}[/dim]")

    # Step 2: Detect format
    console.print(f"[dim]Detecting model format on {_SSH_HOST}...[/dim]")
    try:
        fmt = detect_format(model_path, remote=_SSH_HOST)
    except RuntimeError as exc:
        console.print(f"[red]Format detection failed: {exc}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[dim]Format: {fmt.value}[/dim]")

    # Step 3: Select compatible engines
    engine_instances = _get_compatible_engines(fmt, requested=requested_engines)

    if not engine_instances:
        console.print(
            Panel(
                f"[yellow]No compatible engines found for model format '[bold]{fmt.value}[/bold]'.[/yellow]\n\n"
                "[dim]Supported formats per engine:[/dim]\n"
                "  turboquant / llamacpp  →  GGUF\n"
                "  vLLM (nightly)         →  AWQ, FP8, BF16\n"
                "  SGLang                 →  FP8, BF16",
                title="[bold yellow]No Compatible Engines[/bold yellow]",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=1)

    engine_names = ", ".join(e.name for e in engine_instances)
    console.print(f"[dim]Engines to benchmark: {engine_names}[/dim]")

    # Build prompt
    actual_prompt = prompt if prompt else _make_prompt(prompt_tokens)

    # Step 3: Run benchmark per engine
    all_results: list[BenchResult] = []

    for engine in engine_instances:
        result = _bench_engine(
            engine=engine,
            model_path=model_path,
            model_format=fmt,
            ctx_lens=ctx_lens_list,
            prompt=actual_prompt,
            output_tokens=output_tokens,
            runs=runs,
            warmup=warmup,
        )
        all_results.append(result)

    # Step 4: Display results
    if json_output:
        typer.echo(json.dumps(_results_to_dict(all_results), indent=2))
    else:
        for result in all_results:
            _display_engine_table(result)
        if len(all_results) > 1:
            _display_comparison_table(all_results)

    # Save to file if requested
    if output_file:
        try:
            with open(output_file, "w", encoding="utf-8") as fh:
                json.dump(_results_to_dict(all_results), fh, indent=2)
            console.print(f"\n[green]Results saved to {output_file}[/green]")
        except OSError as exc:
            console.print(f"[red]Failed to write output file: {exc}[/red]")
