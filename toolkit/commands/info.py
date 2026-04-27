"""Info command: inspect model metadata and VRAM estimates."""

import json as _json
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from toolkit.model.detector import ModelFormat, detect_format
from toolkit.model.gguf_meta import GGUFMetadata, parse_gguf_metadata
from toolkit.model.vram import KVDtype, VRAMEstimate, estimate_vram

console = Console()

# Total VRAM available on the remote host (2× RTX 3090)
_TOTAL_VRAM_GIB: float = 48.0

# Context lengths shown in the VRAM estimate table
_CTX_LENS: list[int] = [4_096, 32_768, 131_072]

# Engine compatibility matrix: ModelFormat → {engine: supported}
_ENGINE_COMPAT: dict[ModelFormat, dict[str, bool]] = {
    ModelFormat.GGUF: {
        "llama.cpp": True,
        "llama-cpp-turboquant": True,
        "vLLM": False,
        "SGLang": False,
    },
    ModelFormat.AWQ_COMPRESSED_TENSORS: {
        "llama.cpp": False,
        "llama-cpp-turboquant": False,
        "vLLM": True,
        "SGLang": False,
    },
    ModelFormat.FP8: {
        "llama.cpp": False,
        "llama-cpp-turboquant": False,
        "vLLM": True,
        "SGLang": True,
    },
    ModelFormat.BF16_SAFETENSORS: {
        "llama.cpp": False,
        "llama-cpp-turboquant": False,
        "vLLM": True,
        "SGLang": True,
    },
    ModelFormat.UNKNOWN: {
        "llama.cpp": False,
        "llama-cpp-turboquant": False,
        "vLLM": False,
        "SGLang": False,
    },
}

_ENGINE_NOTES: dict[ModelFormat, dict[str, str]] = {
    ModelFormat.GGUF: {
        "llama.cpp": "GGUF native",
        "llama-cpp-turboquant": "GGUF + turbo3 KV",
        "vLLM": "GGUF not supported",
        "SGLang": "GGUF not supported",
    },
    ModelFormat.AWQ_COMPRESSED_TENSORS: {
        "llama.cpp": "AWQ compressed-tensors not supported",
        "llama-cpp-turboquant": "AWQ compressed-tensors not supported",
        "vLLM": "compressed-tensors AWQ (TP=2)",
        "SGLang": "incompatible with compressed-tensors AWQ",
    },
    ModelFormat.FP8: {
        "llama.cpp": "FP8 safetensors not supported",
        "llama-cpp-turboquant": "FP8 safetensors not supported",
        "vLLM": "FP8 native",
        "SGLang": "FP8 native",
    },
    ModelFormat.BF16_SAFETENSORS: {
        "llama.cpp": "BF16 safetensors not supported",
        "llama-cpp-turboquant": "BF16 safetensors not supported",
        "vLLM": "HuggingFace BF16",
        "SGLang": "HuggingFace BF16",
    },
    ModelFormat.UNKNOWN: {
        "llama.cpp": "unknown format",
        "llama-cpp-turboquant": "unknown format",
        "vLLM": "unknown format",
        "SGLang": "unknown format",
    },
}


def _gib(value: int) -> str:
    """Format bytes as a GiB string with one decimal place."""
    return f"{value / (1024 ** 3):.1f} GiB"


def _fmt_params(count: Optional[int]) -> str:
    """Format a parameter count as a human-readable string (e.g. ``27.4 B``)."""
    if count is None:
        return "—"
    b = count / 1e9
    if b >= 1:
        return f"{b:.1f} B"
    m = count / 1e6
    return f"{m:.0f} M"


def _build_metadata_panel(meta: GGUFMetadata, fmt: ModelFormat) -> Panel:
    """Render the Model Metadata panel.

    Args:
        meta: Parsed GGUF metadata.
        fmt: Detected model format.

    Returns:
        A :class:`rich.panel.Panel` containing formatted metadata rows.
    """
    file_name = Path(meta.file_path).name
    file_size_str = _gib(meta.file_size_bytes) if meta.file_size_bytes else "—"

    rows: list[tuple[str, str]] = [
        ("File", file_name),
        ("Architecture", meta.architecture or "—"),
        ("Quantization", meta.quantization_type or "—"),
        ("Parameters", _fmt_params(meta.parameter_count)),
        ("Context", f"{meta.context_length:,} tokens" if meta.context_length else "—"),
        ("Layers", str(meta.layer_count) if meta.layer_count is not None else "—"),
        (
            "Heads",
            (
                f"{meta.head_count} (KV: {meta.head_count_kv})"
                if meta.head_count is not None and meta.head_count_kv is not None
                else (str(meta.head_count) if meta.head_count is not None else "—")
            ),
        ),
        ("Embedding", f"{meta.embedding_length:,}" if meta.embedding_length else "—"),
        ("File size", file_size_str),
        ("Format", fmt.value.upper()),
    ]

    lines = Text()
    for label, value in rows:
        lines.append(f" {label:<14}", style="dim")
        lines.append(f" {value}\n", style="white")
    # Remove trailing newline
    lines.rstrip()

    return Panel(lines, title="[bold cyan]Model Metadata[/bold cyan]", border_style="cyan")


def _build_vram_panel(meta: GGUFMetadata, kv_dtype: KVDtype) -> Panel:
    """Render the VRAM Estimates panel.

    Args:
        meta: Parsed GGUF metadata.
        kv_dtype: KV cache dtype for the estimate.

    Returns:
        A :class:`rich.panel.Panel` with a VRAM breakdown table.
    """
    table = Table(box=None, padding=(0, 1), show_header=True, header_style="bold")
    table.add_column("CTX", justify="right", style="dim")
    table.add_column("Weights", justify="right")
    table.add_column("KV Cache", justify="right")
    table.add_column("Total", justify="right", style="bold")
    table.add_column("Fits?", justify="center")

    for ctx in _CTX_LENS:
        try:
            est: VRAMEstimate = estimate_vram(meta, ctx_len=ctx, kv_dtype=kv_dtype)
        except ValueError:
            table.add_row(
                f"{ctx:,}",
                "—",
                "—",
                "—",
                "[yellow]?[/yellow]",
            )
            continue

        fits = est.fits_in(_TOTAL_VRAM_GIB)
        fits_cell = "[green]✓[/green]" if fits else "[red]✗[/red]"
        total_style = "green" if fits else "red"

        table.add_row(
            f"{ctx:,}",
            f"{est.weight_gib:.1f} GiB",
            f"{est.kv_cache_gib:.1f} GiB",
            f"[{total_style}]{est.total_gib:.1f} GiB[/{total_style}]",
            fits_cell,
        )

    title_str = (
        f"[bold cyan]VRAM Estimates[/bold cyan] "
        f"[dim](2× RTX 3090 = {_TOTAL_VRAM_GIB:.0f} GiB)[/dim]"
    )
    subtitle = Text(f" KV dtype: {kv_dtype}\n", style="dim")
    content = Text()
    content.append_text(subtitle)

    from rich.console import Group  # local import to avoid top-level circular risk

    return Panel(
        Group(subtitle, table),
        title=title_str,
        border_style="cyan",
    )


def _build_compat_panel(fmt: ModelFormat) -> Panel:
    """Render the Engine Compatibility panel.

    Args:
        fmt: Detected model format.

    Returns:
        A :class:`rich.panel.Panel` with engine compatibility rows.
    """
    compat = _ENGINE_COMPAT.get(fmt, _ENGINE_COMPAT[ModelFormat.UNKNOWN])
    notes = _ENGINE_NOTES.get(fmt, _ENGINE_NOTES[ModelFormat.UNKNOWN])

    lines = Text()
    for engine, supported in compat.items():
        mark = "[green]✓[/green]" if supported else "[red]✗[/red]"
        note = notes.get(engine, "")
        lines.append(f" ")
        # Rich markup in Text requires append with markup=True
        lines.append_text(Text.from_markup(f"{mark} "))
        lines.append(f"{engine:<24}", style="bold" if supported else "dim")
        lines.append(f"({note})\n", style="dim")
    lines.rstrip()

    return Panel(
        lines,
        title="[bold cyan]Engine Compatibility[/bold cyan]",
        border_style="cyan",
    )


def _output_json(
    model_path: str,
    fmt: ModelFormat,
    meta: Optional[GGUFMetadata],
    kv_dtype: KVDtype,
) -> None:
    """Serialize all info to JSON and print to stdout.

    Args:
        model_path: The original model path argument.
        fmt: Detected model format.
        meta: Parsed GGUF metadata (None for non-GGUF formats).
        kv_dtype: KV cache dtype used for VRAM estimates.
    """
    output: dict[str, object] = {
        "model_path": model_path,
        "format": fmt.value,
    }

    if meta is not None:
        from dataclasses import asdict

        meta_dict = asdict(meta)
        output["metadata"] = meta_dict

        vram_estimates: list[dict[str, object]] = []
        for ctx in _CTX_LENS:
            try:
                est = estimate_vram(meta, ctx_len=ctx, kv_dtype=kv_dtype)
                vram_estimates.append(
                    {
                        "ctx_len": ctx,
                        "kv_dtype": kv_dtype,
                        "weight_bytes": est.weight_bytes,
                        "kv_cache_bytes": est.kv_cache_bytes,
                        "overhead_bytes": est.overhead_bytes,
                        "total_bytes": est.total_bytes,
                        "weight_gib": round(est.weight_gib, 2),
                        "kv_cache_gib": round(est.kv_cache_gib, 2),
                        "total_gib": round(est.total_gib, 2),
                        "fits_in_48gib": est.fits_in(_TOTAL_VRAM_GIB),
                    }
                )
            except ValueError as exc:
                vram_estimates.append({"ctx_len": ctx, "error": str(exc)})
        output["vram_estimates"] = vram_estimates
    else:
        output["metadata"] = None
        output["vram_estimates"] = None

    compat = _ENGINE_COMPAT.get(fmt, _ENGINE_COMPAT[ModelFormat.UNKNOWN])
    output["engine_compatibility"] = {k: v for k, v in compat.items()}

    print(_json.dumps(output, indent=2, default=str))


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
    resolved_remote = remote or "local-llm-01"

    # Validate kv_dtype
    valid_dtypes = {"fp16", "fp8", "int8", "int4"}
    if kv_dtype not in valid_dtypes:
        console.print(
            f"[red]Invalid --kv-dtype '{kv_dtype}'. "
            f"Must be one of: {', '.join(sorted(valid_dtypes))}[/red]"
        )
        raise typer.Exit(code=1)

    typed_kv_dtype: KVDtype = kv_dtype  # type: ignore[assignment]

    # Step 1: Detect format
    with console.status(f"[dim]Detecting format for {model_path}...[/dim]"):
        try:
            fmt = detect_format(model_path, remote=resolved_remote)
        except Exception as exc:
            console.print(f"[red]Format detection failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    # Step 2: Parse GGUF metadata (GGUF only)
    meta: Optional[GGUFMetadata] = None
    if fmt == ModelFormat.GGUF:
        with console.status(f"[dim]Parsing GGUF metadata from {resolved_remote}...[/dim]"):
            try:
                meta = parse_gguf_metadata(model_path, remote=resolved_remote)
            except Exception as exc:
                console.print(f"[red]GGUF parse failed:[/red] {exc}")
                raise typer.Exit(code=1) from exc

    # Step 3: Output
    if json_output:
        _output_json(model_path, fmt, meta, typed_kv_dtype)
        return

    # Rich display
    if meta is not None:
        metadata_panel = _build_metadata_panel(meta, fmt)
        vram_panel = _build_vram_panel(meta, typed_kv_dtype)
        compat_panel = _build_compat_panel(fmt)

        console.print()
        console.print(Columns([metadata_panel, vram_panel], equal=False, expand=False))
        console.print(compat_panel)
        console.print()
    else:
        # Non-GGUF: show format and compatibility only
        fmt_panel = Panel(
            Text.from_markup(
                f" [dim]Path:[/dim]    {model_path}\n"
                f" [dim]Format:[/dim]  [bold]{fmt.value.upper()}[/bold]\n\n"
                f" [yellow]VRAM estimation requires GGUF format[/yellow]"
            ),
            title="[bold cyan]Model Info[/bold cyan]",
            border_style="cyan",
        )
        compat_panel = _build_compat_panel(fmt)
        console.print()
        console.print(fmt_panel)
        console.print(compat_panel)
        console.print()
