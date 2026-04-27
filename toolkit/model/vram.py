"""VRAM estimation utilities for LLM inference."""

from dataclasses import dataclass
from typing import Literal

from toolkit.model.gguf_meta import GGUFMetadata

KVDtype = Literal["fp16", "fp8", "int8", "int4"]

# Bytes per element for each KV cache dtype
_KV_BYTES_PER_ELEMENT: dict[KVDtype, float] = {
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass
class VRAMEstimate:
    """Estimated VRAM requirements for running a model.

    All values are in bytes (use the helper properties for GiB).

    Attributes:
        weight_bytes: Estimated bytes required for model weights.
        kv_cache_bytes: Estimated bytes required for KV cache at the given
            context length and dtype.
        overhead_bytes: Estimated bytes for runtime overhead (activations,
            CUDA context, framework buffers) — typically 1–2 GiB.
        total_bytes: Sum of all three components.
        ctx_len: Context length used for the KV cache estimate.
        kv_dtype: KV cache dtype used for the estimate.
    """

    weight_bytes: int
    kv_cache_bytes: int
    overhead_bytes: int
    total_bytes: int
    ctx_len: int
    kv_dtype: KVDtype

    @property
    def weight_gib(self) -> float:
        """Weight size in gibibytes."""
        return self.weight_bytes / (1024**3)

    @property
    def kv_cache_gib(self) -> float:
        """KV cache size in gibibytes."""
        return self.kv_cache_bytes / (1024**3)

    @property
    def overhead_gib(self) -> float:
        """Overhead size in gibibytes."""
        return self.overhead_bytes / (1024**3)

    @property
    def total_gib(self) -> float:
        """Total estimated VRAM in gibibytes."""
        return self.total_bytes / (1024**3)

    def fits_in(self, vram_gib: float) -> bool:
        """Check whether this estimate fits within a given VRAM budget.

        Args:
            vram_gib: Available VRAM in gibibytes.

        Returns:
            True if total_gib <= vram_gib.
        """
        return self.total_gib <= vram_gib


def estimate_vram(
    metadata: GGUFMetadata,
    ctx_len: int = 4096,
    kv_dtype: KVDtype = "fp16",
    overhead_gib: float = 1.5,
) -> VRAMEstimate:
    """Estimate VRAM requirements for serving a GGUF model.

    Formula:
    - ``weight_bytes`` = parameter_count * bytes_per_weight
    - ``kv_cache_bytes`` = 2 * layer_count * head_count_kv * head_dim * ctx_len
                          * kv_bytes_per_element
    - ``overhead_bytes`` = overhead_gib * 1024^3
    - ``total_bytes``    = weight_bytes + kv_cache_bytes + overhead_bytes

    Where ``head_dim = embedding_length // head_count``.

    When the quantization type is unknown (``bytes_per_weight`` is ``None``),
    the on-disk file size is used as a proxy for ``weight_bytes``.

    Args:
        metadata: Parsed :class:`GGUFMetadata` from :func:`parse_gguf_metadata`.
        ctx_len: Target context length in tokens.
        kv_dtype: KV cache element dtype controlling cache memory usage.
        overhead_gib: Fixed overhead allowance in GiB for CUDA context,
            activations, and framework buffers (default: 1.5 GiB).

    Returns:
        A :class:`VRAMEstimate` with per-component and total byte counts.

    Raises:
        ValueError: If required metadata fields (parameter_count, layer_count,
            head_count, head_count_kv, or embedding_length) are missing.
    """
    # Validate required fields
    missing: list[str] = []
    if metadata.parameter_count is None:
        missing.append("parameter_count")
    if metadata.layer_count is None:
        missing.append("layer_count")
    if metadata.head_count is None:
        missing.append("head_count")
    if metadata.head_count_kv is None:
        missing.append("head_count_kv")
    if metadata.embedding_length is None:
        missing.append("embedding_length")
    if missing:
        raise ValueError(
            f"Cannot estimate VRAM: missing required metadata fields: {', '.join(missing)}"
        )

    # Weight bytes: use estimate from quant type, fall back to file size
    weight_bytes: int
    weight_estimate = metadata.weight_size_bytes_estimate
    if weight_estimate is not None:
        weight_bytes = weight_estimate
    elif metadata.file_size_bytes is not None:
        weight_bytes = metadata.file_size_bytes
    else:
        # Last resort: derive from parameter_count assuming fp16
        weight_bytes = int(metadata.parameter_count * 2.0)  # type: ignore[operator]

    # KV cache bytes
    # head_dim = embedding_length // head_count
    # kv_cache = 2 (K+V) * layers * kv_heads * head_dim * ctx_len * bytes_per_element
    head_dim = metadata.embedding_length // metadata.head_count  # type: ignore[operator]
    kv_bytes_per_element = _KV_BYTES_PER_ELEMENT[kv_dtype]
    kv_cache_bytes = int(
        2
        * metadata.layer_count  # type: ignore[operator]
        * metadata.head_count_kv
        * head_dim
        * ctx_len
        * kv_bytes_per_element
    )

    overhead_bytes = int(overhead_gib * 1024**3)
    total_bytes = weight_bytes + kv_cache_bytes + overhead_bytes

    return VRAMEstimate(
        weight_bytes=weight_bytes,
        kv_cache_bytes=kv_cache_bytes,
        overhead_bytes=overhead_bytes,
        total_bytes=total_bytes,
        ctx_len=ctx_len,
        kv_dtype=kv_dtype,
    )
