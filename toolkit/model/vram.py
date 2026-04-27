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
            head_count, embedding_length) are missing.
        NotImplementedError: This function is not yet implemented.
    """
    raise NotImplementedError("estimate_vram() is not yet implemented.")
