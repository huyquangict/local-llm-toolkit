"""GGUF metadata parsing utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class GGUFMetadata:
    """Parsed metadata extracted from a GGUF model file.

    All fields map directly to GGUF key-value metadata entries.  Fields that
    are not present in a particular GGUF file will be ``None``.

    Attributes:
        file_path: Absolute path to the GGUF file.
        architecture: Model architecture string (e.g. ``"llama"``, ``"mistral"``).
        model_name: Human-readable name from the GGUF general.name key.
        quantization_version: GGUF quantization version integer.
        alignment: GGUF tensor alignment in bytes.
        file_size_bytes: Total file size on disk in bytes.
        parameter_count: Total number of model parameters.
        context_length: Training context length in tokens.
        embedding_length: Hidden state / embedding dimension.
        feed_forward_length: FFN intermediate size.
        head_count: Number of attention heads.
        head_count_kv: Number of KV attention heads (for GQA/MQA models).
        layer_count: Number of transformer layers / blocks.
        rope_freq_base: RoPE base frequency (theta).
        vocab_size: Vocabulary size.
        bos_token_id: Beginning-of-sequence token ID.
        eos_token_id: End-of-sequence token ID.
        quantization_type: Quantization type string (e.g. ``"Q4_K_M"``).
        extra: Dictionary of any additional GGUF metadata key-value pairs.
    """

    file_path: str
    architecture: Optional[str] = None
    model_name: Optional[str] = None
    quantization_version: Optional[int] = None
    alignment: Optional[int] = None
    file_size_bytes: Optional[int] = None
    parameter_count: Optional[int] = None
    context_length: Optional[int] = None
    embedding_length: Optional[int] = None
    feed_forward_length: Optional[int] = None
    head_count: Optional[int] = None
    head_count_kv: Optional[int] = None
    layer_count: Optional[int] = None
    rope_freq_base: Optional[float] = None
    vocab_size: Optional[int] = None
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    quantization_type: Optional[str] = None
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def bytes_per_weight(self) -> Optional[float]:
        """Estimate bytes per weight parameter from quantization type.

        Returns:
            Approximate bytes per weight, or None if quantization_type is unknown.
        """
        _BPW: dict[str, float] = {
            "F32": 4.0,
            "F16": 2.0,
            "BF16": 2.0,
            "Q8_0": 1.0,
            "Q6_K": 0.75,
            "Q5_K_M": 0.625,
            "Q5_K_S": 0.625,
            "Q4_K_M": 0.5,
            "Q4_K_S": 0.5,
            "Q3_K_M": 0.375,
            "Q3_K_S": 0.375,
            "Q2_K": 0.25,
            "IQ4_XS": 0.5,
            "IQ3_M": 0.375,
            "IQ2_M": 0.25,
        }
        if self.quantization_type is None:
            return None
        return _BPW.get(self.quantization_type.upper())

    @property
    def weight_size_bytes_estimate(self) -> Optional[int]:
        """Estimate total weight size in bytes from parameter count and bpw.

        Returns:
            Estimated bytes for model weights, or None if data is insufficient.
        """
        bpw = self.bytes_per_weight
        if bpw is None or self.parameter_count is None:
            return None
        return int(self.parameter_count * bpw)


def parse_gguf_metadata(path: str | Path) -> GGUFMetadata:
    """Parse metadata from a GGUF model file.

    Reads the GGUF binary header and key-value metadata section using the
    ``gguf`` library from the llama.cpp project and maps entries to the
    :class:`GGUFMetadata` dataclass.

    Args:
        path: Filesystem path to the ``.gguf`` file.

    Returns:
        A populated :class:`GGUFMetadata` dataclass.

    Raises:
        FileNotFoundError: If the file does not exist at ``path``.
        ValueError: If the file is not a valid GGUF binary.
        NotImplementedError: This function is not yet implemented.
    """
    raise NotImplementedError("parse_gguf_metadata() is not yet implemented.")
