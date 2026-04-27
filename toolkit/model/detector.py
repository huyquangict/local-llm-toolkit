"""Model format detection utilities."""

import os
from enum import Enum
from pathlib import Path


class ModelFormat(str, Enum):
    """Supported model file formats.

    Attributes:
        GGUF: GGUF binary format used by llama.cpp (file extension .gguf).
        AWQ_COMPRESSED_TENSORS: AutoAWQ compressed-tensors safetensors format,
            identified by the presence of a quantize_config.json with AWQ metadata.
        FP8: Float8 quantized safetensors model (HF transformers FP8 checkpoint).
        BF16_SAFETENSORS: Standard bfloat16 or float16 HuggingFace safetensors
            checkpoint without quantization.
        UNKNOWN: Format could not be determined from available metadata.
    """

    GGUF = "gguf"
    AWQ_COMPRESSED_TENSORS = "awq_compressed_tensors"
    FP8 = "fp8"
    BF16_SAFETENSORS = "bf16_safetensors"
    UNKNOWN = "unknown"


def detect_format(path: str | Path) -> ModelFormat:
    """Detect the model format from a file or directory path.

    Detection logic (in priority order):

    1. If path ends with ``.gguf`` -> :attr:`ModelFormat.GGUF`
    2. If path is a directory containing ``quantize_config.json`` with
       ``"quant_type": "awq"`` -> :attr:`ModelFormat.AWQ_COMPRESSED_TENSORS`
    3. If path is a directory containing ``config.json`` with
       ``"quantization_config": {"quant_type": "fp8"}`` -> :attr:`ModelFormat.FP8`
    4. If path is a directory containing any ``*.safetensors`` files
       -> :attr:`ModelFormat.BF16_SAFETENSORS`
    5. Otherwise -> :attr:`ModelFormat.UNKNOWN`

    Args:
        path: Filesystem path to the model file or directory.

    Returns:
        The detected :class:`ModelFormat` enum value.

    Raises:
        NotImplementedError: This function is not yet implemented.
    """
    raise NotImplementedError("detect_format() is not yet implemented.")
