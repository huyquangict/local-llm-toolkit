"""Model format detection utilities."""

import json
import subprocess
from enum import Enum
from pathlib import Path
from typing import Optional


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


def _detect_format_local(path: Path) -> ModelFormat:
    """Run detection logic against a locally accessible path.

    Args:
        path: Filesystem path to the model file or directory.

    Returns:
        The detected :class:`ModelFormat` enum value.
    """
    # 1. GGUF file
    if str(path).endswith(".gguf"):
        return ModelFormat.GGUF

    # Only directories beyond this point
    if not path.is_dir():
        return ModelFormat.UNKNOWN

    # 2. AWQ compressed-tensors: check quantize_config.json
    quantize_config = path / "quantize_config.json"
    if quantize_config.is_file():
        try:
            data = json.loads(quantize_config.read_text(encoding="utf-8"))
            quant_type = str(data.get("quant_type", "")).lower()
            if quant_type == "awq" or "awq_linear" in quant_type or "awq" in quant_type:
                return ModelFormat.AWQ_COMPRESSED_TENSORS
        except (json.JSONDecodeError, OSError):
            pass

    # Also check config.json for AWQ
    config_json = path / "config.json"
    if config_json.is_file():
        try:
            data = json.loads(config_json.read_text(encoding="utf-8"))
            qc = data.get("quantization_config") or {}
            quant_type = str(qc.get("quant_type", "")).lower()
            if "awq" in quant_type:
                return ModelFormat.AWQ_COMPRESSED_TENSORS
        except (json.JSONDecodeError, OSError):
            pass

    # 3. FP8: config.json quantization_config.quant_type contains "fp8"
    if config_json.is_file():
        try:
            data = json.loads(config_json.read_text(encoding="utf-8"))
            qc = data.get("quantization_config") or {}
            quant_type = str(qc.get("quant_type", "")).lower()
            if "fp8" in quant_type:
                return ModelFormat.FP8
        except (json.JSONDecodeError, OSError):
            pass

    # 4. BF16 safetensors: any *.safetensors files
    if any(path.glob("*.safetensors")):
        return ModelFormat.BF16_SAFETENSORS

    return ModelFormat.UNKNOWN


_REMOTE_DETECT_SCRIPT = r"""
import json, pathlib, sys

path = pathlib.Path(sys.argv[1])

if str(path).endswith('.gguf'):
    print('gguf'); sys.exit(0)

if not path.is_dir():
    print('unknown'); sys.exit(0)

qc_file = path / 'quantize_config.json'
if qc_file.is_file():
    try:
        data = json.loads(qc_file.read_text())
        qt = str(data.get('quant_type', '')).lower()
        if 'awq' in qt:
            print('awq_compressed_tensors'); sys.exit(0)
    except Exception:
        pass

cfg_file = path / 'config.json'
if cfg_file.is_file():
    try:
        data = json.loads(cfg_file.read_text())
        qc = data.get('quantization_config') or {}
        qt = str(qc.get('quant_type', '')).lower()
        if 'awq' in qt:
            print('awq_compressed_tensors'); sys.exit(0)
        if 'fp8' in qt:
            print('fp8'); sys.exit(0)
    except Exception:
        pass

if any(path.glob('*.safetensors')):
    print('bf16_safetensors'); sys.exit(0)

print('unknown')
"""


def _detect_format_remote(path: Path, remote: str) -> ModelFormat:
    """Run detection logic on a remote host via SSH.

    Args:
        path: Path on the remote host.
        remote: SSH host alias or user@host string.

    Returns:
        The detected :class:`ModelFormat` enum value.

    Raises:
        RuntimeError: If the SSH command fails.
    """
    escaped_script = _REMOTE_DETECT_SCRIPT.replace("'", "'\\''")
    ssh_cmd = [
        "ssh",
        remote,
        f"python3 -c '{escaped_script}' '{path}'",
    ]
    try:
        result = subprocess.run(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"SSH command timed out for remote={remote!r}") from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"Remote format detection failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )

    raw = result.stdout.strip().lower()
    try:
        return ModelFormat(raw)
    except ValueError:
        return ModelFormat.UNKNOWN


def detect_format(path: str | Path, remote: Optional[str] = None) -> ModelFormat:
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
        remote: Optional SSH host alias or ``user@host`` string.  When provided,
            detection is performed on the remote host via ``ssh``.

    Returns:
        The detected :class:`ModelFormat` enum value.
    """
    resolved = Path(path)
    if remote is not None:
        return _detect_format_remote(resolved, remote)
    return _detect_format_local(resolved)
