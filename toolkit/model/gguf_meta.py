"""GGUF metadata parsing utilities."""

import json
import subprocess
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
            "Q8_K": 1.0,
            "Q8_K_XL": 1.0,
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


# GGUF GGMLQuantizationType enum values → human-readable quant type strings.
# Values from gguf-spec / llama.cpp ggml-quants.h (FILE_TYPE / ftype).
_FTYPE_MAP: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "Q8_K",
    20: "IQ2_XXS",
    21: "IQ2_XS",
    22: "IQ3_XXS",
    23: "IQ1_S",
    24: "IQ4_NL",
    25: "IQ3_S",
    26: "IQ2_S",
    27: "IQ4_XS",
    28: "IQ1_M",
    29: "BF16",
    30: "Q4_0_4_4",
    31: "Q4_0_4_8",
    32: "Q4_0_8_8",
    33: "TQ1_0",
    34: "TQ2_0",
    36: "IQ4_KS",
}


def _quant_from_tensors(reader: object) -> Optional[str]:
    """Infer quantization type from the majority tensor dtype in a GGUFReader.

    Args:
        reader: A ``gguf.GGUFReader`` instance (typed as object for isolation).

    Returns:
        A quantization type string, or None if it cannot be determined.
    """
    from collections import Counter

    tensors = getattr(reader, "tensors", [])
    if not tensors:
        return None

    counts: Counter[int] = Counter()
    for tensor in tensors:
        ggml_type = getattr(tensor, "tensor_type", None)
        if ggml_type is not None:
            val = int(ggml_type.value) if hasattr(ggml_type, "value") else int(ggml_type)
            counts[val] += 1

    if not counts:
        return None

    # Use the most common non-F32/F16 type (embeddings are often F32/F16)
    # Prefer the most-common weight type that isn't fp32 or fp16 output layer
    for ftype_val, _ in counts.most_common():
        if ftype_val not in (0, 1):  # skip F32 and F16
            return _FTYPE_MAP.get(ftype_val)

    # Fallback: just use the most common type
    most_common_val, _ = counts.most_common(1)[0]
    return _FTYPE_MAP.get(most_common_val)


def _parse_gguf_local(path: Path) -> GGUFMetadata:
    """Parse GGUF metadata from a local file.

    Args:
        path: Local path to the ``.gguf`` file.

    Returns:
        Populated :class:`GGUFMetadata`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a valid GGUF binary.
    """
    if not path.exists():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    try:
        from gguf import GGUFReader  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "The 'gguf' package is required. Install it with: pip install gguf"
        ) from exc

    try:
        reader = GGUFReader(str(path))
    except Exception as exc:
        raise ValueError(f"Failed to parse GGUF file {path}: {exc}") from exc

    # Build a flat dict of all KV pairs for easy lookup
    kv: dict[str, object] = {}
    for field_obj in reader.fields.values():
        name: str = field_obj.name
        parts = field_obj.parts
        # The last part holds the actual value(s)
        try:
            if len(field_obj.data) == 1:
                raw = parts[field_obj.data[0]][0]
                # Convert numpy scalar to Python native
                kv[name] = raw.item() if hasattr(raw, "item") else raw
            else:
                # Multi-element (e.g. arrays / string bytes)
                raw_list = [parts[i][0] for i in field_obj.data]
                # Strings are stored as byte arrays; re-join them
                if name.startswith("tokenizer") or any(
                    isinstance(x, (bytes, bytearray)) for x in raw_list
                ):
                    kv[name] = raw_list
                else:
                    kv[name] = [x.item() if hasattr(x, "item") else x for x in raw_list]
        except Exception:
            # Best-effort: skip unparseable fields
            pass

    arch: Optional[str] = kv.get("general.architecture")  # type: ignore[assignment]
    if isinstance(arch, bytes):
        arch = arch.decode("utf-8", errors="replace")

    def _int(key: str) -> Optional[int]:
        v = kv.get(key)
        return int(v) if v is not None else None  # type: ignore[arg-type]

    def _float(key: str) -> Optional[float]:
        v = kv.get(key)
        return float(v) if v is not None else None  # type: ignore[arg-type]

    def _str(key: str) -> Optional[str]:
        v = kv.get(key)
        if v is None:
            return None
        if isinstance(v, bytes):
            return v.decode("utf-8", errors="replace")
        return str(v)

    arch_prefix = arch or ""

    # Collect well-known keys
    known_keys = {
        "general.architecture",
        "general.name",
        "general.quantization_version",
        "general.alignment",
        "general.parameter_count",
        "general.file_type",
        f"{arch_prefix}.context_length",
        f"{arch_prefix}.embedding_length",
        f"{arch_prefix}.feed_forward_length",
        f"{arch_prefix}.attention.head_count",
        f"{arch_prefix}.attention.head_count_kv",
        f"{arch_prefix}.block_count",
        f"{arch_prefix}.rope.freq_base",
        f"{arch_prefix}.vocab_size",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
    }

    extra = {k: v for k, v in kv.items() if k not in known_keys}

    # Quantization type: prefer general.file_type, else infer from tensors
    file_type_val = kv.get("general.file_type")
    quant_type: Optional[str] = None
    if file_type_val is not None:
        quant_type = _FTYPE_MAP.get(int(file_type_val))  # type: ignore[arg-type]
    if quant_type is None:
        quant_type = _quant_from_tensors(reader)

    file_size = path.stat().st_size

    return GGUFMetadata(
        file_path=str(path),
        architecture=arch,
        model_name=_str("general.name"),
        quantization_version=_int("general.quantization_version"),
        alignment=_int("general.alignment"),
        file_size_bytes=file_size,
        parameter_count=_int("general.parameter_count"),
        context_length=_int(f"{arch_prefix}.context_length"),
        embedding_length=_int(f"{arch_prefix}.embedding_length"),
        feed_forward_length=_int(f"{arch_prefix}.feed_forward_length"),
        head_count=_int(f"{arch_prefix}.attention.head_count"),
        head_count_kv=_int(f"{arch_prefix}.attention.head_count_kv"),
        layer_count=_int(f"{arch_prefix}.block_count"),
        rope_freq_base=_float(f"{arch_prefix}.rope.freq_base"),
        vocab_size=_int(f"{arch_prefix}.vocab_size"),
        bos_token_id=_int("tokenizer.ggml.bos_token_id"),
        eos_token_id=_int("tokenizer.ggml.eos_token_id"),
        quantization_type=quant_type,
        extra=extra,
    )


# Inline Python script executed on the remote host via SSH.
# Prints a JSON object with all metadata fields.
_REMOTE_PARSE_SCRIPT = r"""
import json, sys, pathlib
from collections import Counter

path = sys.argv[1]

try:
    from gguf import GGUFReader
except ImportError:
    print(json.dumps({"error": "gguf not installed on remote"}))
    sys.exit(1)

FTYPE_MAP = {
    0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",
    8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K_S",12:"Q3_K_M",
    13:"Q3_K_L",14:"Q4_K_S",15:"Q4_K_M",16:"Q5_K_S",17:"Q5_K_M",
    18:"Q6_K",19:"Q8_K",20:"IQ2_XXS",21:"IQ2_XS",22:"IQ3_XXS",
    23:"IQ1_S",24:"IQ4_NL",25:"IQ3_S",26:"IQ2_S",27:"IQ4_XS",
    28:"IQ1_M",29:"BF16",30:"Q4_0_4_4",31:"Q4_0_4_8",32:"Q4_0_8_8",
    33:"TQ1_0",34:"TQ2_0",36:"IQ4_KS",
}

try:
    reader = GGUFReader(path)
except Exception as e:
    print(json.dumps({"error": str(e)}))
    sys.exit(1)

kv = {}
for f in reader.fields.values():
    try:
        if len(f.data) == 1:
            raw = f.parts[f.data[0]][0]
            kv[f.name] = raw.item() if hasattr(raw, "item") else raw
        else:
            vals = [f.parts[i][0] for i in f.data]
            kv[f.name] = [x.item() if hasattr(x, "item") else x for x in vals]
    except Exception:
        pass

arch = kv.get("general.architecture")
if isinstance(arch, bytes):
    arch = arch.decode()
elif isinstance(arch, list):
    arch = bytes(arch).decode()

def sv(key):
    v = kv.get(key)
    if v is None: return None
    if isinstance(v, bytes): return v.decode("utf-8","replace")
    if isinstance(v, list):
        try: return bytes(v).decode("utf-8","replace")
        except Exception: return str(v)
    return v

def iv(key):
    v = kv.get(key)
    return int(v) if v is not None else None

def fv(key):
    v = kv.get(key)
    return float(v) if v is not None else None

ap = arch or ""

ftv = kv.get("general.file_type")
quant = FTYPE_MAP.get(int(ftv)) if ftv is not None else None
if quant is None:
    counts = Counter()
    for t in reader.tensors:
        tt = getattr(t, "tensor_type", None)
        if tt is not None:
            val = int(tt.value) if hasattr(tt, "value") else int(tt)
            counts[val] += 1
    for fv2, _ in counts.most_common():
        if fv2 not in (0, 1):
            quant = FTYPE_MAP.get(fv2)
            break
    if quant is None and counts:
        quant = FTYPE_MAP.get(counts.most_common(1)[0][0])

file_size = pathlib.Path(path).stat().st_size

known = {
    "general.architecture","general.name","general.quantization_version",
    "general.alignment","general.parameter_count","general.file_type",
    f"{ap}.context_length",f"{ap}.embedding_length",f"{ap}.feed_forward_length",
    f"{ap}.attention.head_count",f"{ap}.attention.head_count_kv",
    f"{ap}.block_count",f"{ap}.rope.freq_base",f"{ap}.vocab_size",
    "tokenizer.ggml.eos_token_id","tokenizer.ggml.bos_token_id",
}

extra = {}
for k, v in kv.items():
    if k not in known:
        try:
            json.dumps(v)
            extra[k] = v
        except Exception:
            extra[k] = str(v)

out = {
    "file_path": path,
    "architecture": arch,
    "model_name": sv("general.name"),
    "quantization_version": iv("general.quantization_version"),
    "alignment": iv("general.alignment"),
    "file_size_bytes": file_size,
    "parameter_count": iv("general.parameter_count"),
    "context_length": iv(f"{ap}.context_length"),
    "embedding_length": iv(f"{ap}.embedding_length"),
    "feed_forward_length": iv(f"{ap}.feed_forward_length"),
    "head_count": iv(f"{ap}.attention.head_count"),
    "head_count_kv": iv(f"{ap}.attention.head_count_kv"),
    "layer_count": iv(f"{ap}.block_count"),
    "rope_freq_base": fv(f"{ap}.rope.freq_base"),
    "vocab_size": iv(f"{ap}.vocab_size"),
    "bos_token_id": iv("tokenizer.ggml.bos_token_id"),
    "eos_token_id": iv("tokenizer.ggml.eos_token_id"),
    "quantization_type": quant,
    "extra": extra,
}
print(json.dumps(out))
"""


def _parse_gguf_remote(path: Path, remote: str) -> GGUFMetadata:
    """Parse GGUF metadata from a file on a remote host via SSH.

    Args:
        path: Path on the remote host.
        remote: SSH host alias or ``user@host`` string.

    Returns:
        Populated :class:`GGUFMetadata`.

    Raises:
        RuntimeError: If the SSH command fails or returns an error payload.
    """
    escaped_script = _REMOTE_PARSE_SCRIPT.replace("'", "'\\''")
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
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"SSH GGUF parse timed out for remote={remote!r}") from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"Remote GGUF parse failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )

    stdout = result.stdout.strip()
    if not stdout:
        raise RuntimeError("Remote GGUF parse returned empty output.")

    try:
        data: dict[str, object] = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Remote GGUF parse returned non-JSON output:\n{stdout[:500]}") from exc

    if "error" in data:
        raise RuntimeError(f"Remote GGUF parse error: {data['error']}")

    def _opt_int(val: object) -> Optional[int]:
        return int(val) if val is not None else None  # type: ignore[arg-type]

    def _opt_float(val: object) -> Optional[float]:
        return float(val) if val is not None else None  # type: ignore[arg-type]

    def _opt_str(val: object) -> Optional[str]:
        return str(val) if val is not None else None

    return GGUFMetadata(
        file_path=_opt_str(data.get("file_path")) or str(path),
        architecture=_opt_str(data.get("architecture")),
        model_name=_opt_str(data.get("model_name")),
        quantization_version=_opt_int(data.get("quantization_version")),
        alignment=_opt_int(data.get("alignment")),
        file_size_bytes=_opt_int(data.get("file_size_bytes")),
        parameter_count=_opt_int(data.get("parameter_count")),
        context_length=_opt_int(data.get("context_length")),
        embedding_length=_opt_int(data.get("embedding_length")),
        feed_forward_length=_opt_int(data.get("feed_forward_length")),
        head_count=_opt_int(data.get("head_count")),
        head_count_kv=_opt_int(data.get("head_count_kv")),
        layer_count=_opt_int(data.get("layer_count")),
        rope_freq_base=_opt_float(data.get("rope_freq_base")),
        vocab_size=_opt_int(data.get("vocab_size")),
        bos_token_id=_opt_int(data.get("bos_token_id")),
        eos_token_id=_opt_int(data.get("eos_token_id")),
        quantization_type=_opt_str(data.get("quantization_type")),
        extra=dict(data.get("extra") or {}),  # type: ignore[arg-type]
    )


def parse_gguf_metadata(path: str | Path, remote: Optional[str] = None) -> GGUFMetadata:
    """Parse metadata from a GGUF model file.

    Reads the GGUF binary header and key-value metadata section using the
    ``gguf`` library from the llama.cpp project and maps entries to the
    :class:`GGUFMetadata` dataclass.

    Args:
        path: Filesystem path to the ``.gguf`` file (local or remote).
        remote: Optional SSH host alias or ``user@host`` string.  When provided,
            the file is read on the remote host via ``ssh``.

    Returns:
        A populated :class:`GGUFMetadata` dataclass.

    Raises:
        FileNotFoundError: If the file does not exist at ``path`` (local only).
        ValueError: If the file is not a valid GGUF binary (local only).
        RuntimeError: If the remote SSH command fails.
    """
    resolved = Path(path)
    if remote is not None:
        return _parse_gguf_remote(resolved, remote)
    return _parse_gguf_local(resolved)
