"""GPU statistics collection via nvidia-smi subprocess."""

import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class GPUStats:
    """Statistics for a single NVIDIA GPU.

    All memory values are in mebibytes (MiB).

    Attributes:
        index: GPU device index (0-based).
        name: GPU product name (e.g. ``"NVIDIA GeForce RTX 3090"``).
        uuid: GPU UUID string (e.g. ``"GPU-abc123..."``).
        vram_total_mib: Total VRAM capacity in MiB.
        vram_used_mib: Currently allocated VRAM in MiB.
        vram_free_mib: Free VRAM in MiB (total minus used).
        utilization_pct: GPU compute utilization as a percentage (0–100).
        memory_utilization_pct: Memory controller utilization percentage (0–100).
        temperature_c: Core temperature in degrees Celsius.
        power_draw_w: Current power draw in watts.
        power_limit_w: Configured power limit in watts.
        fan_speed_pct: Fan speed as a percentage of maximum (0–100).
        clocks_graphics_mhz: Current graphics clock in MHz.
        clocks_memory_mhz: Current memory clock in MHz.
        driver_version: NVIDIA driver version string.
        cuda_version: CUDA version string reported by nvidia-smi.
    """

    index: int
    name: str
    uuid: str
    vram_total_mib: int
    vram_used_mib: int
    vram_free_mib: int
    utilization_pct: float
    memory_utilization_pct: float
    temperature_c: float
    power_draw_w: float
    power_limit_w: float
    fan_speed_pct: float
    clocks_graphics_mhz: int
    clocks_memory_mhz: int
    driver_version: Optional[str] = None
    cuda_version: Optional[str] = None

    @property
    def vram_used_gib(self) -> float:
        """Used VRAM in gibibytes."""
        return self.vram_used_mib / 1024.0

    @property
    def vram_total_gib(self) -> float:
        """Total VRAM in gibibytes."""
        return self.vram_total_mib / 1024.0

    @property
    def vram_utilization_pct(self) -> float:
        """VRAM utilization as a percentage of total capacity."""
        if self.vram_total_mib == 0:
            return 0.0
        return (self.vram_used_mib / self.vram_total_mib) * 100.0


_NVIDIA_SMI_FIELDS = (
    "index,name,uuid,"
    "memory.total,memory.used,memory.free,"
    "utilization.gpu,utilization.memory,"
    "temperature.gpu,"
    "power.draw,power.limit,"
    "fan.speed,"
    "clocks.gr,clocks.mem,"
    "driver_version,cuda_version"
)

_NVIDIA_SMI_CMD = (
    f"nvidia-smi --query-gpu={_NVIDIA_SMI_FIELDS} --format=csv,noheader,nounits"
)


def _parse_float(value: str, default: float = 0.0) -> float:
    """Parse a float from nvidia-smi output, returning ``default`` for N/A values.

    Args:
        value: Raw string field from nvidia-smi CSV output.
        default: Value to return when the field is unavailable.

    Returns:
        Parsed float or ``default``.
    """
    stripped = value.strip()
    if stripped in ("[N/A]", "N/A", ""):
        return default
    try:
        return float(stripped)
    except ValueError:
        return default


def _parse_int(value: str, default: int = 0) -> int:
    """Parse an integer from nvidia-smi output, returning ``default`` for N/A values.

    Args:
        value: Raw string field from nvidia-smi CSV output.
        default: Value to return when the field is unavailable.

    Returns:
        Parsed int or ``default``.
    """
    return int(_parse_float(value, float(default)))


def _parse_optional_str(value: str) -> Optional[str]:
    """Parse an optional string field, returning None for N/A values.

    Args:
        value: Raw string field from nvidia-smi CSV output.

    Returns:
        Stripped string or None if unavailable.
    """
    stripped = value.strip()
    if stripped in ("[N/A]", "N/A", ""):
        return None
    return stripped


def _parse_line(line: str) -> GPUStats:
    """Parse a single CSV line from nvidia-smi into a :class:`GPUStats` instance.

    Args:
        line: One comma-separated line from nvidia-smi ``--format=csv,noheader,nounits``.

    Returns:
        Populated :class:`GPUStats` dataclass.

    Raises:
        ValueError: If the line does not contain the expected number of fields.
    """
    parts = line.split(",")
    if len(parts) < 16:
        raise ValueError(
            f"Expected at least 16 CSV fields from nvidia-smi, got {len(parts)}: {line!r}"
        )
    return GPUStats(
        index=_parse_int(parts[0]),
        name=parts[1].strip(),
        uuid=parts[2].strip(),
        vram_total_mib=_parse_int(parts[3]),
        vram_used_mib=_parse_int(parts[4]),
        vram_free_mib=_parse_int(parts[5]),
        utilization_pct=_parse_float(parts[6]),
        memory_utilization_pct=_parse_float(parts[7]),
        temperature_c=_parse_float(parts[8]),
        power_draw_w=_parse_float(parts[9]),
        power_limit_w=_parse_float(parts[10]),
        fan_speed_pct=_parse_float(parts[11]),
        clocks_graphics_mhz=_parse_int(parts[12]),
        clocks_memory_mhz=_parse_int(parts[13]),
        driver_version=_parse_optional_str(parts[14]),
        cuda_version=_parse_optional_str(parts[15]),
    )


def get_gpu_stats(
    host: Optional[str] = None,
    ssh_user: Optional[str] = None,
    timeout: float = 10.0,
) -> list[GPUStats]:
    """Query per-GPU statistics from nvidia-smi.

    Runs ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` either
    locally (when ``host`` is None) or on a remote machine over SSH.

    Args:
        host: SSH hostname to query. If None, runs nvidia-smi locally.
        ssh_user: SSH username. If None, uses the current user / SSH config.
        timeout: Subprocess timeout in seconds.

    Returns:
        A list of :class:`GPUStats`, one entry per GPU, ordered by device index.

    Raises:
        FileNotFoundError: If nvidia-smi is not found on the target system.
        subprocess.CalledProcessError: If nvidia-smi exits with a non-zero code.
        ValueError: If the nvidia-smi output cannot be parsed.
    """
    if host is not None:
        ssh_target = f"{ssh_user}@{host}" if ssh_user else host
        cmd: list[str] = ["ssh", ssh_target, _NVIDIA_SMI_CMD]
    else:
        cmd = _NVIDIA_SMI_CMD.split()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Command not found while attempting to run nvidia-smi: {exc}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"nvidia-smi timed out after {timeout}s on host {host!r}"
        ) from exc

    stderr_lower = result.stderr.lower()
    if result.returncode != 0:
        if "command not found" in stderr_lower or "no such file" in stderr_lower:
            raise FileNotFoundError(
                f"nvidia-smi not found on {host!r}: {result.stderr.strip()}"
            )
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)

    gpus: list[GPUStats] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        gpus.append(_parse_line(line))

    return sorted(gpus, key=lambda g: g.index)
