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
        NotImplementedError: This function is not yet implemented.
    """
    raise NotImplementedError("get_gpu_stats() is not yet implemented.")
