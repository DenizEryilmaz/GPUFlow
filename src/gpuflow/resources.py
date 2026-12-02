"""Resource inventory, model residency tracking, and reservation leases (SF-201)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Protocol


class ModelResidency(str, Enum):
    UNKNOWN = "unknown"
    UNLOADED = "unloaded"
    LOADING = "loading"
    RESIDENT = "resident"
    UNLOADING = "unloading"
    FAILED = "failed"


@dataclass(frozen=True)
class ResourceSpec:
    vram_mb: int = 0
    ram_mb: int = 0
    disk_mb: int = 0
    device: str = "cuda"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    engine: str
    resources: ResourceSpec
    load_cost_sec: float = 5.0
    unload_cost_sec: float = 1.0
    precision: str = "fp8"
    cpu_fallback: bool = False


@dataclass(frozen=True)
class ResourceSnapshot:
    total_vram_mb: int
    free_vram_mb: int
    reserved_vram_mb: int
    total_ram_mb: int
    free_ram_mb: int
    reserved_ram_mb: int
    device_id: str = "gpu:0"
    source: str = "mock"
    timestamp: str = ""

    @property
    def available_vram_mb(self) -> int:
        return max(0, self.free_vram_mb - self.reserved_vram_mb)

    @property
    def available_ram_mb(self) -> int:
        return max(0, self.free_ram_mb - self.reserved_ram_mb)


class ResourceProbe(Protocol):
    def sample(self) -> tuple[int, int, int, int, str]:
        """Return (total_vram_mb, free_vram_mb, total_ram_mb, free_ram_mb, source)."""
        ...


class MockResourceProbe:
    def __init__(self, total_vram_mb: int = 8192, free_vram_mb: int = 7200, total_ram_mb: int = 16384, free_ram_mb: int = 10240):
        self.total_vram_mb = total_vram_mb
        self.free_vram_mb = free_vram_mb
        self.total_ram_mb = total_ram_mb
        self.free_ram_mb = free_ram_mb

    def sample(self) -> tuple[int, int, int, int, str]:
        return (self.total_vram_mb, self.free_vram_mb, self.total_ram_mb, self.free_ram_mb, "mock")


class CpuOnlyProbe:
    def __init__(self, total_ram_mb: int = 16384, free_ram_mb: int = 8192):
        self.total_ram_mb = total_ram_mb
        self.free_ram_mb = free_ram_mb

    def sample(self) -> tuple[int, int, int, int, str]:
        return (0, 0, self.total_ram_mb, self.free_ram_mb, "cpu")


class NvidiaSmiProbe:
    def sample(self) -> tuple[int, int, int, int, str]:
        total_vram, free_vram = 0, 0
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip().splitlines()
                if out:
                    parts = [int(p.strip()) for p in out[0].split(",")]
                    total_vram, free_vram = parts[0], parts[1]
            except Exception:
                pass
        return (total_vram, free_vram, 16384, 8192, "nvidia-smi")


class ResourceManager:
    """Tracks device capacity, active reservations (leases), safety margin, and model residency."""

    def __init__(
        self,
        probe: ResourceProbe | None = None,
        *,
        vram_safety_margin_mb: int = 512,
        ram_safety_margin_mb: int = 1024,
    ):
        self.probe = probe or MockResourceProbe()
        self.vram_safety_margin_mb = max(0, int(vram_safety_margin_mb))
        self.ram_safety_margin_mb = max(0, int(ram_safety_margin_mb))
        self._leases: dict[str, ResourceSpec] = {}
        self._residency: dict[str, ModelResidency] = {}

    def snapshot(self) -> ResourceSnapshot:
        total_v, free_v, total_r, free_r, source = self.probe.sample()
        res_v = sum(spec.vram_mb for spec in self._leases.values())
        res_r = sum(spec.ram_mb for spec in self._leases.values())
        return ResourceSnapshot(
            total_vram_mb=total_v,
            free_vram_mb=free_v,
            reserved_vram_mb=res_v,
            total_ram_mb=total_r,
            free_ram_mb=free_r,
            reserved_ram_mb=res_r,
            source=source,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def can_fit(self, spec: ResourceSpec, snap: ResourceSnapshot | None = None) -> bool:
        snap = snap or self.snapshot()
        if spec.vram_mb > 0:
            if snap.available_vram_mb - self.vram_safety_margin_mb < spec.vram_mb:
                return False
        if spec.ram_mb > 0:
            if snap.available_ram_mb - self.ram_safety_margin_mb < spec.ram_mb:
                return False
        return True

    def exceeds_device_capacity(self, spec: ResourceSpec, snap: ResourceSnapshot | None = None) -> bool:
        snap = snap or self.snapshot()
        if spec.vram_mb > 0 and snap.total_vram_mb > 0:
            if spec.vram_mb > max(0, snap.total_vram_mb - self.vram_safety_margin_mb):
                return True
        if spec.ram_mb > 0 and snap.total_ram_mb > 0:
            if spec.ram_mb > max(0, snap.total_ram_mb - self.ram_safety_margin_mb):
                return True
        return False

    def try_reserve(self, lease_id: str, spec: ResourceSpec) -> bool:
        if lease_id in self._leases:
            return True
        if not self.can_fit(spec):
            return False
        self._leases[lease_id] = spec
        return True

    def release(self, lease_id: str) -> None:
        self._leases.pop(lease_id, None)

    def set_residency(self, model_key: str, state: ModelResidency) -> None:
        self._residency[model_key] = state

    def residency(self, model_key: str) -> ModelResidency:
        return self._residency.get(model_key, ModelResidency.UNLOADED)

    def resident_models(self) -> set[str]:
        return {k for k, v in self._residency.items() if v == ModelResidency.RESIDENT}
