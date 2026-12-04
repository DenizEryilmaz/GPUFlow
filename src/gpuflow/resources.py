"""Resource inventory, real OS/GPU probes, model residency, leases, and eviction-aware admission (AUD-GF-001..004, 014)."""
from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Protocol

VALID_DEVICES = frozenset({"cuda", "cpu", "mps", "auto"})


class ModelResidency(str, Enum):
    UNKNOWN = "unknown"
    UNLOADED = "unloaded"
    LOADING = "loading"
    RESIDENT = "resident"
    UNLOADING = "unloading"
    FAILED = "failed"


class AdmissionOutcome(str, Enum):
    ADMIT_RESIDENT = "admit_resident"
    ADMIT_FRESH = "admit_fresh"
    ADMIT_WITH_EVICTION = "admit_with_eviction"
    TEMPORARY_PRESSURE = "temporary_pressure"
    PERMANENT_IMPOSSIBLE = "permanent_impossible"
    PROBE_UNAVAILABLE = "probe_unavailable"
    UNSUPPORTED_DISK = "unsupported_disk"


def _validate_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} geçerli bir sayı olmalıdır: {value!r}")
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        raise ValueError(f"{field_name} sonlu tamsayı olmalıdır: {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{field_name} negatif olamaz: {iv}")
    return iv


@dataclass(frozen=True)
class ResourceSpec:
    """Resource budget separating resident model weights from incremental execution workspace."""

    vram_mb: int = 0
    ram_mb: int = 0
    disk_mb: int = 0
    device: str = "cuda"
    model_vram_mb: int | None = None
    workspace_vram_mb: int = 0
    load_peak_vram_mb: int | None = None

    def __post_init__(self) -> None:
        v = _validate_non_negative_int(self.vram_mb, "vram_mb")
        r = _validate_non_negative_int(self.ram_mb, "ram_mb")
        d = _validate_non_negative_int(self.disk_mb, "disk_mb")
        w = _validate_non_negative_int(self.workspace_vram_mb, "workspace_vram_mb")
        mv = _validate_non_negative_int(self.model_vram_mb, "model_vram_mb") if self.model_vram_mb is not None else None
        lp = _validate_non_negative_int(self.load_peak_vram_mb, "load_peak_vram_mb") if self.load_peak_vram_mb is not None else None
        if self.device not in VALID_DEVICES:
            raise ValueError(f"Geçersiz device değeri: '{self.device}'. Geçerli: {sorted(VALID_DEVICES)}")
        object.__setattr__(self, "vram_mb", v)
        object.__setattr__(self, "ram_mb", r)
        object.__setattr__(self, "disk_mb", d)
        object.__setattr__(self, "workspace_vram_mb", w)
        object.__setattr__(self, "model_vram_mb", mv)
        object.__setattr__(self, "load_peak_vram_mb", lp)

    @property
    def effective_model_vram_mb(self) -> int:
        return self.model_vram_mb if self.model_vram_mb is not None else self.vram_mb

    @property
    def effective_workspace_vram_mb(self) -> int:
        return self.workspace_vram_mb

    @property
    def effective_load_peak_vram_mb(self) -> int:
        base = self.effective_model_vram_mb + self.effective_workspace_vram_mb
        return max(base, self.load_peak_vram_mb or 0)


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
    source: str = "unknown"
    gpu_available: bool = False
    probe_ok: bool = True
    error: str = ""
    timestamp: str = ""

    @property
    def available_vram_mb(self) -> int:
        return max(0, self.free_vram_mb - self.reserved_vram_mb)

    @property
    def available_ram_mb(self) -> int:
        return max(0, self.free_ram_mb - self.reserved_ram_mb)


@dataclass(frozen=True)
class AdmissionPlan:
    outcome: AdmissionOutcome
    evict_models: tuple[tuple[str, str], ...] = ()
    reason: str = ""

    @property
    def admitted(self) -> bool:
        return self.outcome in (
            AdmissionOutcome.ADMIT_RESIDENT,
            AdmissionOutcome.ADMIT_FRESH,
            AdmissionOutcome.ADMIT_WITH_EVICTION,
        )


def read_system_ram_mb() -> tuple[int, int, bool]:
    """Read actual host physical RAM (total_mb, free_mb, ok) using stdlib only."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    int(stat.ullTotalPhys // (1024 * 1024)),
                    int(stat.ullAvailPhys // (1024 * 1024)),
                    True,
                )
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = parts[1].strip().split()[0]
                        if num.isdigit():
                            vals[parts[0].strip()] = int(num)
                total_kb = vals.get("MemTotal", 0)
                avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
                if total_kb > 0:
                    return (total_kb // 1024, avail_kb // 1024, True)
            if hasattr(os, "sysconf"):
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                avail_pages = os.sysconf("SC_AVPHYS_PAGES")
                if pages > 0 and page_size > 0:
                    return (
                        int((pages * page_size) // (1024 * 1024)),
                        int((max(0, avail_pages) * page_size) // (1024 * 1024)),
                        True,
                    )
    except Exception:
        pass
    return (0, 0, False)


class ResourceProbe(Protocol):
    def sample(self) -> ResourceSnapshot: ...


class MockResourceProbe:
    """Explicit deterministic mock probe for tests and GPU-free demos."""

    def __init__(
        self,
        total_vram_mb: int = 8192,
        free_vram_mb: int = 7200,
        total_ram_mb: int = 16384,
        free_ram_mb: int = 10240,
        *,
        gpu_available: bool = True,
        probe_ok: bool = True,
        error: str = "",
    ):
        self.total_vram_mb = total_vram_mb
        self.free_vram_mb = free_vram_mb
        self.total_ram_mb = total_ram_mb
        self.free_ram_mb = free_ram_mb
        self.gpu_available = gpu_available
        self.probe_ok = probe_ok
        self.error = error

    def sample(self) -> ResourceSnapshot:
        return ResourceSnapshot(
            total_vram_mb=self.total_vram_mb if self.gpu_available else 0,
            free_vram_mb=self.free_vram_mb if self.gpu_available else 0,
            reserved_vram_mb=0,
            total_ram_mb=self.total_ram_mb,
            free_ram_mb=self.free_ram_mb,
            reserved_ram_mb=0,
            device_id="mock:0" if self.gpu_available else "cpu",
            source="mock",
            gpu_available=self.gpu_available,
            probe_ok=self.probe_ok,
            error=self.error,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


class StatefulFakeProbe:
    """Stateful GPU/RAM probe that accurately reflects load/unload & external process allocations."""

    def __init__(
        self,
        total_vram_mb: int = 8192,
        external_vram_mb: int = 512,
        total_ram_mb: int = 16384,
        external_ram_mb: int = 4096,
        *,
        gpu_available: bool = True,
    ):
        self.total_vram_mb = total_vram_mb
        self.external_vram_mb = external_vram_mb
        self.total_ram_mb = total_ram_mb
        self.external_ram_mb = external_ram_mb
        self.gpu_available = gpu_available
        self.loaded_vram: dict[tuple[str, str], int] = {}
        self.probe_ok = True
        self.error = ""

    def allocate_model(self, model_key: tuple[str, str], vram_mb: int) -> None:
        self.loaded_vram[model_key] = vram_mb

    def free_model(self, model_key: tuple[str, str]) -> None:
        self.loaded_vram.pop(model_key, None)

    @property
    def used_vram_mb(self) -> int:
        return self.external_vram_mb + sum(self.loaded_vram.values())

    def sample(self) -> ResourceSnapshot:
        free_v = max(0, self.total_vram_mb - self.used_vram_mb) if self.gpu_available else 0
        free_r = max(0, self.total_ram_mb - self.external_ram_mb)
        return ResourceSnapshot(
            total_vram_mb=self.total_vram_mb if self.gpu_available else 0,
            free_vram_mb=free_v,
            reserved_vram_mb=0,
            total_ram_mb=self.total_ram_mb,
            free_ram_mb=free_r,
            reserved_ram_mb=0,
            device_id="fake-gpu:0" if self.gpu_available else "cpu",
            source="stateful_fake",
            gpu_available=self.gpu_available,
            probe_ok=self.probe_ok,
            error=self.error,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


class CpuOnlyProbe:
    """Real OS RAM probe for CPU-only hosts (explicitly reports gpu_available=False)."""

    def __init__(self, total_ram_mb: int | None = None, free_ram_mb: int | None = None):
        self._override_total = total_ram_mb
        self._override_free = free_ram_mb

    def sample(self) -> ResourceSnapshot:
        if self._override_total is not None and self._override_free is not None:
            total_r, free_r, ok = self._override_total, self._override_free, True
        else:
            total_r, free_r, ok = read_system_ram_mb()
        return ResourceSnapshot(
            total_vram_mb=0,
            free_vram_mb=0,
            reserved_vram_mb=0,
            total_ram_mb=total_r,
            free_ram_mb=free_r,
            reserved_ram_mb=0,
            device_id="cpu",
            source="cpu",
            gpu_available=False,
            probe_ok=ok,
            error="" if ok else "Host RAM ölçümü okunamadı.",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )


class NvidiaSmiProbe:
    """Real NVIDIA GPU + OS RAM probe via nvidia-smi with explicit failure reporting."""

    def __init__(self, device_index: int = 0):
        self.device_index = max(0, int(device_index))

    def sample(self) -> ResourceSnapshot:
        total_r, free_r, ram_ok = read_system_ram_mb()
        if not shutil.which("nvidia-smi"):
            return ResourceSnapshot(
                total_vram_mb=0,
                free_vram_mb=0,
                reserved_vram_mb=0,
                total_ram_mb=total_r,
                free_ram_mb=free_r,
                reserved_ram_mb=0,
                device_id=f"gpu:{self.device_index}",
                source="nvidia-smi",
                gpu_available=False,
                probe_ok=False,
                error="nvidia-smi bulunamadı.",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip().splitlines()
            if not out:
                raise RuntimeError("nvidia-smi boş yanıt döndü.")
            parts = [int(p.strip()) for p in out[0].split(",")]
            return ResourceSnapshot(
                total_vram_mb=parts[0],
                free_vram_mb=parts[1],
                reserved_vram_mb=0,
                total_ram_mb=total_r,
                free_ram_mb=free_r,
                reserved_ram_mb=0,
                device_id=f"gpu:{self.device_index}",
                source="nvidia-smi",
                gpu_available=parts[0] > 0,
                probe_ok=ram_ok,
                error="" if ram_ok else "RAM ölçümü alınamadı.",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        except Exception as exc:
            return ResourceSnapshot(
                total_vram_mb=0,
                free_vram_mb=0,
                reserved_vram_mb=0,
                total_ram_mb=total_r,
                free_ram_mb=free_r,
                reserved_ram_mb=0,
                device_id=f"gpu:{self.device_index}",
                source="nvidia-smi",
                gpu_available=False,
                probe_ok=False,
                error=f"nvidia-smi hatası: {exc}",
                timestamp=datetime.now(timezone.utc).isoformat(),
            )


class AutoSystemProbe:
    """Default real-system probe: uses NvidiaSmiProbe if available, else CpuOnlyProbe (never fakes 8 GB)."""

    def __init__(self, device_index: int = 0):
        self._gpu_probe = NvidiaSmiProbe(device_index=device_index)
        self._cpu_probe = CpuOnlyProbe()

    def sample(self) -> ResourceSnapshot:
        if shutil.which("nvidia-smi"):
            return self._gpu_probe.sample()
        return self._cpu_probe.sample()


class ResourceManager:
    """Tracks real device capacity, active workspace leases, owned resident models, and eviction-aware admission."""

    def __init__(
        self,
        probe: ResourceProbe | None = None,
        *,
        vram_safety_margin_mb: int = 512,
        ram_safety_margin_mb: int = 1024,
        disk_admission_supported: bool = False,
    ):
        self.probe = probe or AutoSystemProbe()
        self.vram_safety_margin_mb = _validate_non_negative_int(vram_safety_margin_mb, "vram_safety_margin_mb")
        self.ram_safety_margin_mb = _validate_non_negative_int(ram_safety_margin_mb, "ram_safety_margin_mb")
        self.disk_admission_supported = disk_admission_supported
        self._leases: dict[str, ResourceSpec] = {}
        self._residency: dict[tuple[str, str], ModelResidency] = {}
        # Owned models include LOADING / RESIDENT / UNLOADING / FAILED models until verified UNLOADED (V3-GF-04)
        self._owned_models: dict[tuple[str, str], int] = {}
        self._owned_resident_vram: dict[tuple[str, str], int] = {}

    def snapshot(self) -> ResourceSnapshot:
        raw = self.probe.sample()
        res_v = sum(spec.effective_workspace_vram_mb for spec in self._leases.values())
        res_r = sum(spec.ram_mb for spec in self._leases.values())
        return ResourceSnapshot(
            total_vram_mb=raw.total_vram_mb,
            free_vram_mb=raw.free_vram_mb,
            reserved_vram_mb=res_v,
            total_ram_mb=raw.total_ram_mb,
            free_ram_mb=raw.free_ram_mb,
            reserved_ram_mb=res_r,
            device_id=raw.device_id,
            source=raw.source,
            gpu_available=raw.gpu_available,
            probe_ok=raw.probe_ok,
            error=raw.error,
            timestamp=raw.timestamp or datetime.now(timezone.utc).isoformat(),
        )

    def plan_admission(
        self,
        spec: ResourceSpec,
        model_key: tuple[str, str],
        snap: ResourceSnapshot | None = None,
    ) -> AdmissionPlan:
        """Decide admission considering owned resident models (evictable) vs external usage (non-evictable)."""
        if spec.disk_mb > 0 and not self.disk_admission_supported:
            return AdmissionPlan(
                AdmissionOutcome.UNSUPPORTED_DISK,
                reason=f"Disk admission desteklenmiyor ({spec.disk_mb} MB istendi).",
            )
        snap = snap or self.snapshot()
        if not snap.probe_ok:
            return AdmissionPlan(
                AdmissionOutcome.PROBE_UNAVAILABLE,
                reason=snap.error or "Kaynak telemetrisi okunamadı.",
            )

        needs_vram = spec.effective_load_peak_vram_mb > 0
        resident = model_key in self._owned_resident_vram and self.residency(model_key) == ModelResidency.RESIDENT
        if needs_vram:
            if spec.device == "cpu" or not snap.gpu_available:
                return AdmissionPlan(
                    AdmissionOutcome.PERMANENT_IMPOSSIBLE,
                    reason=f"GPU gerektiren görev ({spec.effective_load_peak_vram_mb} MB VRAM) GPU olmayan ortamda çalıştırılamaz.",
                )
            usable_total_vram = max(0, snap.total_vram_mb - self.vram_safety_margin_mb)
            required = spec.effective_workspace_vram_mb if resident else spec.effective_load_peak_vram_mb
            if required > usable_total_vram:
                return AdmissionPlan(
                    AdmissionOutcome.PERMANENT_IMPOSSIBLE,
                    reason=f"Görev GPU kapasitesini aşıyor ({required} > {usable_total_vram} MB).",
                )

        if spec.ram_mb > 0:
            usable_total_ram = max(0, snap.total_ram_mb - self.ram_safety_margin_mb)
            if spec.ram_mb > usable_total_ram:
                return AdmissionPlan(
                    AdmissionOutcome.PERMANENT_IMPOSSIBLE,
                    reason=f"Görev sistem RAM kapasitesini aşıyor ({spec.ram_mb} > {usable_total_ram} MB).",
                )
            if snap.available_ram_mb - self.ram_safety_margin_mb < spec.ram_mb:
                return AdmissionPlan(
                    AdmissionOutcome.TEMPORARY_PRESSURE,
                    reason=f"Yetersiz boş RAM ({snap.available_ram_mb} MB boş, {spec.ram_mb} MB + {self.ram_safety_margin_mb} MB marj gerekli).",
                )

        if not needs_vram:
            return AdmissionPlan(AdmissionOutcome.ADMIT_FRESH, reason="cpu_task_fits")

        avail_after_margin = snap.available_vram_mb - self.vram_safety_margin_mb
        # Case 1: Model is already resident and owned by this manager -> only workspace VRAM is needed (no double counting!)
        if resident:
            if avail_after_margin >= spec.effective_workspace_vram_mb:
                return AdmissionPlan(AdmissionOutcome.ADMIT_RESIDENT, reason="resident_model_reuse")
            return AdmissionPlan(
                AdmissionOutcome.TEMPORARY_PRESSURE,
                reason=f"Resident model için çalışma alanı yetersiz ({avail_after_margin} < {spec.effective_workspace_vram_mb} MB).",
            )

        # Case 2: Fresh load fits directly without eviction
        if avail_after_margin >= spec.effective_load_peak_vram_mb:
            return AdmissionPlan(AdmissionOutcome.ADMIT_FRESH, reason="fresh_vram_fits")

        # Case 3: Evict owned resident models ONLY (external process VRAM is NEVER treated as reclaimable)
        owned_others = [
            (k, v) for k, v in self._owned_resident_vram.items()
            if k != model_key and self.residency(k) == ModelResidency.RESIDENT
        ]
        reclaimable = sum(v for _, v in owned_others)
        if avail_after_margin + reclaimable >= spec.effective_load_peak_vram_mb and owned_others:
            return AdmissionPlan(
                AdmissionOutcome.ADMIT_WITH_EVICTION,
                evict_models=tuple(k for k, _ in owned_others),
                reason=f"evict_{len(owned_others)}_owned_models",
            )

        return AdmissionPlan(
            AdmissionOutcome.TEMPORARY_PRESSURE,
            reason=(
                f"Boş VRAM ({snap.available_vram_mb} MB) + geri alınabilir owned VRAM ({reclaimable} MB) "
                f"- marj ({self.vram_safety_margin_mb} MB) < gereken ({spec.effective_load_peak_vram_mb} MB)."
            ),
        )

    def can_fit(self, spec: ResourceSpec, snap: ResourceSnapshot | None = None, model_key: tuple[str, str] = ("", "")) -> bool:
        return self.plan_admission(spec, model_key, snap).admitted

    def try_reserve(self, lease_id: str, spec: ResourceSpec) -> bool:
        if lease_id in self._leases:
            if self._leases[lease_id] != spec:
                raise ValueError(f"Çakışan lease kimliği '{lease_id}' farklı kaynak isteğiyle yeniden kullanılamaz.")
            return True
        snap = self.snapshot()
        if not snap.probe_ok:
            return False
        if spec.effective_workspace_vram_mb > 0:
            if snap.available_vram_mb - self.vram_safety_margin_mb < spec.effective_workspace_vram_mb:
                return False
        if spec.ram_mb > 0:
            if snap.available_ram_mb - self.ram_safety_margin_mb < spec.ram_mb:
                return False
        self._leases[lease_id] = spec
        return True

    def release(self, lease_id: str) -> None:
        self._leases.pop(lease_id, None)

    def active_leases(self) -> dict[str, ResourceSpec]:
        return dict(self._leases)

    def set_residency(self, model_key: tuple[str, str], state: ModelResidency, *, owned_vram_mb: int | None = None) -> None:
        self._residency[model_key] = state
        if state == ModelResidency.LOADING:
            est = max(0, int(owned_vram_mb)) if owned_vram_mb is not None else self._owned_models.get(model_key, 0)
            self._owned_models[model_key] = est
        elif state == ModelResidency.RESIDENT:
            est = max(0, int(owned_vram_mb)) if owned_vram_mb is not None else self._owned_models.get(model_key, 0)
            self._owned_models[model_key] = est
            self._owned_resident_vram[model_key] = est
        elif state in (ModelResidency.UNKNOWN, ModelResidency.UNLOADING, ModelResidency.FAILED):
            # Keep the ownership handle until the model is confirmed unloaded.
            self._owned_resident_vram.pop(model_key, None)
            if owned_vram_mb is not None:
                self._owned_models[model_key] = max(0, int(owned_vram_mb))
        elif state == ModelResidency.UNLOADED:
            self._owned_resident_vram.pop(model_key, None)
            self._owned_models.pop(model_key, None)

    def residency(self, model_key: tuple[str, str]) -> ModelResidency:
        return self._residency.get(model_key, ModelResidency.UNLOADED)

    def resident_models(self) -> set[tuple[str, str]]:
        return {k for k, v in self._residency.items() if v == ModelResidency.RESIDENT}

    def owned_resident_vram(self) -> dict[tuple[str, str], int]:
        return dict(self._owned_resident_vram)

    def owned_models(self) -> dict[tuple[str, str], int]:
        """All models currently owned by GPUFlow (including partial-load or failed-unload models requiring cleanup)."""
        return dict(self._owned_models)

    def release_ownership(self, model_key: tuple[str, str]) -> None:
        self.set_residency(model_key, ModelResidency.UNKNOWN)
        self._owned_models.pop(model_key, None)
