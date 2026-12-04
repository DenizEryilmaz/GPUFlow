"""Domain-agnostic structured JSONL telemetry recorder & event sink protocol (AUD-GF-009, 013)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


@dataclass
class TaskTelemetryEvent:
    timestamp: str
    job_id: str
    task_id: str
    engine: str
    model: str
    policy: str
    status: str
    attempt: int = 1
    decision_reason: str = ""
    queue_wait_sec: float = 0.0
    load_sec: float = 0.0
    exec_sec: float = 0.0
    unload_sec: float = 0.0
    model_load: bool = False
    model_switch: bool = False
    model_unload: bool = False
    cache_hit: bool = False
    estimated_vram_mb: int = 0
    observed_used_vram_mb: int | None = None
    observed_peak_vram_mb: int | None = None
    probe_source: str = ""
    error_code: str = ""
    run_id: str = ""
    event_kind: str = "task"
    elapsed_sec: float | None = None
    parent_ids: tuple[str, ...] = ()
    device: str = ""
    model_revision: str = ""
    checkpoint_sec: float = 0.0


class EventSink(Protocol):
    def emit(self, event: TaskTelemetryEvent) -> None: ...


class TelemetryRecorder:
    """Domain-agnostic JSONL telemetry sink separating estimated vs observed metrics."""

    def __init__(self, jsonl_path: Path | None = None, *, extra_sinks: list[EventSink] | None = None):
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.extra_sinks = list(extra_sinks or [])
        self.events: list[TaskTelemetryEvent] = []

    def record(self, **kwargs: Any) -> TaskTelemetryEvent:
        evt = TaskTelemetryEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            **kwargs,
        )
        self.events.append(evt)
        errors = []
        if self.jsonl_path is not None:
            try:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(asdict(evt), ensure_ascii=False) + "\n")
            except OSError as error:
                errors.append(f"JSONL: {type(error).__name__}")
        for sink in self.extra_sinks:
            try:
                sink.emit(evt)
            except Exception as error:
                errors.append(f"{type(sink).__name__}: {type(error).__name__}")
        if errors:
            raise RuntimeError("; ".join(errors))
        return evt

    def summary(self) -> dict[str, Any]:
        observed_vals = [e.observed_peak_vram_mb for e in self.events if e.observed_peak_vram_mb is not None]
        tasks = [e for e in self.events if e.event_kind == "task"]
        return {
            "total_events": len(self.events),
            "completed": sum(1 for e in tasks if e.status == "completed"),
            "failed": sum(1 for e in tasks if e.status == "failed"),
            "cancelled": sum(1 for e in tasks if e.status == "cancelled"),
            "blocked": sum(1 for e in tasks if e.status == "blocked"),
            "cache_hits": sum(1 for e in self.events if e.cache_hit),
            "model_loads": sum(1 for e in self.events if e.model_load),
            "model_switches": sum(1 for e in self.events if e.model_switch),
            "model_unloads": sum(1 for e in self.events if e.model_unload),
            "total_load_sec": round(sum(e.load_sec for e in self.events), 4),
            "total_exec_sec": round(sum(e.exec_sec for e in self.events), 4),
            "total_unload_sec": round(sum(e.unload_sec for e in self.events), 4),
            "max_estimated_vram_mb": max((e.estimated_vram_mb for e in self.events), default=0),
            "observed_peak_vram_mb": max(observed_vals) if observed_vals else None,
        }
