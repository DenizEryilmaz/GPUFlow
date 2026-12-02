"""Structured JSONL telemetry recorder and Prometheus metrics exporter (SF-301)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
    model_switch: bool = False
    cache_hit: bool = False
    peak_vram_mb: int = 0
    error_code: str = ""


class TelemetryRecorder:
    """Appends structured JSONL execution records and summarizes run metrics."""

    def __init__(self, jsonl_path: Path | None = None):
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.events: list[TaskTelemetryEvent] = []

    def record(self, **kwargs: Any) -> TaskTelemetryEvent:
        evt = TaskTelemetryEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            **kwargs,
        )
        self.events.append(evt)
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(evt), ensure_ascii=False) + "\n")
        return evt

    def summary(self) -> dict[str, Any]:
        return {
            "total_tasks": len(self.events),
            "completed": sum(1 for e in self.events if e.status == "completed"),
            "failed": sum(1 for e in self.events if e.status == "failed"),
            "cache_hits": sum(1 for e in self.events if e.cache_hit),
            "model_switches": sum(1 for e in self.events if e.model_switch),
            "total_load_sec": round(sum(e.load_sec for e in self.events), 4),
            "total_exec_sec": round(sum(e.exec_sec for e in self.events), 4),
            "total_unload_sec": round(sum(e.unload_sec for e in self.events), 4),
            "peak_vram_mb": max((e.peak_vram_mb for e in self.events), default=0),
        }


def render_prometheus_metrics(store, data_root: Path) -> str:
    """Render Prometheus text exposition metrics without sensitive prompt/path labels."""
    counts: dict[str, int] = {}
    with store.connect() as db:
        for row in db.execute("SELECT status, count(*) AS cnt FROM jobs GROUP BY status").fetchall():
            counts[str(row["status"])] = int(row["cnt"])
    lines = [
        "# HELP shortsflow_jobs_total Number of jobs in SQLite store by status",
        "# TYPE shortsflow_jobs_total gauge",
    ]
    for status in ("queued", "running", "waiting_resource", "retry_wait", "cancel_requested", "completed", "failed", "cancelled"):
        lines.append(f'shortsflow_jobs_total{{status="{status}"}} {counts.get(status, 0)}')
    lines.append("# HELP shortsflow_info Static build info")
    lines.append("# TYPE shortsflow_info gauge")
    lines.append('shortsflow_info{version="1.0.0"} 1')
    return "\n".join(lines) + "\n"
