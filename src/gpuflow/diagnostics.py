"""Offline diagnostics for GPUFlow's structured task events."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any


def summarize_trace(path: Path) -> list[dict[str, Any]]:
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open(encoding="utf-8") as trace:
        for line in trace:
            if line.strip():
                event = json.loads(line)
                runs[event.get("run_id") or "legacy"].append(event)
    return [_summarize_run(run_id, events) for run_id, events in runs.items()]


def _summarize_run(run_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    task_events = [event for event in events if event.get("event_kind", "task") == "task"
                   and event.get("task_id") != "__cleanup__"]
    terminal = {event["task_id"]: event for event in task_events if event["status"] != "retry_wait"}
    statuses = Counter(event["status"] for event in terminal.values())
    finished = next((event for event in reversed(events) if event.get("event_kind") == "run"), {})
    cache_hits = sum(bool(event.get("cache_hit")) for event in terminal.values())

    def total(field: str) -> float:
        return round(sum(event.get(field) or 0 for event in events), 6)

    return {
        "run_id": run_id,
        "job_id": events[0].get("job_id"),
        "policy": events[0].get("policy"),
        "status": finished.get("status"),
        "makespan_sec": finished.get("elapsed_sec"),
        "task_statuses": dict(statuses),
        "cache_hit_ratio": cache_hits / statuses["completed"] if statuses["completed"] else None,
        "retry_count": sum(event["status"] == "retry_wait" for event in task_events),
        "dependency_critical_path": _critical_path(terminal) if finished.get("status") == "completed" else None,
        "admission_wait_sum_sec": total("queue_wait_sec"),
        "load_sum_sec": total("load_sec"),
        "execute_sum_sec": total("exec_sec"),
        "unload_sum_sec": total("unload_sec"),
        "checkpoint_sum_sec": total("checkpoint_sec"),
        "cleanup_failures": sum(event.get("error_code") == "CLEANUP_FAILED" for event in events),
        "probe_sources": sorted({event["probe_source"] for event in events if event.get("probe_source")}),
    }


def _critical_path(tasks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if any("parent_ids" not in event or event["status"] != "completed" for event in tasks.values()):
        return None
    dag = {task_id: event["parent_ids"] for task_id, event in tasks.items()}
    if any(parent not in tasks for parents in dag.values() for parent in parents):
        return None
    try:
        order = tuple(TopologicalSorter(dag).static_order())
    except CycleError:
        return None
    previous: dict[str, str | None] = {}
    time_to: dict[str, float] = {}
    for task_id in order:
        parent = max(dag[task_id], key=time_to.__getitem__, default=None)
        previous[task_id] = parent
        event = tasks[task_id]
        work = sum(event.get(field, 0) for field in ("load_sec", "exec_sec", "checkpoint_sec"))
        time_to[task_id] = (time_to[parent] if parent else 0) + work
    terminal = max(time_to, key=time_to.__getitem__, default=None)
    duration = time_to.get(terminal, 0.0)
    path = []
    while terminal is not None:
        path.append(terminal)
        terminal = previous[terminal]
    return {"task_ids": list(reversed(path)), "work_sec": round(duration, 6)}
