"""Task Dependency Graph (DAG) validation, readiness resolution, and plan preview (SF-202)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .resources import ResourceSpec


class GraphValidationError(ValueError):
    """Raised when a task dependency graph is malformed (cycle, missing dep, duplicate ID)."""


@dataclass(frozen=True)
class TaskSpec:
    id: str
    engine: str
    model: str
    stage: str = "generic"
    depends_on: tuple[str, ...] = ()
    resources: ResourceSpec = field(default_factory=ResourceSpec)
    priority: int = 0
    timeline_index: int = 0
    estimated_load_sec: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def model_key(self) -> str:
        return f"{self.engine}:{self.model}"


class TaskGraph:
    """Validated directed acyclic graph of execution tasks decoupled from scene timeline order."""

    def __init__(self, tasks: list[TaskSpec]):
        self._tasks: dict[str, TaskSpec] = {}
        self._order: list[str] = []
        for task in tasks:
            if not task.id or not task.id.strip():
                raise GraphValidationError("Görev kimliği (id) boş olamaz.")
            if task.id in self._tasks:
                raise GraphValidationError(f"Yinelenen görev kimliği: {task.id}")
            self._tasks[task.id] = task
            self._order.append(task.id)
        self._validate()

    def _validate(self) -> None:
        for tid, task in self._tasks.items():
            for dep in task.depends_on:
                if dep == tid:
                    raise GraphValidationError(f"Görev kendisine bağımlı olamaz: {tid}")
                if dep not in self._tasks:
                    raise GraphValidationError(f"Eksik bağımlılık: {tid} -> {dep}")

        # Kahn's algorithm cycle check
        in_deg = {tid: len(self._tasks[tid].depends_on) for tid in self._order}
        dependents: dict[str, list[str]] = {tid: [] for tid in self._order}
        for tid in self._order:
            for dep in self._tasks[tid].depends_on:
                dependents[dep].append(tid)

        queue = [tid for tid in self._order if in_deg[tid] == 0]
        visited = 0
        while queue:
            cur = queue.pop(0)
            visited += 1
            for nxt in dependents[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        if visited != len(self._order):
            raise GraphValidationError("Görev grafında döngüsel bağımlılık (cycle) tespit edildi.")

    def tasks(self) -> list[TaskSpec]:
        return [self._tasks[tid] for tid in self._order]

    def get(self, task_id: str) -> TaskSpec:
        return self._tasks[task_id]

    def ready_tasks(self, completed: set[str], excluded: set[str] | None = None) -> list[TaskSpec]:
        skip = excluded or set()
        return [
            self._tasks[tid]
            for tid in self._order
            if tid not in completed
            and tid not in skip
            and all(dep in completed for dep in self._tasks[tid].depends_on)
        ]

    def timeline_order(self) -> list[TaskSpec]:
        """Original presentation/assembly order independent of GPU execution order."""
        return sorted(self.tasks(), key=lambda t: (t.timeline_index, self._order.index(t.id)))

    def plan_preview(self) -> dict[str, Any]:
        tasks = self.tasks()
        peak_vram = max((t.resources.vram_mb for t in tasks), default=0)
        peak_ram = max((t.resources.ram_mb for t in tasks), default=0)
        distinct_models = sorted({t.model_key for t in tasks})
        return {
            "task_count": len(tasks),
            "distinct_models": distinct_models,
            "peak_vram_mb": peak_vram,
            "peak_ram_mb": peak_ram,
        }
