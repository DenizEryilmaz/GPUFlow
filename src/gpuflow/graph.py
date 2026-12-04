"""Validated Task Dependency Graph (DAG), immutable TaskSpec, and typed TaskResult dataflow (AUD-GF-006, 015)."""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .resources import ResourceSpec


class GraphValidationError(ValueError):
    """Raised when a task dependency graph is malformed (cycle, missing dep, duplicate ID)."""


@dataclass(frozen=True)
class ArtifactRef:
    path: str
    sha256: str
    media_type: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256, "media_type": self.media_type}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ArtifactRef:
        return cls(
            path=str(raw["path"]),
            sha256=str(raw["sha256"]),
            media_type=str(raw.get("media_type", "")),
        )


@dataclass(frozen=True, init=False)
class TaskResult:
    """Serializable result whose public metadata and artifacts are detached snapshots."""

    task_id: str
    producer_model: str
    result_digest: str
    _metadata_json: str = field(repr=False)
    _artifacts: dict[str, ArtifactRef] = field(repr=False)

    def __init__(
        self,
        task_id: str,
        metadata: dict[str, Any] | None = None,
        artifacts: dict[str, ArtifactRef] | None = None,
        producer_model: str = "",
        result_digest: str = "",
    ) -> None:
        if not task_id or not str(task_id).strip():
            raise ValueError("TaskResult task_id boş olamaz.")
        meta_json = json.dumps(metadata if metadata is not None else {}, sort_keys=True, ensure_ascii=False)
        arts_copy = dict(artifacts or {})
        canonical = {
            "task_id": task_id,
            "metadata": json.loads(meta_json),
            "artifacts": {k: v.to_dict() for k, v in sorted(arts_copy.items())},
            "producer_model": producer_model,
        }
        computed_digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if result_digest and result_digest != computed_digest:
            raise ValueError(
                f"TaskResult '{task_id}' result_digest bütünlük doğrulaması başarısız "
                f"(beklenen={computed_digest[:12]}, gelen={result_digest[:12]})."
            )
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "producer_model", producer_model)
        object.__setattr__(self, "result_digest", computed_digest)
        object.__setattr__(self, "_metadata_json", meta_json)
        object.__setattr__(self, "_artifacts", arts_copy)

    @property
    def metadata(self) -> dict[str, Any]:
        return self.metadata_copy()

    @property
    def artifacts(self) -> dict[str, ArtifactRef]:
        return self.artifacts_copy()

    def metadata_copy(self) -> dict[str, Any]:
        return json.loads(self._metadata_json)

    def artifacts_copy(self) -> dict[str, ArtifactRef]:
        return dict(self._artifacts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "metadata": self.metadata_copy(),
            "artifacts": {k: v.to_dict() for k, v in self._artifacts.items()},
            "producer_model": self.producer_model,
            "result_digest": self.result_digest,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TaskResult:
        arts = {k: ArtifactRef.from_dict(v) for k, v in (raw.get("artifacts") or {}).items()}
        return cls(
            task_id=str(raw["task_id"]),
            metadata=dict(raw.get("metadata") or {}),
            artifacts=arts,
            producer_model=str(raw.get("producer_model", "")),
            result_digest=str(raw.get("result_digest", "")),
        )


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
    model_revision: str = ""
    adapter_version: str = ""
    input_fingerprints: dict[str, str] = field(default_factory=dict)
    max_retries: int = 0
    payload: dict[str, Any] = field(default_factory=dict)
    _payload_json: str = field(init=False, repr=False, compare=False)
    _fingerprints_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.id or not str(self.id).strip():
            raise GraphValidationError("Görev kimliği (id) boş olamaz.")
        if not self.engine or not str(self.engine).strip():
            raise GraphValidationError(f"Görev '{self.id}' için engine boş olamaz.")
        if not self.model or not str(self.model).strip():
            raise GraphValidationError(f"Görev '{self.id}' için model boş olamaz.")
        if not isinstance(self.estimated_load_sec, (int, float)) or isinstance(self.estimated_load_sec, bool) or not math.isfinite(self.estimated_load_sec) or self.estimated_load_sec < 0:
            raise ValueError(f"Görev '{self.id}' estimated_load_sec sonlu ve negatif olmayan bir sayı olmalıdır.")
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError(f"Görev '{self.id}' max_retries negatif olmayan tam sayı olmalıdır.")
        deps = tuple(self.depends_on)
        if len(set(deps)) != len(deps):
            raise GraphValidationError(f"Görev '{self.id}' yinelenen bağımlılık içeriyor: {deps}")
        object.__setattr__(self, "depends_on", deps)
        try:
            pj = json.dumps(self.payload, sort_keys=True, ensure_ascii=False)
            fj = json.dumps(self.input_fingerprints, sort_keys=True, ensure_ascii=False)
        except TypeError as exc:
            raise GraphValidationError(f"Görev '{self.id}' payload/fingerprints JSON serileştirilebilir olmalıdır.") from exc
        object.__setattr__(self, "_payload_json", pj)
        object.__setattr__(self, "_fingerprints_json", fj)
        object.__setattr__(self, "payload", json.loads(pj))
        object.__setattr__(self, "input_fingerprints", json.loads(fj))

    def payload_copy(self) -> dict[str, Any]:
        return json.loads(self._payload_json)

    def fingerprints_copy(self) -> dict[str, str]:
        return json.loads(self._fingerprints_json)

    @property
    def model_key(self) -> tuple[str, str]:
        """Structured collision-free (engine, model) key."""
        return (self.engine, self.model)


class TaskGraph:
    """Validated DAG with O(V+E) cycle check and transitive dependent queries."""

    def __init__(self, tasks: list[TaskSpec]):
        self._tasks: dict[str, TaskSpec] = {}
        self._order: list[str] = []
        self._dependents: dict[str, list[str]] = {}
        for task in tasks:
            if task.id in self._tasks:
                raise GraphValidationError(f"Yinelenen görev kimliği: {task.id}")
            self._tasks[task.id] = task
            self._order.append(task.id)
            self._dependents[task.id] = []
        self._validate()

    def _validate(self) -> None:
        in_deg: dict[str, int] = {}
        for tid in self._order:
            task = self._tasks[tid]
            in_deg[tid] = len(task.depends_on)
            for dep in task.depends_on:
                if dep == tid:
                    raise GraphValidationError(f"Görev kendisine bağımlı olamaz: {tid}")
                if dep not in self._tasks:
                    raise GraphValidationError(f"Eksik bağımlılık: {tid} -> {dep}")
                self._dependents[dep].append(tid)

        queue = deque(tid for tid in self._order if in_deg[tid] == 0)
        visited = 0
        while queue:
            cur = queue.popleft()
            visited += 1
            for nxt in self._dependents[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        if visited != len(self._order):
            raise GraphValidationError("Görev grafında döngüsel bağımlılık (cycle) tespit edildi.")

    def tasks(self) -> list[TaskSpec]:
        return [self._tasks[tid] for tid in self._order]

    def get(self, task_id: str) -> TaskSpec:
        return self._tasks[task_id]

    def dependents(self, task_id: str) -> list[str]:
        return list(self._dependents.get(task_id, ()))

    def transitive_dependents(self, task_id: str) -> set[str]:
        blocked: set[str] = set()
        q = deque(self._dependents.get(task_id, ()))
        while q:
            cur = q.popleft()
            if cur in blocked:
                continue
            blocked.add(cur)
            for nxt in self._dependents.get(cur, ()):
                if nxt not in blocked:
                    q.append(nxt)
        return blocked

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
        return sorted(self.tasks(), key=lambda t: (t.timeline_index, self._order.index(t.id)))

    def plan_preview(self) -> dict[str, Any]:
        tasks = self.tasks()
        peak_vram = max((t.resources.effective_load_peak_vram_mb for t in tasks), default=0)
        peak_ram = max((t.resources.ram_mb for t in tasks), default=0)
        distinct_models = sorted({f"{t.engine}:{t.model}" for t in tasks})
        return {
            "task_count": len(tasks),
            "distinct_models": distinct_models,
            "peak_vram_mb": peak_vram,
            "peak_ram_mb": peak_ram,
        }
