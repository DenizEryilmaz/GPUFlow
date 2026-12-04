"""Stage-level checkpointing with full TaskResult persistence & automatic digest invalidation (AUD-GF-005, 006, 018)."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .graph import TaskResult, TaskSpec

CHECKPOINT_SCHEMA_VERSION = 2


def write_json_atomic(path_str: str, payload: dict[str, Any], **kwargs: Any) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, **kwargs), encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    """Streaming SHA-256 digest (1 MB chunks, safe for large media files)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def task_manifest_sha(task: TaskSpec, parent_results: dict[str, TaskResult]) -> str:
    """Canonical manifest binding task config, model/adapter revision, input fingerprints, and upstream digests."""
    parent_digests = {
        dep: parent_results[dep].result_digest
        for dep in sorted(task.depends_on)
        if dep in parent_results
    }
    canonical = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "task_id": task.id,
        "stage": task.stage,
        "engine": task.engine,
        "model": task.model,
        "model_revision": task.model_revision,
        "adapter_version": task.adapter_version,
        "depends_on": list(task.depends_on),
        "payload": task.payload_copy(),
        "input_fingerprints": task.fingerprints_copy(),
        "parent_result_digests": parent_digests,
    }
    return manifest_digest(canonical)


@dataclass
class StageCheckpoint:
    task_id: str
    manifest_sha256: str
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    attempt: int = 1
    dependencies: list[str] = field(default_factory=list)
    duration_sec: float = 0.0
    engine: str = ""
    model: str = ""
    updated_at: str = ""


class StageCheckpointStore:
    """Atomic JSON-backed stage checkpoint store returning verified TaskResult objects on cache hit."""

    def __init__(self, path: Path, *, namespace: str = "default", artifact_root: Path | None = None):
        self.path = Path(path)
        self.namespace = namespace
        self.artifact_root = Path(artifact_root).resolve() if artifact_root is not None else None
        self._records: dict[str, StageCheckpoint] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if raw.get("schema_version") != CHECKPOINT_SCHEMA_VERSION or raw.get("namespace") != self.namespace:
                return
            for tid, item in (raw.get("stages") or {}).items():
                self._records[tid] = StageCheckpoint(**item)
        except (AttributeError, OSError, ValueError, TypeError):
            # Quarantine corrupt checkpoint file instead of silently hiding corruption (AUD-GF-018)
            quarantine = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex[:8]}.corrupt")
            try:
                os.replace(self.path, quarantine)
            except OSError:
                pass
            self._records = {}

    def _flush_records(self, records: dict[str, StageCheckpoint]) -> None:
        write_json_atomic(
            str(self.path),
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "namespace": self.namespace,
                "stages": {tid: asdict(rec) for tid, rec in records.items()},
            },
            ensure_ascii=False,
            indent=2,
        )

    def _flush(self) -> None:
        self._flush_records(self._records)

    def get(self, task_id: str) -> StageCheckpoint | None:
        return self._records.get(task_id)

    def _artifact_path(self, path: str) -> Path:
        artifact = Path(path).resolve()
        if self.artifact_root is not None and not artifact.is_relative_to(self.artifact_root):
            raise ValueError("Checkpoint artifact is outside the configured artifact root.")
        return artifact

    def record_completed(
        self,
        task_id: str,
        manifest_sha: str,
        result: TaskResult,
        *,
        attempt: int = 1,
        dependencies: list[str] | None = None,
        duration_sec: float = 0.0,
        engine: str = "",
        model: str = "",
    ) -> StageCheckpoint:
        if result.task_id != task_id:
            raise ValueError(f"TaskResult task_id uyumsuzluğu: beklenen '{task_id}', gelen '{result.task_id}'.")
        # Verify every declared artifact exists and matches its SHA-256 before committing!
        for name, ref in result.artifacts.items():
            p = self._artifact_path(ref.path)
            if not p.is_file():
                raise RuntimeError(f"Checkpoint artifact '{name}' bulunamadı: {p}")
            actual = file_sha256(p)
            if actual != ref.sha256:
                raise RuntimeError(f"Checkpoint artifact '{name}' digest uyuşmuyor: {p}")

        rec = StageCheckpoint(
            task_id=task_id,
            manifest_sha256=manifest_sha,
            status="completed",
            result=result.to_dict(),
            attempt=attempt,
            dependencies=list(dependencies or []),
            duration_sec=round(float(duration_sec), 4),
            engine=engine,
            model=model,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        # Copy-on-write commit: flush to disk BEFORE mutating in-memory records (V3-GF-02)
        next_records = {**self._records, task_id: rec}
        self._flush_records(next_records)
        self._records = next_records
        return rec

    def load_valid_result(self, task_id: str, expected_manifest_sha: str) -> TaskResult | None:
        """Return verified TaskResult on valid cache hit, or None on miss/corruption/tampering (V3-GF-01)."""
        rec = self._records.get(task_id)
        if rec is None or rec.task_id != task_id or rec.status != "completed" or rec.manifest_sha256 != expected_manifest_sha:
            return None
        try:
            task_result = TaskResult.from_dict(rec.result)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if task_result.task_id != task_id:
            return None
        for ref in task_result.artifacts.values():
            try:
                p = self._artifact_path(ref.path)
                if not p.is_file() or file_sha256(p) != ref.sha256:
                    return None
            except (OSError, ValueError, RuntimeError):
                return None
        return task_result

    def is_valid(self, task_id: str, expected_manifest_sha: str) -> bool:
        return self.load_valid_result(task_id, expected_manifest_sha) is not None

    def invalidate_downstream(self, changed_task_id: str) -> list[str]:
        next_records = dict(self._records)
        invalidated: list[str] = []
        queue = [changed_task_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            if cur in next_records:
                del next_records[cur]
                invalidated.append(cur)
            for tid, rec in list(next_records.items()):
                if cur in rec.dependencies and tid not in seen:
                    queue.append(tid)
        if invalidated:
            self._flush_records(next_records)
            self._records = next_records
        return invalidated
