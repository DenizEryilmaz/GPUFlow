"""Stage-level checkpointing, manifest digest validation, and resume support (SF-103)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import os, uuid

def write_json_atomic(path_str: str, payload: dict, **kwargs) -> None:
    p = Path(path_str)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, **kwargs), encoding="utf-8")
    os.replace(tmp, p)



def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class StageCheckpoint:
    task_id: str
    manifest_sha256: str
    status: str
    attempt: int = 1
    artifact_path: str = ""
    artifact_sha256: str = ""
    dependencies: list[str] = field(default_factory=list)
    duration_sec: float = 0.0
    engine: str = ""
    model: str = ""
    updated_at: str = ""


class StageCheckpointStore:
    """Atomic JSON-backed per-job stage checkpoint store with digest verification."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._records: dict[str, StageCheckpoint] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for tid, item in (raw.get("stages") or {}).items():
                self._records[tid] = StageCheckpoint(**item)
        except (OSError, ValueError, TypeError):
            self._records = {}

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            str(self.path),
            {"version": 1, "stages": {tid: asdict(rec) for tid, rec in self._records.items()}},
            ensure_ascii=False,
            indent=2,
        )

    def get(self, task_id: str) -> StageCheckpoint | None:
        return self._records.get(task_id)

    def record_completed(
        self,
        task_id: str,
        manifest_sha: str,
        *,
        attempt: int = 1,
        artifact_path: Path | str | None = None,
        dependencies: list[str] | None = None,
        duration_sec: float = 0.0,
        engine: str = "",
        model: str = "",
    ) -> StageCheckpoint:
        art_str = ""
        art_sha = ""
        if artifact_path:
            p = Path(artifact_path)
            if not p.is_file():
                raise RuntimeError(f"Checkpoint artifact bulunamadı: {p}")
            art_str = str(p)
            art_sha = file_sha256(p)
        rec = StageCheckpoint(
            task_id=task_id,
            manifest_sha256=manifest_sha,
            status="completed",
            attempt=attempt,
            artifact_path=art_str,
            artifact_sha256=art_sha,
            dependencies=list(dependencies or []),
            duration_sec=round(float(duration_sec), 4),
            engine=engine,
            model=model,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self._records[task_id] = rec
        self._flush()
        return rec

    def is_valid(self, task_id: str, expected_manifest_sha: str) -> bool:
        rec = self._records.get(task_id)
        if rec is None or rec.status != "completed" or rec.manifest_sha256 != expected_manifest_sha:
            return False
        if rec.artifact_path:
            p = Path(rec.artifact_path)
            if not p.is_file():
                return False
            try:
                if file_sha256(p) != rec.artifact_sha256:
                    return False
            except OSError:
                return False
        return True

    def invalidate_downstream(self, changed_task_id: str) -> list[str]:
        """Invalidate changed_task_id and any downstream stages that transitively depend on it."""
        invalidated: list[str] = []
        queue = [changed_task_id]
        seen = set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            if cur in self._records:
                del self._records[cur]
                invalidated.append(cur)
            for tid, rec in list(self._records.items()):
                if cur in rec.dependencies and tid not in seen:
                    queue.append(tid)
        if invalidated:
            self._flush()
        return invalidated
