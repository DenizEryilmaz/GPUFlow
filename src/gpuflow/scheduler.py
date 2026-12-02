"""Engine Adapter protocol, 3 comparable scheduler policies, and execution runner (SF-104, SF-203, SF-204)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .checkpoints import StageCheckpointStore, manifest_digest
from .graph import TaskGraph, TaskSpec
from .resources import ModelResidency, ResourceManager, ResourceSnapshot, ResourceSpec
from .telemetry import TelemetryRecorder


class EngineAdapter(Protocol):
    name: str

    def health(self) -> bool: ...
    def capabilities(self) -> set[str]: ...
    def estimate_resources(self, task: TaskSpec) -> ResourceSpec: ...
    def load(self, model: str) -> float: ...
    def execute(self, task: TaskSpec) -> dict[str, Any]: ...
    def unload(self, model: str) -> float: ...
    def cancel(self, task_id: str) -> None: ...


class MockEngineAdapter:
    """Deterministic in-memory engine adapter for unit tests, fault injection, and mock benchmarks."""

    def __init__(
        self,
        name: str = "mock",
        *,
        load_sec: float = 0.0,
        exec_sec: float = 0.0,
        unload_sec: float = 0.0,
        fail_tasks: dict[str, Exception] | None = None,
        on_execute: Callable[[TaskSpec], dict[str, Any]] | None = None,
    ):
        self.name = name
        self.load_sec = load_sec
        self.exec_sec = exec_sec
        self.unload_sec = unload_sec
        self.fail_tasks = dict(fail_tasks or {})
        self.on_execute = on_execute
        self.loaded_models: set[str] = set()
        self.load_count = 0
        self.unload_count = 0
        self.executed_ids: list[str] = []

    def health(self) -> bool:
        return True

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        if model not in self.loaded_models:
            self.loaded_models.add(model)
            self.load_count += 1
            return self.load_sec
        return 0.0

    def execute(self, task: TaskSpec) -> dict[str, Any]:
        if task.id in self.fail_tasks:
            err = self.fail_tasks.pop(task.id)
            raise err
        self.executed_ids.append(task.id)
        if self.on_execute:
            return self.on_execute(task)
        return {"ok": True, "task_id": task.id}

    def unload(self, model: str) -> float:
        if model in self.loaded_models:
            self.loaded_models.remove(model)
            self.unload_count += 1
            return self.unload_sec
        return 0.0

    def cancel(self, task_id: str) -> None:
        pass


@dataclass(frozen=True)
class SchedulerDecision:
    task: TaskSpec
    reason: str
    score: float


class SchedulerPolicy(Protocol):
    name: str

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None: ...


class SequentialPolicy:
    """Baseline 1: Strict scene/timeline order."""

    name = "sequential"

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None:
        eligible = [t for t in ready if resources.can_fit(t.resources, snap)]
        if not eligible:
            return None
        chosen = min(eligible, key=lambda t: (t.timeline_index, t.id))
        return SchedulerDecision(task=chosen, reason="sequential_timeline_order", score=0.0)


STAGE_RANK = {"audio": 0, "prompt": 0, "keyframe": 1, "first_frame": 1, "last_frame": 1, "video": 2, "clip": 2, "assembly": 3}
ENGINE_RANK = {"still-motion": 0, "ffmpeg": 0, "lipsync": 1, "ltxv-distilled": 2, "freevideo-h3": 3}


class StageBatchingPolicy:
    """Baseline 2: ShortsFlow's 3-phase stage batching (audio -> keyframe -> engine-grouped video)."""

    name = "stage_batching"

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None:
        eligible = [t for t in ready if resources.can_fit(t.resources, snap)]
        if not eligible:
            return None
        chosen = min(
            eligible,
            key=lambda t: (
                STAGE_RANK.get(t.stage, 5),
                ENGINE_RANK.get(t.engine, 5),
                t.model_key,
                t.timeline_index,
                t.id,
            ),
        )
        return SchedulerDecision(task=chosen, reason=f"stage_batch:{chosen.stage}:{chosen.engine}", score=0.0)


class ResourceAwarePolicy:
    """Resource-aware greedy policy optimizing residency, switch cost, priority, and fairness aging."""

    name = "resource_aware"

    def __init__(
        self,
        *,
        priority_weight: float = 1.0,
        aging_weight: float = 0.05,
        residency_weight: float = 10.0,
        switch_weight: float = 0.5,
    ):
        self.priority_weight = priority_weight
        self.aging_weight = aging_weight
        self.residency_weight = residency_weight
        self.switch_weight = switch_weight

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None:
        eligible = [t for t in ready if resources.can_fit(t.resources, snap)]
        if not eligible:
            return None

        resident = resources.resident_models()
        best_task: TaskSpec | None = None
        best_score = float("-inf")
        best_reason = ""

        for task in eligible:
            is_resident = task.model_key in resident
            wait_s = wait_seconds.get(task.id, 0.0)
            switch_cost = 0.0 if is_resident else max(1.0, task.estimated_load_sec)
            score = (
                self.priority_weight * float(task.priority)
                + self.aging_weight * wait_s
                + (self.residency_weight if is_resident else 0.0)
                - self.switch_weight * switch_cost
            )
            if (
                best_task is None
                or score > best_score
                or (score == best_score and (task.timeline_index, task.id) < (best_task.timeline_index, best_task.id))
            ):
                best_task = task
                best_score = score
                best_reason = "resident_hit" if is_resident else f"switch_to:{task.model_key}"

        assert best_task is not None
        return SchedulerDecision(task=best_task, reason=best_reason, score=round(best_score, 4))


@dataclass
class ExecutionReport:
    policy: str
    status: str
    execution_order: list[str]
    timeline_order: list[str]
    results: dict[str, Any] = field(default_factory=dict)
    failed_tasks: dict[str, str] = field(default_factory=dict)
    model_switches: int = 0
    cache_hits: int = 0
    wall_sec: float = 0.0
    scheduler_overhead_sec: float = 0.0


class ExecutionRunner:
    """Executes a validated TaskGraph with pluggable policy, engine adapters, checkpoints & telemetry."""

    def __init__(
        self,
        engines: dict[str, EngineAdapter],
        policy: SchedulerPolicy,
        resources: ResourceManager | None = None,
        checkpoints: StageCheckpointStore | None = None,
        telemetry: TelemetryRecorder | None = None,
        *,
        job_id: str = "local-job",
        single_gpu_exclusive: bool = True,
    ):
        self.engines = engines
        self.policy = policy
        self.resources = resources or ResourceManager()
        self.checkpoints = checkpoints
        self.telemetry = telemetry or TelemetryRecorder()
        self.job_id = job_id
        self.single_gpu_exclusive = single_gpu_exclusive

    def run(self, graph: TaskGraph) -> ExecutionReport:
        t_start = time.monotonic()
        completed: set[str] = set()
        failed: dict[str, str] = {}
        results: dict[str, Any] = {}
        exec_order: list[str] = []
        ready_since: dict[str, float] = {}
        active_gpu_model: tuple[str, str] | None = None  # (engine_name, model_name)
        model_switches = 0
        cache_hits = 0
        sched_overhead = 0.0

        all_tasks = graph.tasks()
        while len(completed) + len(failed) < len(all_tasks):
            now_mono = time.monotonic()
            ready = graph.ready_tasks(completed, excluded=set(failed))
            if not ready:
                # Remaining tasks are blocked by failed upstream dependencies
                break
            for t in ready:
                ready_since.setdefault(t.id, now_mono)
            waits = {t.id: now_mono - ready_since[t.id] for t in ready}

            # Early rejection of tasks that permanently exceed device capacity
            for t in list(ready):
                if self.resources.exceeds_device_capacity(t.resources):
                    failed[t.id] = f"Görev cihaz kapasitesini aşıyor ({t.resources.vram_mb} MB VRAM)."
                    self.telemetry.record(
                        job_id=self.job_id,
                        task_id=t.id,
                        engine=t.engine,
                        model=t.model,
                        policy=self.policy.name,
                        status="failed",
                        error_code="CAPACITY_EXCEEDED",
                    )
                    ready.remove(t)
            if not ready:
                continue

            t_sched = time.monotonic()
            snap = self.resources.snapshot()
            decision = self.policy.select_next(ready, self.resources, snap, waits)
            sched_overhead += time.monotonic() - t_sched

            if decision is None:
                # Temporary admission failure
                for t in ready:
                    failed[t.id] = "Kaynak yetersiz (admission rejected)."
                break

            task = decision.task
            manifest_sha = manifest_digest({
                "id": task.id,
                "engine": task.engine,
                "model": task.model,
                "payload": task.payload,
            })

            # Stage checkpoint hit check (SF-103)
            if self.checkpoints and self.checkpoints.is_valid(task.id, manifest_sha):
                completed.add(task.id)
                exec_order.append(task.id)
                cache_hits += 1
                results[task.id] = {"cached": True, "task_id": task.id}
                self.telemetry.record(
                    job_id=self.job_id,
                    task_id=task.id,
                    engine=task.engine,
                    model=task.model,
                    policy=self.policy.name,
                    status="completed",
                    decision_reason="checkpoint_hit",
                    cache_hit=True,
                )
                continue

            adapter = self.engines.get(task.engine)
            if adapter is None:
                failed[task.id] = f"Motor adaptörü bulunamadı: {task.engine}"
                continue

            unload_sec = 0.0
            load_sec = 0.0
            switched = False

            # Exclusive single-GPU handoff: unload previous GPU model before loading a different one
            if self.single_gpu_exclusive and task.resources.vram_mb > 0:
                desired = (task.engine, task.model)
                if active_gpu_model is not None and active_gpu_model != desired:
                    prev_eng, prev_mod = active_gpu_model
                    prev_adapter = self.engines.get(prev_eng)
                    if prev_adapter is not None:
                        self.resources.set_residency(f"{prev_eng}:{prev_mod}", ModelResidency.UNLOADING)
                        unload_sec = prev_adapter.unload(prev_mod)
                        self.resources.set_residency(f"{prev_eng}:{prev_mod}", ModelResidency.UNLOADED)
                    active_gpu_model = None
                if active_gpu_model != desired:
                    self.resources.set_residency(task.model_key, ModelResidency.LOADING)
                    load_sec = adapter.load(task.model)
                    self.resources.set_residency(task.model_key, ModelResidency.RESIDENT)
                    active_gpu_model = desired
                    model_switches += 1
                    switched = True

            if not self.resources.try_reserve(task.id, task.resources):
                failed[task.id] = "Kaynak rezervasyonu alınamadı."
                continue

            t_exec = time.monotonic()
            try:
                res = adapter.execute(task)
                exec_sec = time.monotonic() - t_exec
                completed.add(task.id)
                exec_order.append(task.id)
                results[task.id] = res
                if self.checkpoints:
                    self.checkpoints.record_completed(
                        task.id,
                        manifest_sha,
                        artifact_path=res.get("artifact_path") if isinstance(res, dict) else None,
                        dependencies=list(task.depends_on),
                        duration_sec=exec_sec,
                        engine=task.engine,
                        model=task.model,
                    )
                self.telemetry.record(
                    job_id=self.job_id,
                    task_id=task.id,
                    engine=task.engine,
                    model=task.model,
                    policy=self.policy.name,
                    status="completed",
                    decision_reason=decision.reason,
                    queue_wait_sec=round(waits.get(task.id, 0.0), 4),
                    load_sec=round(load_sec, 4),
                    exec_sec=round(exec_sec, 4),
                    unload_sec=round(unload_sec, 4),
                    model_switch=switched,
                    peak_vram_mb=task.resources.vram_mb,
                )
            except Exception as exc:
                exec_sec = time.monotonic() - t_exec
                failed[task.id] = str(exc)
                self.telemetry.record(
                    job_id=self.job_id,
                    task_id=task.id,
                    engine=task.engine,
                    model=task.model,
                    policy=self.policy.name,
                    status="failed",
                    decision_reason=decision.reason,
                    exec_sec=round(exec_sec, 4),
                    model_switch=switched,
                    error_code=type(exc).__name__,
                )
            finally:
                self.resources.release(task.id)

        # Clean up final resident GPU model on exit
        if active_gpu_model is not None:
            prev_eng, prev_mod = active_gpu_model
            prev_adapter = self.engines.get(prev_eng)
            if prev_adapter is not None:
                prev_adapter.unload(prev_mod)
                self.resources.set_residency(f"{prev_eng}:{prev_mod}", ModelResidency.UNLOADED)

        status = "completed" if len(completed) == len(all_tasks) else "failed"
        return ExecutionReport(
            policy=self.policy.name,
            status=status,
            execution_order=exec_order,
            timeline_order=[t.id for t in graph.timeline_order()],
            results=results,
            failed_tasks=failed,
            model_switches=model_switches,
            cache_hits=cache_hits,
            wall_sec=round(time.monotonic() - t_start, 4),
            scheduler_overhead_sec=round(sched_overhead, 6),
        )
