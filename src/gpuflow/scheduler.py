"""Engine adapters, 3 domain-agnostic scheduler policies, and hardened ExecutionRunner (AUD-GF-001..013)."""
from __future__ import annotations

import inspect
import time
from uuid import uuid4
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol

from .checkpoints import StageCheckpointStore, task_manifest_sha
from .graph import ArtifactRef, TaskGraph, TaskResult, TaskSpec
from .resources import (
    AdmissionOutcome,
    AdmissionPlan,
    ModelResidency,
    ResourceManager,
    ResourceSnapshot,
    ResourceSpec,
    StatefulFakeProbe,
)
from .states import (
    ResourceUnavailableError,
    TaskCancelledError,
    TaskFailure,
    TaskFailureKind,
)
from .telemetry import TelemetryRecorder


@dataclass(frozen=True)
class ExecutionContext:
    """Immutable execution context passed to EngineAdapter.execute(task, context)."""

    parent_results: dict[str, TaskResult] = field(default_factory=dict)
    cancel_check: Callable[[], bool] = lambda: False


class EngineAdapter(Protocol):
    name: str

    def health(self) -> bool: ...
    def capabilities(self) -> set[str]: ...
    def estimate_resources(self, task: TaskSpec) -> ResourceSpec: ...
    def load(self, model: str) -> float: ...
    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult | dict[str, Any]: ...
    def unload(self, model: str) -> float | None: ...
    def cancel(self, task_id: str) -> None: ...


class MockEngineAdapter:
    """Deterministic engine adapter supporting stateful VRAM simulation, parent dataflow, and fault injection."""

    def __init__(
        self,
        name: str = "mock",
        *,
        load_sec: float = 0.0,
        exec_sec: float = 0.0,
        unload_sec: float = 0.0,
        model_vram_map: dict[str, int] | None = None,
        stateful_probe: StatefulFakeProbe | None = None,
        fail_tasks: dict[str, Exception] | None = None,
        fail_load: dict[str, Exception] | None = None,
        partial_alloc_fail_load: dict[str, tuple[int, Exception]] | None = None,
        fail_unload: dict[str, Exception] | None = None,
        healthy: bool = True,
        lifecycle_mode: str = "eager",
        on_execute: Callable[[TaskSpec, ExecutionContext | None], TaskResult | dict[str, Any]] | None = None,
    ):
        self.name = name
        self.load_sec = load_sec
        self.exec_sec = exec_sec
        self.unload_sec = unload_sec
        self.model_vram_map = dict(model_vram_map or {})
        self.stateful_probe = stateful_probe
        self.fail_tasks = dict(fail_tasks or {})
        self.fail_load = dict(fail_load or {})
        self.partial_alloc_fail_load = dict(partial_alloc_fail_load or {})
        self.fail_unload = dict(fail_unload or {})
        self._healthy = healthy
        self.lifecycle_mode = lifecycle_mode
        self.on_execute = on_execute
        self.loaded_models: set[str] = set()
        self.load_count = 0
        self.unload_count = 0
        self.cancelled_ids: list[str] = []
        self.executed_ids: list[str] = []

    def health(self) -> bool:
        return self._healthy

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        if model in self.partial_alloc_fail_load:
            vram_mb, exc = self.partial_alloc_fail_load.pop(model)
            self.loaded_models.add(model)
            if self.stateful_probe is not None:
                self.stateful_probe.allocate_model((self.name, model), vram_mb)
            raise exc
        if model in self.fail_load:
            raise self.fail_load.pop(model)
        if model not in self.loaded_models:
            self.loaded_models.add(model)
            self.load_count += 1
            if self.stateful_probe is not None:
                self.stateful_probe.allocate_model((self.name, model), self.model_vram_map.get(model, 0))
            return self.load_sec
        return 0.0

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
        if task.id in self.fail_tasks:
            raise self.fail_tasks.pop(task.id)
        self.executed_ids.append(task.id)
        if self.on_execute:
            raw = self.on_execute(task, context)
            if isinstance(raw, TaskResult):
                return raw
            return _normalize_result(task, raw)
        parent_meta = {
            dep: res.metadata for dep, res in (context.parent_results.items() if context else ())
        }
        return TaskResult(
            task_id=task.id,
            metadata={"ok": True, "payload": task.payload_copy(), "parents": parent_meta},
            producer_model=f"{self.name}:{task.model}",
        )

    def unload(self, model: str) -> float:
        if model in self.fail_unload:
            raise self.fail_unload.pop(model)
        if model in self.loaded_models:
            self.loaded_models.remove(model)
            self.unload_count += 1
            if self.stateful_probe is not None:
                self.stateful_probe.free_model((self.name, model))
            return self.unload_sec
        return 0.0

    def cancel(self, task_id: str) -> None:
        self.cancelled_ids.append(task_id)


def _normalize_result(task: TaskSpec, raw: TaskResult | dict[str, Any]) -> TaskResult:
    if isinstance(raw, TaskResult):
        if raw.task_id != task.id:
            raise ValueError(f"Adapter yanlış task_id ile TaskResult döndü: beklenen '{task.id}', gelen '{raw.task_id}'.")
        return raw
    if not isinstance(raw, dict):
        return TaskResult(task_id=task.id, metadata={"value": raw}, producer_model=f"{task.engine}:{task.model}")
    artifacts: dict[str, ArtifactRef] = {}
    if isinstance(raw.get("artifacts"), dict):
        for k, v in raw["artifacts"].items():
            if isinstance(v, ArtifactRef):
                artifacts[k] = v
            elif isinstance(v, dict) and "path" in v and "sha256" in v:
                artifacts[k] = ArtifactRef.from_dict(v)
    meta = {k: v for k, v in raw.items() if k != "artifacts"}
    return TaskResult(
        task_id=task.id,
        metadata=meta,
        artifacts=artifacts,
        producer_model=f"{task.engine}:{task.model}",
    )


def _invoke_execute(adapter: EngineAdapter, task: TaskSpec, context: ExecutionContext) -> TaskResult | dict[str, Any]:
    sig = inspect.signature(adapter.execute)
    params = list(sig.parameters.values())
    if len(params) >= 2 or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return adapter.execute(task, context)
    return adapter.execute(task)  # type: ignore[call-arg]


@dataclass(frozen=True)
class SchedulerDecision:
    task: TaskSpec
    plan: AdmissionPlan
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
    """Baseline 1: Strict timeline order among eviction-eligible tasks."""

    name = "sequential"

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None:
        eligible = []
        for t in ready:
            plan = resources.plan_admission(t.resources, t.model_key, snap)
            if plan.admitted:
                eligible.append((t, plan))
        if not eligible:
            return None
        chosen, plan = min(eligible, key=lambda pair: (pair[0].timeline_index, pair[0].id))
        return SchedulerDecision(task=chosen, plan=plan, reason="sequential_timeline_order", score=0.0)


class StageBatchingPolicy:
    """Generic stage-batching policy parameterized by domain-supplied stage/engine ranks (AUD-GF-013)."""

    name = "stage_batching"

    def __init__(
        self,
        *,
        stage_rank: dict[str, int] | None = None,
        engine_rank: dict[str, int] | None = None,
    ):
        self.stage_rank = dict(stage_rank or {})
        self.engine_rank = dict(engine_rank or {})

    def select_next(
        self,
        ready: list[TaskSpec],
        resources: ResourceManager,
        snap: ResourceSnapshot,
        wait_seconds: dict[str, float],
    ) -> SchedulerDecision | None:
        eligible = []
        for t in ready:
            plan = resources.plan_admission(t.resources, t.model_key, snap)
            if plan.admitted:
                eligible.append((t, plan))
        if not eligible:
            return None
        chosen, plan = min(
            eligible,
            key=lambda pair: (
                self.stage_rank.get(pair[0].stage, 999),
                pair[0].stage,
                self.engine_rank.get(pair[0].engine, 999),
                pair[0].model_key,
                pair[0].timeline_index,
                pair[0].id,
            ),
        )
        return SchedulerDecision(
            task=chosen,
            plan=plan,
            reason=f"stage_batch:{chosen.stage}:{chosen.engine}",
            score=0.0,
        )


class ResourceAwarePolicy:
    """Eviction-aware greedy policy optimizing residency, switch cost, priority, and fairness aging."""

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
        resident = resources.resident_models()
        best: SchedulerDecision | None = None

        for task in ready:
            plan = resources.plan_admission(task.resources, task.model_key, snap)
            if not plan.admitted:
                continue
            is_resident = task.model_key in resident and plan.outcome == AdmissionOutcome.ADMIT_RESIDENT
            wait_s = wait_seconds.get(task.id, 0.0)
            switch_cost = 0.0 if is_resident else max(1.0, task.estimated_load_sec)
            score = (
                self.priority_weight * float(task.priority)
                + self.aging_weight * wait_s
                + (self.residency_weight if is_resident else 0.0)
                - self.switch_weight * switch_cost
            )
            reason = "resident_hit" if is_resident else f"{plan.outcome.value}:{task.engine}:{task.model}"
            if (
                best is None
                or score > best.score
                or (score == best.score and (task.timeline_index, task.id) < (best.task.timeline_index, best.task.id))
            ):
                best = SchedulerDecision(task=task, plan=plan, reason=reason, score=round(score, 4))
        return best


@dataclass
class ExecutionReport:
    policy: str
    status: str
    execution_order: list[str]
    timeline_order: list[str]
    results: dict[str, TaskResult] = field(default_factory=dict)
    completed_tasks: list[str] = field(default_factory=list)
    failed_tasks: dict[str, str] = field(default_factory=dict)
    failure_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    cancelled_tasks: list[str] = field(default_factory=list)
    blocked_tasks: dict[str, str] = field(default_factory=dict)
    cleanup_errors: list[str] = field(default_factory=list)
    degraded_telemetry: bool = False
    telemetry_errors: list[str] = field(default_factory=list)
    model_loads: int = 0
    model_switches: int = 0
    model_unloads: int = 0
    cache_hits: int = 0
    wall_sec: float = 0.0
    scheduler_overhead_sec: float = 0.0
    run_id: str = ""
    model_loads_complete: bool = True


def _classify_exception(exc: Exception) -> tuple[TaskFailureKind, str, bool]:
    if isinstance(exc, TaskCancelledError):
        return TaskFailureKind.CANCELLED, exc.code, False
    if isinstance(exc, TaskFailure):
        return exc.kind, exc.code, exc.retryable
    if isinstance(exc, TimeoutError):
        return TaskFailureKind.TIMEOUT, "TIMEOUT", True
    return TaskFailureKind.ADAPTER_ERROR, type(exc).__name__, False


class ExecutionRunner:
    """Executes a validated TaskGraph with eviction-aware admission, commit-before-complete, and full accounting."""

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
        max_wait_attempts: int = 2,
        wait_backoff_sec: float = 0.0,
    ):
        if not single_gpu_exclusive:
            raise ValueError("single_gpu_exclusive=False henüz desteklenmiyor; tek GPU yürütme lane'i zorunludur.")
        self.engines = engines
        self.policy = policy
        self.resources = resources or ResourceManager()
        self.checkpoints = checkpoints
        self.telemetry = telemetry or TelemetryRecorder()
        self.job_id = job_id
        self.single_gpu_exclusive = single_gpu_exclusive
        self.max_wait_attempts = max(0, int(max_wait_attempts))
        self.wait_backoff_sec = max(0.0, float(wait_backoff_sec))

    def run(
        self,
        graph: TaskGraph,
        *,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionReport:
        t_start = time.monotonic()
        run_id = uuid4().hex
        is_cancelled = cancel_check or (lambda: False)
        completed: set[str] = set()
        failed: dict[str, str] = {}
        failure_details: dict[str, dict[str, Any]] = {}
        cancelled: set[str] = set()
        blocked: dict[str, str] = {}
        results: dict[str, TaskResult] = {}
        exec_order: list[str] = []
        ready_since: dict[str, float] = {}
        wait_attempts: dict[str, int] = {}
        task_retries: dict[str, int] = {}
        cleanup_errors: list[str] = []
        telemetry_errors: list[str] = []

        had_gpu_model_loaded = False
        active_gpu_model: tuple[str, str] | None = None
        model_loads = 0
        model_switches = 0
        model_loads_complete = True
        model_unloads = 0
        cache_hits = 0
        sched_overhead = 0.0

        all_tasks = graph.tasks()
        tasks_by_id = {task.id: task for task in all_tasks}

        def _safe_telemetry(**kwargs: Any) -> None:
            """Isolate telemetry sink failures from task completion state (V3-GF-02)."""
            task = tasks_by_id.get(kwargs.get("task_id"))
            if task is not None:
                kwargs.update(parent_ids=task.depends_on, device=task.resources.device, model_revision=task.model_revision)
            try:
                self.telemetry.record(run_id=run_id, elapsed_sec=round(time.monotonic() - t_start, 6), **kwargs)
            except Exception as tel_exc:
                telemetry_errors.append(f"{kwargs.get('task_id', '?')}: {tel_exc}")

        def _record_failure(
            task_id: str,
            message: str,
            *,
            kind: TaskFailureKind,
            code: str,
            retryable: bool = False,
        ) -> None:
            failed[task_id] = message
            failure_details[task_id] = {
                "kind": kind.value,
                "code": code,
                "message": message,
                "retryable": retryable,
            }

        def _effective_spec(adapter: EngineAdapter, task: TaskSpec) -> ResourceSpec:
            try:
                est = adapter.estimate_resources(task)
                if isinstance(est, ResourceSpec):
                    return est
            except Exception:
                pass
            return task.resources

        def _mark_blocked_from(source_id: str, reason: str) -> None:
            for dep_id in graph.transitive_dependents(source_id):
                if dep_id not in completed and dep_id not in failed and dep_id not in cancelled and dep_id not in blocked:
                    blocked[dep_id] = f"Üst görev '{source_id}' başarısız/iptal ({reason})."
                    dep_t = graph.get(dep_id)
                    _safe_telemetry(
                        job_id=self.job_id,
                        task_id=dep_id,
                        engine=dep_t.engine,
                        model=dep_t.model,
                        policy=self.policy.name,
                        status="blocked",
                        error_code="UPSTREAM_BLOCKED",
                    )

        def _unload_model(model_key: tuple[str, str]) -> float | None:
            nonlocal active_gpu_model, model_unloads
            eng_name, mod_name = model_key
            adapter = self.engines.get(eng_name)
            self.resources.set_residency(model_key, ModelResidency.UNLOADING)
            try:
                if adapter is None:
                    raise RuntimeError(f"Missing adapter during cleanup: {eng_name}")
                duration = adapter.unload(mod_name)
                if duration is None:
                    self.resources.release_ownership(model_key)
                else:
                    self.resources.set_residency(model_key, ModelResidency.UNLOADED)
                    model_unloads += 1
                if active_gpu_model == model_key:
                    active_gpu_model = None
                return float(duration) if duration is not None else None
            except Exception:
                # Keep ownership handle so cleanup still retries/reports (V3-GF-04)
                self.resources.set_residency(model_key, ModelResidency.FAILED)
                raise

        try:
            while len(completed) + len(failed) + len(cancelled) + len(blocked) < len(all_tasks):
                terminated = completed | set(failed) | cancelled | set(blocked)

                if is_cancelled():
                    for t in all_tasks:
                        if t.id not in terminated:
                            cancelled.add(t.id)
                            _safe_telemetry(
                                job_id=self.job_id,
                                task_id=t.id,
                                engine=t.engine,
                                model=t.model,
                                policy=self.policy.name,
                                status="cancelled",
                                error_code="CANCELLED",
                            )
                    break

                ready = graph.ready_tasks(completed, excluded=set(failed) | cancelled | set(blocked))
                if not ready:
                    break

                # Step A: Cache-Before-Admission (AUD-GF-006) — valid cache hits work even without a GPU!
                cache_progressed = False
                if self.checkpoints is not None:
                    for t in list(ready):
                        parent_res = {dep: results[dep] for dep in t.depends_on if dep in results}
                        m_sha = task_manifest_sha(t, parent_res)
                        cached_res = self.checkpoints.load_valid_result(t.id, m_sha)
                        if cached_res is not None:
                            completed.add(t.id)
                            results[t.id] = cached_res
                            exec_order.append(t.id)
                            cache_hits += 1
                            cache_progressed = True
                            _safe_telemetry(
                                job_id=self.job_id,
                                task_id=t.id,
                                engine=t.engine,
                                model=t.model,
                                policy=self.policy.name,
                                status="completed",
                                decision_reason="checkpoint_hit",
                                cache_hit=True,
                            )
                if cache_progressed:
                    continue

                now_mono = time.monotonic()
                for t in ready:
                    ready_since.setdefault(t.id, now_mono)
                waits = {t.id: now_mono - ready_since[t.id] for t in ready}

                snap = self.resources.snapshot()

                # Early permanent rejection (oversized, CPU-only GPU task, unsupported disk, missing/unhealthy adapter)
                rejected_any = False
                effective_specs: dict[str, ResourceSpec] = {}
                for t in list(ready):
                    adapter = self.engines.get(t.engine)
                    if adapter is None:
                        _record_failure(t.id, f"Motor adaptörü bulunamadı: {t.engine}", kind=TaskFailureKind.PERMANENT, code="MISSING_ADAPTER")
                        _safe_telemetry(job_id=self.job_id, task_id=t.id, engine=t.engine, model=t.model,
                                        policy=self.policy.name, status="failed", error_code="MISSING_ADAPTER")
                        _mark_blocked_from(t.id, "MISSING_ADAPTER")
                        ready.remove(t)
                        rejected_any = True
                        continue
                    health_for_task = getattr(adapter, "health_for_task", None)
                    if not (health_for_task(t) if health_for_task else adapter.health()):
                        _record_failure(t.id, f"Motor adaptörü sağlıksız: {t.engine}", kind=TaskFailureKind.RETRYABLE_RESOURCE, code="ADAPTER_UNHEALTHY", retryable=True)
                        _safe_telemetry(job_id=self.job_id, task_id=t.id, engine=t.engine, model=t.model,
                                        policy=self.policy.name, status="failed", error_code="ADAPTER_UNHEALTHY")
                        _mark_blocked_from(t.id, "ADAPTER_UNHEALTHY")
                        ready.remove(t)
                        rejected_any = True
                        continue
                    spec = _effective_spec(adapter, t)
                    effective_specs[t.id] = spec
                    plan = self.resources.plan_admission(spec, t.model_key, snap)
                    if plan.outcome in (AdmissionOutcome.PERMANENT_IMPOSSIBLE, AdmissionOutcome.UNSUPPORTED_DISK):
                        _record_failure(t.id, plan.reason, kind=TaskFailureKind.PERMANENT, code=plan.outcome.value.upper())
                        _safe_telemetry(
                            job_id=self.job_id,
                            task_id=t.id,
                            engine=t.engine,
                            model=t.model,
                            policy=self.policy.name,
                            status="failed",
                            error_code=plan.outcome.value.upper(),
                            estimated_vram_mb=spec.effective_load_peak_vram_mb,
                            probe_source=snap.source,
                        )
                        _mark_blocked_from(t.id, plan.outcome.value)
                        ready.remove(t)
                        rejected_any = True
                if rejected_any and not ready:
                    continue

                estimated_ready = [
                    replace(t, resources=effective_specs[t.id]) if effective_specs[t.id] != t.resources else t
                    for t in ready
                ]
                t_sched = time.monotonic()
                decision = self.policy.select_next(estimated_ready, self.resources, snap, waits)
                sched_overhead += time.monotonic() - t_sched

                if decision is None:
                    if (
                        active_gpu_model is not None
                        and self.resources.residency(active_gpu_model) == ModelResidency.UNKNOWN
                        and any(t.resources.effective_load_peak_vram_mb > 0 for t in estimated_ready)
                    ):
                        pending_model = active_gpu_model
                        try:
                            released = _unload_model(pending_model)
                        except Exception as error:
                            cleanup_errors.append(f"{pending_model[0]}:{pending_model[1]} -> {error}")
                        else:
                            if released is not None:
                                _safe_telemetry(job_id=self.job_id, task_id="__cleanup__", engine=pending_model[0],
                                                model=pending_model[1], policy=self.policy.name, status="completed",
                                                event_kind="cleanup", decision_reason="unknown_residency_pressure",
                                                unload_sec=released, model_unload=True)
                            continue
                    # Temporary resource pressure or probe unavailability -> bounded wait instead of instant crash!
                    any_waiting = False
                    for t in ready:
                        wait_attempts[t.id] = wait_attempts.get(t.id, 0) + 1
                        if wait_attempts[t.id] <= self.max_wait_attempts:
                            any_waiting = True
                        else:
                            spec = effective_specs.get(t.id, t.resources)
                            plan = self.resources.plan_admission(spec, t.model_key, snap)
                            _record_failure(
                                t.id,
                                f"Kaynak bekleme sınırı aşıldı: {plan.reason}",
                                kind=TaskFailureKind.RETRYABLE_RESOURCE,
                                code=plan.outcome.value.upper(),
                                retryable=True,
                            )
                            _safe_telemetry(
                                job_id=self.job_id,
                                task_id=t.id,
                                engine=t.engine,
                                model=t.model,
                                policy=self.policy.name,
                                status="failed",
                                error_code=plan.outcome.value.upper(),
                                estimated_vram_mb=spec.effective_load_peak_vram_mb,
                                probe_source=snap.source,
                            )
                            _mark_blocked_from(t.id, plan.outcome.value)
                    if any_waiting:
                        if self.wait_backoff_sec > 0:
                            time.sleep(self.wait_backoff_sec)
                        continue
                    continue

                task = graph.get(decision.task.id)
                adapter = self.engines[task.engine]
                spec = effective_specs[task.id]
                lifecycle_mode = str(getattr(adapter, "lifecycle_mode", "eager") or "eager")
                parent_res = {dep: results[dep] for dep in task.depends_on if dep in results}
                manifest_sha = task_manifest_sha(task, parent_res)

                unload_sec = 0.0
                load_sec = 0.0
                exec_sec = 0.0
                checkpoint_sec = 0.0
                did_load = False
                did_switch = False
                did_unload = False
                leased = False
                observed_used_vram: int | None = None
                observed_peak_vram: int | None = None

                # Workspace-only lease prevents double counting resident model weights (AUD-GF-002)!
                workspace_lease_spec = ResourceSpec(
                    vram_mb=0,
                    model_vram_mb=0,
                    workspace_vram_mb=spec.effective_workspace_vram_mb,
                    ram_mb=spec.ram_mb,
                    device=spec.device,
                )

                try:
                    # Exclusive GPU eviction & model load
                    if spec.effective_load_peak_vram_mb > 0:
                        desired = task.model_key
                        evict_list = list(decision.plan.evict_models)
                        if active_gpu_model is not None and active_gpu_model != desired and active_gpu_model not in evict_list:
                            evict_list.append(active_gpu_model)
                        for ev_key in evict_list:
                            duration = _unload_model(ev_key)
                            if duration is not None:
                                unload_sec += duration
                                did_unload = True

                        # Refresh probe after eviction before loading new model!
                        if evict_list:
                            post_evict_snap = self.resources.snapshot()
                            recheck = self.resources.plan_admission(spec, desired, post_evict_snap)
                            if not recheck.admitted:
                                raise ResourceUnavailableError(
                                    f"Model boşaltma sonrası bellek geri kazanılamadı: {recheck.reason}",
                                    code="EVICTION_INCOMPLETE",
                                )

                        if active_gpu_model != desired:
                            # Register ownership BEFORE calling load() so partial-alloc failures get cleaned up (V3-GF-04)!
                            self.resources.set_residency(
                                desired,
                                ModelResidency.LOADING,
                                owned_vram_mb=spec.effective_model_vram_mb,
                            )
                            load_sec = float(adapter.load(task.model))
                            active_gpu_model = desired
                            if lifecycle_mode == "eager":
                                self.resources.set_residency(
                                    desired, ModelResidency.RESIDENT, owned_vram_mb=spec.effective_model_vram_mb
                                )
                                model_loads += 1
                                did_load = True
                                if had_gpu_model_loaded:
                                    model_switches += 1
                                    did_switch = True
                                had_gpu_model_loaded = True
                            else:
                                model_loads_complete = False

                        post_load_snap = self.resources.snapshot()
                        if post_load_snap.probe_ok and post_load_snap.gpu_available and post_load_snap.source not in ("mock", "stateful_fake"):
                            observed_used_vram = max(0, post_load_snap.total_vram_mb - post_load_snap.free_vram_mb)
                            observed_peak_vram = observed_used_vram

                    if not self.resources.try_reserve(task.id, workspace_lease_spec):
                        raise ResourceUnavailableError("Çalışma alanı (workspace) kaynak rezervasyonu alınamadı.", code="WORKSPACE_RESERVE_FAILED")
                    leased = True

                    if is_cancelled():
                        if "cancel" in adapter.capabilities():
                            adapter.cancel(task.id)
                        cancelled.add(task.id)
                        _mark_blocked_from(task.id, "CANCELLED")
                        continue

                    ctx = ExecutionContext(parent_results=parent_res, cancel_check=is_cancelled)
                    t_exec = time.monotonic()
                    raw_res = _invoke_execute(adapter, task, ctx)
                    exec_sec = time.monotonic() - t_exec

                    # Sample hardware VRAM again after execute to improve peak estimate (V3-GF-05)
                    if spec.effective_load_peak_vram_mb > 0:
                        post_exec_snap = self.resources.snapshot()
                        if post_exec_snap.probe_ok and post_exec_snap.gpu_available and post_exec_snap.source not in ("mock", "stateful_fake"):
                            post_exec_used = max(0, post_exec_snap.total_vram_mb - post_exec_snap.free_vram_mb)
                            observed_peak_vram = max(observed_peak_vram or 0, post_exec_used)
                        # Ephemeral subprocess engines release VRAM on process exit — never leave them marked RESIDENT!
                        if lifecycle_mode == "ephemeral":
                            self.resources.set_residency(task.model_key, ModelResidency.UNLOADED)
                            if active_gpu_model == task.model_key:
                                active_gpu_model = None
                        elif lifecycle_mode == "lazy":
                            inspect_residency = getattr(adapter, "resident_vram_mb", None)
                            resident_mb = inspect_residency(task.model) if inspect_residency else None
                            if resident_mb is None:
                                self.resources.set_residency(task.model_key, ModelResidency.UNKNOWN)
                            elif resident_mb > 0:
                                self.resources.set_residency(task.model_key, ModelResidency.RESIDENT, owned_vram_mb=resident_mb)
                            else:
                                self.resources.set_residency(task.model_key, ModelResidency.UNLOADED)
                                active_gpu_model = None

                    # Re-check cooperative cancellation AFTER execute and BEFORE checkpoint commit (V3-GF-03)
                    if is_cancelled():
                        cancelled.add(task.id)
                        _mark_blocked_from(task.id, "CANCELLED")
                        continue

                    task_result = _normalize_result(task, raw_res)

                    # Commit-before-complete (AUD-GF-011): checkpoint MUST succeed before marking completed!
                    if self.checkpoints is not None:
                        checkpoint_started = time.monotonic()
                        try:
                            self.checkpoints.record_completed(
                                task.id,
                                manifest_sha,
                                task_result,
                                attempt=task_retries.get(task.id, 0) + 1,
                                dependencies=list(task.depends_on),
                                duration_sec=exec_sec,
                                engine=task.engine,
                                model=task.model,
                            )
                        except Exception as cp_exc:
                            raise TaskFailure(
                                str(cp_exc),
                                kind=TaskFailureKind.CHECKPOINT_ERROR,
                                code="CHECKPOINT_COMMIT_ERROR",
                                retryable=False,
                            ) from cp_exc
                        finally:
                            checkpoint_sec = time.monotonic() - checkpoint_started

                    completed.add(task.id)
                    results[task.id] = task_result
                    exec_order.append(task.id)
                    _safe_telemetry(
                        job_id=self.job_id,
                        task_id=task.id,
                        engine=task.engine,
                        model=task.model,
                        policy=self.policy.name,
                        status="completed",
                        attempt=task_retries.get(task.id, 0) + 1,
                        decision_reason=decision.reason,
                        queue_wait_sec=round(waits.get(task.id, 0.0), 4),
                        load_sec=round(load_sec, 4),
                        exec_sec=round(exec_sec, 4),
                        unload_sec=round(unload_sec, 4),
                        checkpoint_sec=checkpoint_sec,
                        model_load=did_load,
                        model_switch=did_switch,
                        model_unload=did_unload,
                        estimated_vram_mb=spec.effective_load_peak_vram_mb,
                        observed_used_vram_mb=observed_used_vram,
                        observed_peak_vram_mb=observed_peak_vram,
                        probe_source=snap.source,
                    )
                except Exception as exc:
                    if spec.effective_load_peak_vram_mb > 0 and self.resources.residency(task.model_key) == ModelResidency.LOADING:
                        self.resources.set_residency(task.model_key, ModelResidency.FAILED)
                    kind, code, retryable = _classify_exception(exc)

                    if kind == TaskFailureKind.CANCELLED or is_cancelled():
                        cancelled.add(task.id)
                        _safe_telemetry(
                            job_id=self.job_id,
                            task_id=task.id,
                            engine=task.engine,
                            model=task.model,
                            policy=self.policy.name,
                            status="cancelled",
                            decision_reason=decision.reason,
                            error_code="CANCELLED",
                        )
                        _mark_blocked_from(task.id, "CANCELLED")
                        continue

                    if retryable and task_retries.get(task.id, 0) < task.max_retries:
                        task_retries[task.id] = task_retries.get(task.id, 0) + 1
                        _safe_telemetry(
                            job_id=self.job_id,
                            task_id=task.id,
                            engine=task.engine,
                            model=task.model,
                            policy=self.policy.name,
                            status="retry_wait",
                            attempt=task_retries[task.id],
                            decision_reason=decision.reason,
                            error_code=code,
                            load_sec=load_sec,
                            exec_sec=exec_sec,
                            unload_sec=unload_sec,
                        )
                        continue

                    _record_failure(task.id, str(exc), kind=kind, code=code, retryable=retryable)
                    _safe_telemetry(
                        job_id=self.job_id,
                        task_id=task.id,
                        engine=task.engine,
                        model=task.model,
                        policy=self.policy.name,
                        status="failed",
                        attempt=task_retries.get(task.id, 0) + 1,
                        decision_reason=decision.reason,
                        load_sec=round(load_sec, 4),
                        unload_sec=round(unload_sec, 4),
                        exec_sec=round(exec_sec, 4),
                        checkpoint_sec=checkpoint_sec,
                        model_load=did_load,
                        model_switch=did_switch,
                        model_unload=did_unload,
                        estimated_vram_mb=spec.effective_load_peak_vram_mb,
                        observed_used_vram_mb=observed_used_vram,
                        observed_peak_vram_mb=observed_peak_vram,
                        probe_source=snap.source,
                        error_code=code,
                    )
                    _mark_blocked_from(task.id, code)
                finally:
                    if leased:
                        self.resources.release(task.id)
        finally:
            # Always clean up ALL owned GPU models (including partial-load / FAILED models) without masking primary errors (V3-GF-04)
            for mk in list(self.resources.owned_models().keys()):
                try:
                    u_sec = _unload_model(mk)
                    _safe_telemetry(
                        job_id=self.job_id,
                        task_id="__cleanup__",
                        engine=mk[0],
                        model=mk[1],
                        policy=self.policy.name,
                        status="completed" if u_sec is not None else "unmanaged",
                        event_kind="cleanup",
                        decision_reason="final_cleanup_unload",
                        unload_sec=round(u_sec or 0, 4),
                        model_unload=u_sec is not None,
                    )
                except Exception as clean_exc:
                    cleanup_errors.append(f"{mk[0]}:{mk[1]} -> {clean_exc}")
                    _safe_telemetry(job_id=self.job_id, task_id="__cleanup__", engine=mk[0], model=mk[1],
                                    policy=self.policy.name, status="failed", event_kind="cleanup",
                                    error_code="CLEANUP_FAILED")

        if len(completed) == len(all_tasks):
            status = "completed"
        elif cancelled and not failed:
            status = "cancelled"
        else:
            status = "failed"

        wall_sec = round(time.monotonic() - t_start, 4)
        _safe_telemetry(job_id=self.job_id, task_id="__run__", engine="", model="", policy=self.policy.name,
                        status=status, event_kind="run")
        return ExecutionReport(
            policy=self.policy.name,
            status=status,
            execution_order=exec_order,
            timeline_order=[t.id for t in graph.timeline_order()],
            results=results,
            completed_tasks=sorted(completed),
            failed_tasks=failed,
            failure_details=failure_details,
            cancelled_tasks=sorted(cancelled),
            blocked_tasks=blocked,
            cleanup_errors=cleanup_errors,
            degraded_telemetry=bool(telemetry_errors),
            telemetry_errors=telemetry_errors,
            model_loads=model_loads,
            model_switches=model_switches,
            model_unloads=model_unloads,
            cache_hits=cache_hits,
            wall_sec=wall_sec,
            scheduler_overhead_sec=round(sched_overhead, 6),
            run_id=run_id,
            model_loads_complete=model_loads_complete,
        )
