"""Engine adapters, 3 domain-agnostic scheduler policies, and hardened ExecutionRunner (AUD-GF-001..013)."""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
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
    def unload(self, model: str) -> float: ...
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
        fail_unload: dict[str, Exception] | None = None,
        healthy: bool = True,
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
        self.fail_unload = dict(fail_unload or {})
        self._healthy = healthy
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
    cancelled_tasks: list[str] = field(default_factory=list)
    blocked_tasks: dict[str, str] = field(default_factory=dict)
    model_loads: int = 0
    model_switches: int = 0
    model_unloads: int = 0
    cache_hits: int = 0
    wall_sec: float = 0.0
    scheduler_overhead_sec: float = 0.0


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
        is_cancelled = cancel_check or (lambda: False)
        completed: set[str] = set()
        failed: dict[str, str] = {}
        cancelled: set[str] = set()
        blocked: dict[str, str] = {}
        results: dict[str, TaskResult] = {}
        exec_order: list[str] = []
        ready_since: dict[str, float] = {}
        wait_attempts: dict[str, int] = {}

        had_gpu_model_loaded = False
        active_gpu_model: tuple[str, str] | None = None
        model_loads = 0
        model_switches = 0
        model_unloads = 0
        cache_hits = 0
        sched_overhead = 0.0

        all_tasks = graph.tasks()

        def _mark_blocked_from(source_id: str, reason: str) -> None:
            for dep_id in graph.transitive_dependents(source_id):
                if dep_id not in completed and dep_id not in failed and dep_id not in cancelled and dep_id not in blocked:
                    blocked[dep_id] = f"Üst görev '{source_id}' başarısız/iptal ({reason})."
                    dep_t = graph.get(dep_id)
                    self.telemetry.record(
                        job_id=self.job_id,
                        task_id=dep_id,
                        engine=dep_t.engine,
                        model=dep_t.model,
                        policy=self.policy.name,
                        status="blocked",
                        error_code="UPSTREAM_BLOCKED",
                    )

        def _unload_model(model_key: tuple[str, str], task_id: str) -> float:
            nonlocal active_gpu_model, model_unloads
            eng_name, mod_name = model_key
            adapter = self.engines.get(eng_name)
            if adapter is None:
                self.resources.set_residency(model_key, ModelResidency.UNLOADED)
                if active_gpu_model == model_key:
                    active_gpu_model = None
                return 0.0
            self.resources.set_residency(model_key, ModelResidency.UNLOADING)
            try:
                sec = float(adapter.unload(mod_name))
                self.resources.set_residency(model_key, ModelResidency.UNLOADED)
                model_unloads += 1
                if active_gpu_model == model_key:
                    active_gpu_model = None
                return sec
            except Exception:
                self.resources.set_residency(model_key, ModelResidency.FAILED)
                raise

        try:
            while len(completed) + len(failed) + len(cancelled) + len(blocked) < len(all_tasks):
                terminated = completed | set(failed) | cancelled | set(blocked)

                if is_cancelled():
                    for t in all_tasks:
                        if t.id not in terminated:
                            cancelled.add(t.id)
                            self.telemetry.record(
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
                            self.telemetry.record(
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
                for t in list(ready):
                    adapter = self.engines.get(t.engine)
                    if adapter is None:
                        failed[t.id] = f"Motor adaptörü bulunamadı: {t.engine}"
                        _mark_blocked_from(t.id, "MISSING_ADAPTER")
                        ready.remove(t)
                        rejected_any = True
                        continue
                    if not adapter.health():
                        failed[t.id] = f"Motor adaptörü sağlıksız: {t.engine}"
                        _mark_blocked_from(t.id, "ADAPTER_UNHEALTHY")
                        ready.remove(t)
                        rejected_any = True
                        continue
                    plan = self.resources.plan_admission(t.resources, t.model_key, snap)
                    if plan.outcome in (AdmissionOutcome.PERMANENT_IMPOSSIBLE, AdmissionOutcome.UNSUPPORTED_DISK):
                        failed[t.id] = plan.reason
                        self.telemetry.record(
                            job_id=self.job_id,
                            task_id=t.id,
                            engine=t.engine,
                            model=t.model,
                            policy=self.policy.name,
                            status="failed",
                            error_code=plan.outcome.value.upper(),
                            estimated_vram_mb=t.resources.effective_load_peak_vram_mb,
                            probe_source=snap.source,
                        )
                        _mark_blocked_from(t.id, plan.outcome.value)
                        ready.remove(t)
                        rejected_any = True
                if rejected_any and not ready:
                    continue

                t_sched = time.monotonic()
                decision = self.policy.select_next(ready, self.resources, snap, waits)
                sched_overhead += time.monotonic() - t_sched

                if decision is None:
                    # Temporary resource pressure or probe unavailability -> bounded wait instead of instant crash!
                    any_waiting = False
                    for t in ready:
                        wait_attempts[t.id] = wait_attempts.get(t.id, 0) + 1
                        if wait_attempts[t.id] <= self.max_wait_attempts:
                            any_waiting = True
                        else:
                            plan = self.resources.plan_admission(t.resources, t.model_key, snap)
                            failed[t.id] = f"Kaynak bekleme sınırı aşıldı: {plan.reason}"
                            self.telemetry.record(
                                job_id=self.job_id,
                                task_id=t.id,
                                engine=t.engine,
                                model=t.model,
                                policy=self.policy.name,
                                status="failed",
                                error_code=plan.outcome.value.upper(),
                                estimated_vram_mb=t.resources.effective_load_peak_vram_mb,
                                probe_source=snap.source,
                            )
                            _mark_blocked_from(t.id, plan.outcome.value)
                    if any_waiting:
                        if self.wait_backoff_sec > 0:
                            time.sleep(self.wait_backoff_sec)
                        continue
                    continue

                task = decision.task
                adapter = self.engines[task.engine]
                parent_res = {dep: results[dep] for dep in task.depends_on if dep in results}
                manifest_sha = task_manifest_sha(task, parent_res)

                unload_sec = 0.0
                load_sec = 0.0
                did_load = False
                did_switch = False
                did_unload = False
                leased = False
                observed_vram: int | None = None

                # Workspace-only lease prevents double counting resident model weights (AUD-GF-002)!
                workspace_lease_spec = ResourceSpec(
                    vram_mb=0,
                    model_vram_mb=0,
                    workspace_vram_mb=task.resources.effective_workspace_vram_mb,
                    ram_mb=task.resources.ram_mb,
                    device=task.resources.device,
                )

                try:
                    # Exclusive GPU eviction & model load
                    if task.resources.effective_load_peak_vram_mb > 0:
                        desired = task.model_key
                        evict_list = list(decision.plan.evict_models)
                        if active_gpu_model is not None and active_gpu_model != desired and active_gpu_model not in evict_list:
                            evict_list.append(active_gpu_model)
                        for ev_key in evict_list:
                            unload_sec += _unload_model(ev_key, task.id)
                            did_unload = True

                        # Refresh probe after eviction before loading new model!
                        if evict_list:
                            post_evict_snap = self.resources.snapshot()
                            recheck = self.resources.plan_admission(task.resources, desired, post_evict_snap)
                            if not recheck.admitted:
                                raise RuntimeError(f"Model boşaltma sonrası bellek geri kazanılamadı: {recheck.reason}")

                        if active_gpu_model != desired:
                            self.resources.set_residency(desired, ModelResidency.LOADING)
                            load_sec = float(adapter.load(task.model))
                            self.resources.set_residency(
                                desired,
                                ModelResidency.RESIDENT,
                                owned_vram_mb=task.resources.effective_model_vram_mb,
                            )
                            active_gpu_model = desired
                            model_loads += 1
                            did_load = True
                            if had_gpu_model_loaded:
                                model_switches += 1
                                did_switch = True
                            had_gpu_model_loaded = True

                        post_load_snap = self.resources.snapshot()
                        if post_load_snap.probe_ok and post_load_snap.gpu_available and post_load_snap.source not in ("mock", "stateful_fake"):
                            observed_vram = max(0, post_load_snap.total_vram_mb - post_load_snap.free_vram_mb)

                    if not self.resources.try_reserve(task.id, workspace_lease_spec):
                        raise RuntimeError("Çalışma alanı (workspace) kaynak rezervasyonu alınamadı.")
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
                    task_result = _normalize_result(task, raw_res)

                    # Commit-before-complete (AUD-GF-011): checkpoint MUST succeed before marking completed!
                    if self.checkpoints is not None:
                        self.checkpoints.record_completed(
                            task.id,
                            manifest_sha,
                            task_result,
                            dependencies=list(task.depends_on),
                            duration_sec=exec_sec,
                            engine=task.engine,
                            model=task.model,
                        )

                    completed.add(task.id)
                    results[task.id] = task_result
                    exec_order.append(task.id)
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
                        model_load=did_load,
                        model_switch=did_switch,
                        model_unload=did_unload,
                        estimated_vram_mb=task.resources.effective_load_peak_vram_mb,
                        observed_peak_vram_mb=observed_vram,
                        probe_source=snap.source,
                    )
                except Exception as exc:
                    if task.resources.effective_load_peak_vram_mb > 0 and self.resources.residency(task.model_key) == ModelResidency.LOADING:
                        self.resources.set_residency(task.model_key, ModelResidency.FAILED)
                    failed[task.id] = str(exc)
                    self.telemetry.record(
                        job_id=self.job_id,
                        task_id=task.id,
                        engine=task.engine,
                        model=task.model,
                        policy=self.policy.name,
                        status="failed",
                        decision_reason=decision.reason,
                        load_sec=round(load_sec, 4),
                        unload_sec=round(unload_sec, 4),
                        model_load=did_load,
                        model_switch=did_switch,
                        model_unload=did_unload,
                        estimated_vram_mb=task.resources.effective_load_peak_vram_mb,
                        observed_peak_vram_mb=observed_vram,
                        probe_source=snap.source,
                        error_code=type(exc).__name__,
                    )
                    _mark_blocked_from(task.id, type(exc).__name__)
                finally:
                    if leased:
                        self.resources.release(task.id)
        finally:
            # Always clean up owned resident GPU models without masking primary errors (AUD-GF-007)
            for mk in list(self.resources.owned_resident_vram().keys()):
                try:
                    u_sec = _unload_model(mk, "__cleanup__")
                    self.telemetry.record(
                        job_id=self.job_id,
                        task_id="__cleanup__",
                        engine=mk[0],
                        model=mk[1],
                        policy=self.policy.name,
                        status="completed",
                        decision_reason="final_cleanup_unload",
                        unload_sec=round(u_sec, 4),
                        model_unload=True,
                    )
                except Exception:
                    pass

        if len(completed) == len(all_tasks):
            status = "completed"
        elif cancelled and not failed:
            status = "cancelled"
        else:
            status = "failed"

        return ExecutionReport(
            policy=self.policy.name,
            status=status,
            execution_order=exec_order,
            timeline_order=[t.id for t in graph.timeline_order()],
            results=results,
            completed_tasks=sorted(completed),
            failed_tasks=failed,
            cancelled_tasks=sorted(cancelled),
            blocked_tasks=blocked,
            model_loads=model_loads,
            model_switches=model_switches,
            model_unloads=model_unloads,
            cache_hits=cache_hits,
            wall_sec=round(time.monotonic() - t_start, 4),
            scheduler_overhead_sec=round(sched_overhead, 6),
        )
