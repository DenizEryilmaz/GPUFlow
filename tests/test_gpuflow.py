"""GPUFlow 0.2.0 unit, audit-reproducer, and second-use-case tests (AUD-GF-001..018)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gpuflow import (
    AdmissionOutcome,
    ArtifactRef,
    AutoSystemProbe,
    CpuOnlyProbe,
    ExecutionContext,
    ExecutionRunner,
    GraphValidationError,
    MockEngineAdapter,
    MockResourceProbe,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSnapshot,
    ResourceSpec,
    SequentialPolicy,
    StageBatchingPolicy,
    StageCheckpointStore,
    StatefulFakeProbe,
    TaskGraph,
    TaskResult,
    TaskSpec,
    TelemetryRecorder,
    file_sha256,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))


def test_aud_gf_001_eviction_owned_vs_external_vram():
    """8192 MiB GPU: 6000 MiB owned resident model is evictable for a 5000 MiB task,
    while 6000 MiB external non-evictable VRAM MUST NOT admit a 5000 MiB task."""
    # Case A: 5600+400 MiB model is owned by GPUFlow -> eviction makes room for 4600+400 MiB task
    probe_owned = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=200)
    rm_owned = ResourceManager(probe_owned, vram_safety_margin_mb=400)
    engines = {
        "e1": MockEngineAdapter("e1", stateful_probe=probe_owned, model_vram_map={"m_big_1": 5600}),
        "e2": MockEngineAdapter("e2", stateful_probe=probe_owned, model_vram_map={"m_big_2": 4600}),
    }
    graph = TaskGraph([
        TaskSpec(id="t1", engine="e1", model="m_big_1", resources=ResourceSpec(model_vram_mb=5600, workspace_vram_mb=400), timeline_index=1),
        TaskSpec(id="t2", engine="e2", model="m_big_2", depends_on=("t1",), resources=ResourceSpec(model_vram_mb=4600, workspace_vram_mb=400), timeline_index=2),
    ])
    rep = ExecutionRunner(engines, ResourceAwarePolicy(), rm_owned).run(graph)
    assert rep.status == "completed"
    assert rep.completed_tasks == ["t1", "t2"]
    assert rep.model_loads == 2
    assert rep.model_switches == 1
    assert rep.model_unloads >= 2  # evicted m_big_1 + final cleanup of m_big_2

    # Case B: 6000 MiB is EXTERNAL (non-evictable) -> 5000 MiB task MUST NOT be admitted
    probe_ext = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=6000)
    rm_ext = ResourceManager(probe_ext, vram_safety_margin_mb=400)
    plan = rm_ext.plan_admission(ResourceSpec(vram_mb=5000), ("e2", "m_big_2"))
    assert not plan.admitted
    assert plan.outcome == AdmissionOutcome.TEMPORARY_PRESSURE
    assert plan.evict_models == ()


def test_aud_gf_002_no_double_counting_loaded_model_weights():
    """Once a 5500 MiB model is resident on an 8192 MiB GPU, subsequent tasks using that
    same model must only lease workspace_vram_mb (500 MiB), not double-count 5500 MiB."""
    probe = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=400)
    rm = ResourceManager(probe, vram_safety_margin_mb=512)
    engines = {"gen": MockEngineAdapter("gen", stateful_probe=probe, model_vram_map={"flux-5.5g": 5500})}
    tasks = [
        TaskSpec(
            id=f"shot_{i}",
            engine="gen",
            model="flux-5.5g",
            resources=ResourceSpec(model_vram_mb=5500, workspace_vram_mb=500),
            timeline_index=i,
        )
        for i in range(1, 5)
    ]
    rep = ExecutionRunner(engines, ResourceAwarePolicy(), rm).run(TaskGraph(tasks))
    assert rep.status == "completed"
    assert len(rep.completed_tasks) == 4
    assert rep.model_loads == 1
    assert rep.model_switches == 0
    assert rm.active_leases() == {}


def test_aud_gf_003_and_004_default_probe_is_auto_and_cpu_only_rejects_gpu():
    """Default ResourceManager uses AutoSystemProbe (never MockResourceProbe),
    and CpuOnlyProbe rejects GPU tasks instead of pretending 8192 MiB exists."""
    rm_default = ResourceManager()
    assert isinstance(rm_default.probe, AutoSystemProbe)

    # Simulate host without nvidia-smi -> AutoSystemProbe falls back to CpuOnlyProbe
    with patch("gpuflow.resources.shutil.which", return_value=None):
        snap = AutoSystemProbe().sample()
        assert snap.total_vram_mb == 0
        assert snap.free_vram_mb == 0
        assert snap.gpu_available is False
        assert snap.source == "cpu"

    # CpuOnlyProbe rejects GPU task, admits CPU-only task
    rm_cpu = ResourceManager(CpuOnlyProbe(total_ram_mb=16384, free_ram_mb=8192))
    gpu_task = TaskSpec(id="gpu", engine="e", model="m", resources=ResourceSpec(vram_mb=1000))
    cpu_task = TaskSpec(id="cpu", engine="e", model="m", resources=ResourceSpec(vram_mb=0, ram_mb=512))
    assert rm_cpu.plan_admission(gpu_task.resources, gpu_task.model_key).outcome == AdmissionOutcome.PERMANENT_IMPOSSIBLE
    assert rm_cpu.plan_admission(cpu_task.resources, cpu_task.model_key).admitted

    rep = ExecutionRunner({"e": MockEngineAdapter("e")}, ResourceAwarePolicy(), rm_cpu).run(TaskGraph([gpu_task]))
    assert rep.status == "failed"
    assert "gpu" in rep.failed_tasks


def test_aud_gf_005_and_006_parent_dataflow_auto_invalidation_and_cache_before_admission(tmp_path):
    """Parent TaskResult flows into ExecutionContext; changing A automatically invalidates B & C;
    valid checkpoint hits succeed even under CpuOnlyProbe (cache-before-admission)."""
    cp_path = tmp_path / "checkpoints.json"
    cp = StageCheckpointStore(cp_path)
    out_a = tmp_path / "a.txt"
    out_b = tmp_path / "b.txt"
    out_c = tmp_path / "c.txt"
    seen_parent_outputs: dict[str, dict] = {}

    class DataflowEngine:
        name = "e"

        def __init__(self) -> None:
            self.executed: list[str] = []

        def health(self) -> bool:
            return True

        def capabilities(self) -> set[str]:
            return {"load", "unload", "execute", "cancel"}

        def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
            return task.resources

        def load(self, model: str) -> float:
            return 0.0

        def unload(self, model: str) -> float:
            return 0.0

        def cancel(self, task_id: str) -> None:
            return None

        def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
            self.executed.append(task.id)
            parents = context.parent_results if context else {}
            seen_parent_outputs[task.id] = {pid: r.metadata for pid, r in parents.items()}
            target = Path(task.payload_copy()["out"])
            parent_text = "|".join(str(r.metadata.get("val", "")) for r in parents.values())
            val = f"{task.payload_copy()['seed']}:{parent_text}"
            target.write_text(val, encoding="utf-8")
            return TaskResult(
                task_id=task.id,
                metadata={"val": val},
                artifacts={"out": ArtifactRef(path=str(target), sha256=file_sha256(target), media_type="text/plain")},
                producer_model=f"e:{task.model}",
            )

    def build_chain(seed_a: str) -> TaskGraph:
        return TaskGraph([
            TaskSpec(id="A", engine="e", model="m1", resources=ResourceSpec(vram_mb=2000), payload={"seed": seed_a, "out": str(out_a)}),
            TaskSpec(id="B", engine="e", model="m2", depends_on=("A",), resources=ResourceSpec(vram_mb=2000), payload={"seed": "b", "out": str(out_b)}),
            TaskSpec(id="C", engine="e", model="m3", depends_on=("B",), resources=ResourceSpec(vram_mb=2000), payload={"seed": "c", "out": str(out_c)}),
        ])

    # Run 1: full execution with GPU mock
    eng1 = DataflowEngine()
    probe = StatefulFakeProbe(total_vram_mb=8192)
    r1 = ExecutionRunner({"e": eng1}, ResourceAwarePolicy(), ResourceManager(probe), checkpoints=cp).run(build_chain("v1"))
    assert r1.status == "completed"
    assert eng1.executed == ["A", "B", "C"]
    assert seen_parent_outputs["B"]["A"]["val"] == "v1:"
    assert seen_parent_outputs["C"]["B"]["val"] == "b:v1:"

    # Run 2: SAME inputs, but run on a CPU-only host -> cache hits BEFORE VRAM admission!
    eng2 = DataflowEngine()
    rm_cpu = ResourceManager(CpuOnlyProbe(total_ram_mb=16384, free_ram_mb=8192))
    r2 = ExecutionRunner({"e": eng2}, ResourceAwarePolicy(), rm_cpu, checkpoints=cp).run(build_chain("v1"))
    assert r2.status == "completed"
    assert r2.cache_hits == 3
    assert eng2.executed == []
    assert r2.results["C"].metadata["val"] == "c:b:v1:"

    # Run 3: Change A's payload ("v2") WITHOUT manual invalidate_downstream() -> A, B, C MUST all re-run!
    eng3 = DataflowEngine()
    probe3 = StatefulFakeProbe(total_vram_mb=8192)
    r3 = ExecutionRunner({"e": eng3}, ResourceAwarePolicy(), ResourceManager(probe3), checkpoints=cp).run(build_chain("v2"))
    assert r3.status == "completed"
    assert r3.cache_hits == 0
    assert eng3.executed == ["A", "B", "C"]
    assert r3.results["C"].metadata["val"] == "c:b:v2:"


def test_aud_gf_007_fault_injection_load_execute_unload_and_finally_cleanup():
    """Exceptions during load, execute, or unload must never leak active leases or
    skip outer finally cleanup, and cleanup errors must not mask primary failures."""
    for fail_mode in ("load", "execute", "unload"):
        probe = StatefulFakeProbe(total_vram_mb=8192)
        rm = ResourceManager(probe)
        eng = MockEngineAdapter(
            "e",
            stateful_probe=probe,
            model_vram_map={"m1": 2000, "m2": 2000},
            fail_load={"m1": RuntimeError("load boom")} if fail_mode == "load" else None,
            fail_tasks={"t1": RuntimeError("exec boom")} if fail_mode == "execute" else None,
            fail_unload={"m1": RuntimeError("unload boom")} if fail_mode == "unload" else None,
        )
        graph = TaskGraph([
            TaskSpec(id="t1", engine="e", model="m1", resources=ResourceSpec(vram_mb=2000)),
            TaskSpec(id="t2", engine="e", model="m2", depends_on=("t1",), resources=ResourceSpec(vram_mb=2000)),
        ])
        rep = ExecutionRunner({"e": eng}, ResourceAwarePolicy(), rm).run(graph)
        assert rm.active_leases() == {}, f"Leaked lease on {fail_mode} failure"
        if fail_mode in ("load", "execute"):
            assert rep.status == "failed"
            assert list(rep.failed_tasks.keys()) == ["t1"]
            assert list(rep.blocked_tasks.keys()) == ["t2"]
            assert rep.completed_tasks == []
        else:
            # unload failed during switch from m1 to m2; t1 completed, t2 failed to evict m1
            assert rep.status == "failed"
            assert "t1" in rep.completed_tasks
            assert "t2" in rep.failed_tasks


def test_aud_gf_008_temporary_pressure_bounded_wait():
    """When temporary external VRAM pressure clears within retry window, task runs;
    when it persists past max_wait_attempts, task fails cleanly without infinite hang."""
    class TransientPressureProbe:
        def __init__(self, clear_after: int) -> None:
            self.calls = 0
            self.clear_after = clear_after

        def sample(self) -> ResourceSnapshot:
            self.calls += 1
            free = 500 if self.calls <= self.clear_after else 7000
            return ResourceSnapshot(
                total_vram_mb=8192,
                free_vram_mb=free,
                reserved_vram_mb=0,
                total_ram_mb=16384,
                free_ram_mb=12000,
                reserved_ram_mb=0,
                source="fake",
                gpu_available=True,
                probe_ok=True,
            )

    rm_recovers = ResourceManager(TransientPressureProbe(clear_after=2))
    g = TaskGraph([TaskSpec(id="t1", engine="e", model="m", resources=ResourceSpec(vram_mb=3000))])
    rep_ok = ExecutionRunner(
        {"e": MockEngineAdapter("e")},
        ResourceAwarePolicy(),
        rm_recovers,
        max_wait_attempts=4,
        wait_backoff_sec=0.001,
    ).run(g)
    assert rep_ok.status == "completed"

    rm_stuck = ResourceManager(TransientPressureProbe(clear_after=100))
    rep_fail = ExecutionRunner(
        {"e": MockEngineAdapter("e")},
        ResourceAwarePolicy(),
        rm_stuck,
        max_wait_attempts=2,
        wait_backoff_sec=0.001,
    ).run(g)
    assert rep_fail.status == "failed"
    assert "t1" in rep_fail.failed_tasks


def test_aud_gf_009_010_013_telemetry_honesty_and_exclusive_guard(tmp_path):
    """Mock runs emit observed_peak_vram_mb=None (never fabricated), single_gpu_exclusive=False
    raises ValueError, and telemetry has zero ShortsFlow SQLite Prometheus helpers."""
    import gpuflow.telemetry as tel_mod

    assert not hasattr(tel_mod, "export_prometheus_metrics")

    with pytest.raises(ValueError):
        ExecutionRunner(
            {"e": MockEngineAdapter("e")},
            ResourceAwarePolicy(),
            ResourceManager(MockResourceProbe()),
            single_gpu_exclusive=False,
        )

    log_path = tmp_path / "events.jsonl"
    tel = TelemetryRecorder(log_path)
    g = TaskGraph([TaskSpec(id="t1", engine="e", model="m1", resources=ResourceSpec(vram_mb=3200))])
    rep = ExecutionRunner({"e": MockEngineAdapter("e")}, ResourceAwarePolicy(), ResourceManager(MockResourceProbe()), telemetry=tel).run(g)
    assert rep.status == "completed"
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    done_ev = [e for e in events if e["task_id"] == "t1" and e["status"] == "completed"][0]
    assert done_ev["estimated_vram_mb"] == 3200
    assert done_ev["observed_peak_vram_mb"] is None
    assert done_ev["model_load"] is True
    assert done_ev["model_switch"] is False


def test_aud_gf_011_checkpoint_commit_failure_prevents_completed(tmp_path):
    """If checkpoint commit raises an IO error, the task MUST be marked failed (not completed)
    and downstream children MUST be marked blocked."""
    class BrokenCheckpointStore(StageCheckpointStore):
        def record_completed(self, *args, **kwargs):  # type: ignore[override]
            raise OSError("disk full during checkpoint write")

    cp = BrokenCheckpointStore(tmp_path / "cp.json")
    g = TaskGraph([
        TaskSpec(id="parent", engine="e", model="m1", resources=ResourceSpec(vram_mb=1000)),
        TaskSpec(id="child", engine="e", model="m2", depends_on=("parent",), resources=ResourceSpec(vram_mb=1000)),
    ])
    rep = ExecutionRunner({"e": MockEngineAdapter("e")}, ResourceAwarePolicy(), ResourceManager(MockResourceProbe()), checkpoints=cp).run(g)
    assert rep.status == "failed"
    assert rep.completed_tasks == []
    assert list(rep.failed_tasks.keys()) == ["parent"]
    assert list(rep.blocked_tasks.keys()) == ["child"]


def test_aud_gf_014_015_018_validation_and_corrupt_checkpoint_quarantine(tmp_path):
    """Reject negative/NaN ResourceSpec, unsupported disk_mb admission, duplicate depends_on,
    conflicting lease IDs, and quarantine corrupt checkpoint JSON."""
    with pytest.raises(ValueError):
        ResourceSpec(vram_mb=-100)
    with pytest.raises(ValueError):
        ResourceSpec(ram_mb=-1)
    with pytest.raises(ValueError):
        TaskSpec(id="bad", engine="e", model="m", estimated_load_sec=math.nan)
    with pytest.raises(GraphValidationError):
        TaskSpec(id="dup", engine="e", model="m", depends_on=("a", "a"))

    rm = ResourceManager(MockResourceProbe())
    plan_disk = rm.plan_admission(ResourceSpec(vram_mb=0, disk_mb=500), ("e", "m"))
    assert plan_disk.outcome == AdmissionOutcome.UNSUPPORTED_DISK

    assert rm.try_reserve("task_1", ResourceSpec(workspace_vram_mb=100))
    with pytest.raises(ValueError):
        rm.try_reserve("task_1", ResourceSpec(workspace_vram_mb=200))
    rm.release("task_1")

    # Corrupt checkpoint file gets quarantined instead of crashing
    cp_file = tmp_path / "corrupt_cp.json"
    cp_file.write_text("{not valid json", encoding="utf-8")
    store = StageCheckpointStore(cp_file)
    assert store.get("anything") is None
    quarantined = list(tmp_path.glob("corrupt_cp.json*.corrupt"))
    assert len(quarantined) == 1


def test_aud_gf_013_generic_stage_batching_policy():
    """StageBatchingPolicy has no hard-coded video/ShortsFlow stage names; callers supply stage_rank."""
    g = TaskGraph([
        TaskSpec(id="d1_ocr", engine="ocr", model="m1", stage="ocr", resources=ResourceSpec(vram_mb=2000), timeline_index=1),
        TaskSpec(id="d1_llm", engine="llm", model="m2", stage="summarize", depends_on=("d1_ocr",), resources=ResourceSpec(vram_mb=2000), timeline_index=1),
        TaskSpec(id="d2_ocr", engine="ocr", model="m1", stage="ocr", resources=ResourceSpec(vram_mb=2000), timeline_index=2),
        TaskSpec(id="d2_llm", engine="llm", model="m2", stage="summarize", depends_on=("d2_ocr",), resources=ResourceSpec(vram_mb=2000), timeline_index=2),
    ])
    policy = StageBatchingPolicy(stage_rank={"ocr": 0, "summarize": 1})
    engines = {"ocr": MockEngineAdapter("ocr"), "llm": MockEngineAdapter("llm")}
    rep = ExecutionRunner(engines, policy, ResourceManager(MockResourceProbe())).run(g)
    assert rep.status == "completed"
    assert rep.execution_order == ["d1_ocr", "d2_ocr", "d1_llm", "d2_llm"]
    assert rep.model_loads == 2
    assert rep.model_switches == 1


def test_gpuflow_second_independent_use_case_doc_vision_pipeline():
    from doc_vision_pipeline import build_document_pipeline

    graph = build_document_pipeline(doc_count=6)
    vram_map = {"paddle-vl-3b": 2800, "bge-m3": 1500, "qwen3-8b": 5200}
    probe_seq = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=500)
    probe_ra = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=500)
    engines_seq = {k: MockEngineAdapter(k, stateful_probe=probe_seq, model_vram_map=vram_map, load_sec=5.0) for k in ("vision_ocr", "embedder", "llm")}
    engines_ra = {k: MockEngineAdapter(k, stateful_probe=probe_ra, model_vram_map=vram_map, load_sec=5.0) for k in ("vision_ocr", "embedder", "llm")}

    rep_seq = ExecutionRunner(engines_seq, SequentialPolicy(), ResourceManager(probe_seq)).run(graph)
    rep_ra = ExecutionRunner(engines_ra, ResourceAwarePolicy(), ResourceManager(probe_ra)).run(graph)

    assert rep_seq.status == "completed" and rep_ra.status == "completed"
    assert len(rep_ra.execution_order) == 18
    assert rep_seq.model_loads == 18
    assert rep_seq.model_switches == 17
    assert rep_ra.model_loads == 3
    assert rep_ra.model_switches == 2
