"""V3 Audit Regression Tests for GPUFlow (V3-GF-01..05)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpuflow import (
    ArtifactRef,
    ExecutionRunner,
    MockEngineAdapter,
    MockResourceProbe,
    ModelResidency,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSnapshot,
    ResourceSpec,
    ResourceUnavailableError,
    StageCheckpointStore,
    StatefulFakeProbe,
    TaskCancelledError,
    TaskFailureKind,
    TaskGraph,
    TaskResult,
    TaskSpec,
    TelemetryRecorder,
    file_sha256,
)
from gpuflow.diagnostics import summarize_trace


def test_diagnostics_reports_dependency_work_and_degraded_sink(tmp_path):
    class BrokenSink:
        def emit(self, event):
            raise RuntimeError("unavailable")

    trace = tmp_path / "trace.jsonl"
    recorder = TelemetryRecorder(trace, extra_sinks=[BrokenSink()])
    graph = TaskGraph([
        TaskSpec(id="audio", engine="cpu", model="voice"),
        TaskSpec(id="frame", engine="cpu", model="image"),
        TaskSpec(id="clip", engine="cpu", model="mux", depends_on=("audio", "frame")),
    ])
    runner = ExecutionRunner({"cpu": MockEngineAdapter("cpu")}, ResourceAwarePolicy(), telemetry=recorder)
    report = runner.run(graph)
    assert report.completed_tasks == ["audio", "clip", "frame"]
    assert report.degraded_telemetry

    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    for event in events:
        event["exec_sec"] = {"audio": 2, "frame": 3, "clip": 4}.get(event["task_id"], 0)
        event["queue_wait_sec"] = 10 if event["task_id"] == "clip" else 0
    trace.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    [diagnostics] = summarize_trace(trace)
    assert diagnostics["run_id"] == report.run_id
    assert diagnostics["task_statuses"] == {"completed": 3}
    assert diagnostics["dependency_critical_path"] == {"task_ids": ["frame", "clip"], "work_sec": 7.0}
    assert diagnostics["admission_wait_sum_sec"] == 10


def test_v3_gf_01_task_result_digest_tampering_and_wrong_task_id_rejected(tmp_path):
    """Tampered result_digest, wrong task_id, and tampered checkpoint metadata must all be rejected."""
    r = TaskResult(task_id="t1", metadata={"v": 1, "nested": {"values": [1]}}, producer_model="e:m")
    # External mutation of to_dict() must not alter original result
    d = r.to_dict()
    d["metadata"]["v"] = 999
    assert r.metadata["v"] == 1
    r.metadata["nested"]["values"].append(2)
    r.artifacts["fake"] = ArtifactRef("not-used", "unverified")
    assert r.metadata["nested"]["values"] == [1]
    assert not r.artifacts

    # Tampered metadata with old result_digest MUST raise ValueError
    with pytest.raises(ValueError, match="bütünlük"):
        TaskResult.from_dict(d)

    # Wrong task_id returned by adapter MUST fail task
    bad_eng = MockEngineAdapter(
        "e",
        on_execute=lambda task, ctx: TaskResult(task_id="WRONG_ID", metadata={"ok": True}),
    )
    rep = ExecutionRunner({"e": bad_eng}, ResourceAwarePolicy(), ResourceManager(MockResourceProbe())).run(
        TaskGraph([TaskSpec(id="t1", engine="e", model="m")])
    )
    assert rep.status == "failed"
    assert "WRONG_ID" in rep.failed_tasks["t1"]

    # Tampered checkpoint JSON on disk must cause cache miss (None)
    cp_path = tmp_path / "cp.json"
    cp = StageCheckpointStore(cp_path)
    art = tmp_path / "out.txt"
    art.write_text("hello", encoding="utf-8")
    res = TaskResult(
        task_id="t1",
        metadata={"val": "clean"},
        artifacts={"out": ArtifactRef(path=str(art), sha256=file_sha256(art))},
    )
    cp.record_completed("t1", "sha_m1", res)
    raw = json.loads(cp_path.read_text(encoding="utf-8"))
    raw["stages"]["t1"]["result"]["metadata"]["val"] = "TAMPERED"
    cp_path.write_text(json.dumps(raw), encoding="utf-8")

    reloaded = StageCheckpointStore(cp_path)
    assert reloaded.load_valid_result("t1", "sha_m1") is None

    root = tmp_path / "job"
    bounded = StageCheckpointStore(root / "cp.json", artifact_root=root)
    with pytest.raises(ValueError, match="outside"):
        bounded.record_completed("t1", "sha_m1", res)
    cp.record_completed("t1", "sha_m1", res)
    assert StageCheckpointStore(cp_path, artifact_root=root).load_valid_result("t1", "sha_m1") is None


def test_v3_gf_02_checkpoint_flush_rollback_and_telemetry_error_isolation(tmp_path):
    """Flush failure must NOT pollute in-memory checkpoint store; telemetry write errors
    must NEVER move a completed task into failed_tasks (no double accounting)."""
    class FailingFlushStore(StageCheckpointStore):
        def _flush_records(self, records):  # type: ignore[override]
            raise OSError("ENOSPC: disk full")

    cp = FailingFlushStore(tmp_path / "cp.json")
    res = TaskResult(task_id="t1", metadata={"ok": True})
    with pytest.raises(OSError):
        cp.record_completed("t1", "m1", res)
    # In-memory cache MUST remain clean (rolled back)!
    assert cp.get("t1") is None

    # Broken telemetry sink must NOT cause double-accounting
    class ExplodingTelemetry(TelemetryRecorder):
        def record(self, **kwargs):  # type: ignore[override]
            raise OSError("telemetry disk broken")

    g = TaskGraph([TaskSpec(id="t1", engine="e", model="m", resources=ResourceSpec(vram_mb=1000))])
    rep = ExecutionRunner(
        {"e": MockEngineAdapter("e")},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe()),
        telemetry=ExplodingTelemetry(),
    ).run(g)
    assert rep.status == "completed"
    assert rep.completed_tasks == ["t1"]
    assert rep.failed_tasks == {}
    assert rep.degraded_telemetry is True
    assert len(rep.telemetry_errors) >= 1


def test_v3_gf_03_typed_failures_retries_and_post_execute_cancel(tmp_path):
    """Typed ResourceUnavailableError / TaskCancelledError preserve classification,
    task.max_retries retries transient errors, and post-execute cancel skips checkpoint commit."""
    # 1. Retryable ResourceUnavailableError succeeds on 2nd attempt when max_retries=1
    calls = {"n": 0}

    def flaky(task, ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ResourceUnavailableError("temporary GPU contention")
        return TaskResult(task_id=task.id, metadata={"attempt": calls["n"]})

    g_retry = TaskGraph([TaskSpec(id="t1", engine="e", model="m", max_retries=1)])
    rep_ok = ExecutionRunner(
        {"e": MockEngineAdapter("e", on_execute=flaky)},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe()),
    ).run(g_retry)
    assert rep_ok.status == "completed"
    assert calls["n"] == 2

    # 2. Exhausted ResourceUnavailableError preserves typed failure_details
    eng_fail = MockEngineAdapter("e", fail_tasks={"t1": ResourceUnavailableError("busy")})
    rep_fail = ExecutionRunner(
        {"e": eng_fail},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe()),
    ).run(TaskGraph([TaskSpec(id="t1", engine="e", model="m", max_retries=0)]))
    assert rep_fail.status == "failed"
    assert rep_fail.failure_details["t1"]["kind"] == TaskFailureKind.RETRYABLE_RESOURCE.value
    assert rep_fail.failure_details["t1"]["retryable"] is True

    # 3. Cancellation triggered DURING execute() skips checkpoint commit & marks task cancelled
    cancel_flag = {"cancelled": False}
    cp = StageCheckpointStore(tmp_path / "cancel_cp.json")

    def exec_and_cancel(task, ctx):
        cancel_flag["cancelled"] = True
        return TaskResult(task_id=task.id, metadata={"done": True})

    rep_cancel = ExecutionRunner(
        {"e": MockEngineAdapter("e", on_execute=exec_and_cancel)},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe()),
        checkpoints=cp,
    ).run(
        TaskGraph([TaskSpec(id="t1", engine="e", model="m")]),
        cancel_check=lambda: cancel_flag["cancelled"],
    )
    assert rep_cancel.status == "cancelled"
    assert rep_cancel.cancelled_tasks == ["t1"]
    assert rep_cancel.completed_tasks == []
    assert cp.get("t1") is None

    # 4. TaskCancelledError inside execute() -> cancelled (not failed)
    rep_exc_cancel = ExecutionRunner(
        {"e": MockEngineAdapter("e", fail_tasks={"t1": TaskCancelledError("interrupted")})},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe()),
    ).run(TaskGraph([TaskSpec(id="t1", engine="e", model="m")]))
    assert rep_exc_cancel.status == "cancelled"
    assert rep_exc_cancel.cancelled_tasks == ["t1"]
    assert rep_exc_cancel.failed_tasks == {}


def test_v3_gf_04_partial_load_allocation_cleanup_and_visible_cleanup_errors():
    """If load() allocates partial VRAM and then raises, ownership MUST remain tracked so
    outer finally cleanup calls unload() and frees VRAM; if cleanup itself raises, it is recorded
    in cleanup_errors without masking primary failure."""
    # Case A: Partial alloc + load fail -> finally cleanup unloads and reclaims ALL VRAM!
    probe = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=400)
    rm = ResourceManager(probe)
    eng = MockEngineAdapter(
        "e",
        stateful_probe=probe,
        partial_alloc_fail_load={"m_big": (3500, RuntimeError("OOM halfway through load"))},
    )
    rep = ExecutionRunner({"e": eng}, ResourceAwarePolicy(), rm).run(
        TaskGraph([TaskSpec(id="t1", engine="e", model="m_big", resources=ResourceSpec(vram_mb=4000))])
    )
    assert rep.status == "failed"
    assert "OOM halfway" in rep.failed_tasks["t1"]
    assert eng.unload_count == 1
    assert probe.loaded_vram == {}  # 3500 MiB partial alloc was cleanly reclaimed!
    assert rm.owned_models() == {}
    assert rep.cleanup_errors == []

    # Case B: Cleanup unload ALSO fails -> recorded in cleanup_errors without masking primary error
    probe2 = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=400)
    rm2 = ResourceManager(probe2)
    eng2 = MockEngineAdapter(
        "e",
        stateful_probe=probe2,
        partial_alloc_fail_load={"m_big": (3500, RuntimeError("primary load error"))},
        fail_unload={"m_big": RuntimeError("cleanup unload hung")},
    )
    rep2 = ExecutionRunner({"e": eng2}, ResourceAwarePolicy(), rm2).run(
        TaskGraph([TaskSpec(id="t1", engine="e", model="m_big", resources=ResourceSpec(vram_mb=4000))])
    )
    assert rep2.status == "failed"
    assert "primary load error" in rep2.failed_tasks["t1"]
    assert any("cleanup unload hung" in e for e in rep2.cleanup_errors)


def test_v3_gf_05_estimate_resources_ephemeral_lifecycle_and_hardware_vram_observation():
    """Runner honors adapter.estimate_resources(), ephemeral adapters do not remain RESIDENT,
    and real hardware probes record observed_used_vram_mb and observed_peak_vram_mb."""
    # 1. estimate_resources override rejects oversized task dynamically
    class DynamicEstimateAdapter(MockEngineAdapter):
        def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
            return ResourceSpec(vram_mb=12000)

    rep_over = ExecutionRunner(
        {"e": DynamicEstimateAdapter("e")},
        ResourceAwarePolicy(),
        ResourceManager(MockResourceProbe(total_vram_mb=8192, free_vram_mb=7200)),
    ).run(TaskGraph([TaskSpec(id="t1", engine="e", model="m", resources=ResourceSpec(vram_mb=1000))]))
    assert rep_over.status == "failed"
    assert "kapasitesini aşıyor" in rep_over.failed_tasks["t1"]

    # 2. Ephemeral adapter (e.g. CLI subprocess) resets residency to UNLOADED after execute
    rm_eph = ResourceManager(MockResourceProbe(total_vram_mb=8192, free_vram_mb=7200))
    eph = MockEngineAdapter("cli_eng", lifecycle_mode="ephemeral")
    rep_eph = ExecutionRunner({"cli_eng": eph}, ResourceAwarePolicy(), rm_eph).run(
        TaskGraph([TaskSpec(id="t1", engine="cli_eng", model="h3", resources=ResourceSpec(vram_mb=4000))])
    )
    assert rep_eph.status == "completed"
    assert rm_eph.residency(("cli_eng", "h3")) == ModelResidency.UNLOADED

    # 3. Hardware-like probe (source="nvidia-smi") captures observed_used_vram_mb & sampled observed_peak_vram_mb
    class FakeNvidiaProbe:
        def __init__(self) -> None:
            self.seq = [6000, 4000, 2500, 6000]  # free VRAM drops during execute -> peak = 8192 - 2500 = 5692
            self.idx = 0

        def sample(self) -> ResourceSnapshot:
            free = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return ResourceSnapshot(
                total_vram_mb=8192,
                free_vram_mb=free,
                reserved_vram_mb=0,
                total_ram_mb=16384,
                free_ram_mb=12000,
                reserved_ram_mb=0,
                device_id="gpu:0",
                source="nvidia-smi",
                gpu_available=True,
                probe_ok=True,
            )

    tel = TelemetryRecorder()
    rep_hw = ExecutionRunner(
        {"e": MockEngineAdapter("e")},
        ResourceAwarePolicy(),
        ResourceManager(FakeNvidiaProbe()),
        telemetry=tel,
    ).run(TaskGraph([TaskSpec(id="t1", engine="e", model="m", resources=ResourceSpec(vram_mb=3000))]))
    assert rep_hw.status == "completed"
    done_ev = [e for e in tel.events if e.task_id == "t1" and e.status == "completed"][0]
    assert done_ev.observed_used_vram_mb is not None
    assert done_ev.observed_peak_vram_mb is not None
    assert done_ev.observed_peak_vram_mb >= done_ev.observed_used_vram_mb
