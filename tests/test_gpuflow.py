"""GPUFlow standalone unit, invariant, and second-use-case test suite (GF-001..GF-006)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gpuflow import (
    ExecutionRunner,
    GraphValidationError,
    MockEngineAdapter,
    MockResourceProbe,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    SequentialPolicy,
    StageBatchingPolicy,
    StageCheckpointStore,
    TaskGraph,
    TaskSpec,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))


def test_gpuflow_second_independent_use_case_doc_vision_pipeline():
    from doc_vision_pipeline import build_document_pipeline

    graph = build_document_pipeline(doc_count=6)
    engines_seq = {k: MockEngineAdapter(k, load_sec=5.0) for k in ("vision_ocr", "embedder", "llm")}
    engines_ra = {k: MockEngineAdapter(k, load_sec=5.0) for k in ("vision_ocr", "embedder", "llm")}

    rep_seq = ExecutionRunner(engines_seq, SequentialPolicy(), ResourceManager(MockResourceProbe())).run(graph)
    rep_ra = ExecutionRunner(engines_ra, ResourceAwarePolicy(), ResourceManager(MockResourceProbe())).run(graph)

    assert rep_seq.status == "completed" and rep_ra.status == "completed"
    assert len(rep_ra.execution_order) == 18
    # ResourceAware reduces 18 switches (sequential) down to just 3 switches!
    assert rep_seq.model_switches == 18
    assert rep_ra.model_switches == 3


def test_gpuflow_dag_invariants_and_checkpoint_resume(tmp_path):
    with pytest.raises(GraphValidationError):
        TaskGraph([
            TaskSpec(id="a", engine="e", model="m", depends_on=("b",)),
            TaskSpec(id="b", engine="e", model="m", depends_on=("a",)),
        ])

    cp = StageCheckpointStore(tmp_path / "cp.json")
    g = TaskGraph([
        TaskSpec(id="t1", engine="e", model="m1", resources=ResourceSpec(vram_mb=2000), timeline_index=1),
        TaskSpec(id="t2", engine="e", model="m2", depends_on=("t1",), resources=ResourceSpec(vram_mb=3000), timeline_index=1),
    ])
    r1 = ExecutionRunner({"e": MockEngineAdapter("e")}, ResourceAwarePolicy(), ResourceManager(), checkpoints=cp).run(g)
    assert r1.status == "completed" and r1.cache_hits == 0

    r2 = ExecutionRunner({"e": MockEngineAdapter("e")}, ResourceAwarePolicy(), ResourceManager(), checkpoints=cp).run(g)
    assert r2.status == "completed" and r2.cache_hits == 2
