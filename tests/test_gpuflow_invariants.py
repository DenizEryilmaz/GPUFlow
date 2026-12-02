"""Property & invariant test suite across 50 randomly generated DAGs (AUD-GF-012, 015)."""
from __future__ import annotations

import random

import pytest

from gpuflow import (
    ExecutionRunner,
    MockEngineAdapter,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    SequentialPolicy,
    StageBatchingPolicy,
    StatefulFakeProbe,
    TaskGraph,
    TaskSpec,
)


def _random_dag(seed: int, n_tasks: int = 10) -> TaskGraph:
    rng = random.Random(seed)
    engines_models = [
        ("ocr", "ocr-2g", 1800, 300),
        ("embed", "bge-1g", 1200, 200),
        ("llm", "qwen-5g", 4800, 400),
        ("gen", "flux-5g", 5000, 500),
    ]
    tasks: list[TaskSpec] = []
    for i in range(n_tasks):
        eng, mod, mvram, wvram = rng.choice(engines_models)
        deps: list[str] = []
        if i > 0:
            k = rng.randint(0, min(2, i))
            deps = sorted(rng.sample([f"t{j}" for j in range(i)], k))
        tasks.append(TaskSpec(
            id=f"t{i}",
            engine=eng,
            model=mod,
            stage=eng,
            depends_on=tuple(deps),
            resources=ResourceSpec(model_vram_mb=mvram, workspace_vram_mb=wvram, ram_mb=512),
            timeline_index=i,
        ))
    return TaskGraph(tasks)


@pytest.mark.parametrize("policy_cls", [SequentialPolicy, StageBatchingPolicy, ResourceAwarePolicy])
def test_50_random_dags_accounting_and_topological_invariants(policy_cls):
    """Across 50 random DAGs (including injected mid-graph failures and cancellations):
    1. completed, failed, cancelled, blocked are pairwise disjoint.
    2. Their union equals EVERY task in the graph.
    3. Every completed task ran strictly after all its dependencies.
    4. Active leases are always empty after run().
    """
    vram_map = {"ocr-2g": 1800, "bge-1g": 1200, "qwen-5g": 4800, "flux-5g": 5000}
    for seed in range(50):
        graph = _random_dag(seed, n_tasks=10)
        probe = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=400)
        rm = ResourceManager(probe, vram_safety_margin_mb=400)

        # Inject failures on 1/3 of seeds, cancellation on another 1/3, clean runs on the rest
        fail_map = {f"t{seed % 10}": RuntimeError("injected failure")} if seed % 3 == 1 else {}
        cancel_counter = {"n": 0}

        def cancel_check() -> bool:
            if seed % 3 != 2:
                return False
            cancel_counter["n"] += 1
            return cancel_counter["n"] > 4

        engines = {
            name: MockEngineAdapter(name, stateful_probe=probe, model_vram_map=vram_map, fail_tasks=fail_map)
            for name in ("ocr", "embed", "llm", "gen")
        }
        policy = policy_cls()
        rep = ExecutionRunner(engines, policy, rm).run(graph, cancel_check=cancel_check)

        c_set = set(rep.completed_tasks)
        f_set = set(rep.failed_tasks.keys())
        x_set = set(rep.cancelled_tasks)
        b_set = set(rep.blocked_tasks.keys())
        all_ids = {t.id for t in graph.tasks()}

        # Pairwise disjoint
        assert c_set.isdisjoint(f_set)
        assert c_set.isdisjoint(x_set)
        assert c_set.isdisjoint(b_set)
        assert f_set.isdisjoint(x_set)
        assert f_set.isdisjoint(b_set)
        assert x_set.isdisjoint(b_set)

        # Exact partition of graph tasks
        assert (c_set | f_set | x_set | b_set) == all_ids

        # Topological order preserved for executed/completed tasks
        pos = {tid: idx for idx, tid in enumerate(rep.execution_order)}
        for tid in rep.completed_tasks:
            for dep in graph.get(tid).depends_on:
                assert dep in c_set, f"Task {tid} completed without completed dep {dep}"
                assert pos[dep] < pos[tid], f"Task {tid} ran before dep {dep}"

        # No leaked leases
        assert rm.active_leases() == {}

        # Status consistency
        if fail_map:
            assert rep.status in ("failed", "cancelled")
        elif seed % 3 == 0:
            assert rep.status == "completed"
            assert c_set == all_ids
