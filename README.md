# GPUFlow

**Resource-aware task DAG orchestration for heterogeneous local AI inference workloads.**

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Core_Deps-Zero-22c55e.svg)](#quick-start)
[![CI](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml)

GPUFlow is a **zero-dependency** Python library for scheduling local inference tasks on one GPU. It runs dependency graphs, checks resource budgets and restores verified stage results. [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow) uses it for episode rendering.

> **Scope:** GPUFlow is a **single-GPU task & resource orchestration layer** on top of existing inference engines — not a CUDA kernel library, training framework, or distributed cluster scheduler.

---

## Key Capabilities
- **Validated Task DAG (`TaskGraph`):** Rejects cycles, duplicate IDs, duplicate dependencies, and missing dependencies; decouples GPU execution order from original presentation/timeline order.
- **Eviction-Aware Admission & Model Residency (`ResourceManager`):** Uses `AutoSystemProbe` (`nvidia-smi` GPU detection with automatic `CpuOnlyProbe` + OS RAM fallback), separates evictable GPUFlow-owned resident VRAM from non-evictable external GPU usage, and leases only workspace VRAM for resident models so weights are never double-counted.
- **3 Comparable Scheduler Policies:** `SequentialPolicy`, generic `StageBatchingPolicy(stage_rank=..., engine_rank=...)`, and `ResourceAwarePolicy` (greedy priority + aging + residency bonus − switch cost, with explainable decision reason codes).
- **Parent Dataflow & Automatic Downstream Invalidation:** Tasks receive verified parent `TaskResult` objects via `ExecutionContext`; `StageCheckpointStore` hashes `parent_result_digests` into every task manifest so upstream changes automatically invalidate downstream stages on resume.
- **Telemetry (`TelemetryRecorder`):** JSONL traces capture dependency IDs, execution phases, cache hits, and terminal states. The NVIDIA probe reports device-wide VRAM snapshots. The maximum of stage-boundary samples can miss short allocation spikes.

---

## Quick Start

```bash
pip install -e .
gpuflow doctor      # inspects local GPU/RAM via AutoSystemProbe
gpuflow demo        # runs a SIMULATED mock-adapter comparison
gpuflow diagnostics path/to/tasks.jsonl
pytest -v
```

```python
from gpuflow import (
    ExecutionRunner,
    MockEngineAdapter,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    StatefulFakeProbe,
    TaskGraph,
    TaskSpec,
)

# Simulated 8 GB GPU example (for real hardware, omit the probe to use AutoSystemProbe())
probe = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=800)
graph = TaskGraph([
    TaskSpec(id="ocr", engine="vision", model="ocr-v1", resources=ResourceSpec(vram_mb=2400), timeline_index=1),
    TaskSpec(id="embed", engine="embed", model="bge-m3", depends_on=("ocr",), resources=ResourceSpec(vram_mb=1800), timeline_index=1),
    TaskSpec(id="summary", engine="llm", model="qwen-8b", depends_on=("embed",), resources=ResourceSpec(vram_mb=5400), timeline_index=1),
])

engines = {
    "vision": MockEngineAdapter("vision", stateful_probe=probe, model_vram_map={"ocr-v1": 2400}, load_sec=4.0),
    "embed": MockEngineAdapter("embed", stateful_probe=probe, model_vram_map={"bge-m3": 1800}, load_sec=3.0),
    "llm": MockEngineAdapter("llm", stateful_probe=probe, model_vram_map={"qwen-8b": 5400}, load_sec=9.0),
}
report = ExecutionRunner(engines, ResourceAwarePolicy(), ResourceManager(probe)).run(graph)
print(report.status, report.model_loads, report.model_switches, report.execution_order)
```

---

## Integrations and examples

- [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow) uses `ExecutionRunner` for its video production DAG. Its benchmark reports distinguish simulated workloads and real GPU runs.
- [`examples/doc_vision_pipeline.py`](./examples/doc_vision_pipeline.py) simulates OCR, embedding, and summarization to demonstrate parent results and eviction. It uses mock engines.
