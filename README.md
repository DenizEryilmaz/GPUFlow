# GPUFlow

**Resource-aware task DAG orchestration for heterogeneous local AI inference workloads.**

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Core_Deps-Zero-22c55e.svg)](#quick-start)
[![CI](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml)

GPUFlow is a lightweight, **zero-dependency** Python library extracted from [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow) for scheduling multi-engine local AI pipelines (LLMs, vision/OCR, diffusion, video, embeddings, TTS) on constrained single-GPU hosts without unnecessary model reloading or VRAM thrashing.

> **Scope:** GPUFlow is a **task & resource orchestration layer** on top of existing inference engines — not a CUDA kernel library, training framework, or distributed cluster scheduler.

---

## Key Capabilities
- **Validated Task DAG (`TaskGraph`):** Rejects cycles, duplicate IDs, and missing dependencies; decouples GPU execution order from original presentation/timeline order.
- **Resource Manager & Model Residency:** Tracks VRAM/RAM capacity, safety margins, active leases, and model residency states (`unloaded → loading → resident → unloading`).
- **3 Comparable Scheduler Policies:** `SequentialPolicy`, `StageBatchingPolicy`, and `ResourceAwarePolicy` (greedy priority + aging + residency bonus − switch cost, with explainable decision reason codes).
- **Stage Checkpoints & Digest Verification:** Atomic JSON checkpoints with SHA-256 artifact verification and transitive downstream invalidation.
- **Structured Telemetry:** JSONL event sink recording per-task load/exec/unload latency, switches, cache hits, and peak VRAM.

---

## Quick Start

```bash
pip install -e .
gpuflow demo
pytest -v
```

```python
from gpuflow import (
    ExecutionRunner,
    MockEngineAdapter,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    TaskGraph,
    TaskSpec,
)

graph = TaskGraph([
    TaskSpec(id="ocr", engine="vision", model="ocr-v1", resources=ResourceSpec(vram_mb=2400), timeline_index=1),
    TaskSpec(id="embed", engine="embed", model="bge-m3", depends_on=("ocr",), resources=ResourceSpec(vram_mb=1800), timeline_index=1),
    TaskSpec(id="summary", engine="llm", model="qwen-8b", depends_on=("embed",), resources=ResourceSpec(vram_mb=5400), timeline_index=1),
])

engines = {
    "vision": MockEngineAdapter("vision", load_sec=4.0),
    "embed": MockEngineAdapter("embed", load_sec=3.0),
    "llm": MockEngineAdapter("llm", load_sec=9.0),
}
report = ExecutionRunner(engines, ResourceAwarePolicy(), ResourceManager()).run(graph)
print(report.status, report.model_switches, report.execution_order)
```

---

## Validated Use Cases
1. **[ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow):** Multi-scene local AI video studio (LLM + FLUX.2 + LTX-Video + FreeVideo + Ditto Lip-Sync + Kokoro TTS).
2. **Document Vision & Summarization Pipeline (`examples/doc_vision_pipeline.py`):** Domain-independent batch PDF/image OCR → dense embeddings → LLM summarization workflow with zero media/FastAPI/React dependencies.
