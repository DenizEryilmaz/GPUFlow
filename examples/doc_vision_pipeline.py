"""Second independent GPUFlow use case (SIMULATED MOCK): Local Document OCR -> Embedding -> LLM Summarization.

Demonstrates GPUFlow running a completely non-video, domain-agnostic multi-engine AI pipeline
with real parent TaskResult dataflow and StatefulFakeProbe VRAM eviction tracking — with zero
FastAPI, React, ComfyUI, or ShortsFlow dependencies.

NOTE: This example uses simulated mock adapters (MockEngineAdapter + StatefulFakeProbe),
not live GPU model inference.
"""
from __future__ import annotations

from gpuflow import (
    ExecutionRunner,
    MockEngineAdapter,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    SequentialPolicy,
    StatefulFakeProbe,
    TaskGraph,
    TaskSpec,
)


def build_document_pipeline(doc_count: int = 8) -> TaskGraph:
    tasks = []
    for i in range(1, doc_count + 1):
        tasks.append(TaskSpec(
            id=f"doc{i}_ocr",
            engine="vision_ocr",
            model="paddle-vl-3b",
            stage="ocr",
            resources=ResourceSpec(model_vram_mb=2800, workspace_vram_mb=400, ram_mb=1500),
            timeline_index=i,
            estimated_load_sec=6.0,
            payload={"doc": f"invoice_{i:03d}.png"},
        ))
        tasks.append(TaskSpec(
            id=f"doc{i}_embed",
            engine="embedder",
            model="bge-m3",
            stage="embed",
            depends_on=(f"doc{i}_ocr",),
            resources=ResourceSpec(model_vram_mb=1500, workspace_vram_mb=300, ram_mb=1024),
            timeline_index=i,
            estimated_load_sec=3.5,
            payload={"doc": f"invoice_{i:03d}.png"},
        ))
        tasks.append(TaskSpec(
            id=f"doc{i}_summary",
            engine="llm",
            model="qwen3-8b",
            stage="summarize",
            depends_on=(f"doc{i}_embed",),
            resources=ResourceSpec(model_vram_mb=5200, workspace_vram_mb=400, ram_mb=2048),
            timeline_index=i,
            estimated_load_sec=10.0,
            payload={"doc": f"invoice_{i:03d}.png"},
        ))
    return TaskGraph(tasks)


def main() -> None:
    print("GPUFlow Example: Document OCR -> Embedding -> LLM Summarization (SIMULATED MOCK)")
    graph = build_document_pipeline(doc_count=8)
    for policy in (SequentialPolicy(), ResourceAwarePolicy()):
        probe = StatefulFakeProbe(total_vram_mb=8192, external_vram_mb=600)
        engines = {
            "vision_ocr": MockEngineAdapter("vision_ocr", stateful_probe=probe, model_vram_map={"paddle-vl-3b": 2800}, load_sec=6.0, unload_sec=1.0),
            "embedder": MockEngineAdapter("embedder", stateful_probe=probe, model_vram_map={"bge-m3": 1500}, load_sec=3.5, unload_sec=0.5),
            "llm": MockEngineAdapter("llm", stateful_probe=probe, model_vram_map={"qwen3-8b": 5200}, load_sec=10.0, unload_sec=1.5),
        }
        rm = ResourceManager(probe)
        rep = ExecutionRunner(engines, policy, rm, job_id=f"doc-demo-{policy.name}").run(graph)
        print(
            f"[{policy.name:15s}] status={rep.status} completed={len(rep.completed_tasks)} "
            f"loads={rep.model_loads} switches={rep.model_switches} unloads={rep.model_unloads}"
        )


if __name__ == "__main__":
    main()
