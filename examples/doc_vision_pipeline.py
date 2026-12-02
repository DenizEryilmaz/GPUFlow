"""Second independent GPUFlow use case: Local Document OCR -> Embedding -> LLM Summarization (GF-001).

Demonstrates GPUFlow running a completely non-video, domain-agnostic multi-engine AI pipeline
with zero FastAPI, React, ComfyUI, or ShortsFlow dependencies.
"""
from __future__ import annotations

from gpuflow import (
    ExecutionRunner,
    MockEngineAdapter,
    MockResourceProbe,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    SequentialPolicy,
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
            resources=ResourceSpec(vram_mb=3200, ram_mb=1500),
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
            resources=ResourceSpec(vram_mb=1800, ram_mb=1024),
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
            resources=ResourceSpec(vram_mb=5600, ram_mb=2048),
            timeline_index=i,
            estimated_load_sec=10.0,
            payload={"doc": f"invoice_{i:03d}.png"},
        ))
    return TaskGraph(tasks)


def main() -> None:
    graph = build_document_pipeline(doc_count=8)
    for policy in (SequentialPolicy(), ResourceAwarePolicy()):
        engines = {
            "vision_ocr": MockEngineAdapter("vision_ocr", load_sec=6.0, unload_sec=1.0),
            "embedder": MockEngineAdapter("embedder", load_sec=3.5, unload_sec=0.5),
            "llm": MockEngineAdapter("llm", load_sec=10.0, unload_sec=1.5),
        }
        rm = ResourceManager(MockResourceProbe(total_vram_mb=8192, free_vram_mb=7200))
        rep = ExecutionRunner(engines, policy, rm, job_id=f"doc-demo-{policy.name}").run(graph)
        print(f"[{policy.name:15s}] status={rep.status} tasks={len(rep.execution_order)} model_switches={rep.model_switches}")


if __name__ == "__main__":
    main()
