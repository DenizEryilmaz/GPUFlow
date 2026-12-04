"""Minimal CLI for GPUFlow (`gpuflow demo`, `gpuflow doctor`)."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
from pathlib import Path

from .diagnostics import summarize_trace
from .graph import TaskGraph, TaskSpec
from .resources import AutoSystemProbe, MockResourceProbe, ResourceManager, ResourceSpec
from .scheduler import ExecutionRunner, MockEngineAdapter, ResourceAwarePolicy, SequentialPolicy


def cmd_doctor() -> int:
    snap = AutoSystemProbe().sample()
    print(f"Python: {platform.python_version()} | OS: {platform.platform()}")
    print(
        f"Probe: {snap.source} | probe_ok={snap.probe_ok} | gpu_available={snap.gpu_available} "
        f"| VRAM: {snap.free_vram_mb}/{snap.total_vram_mb} MB | RAM: {snap.free_ram_mb}/{snap.total_ram_mb} MB"
    )
    if snap.error:
        print(f"Probe note: {snap.error}")
    print(f"nvidia-smi: {bool(shutil.which('nvidia-smi'))}")
    return 0 if snap.probe_ok else 1


def cmd_demo() -> int:
    print("GPUFlow Demo (simulated mock engines — no GPU inference)")
    tasks = []
    for i in range(1, 5):
        tasks.append(TaskSpec(id=f"doc{i}_ocr", engine="ocr", model="vl-3b", resources=ResourceSpec(model_vram_mb=3000, workspace_vram_mb=512), timeline_index=i, estimated_load_sec=6.0))
        tasks.append(TaskSpec(id=f"doc{i}_llm", engine="llm", model="qwen-8b", depends_on=(f"doc{i}_ocr",), resources=ResourceSpec(model_vram_mb=5400, workspace_vram_mb=512), timeline_index=i, estimated_load_sec=10.0))
    graph = TaskGraph(tasks)
    for policy in (SequentialPolicy(), ResourceAwarePolicy()):
        engines = {"ocr": MockEngineAdapter("ocr", load_sec=6.0), "llm": MockEngineAdapter("llm", load_sec=10.0)}
        rep = ExecutionRunner(engines, policy, ResourceManager(MockResourceProbe())).run(graph)
        print(f"policy={policy.name:15s} status={rep.status} loads={rep.model_loads} switches={rep.model_switches} unloads={rep.model_unloads} tasks={len(rep.completed_tasks)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="gpuflow", description="GPUFlow local AI resource-aware task orchestrator")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("doctor", help="Inspect real host OS RAM / GPU telemetry probe")
    sub.add_parser("demo", help="Run deterministic zero-GPU simulated policy comparison")
    diagnostics = sub.add_parser("diagnostics", help="Summarize local JSONL task traces")
    diagnostics.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "doctor":
        return cmd_doctor()
    if args.command == "diagnostics":
        try:
            results = [result for trace in args.trace for result in summarize_trace(trace)]
        except (OSError, ValueError, KeyError, TypeError) as error:
            diagnostics.error(str(error))
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    return cmd_demo()


if __name__ == "__main__":
    raise SystemExit(main())
