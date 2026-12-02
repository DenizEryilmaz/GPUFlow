"""Minimal CLI for GPUFlow (`gpuflow demo`, `gpuflow doctor`)."""
from __future__ import annotations

import argparse
import platform
import shutil

from .graph import TaskGraph, TaskSpec
from .resources import MockResourceProbe, NvidiaSmiProbe, ResourceManager, ResourceSpec
from .scheduler import ExecutionRunner, MockEngineAdapter, ResourceAwarePolicy, SequentialPolicy


def cmd_doctor() -> int:
    probe = NvidiaSmiProbe()
    total_v, free_v, total_r, free_r, source = probe.sample()
    print(f"Python: {platform.python_version()} | OS: {platform.platform()}")
    print(f"Probe: {source} | GPU VRAM: {free_v}/{total_v} MB | nvidia-smi: {bool(shutil.which('nvidia-smi'))}")
    return 0


def cmd_demo() -> int:
    tasks = []
    for i in range(1, 5):
        tasks.append(TaskSpec(id=f"doc{i}_ocr", engine="ocr", model="vl-3b", resources=ResourceSpec(vram_mb=3000), timeline_index=i, estimated_load_sec=6.0))
        tasks.append(TaskSpec(id=f"doc{i}_llm", engine="llm", model="qwen-8b", depends_on=(f"doc{i}_ocr",), resources=ResourceSpec(vram_mb=5400), timeline_index=i, estimated_load_sec=10.0))
    graph = TaskGraph(tasks)
    for policy in (SequentialPolicy(), ResourceAwarePolicy()):
        engines = {"ocr": MockEngineAdapter("ocr", load_sec=6.0), "llm": MockEngineAdapter("llm", load_sec=10.0)}
        rep = ExecutionRunner(engines, policy, ResourceManager(MockResourceProbe())).run(graph)
        print(f"policy={policy.name:15s} status={rep.status} switches={rep.model_switches} tasks={len(rep.execution_order)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="gpuflow", description="GPUFlow local AI resource-aware task orchestrator")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("doctor", help="Check local Python/GPU telemetry environment")
    sub.add_parser("demo", help="Run deterministic zero-GPU scheduler policy comparison")
    args = parser.parse_args()
    if args.command == "doctor":
        return cmd_doctor()
    return cmd_demo()


if __name__ == "__main__":
    raise SystemExit(main())
