"""Compare GPUFlow policies with real, deterministic CUDA work and controlled memory budgets."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from gpuflow import ExecutionRunner, NvidiaSmiProbe, ResourceAwarePolicy, ResourceManager, ResourceSpec, SequentialPolicy, TaskGraph, TaskSpec
from gpuflow.resources import ResourceSnapshot
from gpuflow.scheduler import ExecutionContext

MIB = 2**20
WIDTH = 4096
STAGES = (("encode", 128, 0.125), ("project", 192, 0.25), ("score", 256, 0.5))


class CudaProbe:
    def __init__(self, budget_mib: int) -> None:
        self.budget_mib = budget_mib
        self.host = NvidiaSmiProbe().sample()

    def sample(self) -> ResourceSnapshot:
        free, total = torch.cuda.mem_get_info()
        active_mib = math.ceil(torch.cuda.memory_allocated() / MIB)
        free_in_budget = max(0, self.budget_mib - active_mib)
        return replace(
            self.host, source="cuda_mem_get_info_with_test_budget", gpu_available=True,
            total_vram_mb=min(self.budget_mib, total // MIB),
            free_vram_mb=min(free_in_budget, free // MIB), reserved_vram_mb=0,
        )


class MatrixAdapter:
    def __init__(self, weights: torch.Tensor) -> None:
        self.cpu_weights = weights
        self.weights: torch.Tensor | None = None

    def health(self) -> bool:
        return torch.cuda.is_available()

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        started = perf_counter()
        self.weights = self.cpu_weights.to("cuda")
        torch.cuda.synchronize()
        return perf_counter() - started

    def unload(self, model: str) -> float:
        started = perf_counter()
        self.weights = None
        torch.cuda.empty_cache()
        return perf_counter() - started

    def cancel(self, task_id: str) -> None:
        pass

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> dict:
        if self.weights is None:
            raise RuntimeError("Model weights are not resident")
        parent_values = [float(item.metadata["value"]) for item in context.parent_results.values()] if context else []
        scale = 0.125 + int(task.payload["item"]) / 256 + sum(parent_values) / 65536
        with torch.inference_mode():
            vector = torch.full((WIDTH, 4), scale, device="cuda", dtype=torch.float16)
            checksum = float((self.weights @ vector).float().mean().item())
        return {"value": checksum}


def make_graph(count: int) -> TaskGraph:
    tasks = []
    for i in range(count):
        previous = None
        for name, size, _ in STAGES:
            task_id = f"{i}-{name}"
            tasks.append(TaskSpec(
                id=task_id, engine=name, model=name, stage=name, timeline_index=i,
                depends_on=(previous,) if previous else (), payload={"item": i},
                resources=ResourceSpec(model_vram_mb=size, workspace_vram_mb=24, ram_mb=32),
            ))
            previous = task_id
    return TaskGraph(tasks)


def benchmark(repeats: int, item_counts: list[int]) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and an NVIDIA GPU are required")
    cpu_weights = {name: torch.full((size * MIB // (WIDTH * 2), WIDTH), value, dtype=torch.float16) for name, size, value in STAGES}
    with torch.inference_mode():
        warm = torch.ones((512, 512), device="cuda", dtype=torch.float16)
        torch.mm(warm, warm)
        torch.cuda.synchronize()
        del warm
    rows = []
    for count in item_counts:
        graph = make_graph(count)
        for budget in (380, 900):
            reference = None
            for repeat in range(repeats):
                policies = (SequentialPolicy(), ResourceAwarePolicy())
                if repeat % 2:
                    policies = policies[::-1]
                for policy in policies:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    engines = {name: MatrixAdapter(weights) for name, weights in cpu_weights.items()}
                    manager = ResourceManager(CudaProbe(budget), vram_safety_margin_mb=8, ram_safety_margin_mb=0)
                    result = ExecutionRunner(engines, policy, manager).run(graph)
                    if result.status != "completed" or len(result.results) != count * len(STAGES):
                        raise RuntimeError(f"{policy.name} failed with {result.failure_details} and {result.blocked_tasks}")
                    output = {key: value.metadata["value"] for key, value in result.results.items()}
                    if reference is None:
                        reference = output
                    elif output != reference:
                        raise RuntimeError("CUDA task outputs differed between scheduler policies")
                    rows.append({
                        "items": count, "tasks": len(output), "budget_mib": budget, "repeat": repeat + 1,
                        "policy": policy.name, "seconds": round(result.wall_sec, 4),
                        "model_loads": result.model_loads, "model_switches": result.model_switches,
                        "model_unloads": result.model_unloads,
                        "pytorch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
                        "outputs_match": True,
                    })
                    for name, adapter in engines.items():
                        adapter.unload(name)
    groups = []
    for count in item_counts:
        for budget in (380, 900):
            for policy_name in ("sequential", "resource_aware"):
                runs = [row for row in rows if (row["items"], row["budget_mib"], row["policy"]) == (count, budget, policy_name)]
                groups.append({"items": count, "budget_mib": budget, "policy": policy_name,
                               "median_seconds": round(median(row["seconds"] for row in runs), 4),
                               "median_switches": median(row["model_switches"] for row in runs)})
    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(), "device": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__, "cuda": torch.version.cuda, "workload": "synthetic FP16 CUDA matrix multiply DAG",
        "budget_type": "logical admission cap backed by real CUDA free-memory measurements", "groups": groups, "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, nargs="+", default=[6, 18])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.items) < 1:
        parser.error("items and repeats must be positive")
    report = benchmark(args.repeats, args.items)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report["groups"], indent=2))


if __name__ == "__main__":
    main()
