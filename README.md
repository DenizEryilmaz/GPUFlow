# GPUFlow

**Resource-aware orchestration for local inference pipelines**

Run a dependency graph on one host and one GPU. GPUFlow admits work against RAM and VRAM budgets, manages model residency through engine adapters, and resumes from verified stage outputs. It runs in your Python process with zero runtime dependencies.

[![Release](https://img.shields.io/github/v/release/DenizEryilmaz/GPUFlow?label=release)](https://github.com/DenizEryilmaz/GPUFlow/releases/latest)
[![CI](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-555)](./LICENSE)

[Install](#install) · [Runtime model](#runtime-model) · [Build an adapter](#build-an-adapter) · [CUDA benchmark](#cuda-benchmark-on-rtx-5060) · [Integrations](#integrations)

## Runtime model

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 27}}}%%
flowchart LR
    dag["Task graph"] --> scheduler["Scheduler"]
    scheduler --> cache{"Checkpoint<br/>hit?"}
    cache -->|Reuse| result["Task result"]
    cache -->|Run| admission["RAM / VRAM<br/>admission"]
    probes["Host probes"] --> admission
    admission --> engine["Engine adapter"]
    engine -->|Commit checkpoint| result
    result -.->|Parent output| scheduler
    scheduler -.-> trace["JSONL trace"] --> diagnostics["Diagnostics"]
```

| Concern | Runtime behavior |
| --- | --- |
| **Scheduling** | The runner validates the DAG and selects from dependency-ready tasks. Execution order and presentation order are tracked separately. |
| **Resource admission** | The resource manager distinguishes model weights, temporary workspace, and memory used by other processes. It can evict models it owns and admit a resident model using its workspace requirement. |
| **Stage recovery** | A checkpoint hit is verified before resource admission. Cache keys include task inputs, model and adapter revisions, and parent result digests. Restored artifacts are checked against their SHA-256 hashes. |
| **Failure handling** | Adapters can report typed failures and support cooperative cancellation. The runner supports bounded waits and retries and distinguishes failed, blocked, cancelled, and completed tasks. |
| **Diagnostics** | Each run can emit JSONL events with timing, dependencies, cache decisions, and resource samples. Cleanup errors and degraded telemetry remain visible in the execution report. |

## Install

GPUFlow requires **Python 3.11 or newer**. Install the wheel from GitHub Releases, inspect your host, and run the scheduler simulation.

```bash
python -m pip install "https://github.com/DenizEryilmaz/GPUFlow/releases/download/v0.3.0/gpuflow-0.3.0-py3-none-any.whl"
gpuflow doctor
gpuflow demo
```

## Build an adapter

An application supplies the engine adapters and a graph of `TaskSpec` objects. An adapter estimates resources, executes stages, and exposes lifecycle hooks for model loading and cleanup. Tasks receive upstream results through `ExecutionContext.parent_results` and return a `TaskResult` containing metadata and optional artifacts.

| Policy | How it selects ready work |
| --- | --- |
| `SequentialPolicy` | Follows timeline order. |
| `StageBatchingPolicy` | Applies caller-defined stage and engine priorities. |
| `ResourceAwarePolicy` | Scores priority, wait time, model residency, and estimated switch cost. |

<details>
<summary>Runnable CPU adapter with parent dataflow and checkpoint resume</summary>

Save as `resume_example.py` in a fresh working directory.

```python
from pathlib import Path

from gpuflow import (
    ExecutionContext,
    ExecutionRunner,
    ResourceSpec,
    SequentialPolicy,
    StageCheckpointStore,
    TaskGraph,
    TaskResult,
    TaskSpec,
    TelemetryRecorder,
)


class TextAdapter:
    name = "text"
    lifecycle_mode = "ephemeral"

    def health(self) -> bool:
        return True

    def capabilities(self) -> set[str]:
        return {"execute"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        return 0.0

    def unload(self, model: str) -> None:
        return None

    def cancel(self, task_id: str) -> None:
        return None

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
        if task.id == "normalize":
            text = " ".join(task.payload_copy()["text"].split())
            return TaskResult(task_id=task.id, metadata={"text": text})
        if context is None:
            raise ValueError("The count task requires a parent result.")
        text = context.parent_results["normalize"].metadata["text"]
        return TaskResult(task_id=task.id, metadata={"words": len(text.split())})


graph = TaskGraph([
    TaskSpec(id="normalize", engine="text", model="cpu", payload={"text": "one   two three"}),
    TaskSpec(id="count", engine="text", model="cpu", depends_on=("normalize",)),
])

state = Path("gpuflow-run")
report = ExecutionRunner(
    {"text": TextAdapter()},
    SequentialPolicy(),
    checkpoints=StageCheckpointStore(state / "checkpoints.json", artifact_root=state),
    telemetry=TelemetryRecorder(state / "tasks.jsonl"),
).run(graph)

print(report.status, report.results["count"].metadata["words"], report.cache_hits)
```

```bash
python resume_example.py
python resume_example.py
gpuflow diagnostics gpuflow-run/tasks.jsonl
```

The first run prints `completed 3 0`. The second prints `completed 3 2` because both stages are restored from disk. Change `three` to `three four` in the input and run again. The result becomes `completed 4 0` as both stages recompute.

</details>

### Read a run trace

```bash
gpuflow diagnostics gpuflow-run/tasks.jsonl
```

Diagnostics reports makespan, the dependency critical path, retries, cache reuse, and time spent in execution, checkpointing, and resource waits. With NVIDIA hardware, the automatic probe samples device-wide VRAM at runtime boundaries. Short allocation spikes can fall between samples.

## Standalone example

The document pipeline models OCR, embedding, and summarization for eight documents. Run it from a GPUFlow checkout after installing the wheel. [Example source](./examples/doc_vision_pipeline.py)

```bash
python examples/doc_vision_pipeline.py
```

Both policies complete 24 tasks with simulated engine adapters. The resource-aware policy groups compatible work to make better use of resident models in this workload.

| Policy | Model loads | Model switches |
| --- | ---: | ---: |
| Sequential | 24 | 23 |
| Resource-aware | 3 | 2 |

## CUDA benchmark on RTX 5060

The [standalone benchmark](./examples/benchmark_cuda.py) uses real CUDA allocations and CPU-to-GPU weight transfers across three FP16 matrix operations. GPUFlow completes 54 dependent tasks in the 18-item workload. These are medians of three runs per configuration, with the policy order alternated. Both policies produced matching task outputs.

| Items | Admission cap | Sequential switches / time | Resource-aware switches / time |
| ---: | ---: | ---: | ---: |
| 6 | 380 MiB | 17 / 0.851 s | 2 / 0.171 s |
| 6 | 900 MiB | 17 / 0.772 s | 2 / 0.149 s |
| 18 | 380 MiB | 53 / 2.118 s | 2 / 0.221 s |
| 18 | 900 MiB | 53 / 2.221 s | 2 / 0.217 s |

The matrices are synthetic and the caps are inputs to the admission policy. The timings quantify scheduling and weight transfer for this graph. [Raw timings and allocation samples](./benchmarks/rtx5060-cuda.json)

Run this from a GPUFlow checkout with CUDA-enabled PyTorch installed. PyTorch is only needed for this example. GPUFlow itself has zero runtime dependencies.

```bash
python examples/benchmark_cuda.py --items 6 18 --repeats 3 --output benchmarks/local-cuda.json
```

## Integrations

**ShortsFlow** uses GPUFlow inside its episode-rendering worker and exports per-stage execution metrics. Its System screen lists live host resources. [Adapter implementation](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/studio/orchestrator.py) · [RTX 5060 run](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/benchmarks/reports/rtx-5060-smoke.md)

![ShortsFlow System screen showing real RTX 5060 VRAM, system RAM, and disk and cache usage](./.github/assets/shortsflow-resources.png)

*ShortsFlow’s Hardware and Storage panel, captured from a local instance with live host readings.*

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/doc_vision_pipeline.py
```

CI exercises Windows and Linux on Python 3.11 and 3.12, builds distributions, and installs the wheel in a clean virtual environment. [CI workflow](./.github/workflows/ci.yml)

[Changelog](./CHANGELOG.md) · [Release files](https://github.com/DenizEryilmaz/GPUFlow/releases) · [Security policy](./SECURITY.md) · [Apache 2.0 license](./LICENSE)
