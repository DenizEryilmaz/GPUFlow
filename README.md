# GPUFlow

**Resource-aware orchestration for local inference pipelines**

Run a dependency graph on one host and one GPU. GPUFlow admits work against RAM and VRAM budgets, manages model residency through engine adapters, and resumes from verified stage outputs. It runs in your Python process with zero runtime dependencies.

[![Release](https://img.shields.io/github/v/release/DenizEryilmaz/GPUFlow?label=release)](https://github.com/DenizEryilmaz/GPUFlow/releases/latest)
[![CI](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DenizEryilmaz/GPUFlow/actions/workflows/ci.yml)
[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-555)](./LICENSE)

[Install](#install) · [Runtime model](#runtime-model) · [Integration and benchmarks](#integration-and-benchmarks) · [Build an adapter](#build-an-adapter)

**Used by [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow).** Its worker schedules narration, prompt preparation, keyframes, and clips through GPUFlow, then assembles the episode in scene order. [ShortsFlow adapter and runner wiring](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/studio/orchestrator.py)

## Runtime model

```mermaid
flowchart LR
    dag["Task graph"] --> runner["Execution runner"]
    runner --> cache{"Valid checkpoint?"}
    cache -->|Hit| result["Verified task result"]
    cache -->|Miss| admission["Resource admission"]
    admission --> engine["Engine adapter"]
    engine --> commit["Commit result and artifact hashes"]
    commit --> result
    result -.->|Parent outputs| runner
    runner -.-> trace["JSONL trace"]
```

| Concern | Runtime behavior |
| --- | --- |
| **Scheduling** | The runner validates the DAG and selects from dependency-ready tasks. Execution order and presentation order are tracked separately. |
| **Resource admission** | The resource manager distinguishes model weights, temporary workspace, and memory used by other processes. It can evict models it owns and admit a resident model using its workspace requirement. |
| **Stage recovery** | A checkpoint hit is verified before resource admission. Cache keys include task inputs, model and adapter revisions, and parent result digests. Restored artifacts are checked against their SHA-256 hashes. |
| **Failure handling** | Adapters can report typed failures and support cooperative cancellation. The runner supports bounded waits and retries and distinguishes failed, blocked, cancelled, and completed tasks. |
| **Diagnostics** | Each run can emit JSONL events with timing, dependencies, cache decisions, and resource samples. Cleanup errors and degraded telemetry remain visible in the execution report. |

## Integration and benchmarks

### ShortsFlow on real hardware

On an **RTX 5060**, ShortsFlow rendered a two-scene, **256 × 256** workload with FLUX.2 keyframes, Piper narration, CPU camera motion, and LTX-Video. The episode completed in **73.8 s** and the sampled device peak was **7,395 MiB**. The GPUFlow trace reported eight completed tasks and identified the second scene’s path as the critical path. This was a single run of that configuration. [Hardware, workload, and reproduction steps](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/benchmarks/reports/rtx-5060-smoke.md)

### Scheduler simulation

A stateful **300-task mock workload** from GPUFlow 0.2.0 isolates model residency and switching behavior. The figures below are median event counts over three repeats in simulated GPU memory.

| Policy | Model loads | Model switches |
| --- | ---: | ---: |
| Sequential | 150 | 149 |
| Stage batching | 3 | 2 |
| Resource-aware | 3 | 2 |

In a separate simulated edit, changing one scene’s prompt reused **16 of 18** checkpoints. [Simulation methodology and workloads](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/benchmarks/reports/scheduler-comparison.md)

## Install

GPUFlow requires **Python 3.11 or newer**. Install the wheel from GitHub Releases and inspect the current host:

```bash
python -m pip install "https://github.com/DenizEryilmaz/GPUFlow/releases/download/v0.3.0/gpuflow-0.3.0-py3-none-any.whl"
gpuflow doctor
```

Run `gpuflow demo` for a self-contained scheduler simulation that runs without GPU models.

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

For a multi-engine simulation, see the [OCR → embedding → summarization example](./examples/doc_vision_pipeline.py). For a real GPU adapter, see [ShortsFlow’s engine adapter](https://github.com/DenizEryilmaz/ShortsFlow/blob/c8af262d24d1bd8d8e463ee55ad918d72b61fa84/studio/orchestrator.py).

### Read a run trace

```bash
gpuflow diagnostics gpuflow-run/tasks.jsonl
```

Diagnostics reports makespan, the dependency critical path, retries, cache reuse, and time spent in execution, checkpointing, and resource waits. With NVIDIA hardware, the automatic probe samples device-wide VRAM at runtime boundaries. Short allocation spikes can fall between samples.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/doc_vision_pipeline.py
```

CI exercises Windows and Linux on Python 3.11 and 3.12, builds distributions, and installs the wheel in a clean virtual environment. [CI workflow](./.github/workflows/ci.yml)

[Changelog](./CHANGELOG.md) · [Release files](https://github.com/DenizEryilmaz/GPUFlow/releases) · [Security policy](./SECURITY.md) · [Apache 2.0 license](./LICENSE)
