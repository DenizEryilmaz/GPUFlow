# Changelog

## 0.3.0 — 2026-12-04

- Checkpoints verify task IDs, canonical result digests and artifact digests. Applications can restrict artifacts to a job directory.
- Task failures retain their type and retryability. Cleanup errors and degraded telemetry remain visible in the execution report.
- Lazy adapters report residency only when they can measure it. Ephemeral adapters release their ownership when execution finishes.
- Structured traces link run and task IDs. `gpuflow diagnostics` summarizes completed JSONL traces offline.

ShortsFlow uses the 0.3.0 API for resume and typed resource errors. Upgrade the two together. Keep `0.2.0` paired with the earlier ShortsFlow version when rolling back.

## 0.2.0 — 2026-12-02
- **Eviction-Aware Admission (`resources.py`):** `ResourceManager.plan_admission()` distinguishes GPUFlow-owned resident models (evictable) from external GPU VRAM usage (non-evictable), avoiding deadlock on constrained GPUs and rejecting GPU tasks when external VRAM cannot fit.
- **No Double-Counting VRAM Leases:** Active task leases reserve only `workspace_vram_mb` once model weights (`model_vram_mb`) are already resident in VRAM, preventing false rejection on 8 GB GPUs.
- **Real Default System Probe (`AutoSystemProbe`):** `ResourceManager()` now defaults to `AutoSystemProbe()` (detecting `nvidia-smi` GPU or falling back to `CpuOnlyProbe` with real OS RAM via stdlib) instead of silently defaulting to an 8 GB mock GPU.
- **Real Parent Dataflow & Automatic Downstream Invalidation:** `TaskResult` + `ExecutionContext` pass verified outputs/artifacts from parent tasks to children; `StageCheckpointStore` (schema v2) hashes `parent_result_digests` into every task manifest so upstream changes automatically invalidate downstream tasks without manual calls.
- **Cache-Before-Admission & Commit-Before-Complete:** Valid checkpoint hits return verified `TaskResult` objects before VRAM admission; checkpoint write failures prevent tasks from transitioning to `completed`.
- **Exception-Safe Execution & Accounting Invariants:** Outer `try/finally` guarantees lease release and `unload_all` cleanup even on `load`/`execute`/`unload` failures; `ExecutionReport` enforces disjoint `completed / failed / cancelled / blocked` sets covering every task in the graph.
- **Honest Telemetry & Clean Domain Separation:** Separated `model_loads`, `model_switches`, and `model_unloads`; separated `estimated_vram_mb` from `observed_peak_vram_mb: int | None` (never fabricated from estimates); removed ShortsFlow-specific SQLite Prometheus code from `gpuflow.telemetry`; made `StageBatchingPolicy` fully domain-agnostic via configurable `stage_rank` / `engine_rank`.
- **Strict Validation & Invariant Suite:** Rejects negative/NaN resource specs, unsupported `disk_mb`, duplicate `depends_on`, conflicting leases, and `single_gpu_exclusive=False`; quarantines corrupt checkpoint files; verified by 50-graph property/invariant + fault-injection tests and clean external-venv wheel smoke tests in CI.

## 0.1.0 — 2026-12-02
- Initial standalone Apache-2.0 release extracted from [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow).
- Validated task DAG (`TaskGraph`) with cycle, missing-dependency, and duplicate-ID checks.
- `ResourceManager` with safety margins, active leases, and model residency tracking (`unknown / unloaded / loading / resident / unloading / failed`).
- Three comparable scheduler policies: `SequentialPolicy`, `StageBatchingPolicy`, and `ResourceAwarePolicy`.
- Atomic JSON `StageCheckpointStore` with SHA-256 artifact verification and transitive downstream invalidation.
- Structured JSONL `TelemetryRecorder`, CLI (`gpuflow demo`, `gpuflow doctor`), and independent Document Vision + LLM example (`examples/doc_vision_pipeline.py`).
