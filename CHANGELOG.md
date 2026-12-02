# Changelog

## 0.1.0 — 2026-12-02
- Initial standalone Apache-2.0 release extracted from [ShortsFlow](https://github.com/DenizEryilmaz/ShortsFlow).
- Validated task DAG (`TaskGraph`) with cycle, missing-dependency, and duplicate-ID checks.
- `ResourceManager` with safety margins, active leases, and model residency tracking (`unknown / unloaded / loading / resident / unloading / failed`).
- Three comparable scheduler policies: `SequentialPolicy`, `StageBatchingPolicy`, and `ResourceAwarePolicy`.
- Atomic JSON `StageCheckpointStore` with SHA-256 artifact verification and transitive downstream invalidation.
- Structured JSONL `TelemetryRecorder`, CLI (`gpuflow demo`, `gpuflow doctor`), and independent Document Vision + LLM example (`examples/doc_vision_pipeline.py`).
