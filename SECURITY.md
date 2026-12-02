# Security Policy

## Scope
GPUFlow is a local-first Python orchestration library with zero required third-party runtime dependencies.

- GPUFlow never executes arbitrary shell commands on behalf of user prompts; external engine adapters are responsible for validating their own command arguments and network boundaries.
- Telemetry sinks (`TelemetryRecorder`) record task IDs, timings, model IDs, and resource metrics — avoid placing secrets or sensitive payloads inside task IDs or error codes.

## Reporting a Vulnerability
Please open a private security advisory on GitHub or contact the maintainer directly before public disclosure.
