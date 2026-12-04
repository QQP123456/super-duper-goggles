# Project compute concurrency

User preference explicitly confirmed 2026-11-13: substantial spare CPU capacity; independent Julia/Python/GPU jobs should run concurrently when outputs/results do not interfere. This supersedes routine CPU-slot queuing in earlier handoffs. Do not repeatedly ask permission or await another worker solely because a numerical process exists.

- Each job owns its output directory, temporary files, checkpoints, PID/deadline and frozen configuration/source snapshot. Shared scientific inputs are read-only. Never start duplicate writers against a prepared/running study.
- Keep environments/dependency mutations isolated. GPU worker owns its new experiment/environment; no package updates or production-file edits while another job imports those shared sources.
- Multiple Julia processes can use separate physical cores. Start BLAS/OMP at1 for small-matrix MPS; allocate Julia workers according to useful independent replay/candidate work. Do not blindly give every process all20physicalcores or multiply process×Julia×BLAS threads without checking.
- Memory and VRAM are shared capacity, not correctness evidence. Inspect real RSS/device allocation for the chosen workload before increasing process count; avoid paging or deviceOOM. No arbitrary universal concurrency cap is inferred from one N12 probe.
- Simultaneous compute does not by itself invalidate numerical results; it can affect timing. Record machine load and distinguish actual throughput from a controlled isolated speedup benchmark. Brief exclusive timing windows only when that specific measurement requires them; normal optimization/validation need not wait.
- Independent candidates, FD forward probes, experiments and checkpoint replays can parallelize when their implementations have separate mutable state/gradient storage. Consecutive physical time steps and adjoint boundaries retain dependencies; don't parallelize dependent evolution intervals as if independent.
- No need for a new numerical experiment just to fill unused cores. Existing authorized jobs take advantage of concurrency; do not expand scientific scope/retrain frozen results solely for utilization.

Current authorized independent streams: root300-stepN12study, top-rightPulser/RydOptfollow-up, bottom-rightGPUexploration. Each has distinct output/source ownership and a real supervisor/deadline. No continuous coordinator monitoring promised.
