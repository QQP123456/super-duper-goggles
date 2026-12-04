# Durable43 optimizer restart: implemented and tested

Complete L-BFGS-B state persistence is now connected to the prepared43 entry, with manual orderly pause and restart into a new run directory. User correction applied: **automatic pause at10 is disabled**, default pause-after0. Maxdim64/cap64, initial pulse,150steps,20accepted/200newFG limits and no training deadline are unchanged. No43training/MPS evolution was started.

## Verification and limitations

Successful test group: seven newJulia processes/30.360s; a real4D classical Rosenbrock L-BFGS-B objective. The continuous baseline has31FG/20accepted. Restart after pendingFG, completedFG and NEW_X each gives exactly the same full requested-point/cost/gradient and accepted-point trajectory/final result. Every saved optimizer field matches before continuing. Corrupted-current checksum recovery and mismatched identity rejection pass. These tests validate solver continuation, **not physical43 accuracy or bitwise fresh-process MPS equivalence**.

The first test harness failed to expose its pendingFG stop position and therefore ran to completion; initial report/logs and exact source are preserved. Only that harness scheduling was repaired. No physical calculation was retried. Successful evidence: `D:/Desktop/DATA/GRAPE/performance-archive-20261117/mps43-resume-20261117-test02/`; first attempt is the sibling `mps43-resume-20261117/`.

Actual43 entry setup passes with903variables,64/64, correct N12 initial pulse, actual LBFGSB library/source identity and optimizer roundtrip. No model/forward/gradient call. Four supervisor tests with fake children pass: orderly pause/readout, pause before first best, resume pointer, source mismatch rejection. PowerShell scripts parse; Python syntax passes. `checked_ready()` passes with explicit inherited backend scope. NoOS reboot/shutdown was performed.

## Operation

See USAGE.md. Entry scripts: START_MPS43_PREPARED.cmd; PAUSE_MPS43_PREPARED.cmd; RESUME_MPS43_PREPARED.cmd. Normal pause waits until a completedFG/state boundary, then exits the numerical child, does readout/lift/presentation, and writes SAFE_TO_SHUTDOWN.json for this owned job. Other apps/services are outside its scope. The emergency STOP_REQUEST hard-kill path still exists and is not the normal shutdown procedure.

Saved optimizer state includes x/f/g, bounds, every L_BFGS_B field (scalar sizes and task/csave/lsave/isave/dsave/wa/iwa/g/nbd/l/u arrays), pending-versus-completedFG phase, counters/history, exact point cache, stall detector, best candidateMPS and pulse, accumulated active time, code/input/environment/library identity. Every field is verified by the test's fieldnames loop. Temporary write/content checksum/previous generation protect completed files. An interruptedFG is recomputed from its saved request; no inner-tape checkpoint or zero-loss arbitrary power-failure guarantee is claimed. NormalOS shutdown should follow the ready marker.

Checkpoints are written synchronously before a newFG request, after completedFG, and after NEW_X. No full forward/adjoint trajectory is serialized. Reusable performance caches rebuild after restart. Resume creates a fresh run and preserves the old run, maintains cumulative accepted/FG limits, and refuses source/input/environment changes instead of silently warm-starting.

Production physics/gradient/tensor kernels are unchanged. Source diff is IMPLEMENTATION.diff; before snapshots preserve original files; old64 preparation is prepared-revision06. New qualification inherits earlier backend evidence and adds restart/setup tests only;64numerical/runtime qualification remains unmeasured. Current work is stopped, with no new MPS job running.


2026-11-17 correction: this43 prepared driver has151 nodes x3=453 physical control entries (449free), not903. Earlier restart prose reused the N12 301-node count incorrectly. Actual setup/restart serialization always used length(cfg.controls)=453 and shape(151,3), so optimizer allocation, restored state and numerical settings were correct. restart_setup.toml and SUMMARY.json are authoritative. No computation or parameter changed for this correction.
