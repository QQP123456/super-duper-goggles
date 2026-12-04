# Checkpoint implementation / evidence scope

- optimizer_checkpoint.jl: copies every L_BFGS_B scalar/array field; checksummed serialized payload, temporary-file replacement, one previous generation. No raw Fortran pointer is persisted. Current point/value, gradient, stage and driver state are saved by the production driver.
- train_prepared.jl: reverse-communication stage is explicit. PendingFG resumes by evaluating that point; completedFG/NEW_X resumes with the next solver call. Saves do not reset the L-BFGS history or change FG math. Identity includes original inputs/config/bounds, backend, driver/helper, actual package/library hashes, and Julia Project/Manifest.
- run_prepared.py: resume into a fresh run folder, preserve old evidence, no training deadline, pause/readout/SAFE marker lifecycle. Hard STOP_REQUEST remains an emergency kill path; PAUSE_REQUEST is the orderly path.
- test_optimizer_restart.jl/test_restart.py: seven fresh child processes in the successful group, a4D classical objective, no MPS. Each resumed path matches all31FG requests and20accepted points of the baseline. All fields match immediately after load; Fortran timing counters can naturally diverge after execution and are not used as an optimization equality claim.
- Initial attempt did not expose the pendingFG boundary in the test loop; two processes, failed test report/log and exact source snapshots preserved. Only the test scheduler changed before test02; no physical calculation was retried.
- setup_check.jl: actual43 driver setup,903-variable state roundtrip and library identity, no model construction or propagation.
- test_resume_supervisor.py: four actual supervisor code-path tests with fake children; not a scientific/numeric validation.

Evidence directory: D:/Desktop/DATA/GRAPE/performance-archive-20261117/mps43-resume-20261117-test02/; initial attempt is the sibling mps43-resume-20261117/. No performance/accuracy improvement is inferred from this feature. Normal filesystem atomic replacement and integrity checks do not guarantee arbitrary hardware/power-failure durability without an OS-level flushed shutdown.
