# Toward scalable 43-site pulse optimization

Updated 2026-11-16. Current optimized scientific result remains the accepted N12 MPS run; no validated new 43-site optimization result is claimed.

## 2026-11-16 smooth-operator milestone

The new smooth spectral v2 forward passed one-direction/two-epsilon complete N12 3000-step FD: errors4.92e-6/1.59e-6, stability3.33e-6;1177.5s total, FG554.387s, maxbond39/cap64, peak1.943GiB. This validates that new approximate objective at one point, not the old hard-TSVD derivative or the full Jacobian. Same-grid state probability bias is2.44633e-4 (ordinary adaptive TSVD9.88722e-6); no runtime speedup is claimed.

V3 fixed the numerical-floor VJP contract; matrices and N12 coarse FG passed. The explicit smooth backend takes physical fine-grid controls and requires dt/c6/rank policy/checkpoint block; no research adapter/GRAPE/other-project Geometry dependency. N4 finite-chi R/shape wiring passed. V4 adds actual trace/replay check counts and rejects unsupported fixed_ranks/custom split_pullback rather than silently ignoring them; one N4 FG equals v3 exactly,42 real comparisons. Old versions/production defaults remain frozen. The13 logged exact-gauge warnings (max1.68e-5) are preserved; their effect has no global bound.

A single saved-high-rank-state43 two-interval V4 resource probe is delegated to the existing Herdr Codex,600s/no FD/no optimizer/no statevector. It is not a full43 evolution or gradient/physics qualification. No new subagents per latest user instruction. Main plan and input interpretation: reports/mps43-smooth-plan-20261116/PLAN.md. Frozen43 scaling makes mean edge6 and graph Rb8.92517, not graph Rb6; preserve SCALE exactly.

## 2026-11-15 investigation update

Do not automatically restart the historical43 batch: its training uses the checkpointed legacy inverse-gate approximate adjoint, not the new SVD-AD tape; the old N12 probe checked equivalence to that legacy gradient. A future production migration must explicitly wire the intended derivative.

At the saved coarse150 N12 chi32/cutoff1e-8 point, the old apparent gradient disagreement is now explained by the local FD scale: .001/.0005 slopes were not in a linear regime. The unchanged vendor gradient passes a separately saved5e-6/2.5e-6 directional pair (worst relative2.77e-4, stability2.07e-4). Original tests remain failed/inconclusive, not relabeled. Numerical-rank gauge cleanup and freezing all compression ranks do not change this point. An independent projector-chart derivative matches the vendor derivative here but does not make the hardcap objective smoother.

At the same point, initial ceiling32 with adaptive cap64/cutoff1e-8 actually reaches59 and has zero capped events; original .001/.0005 directional tests pass at2.58e-7. Same-grid state fidelity improves .98672->.99999456, cost bias−.41270->−.0005145. This is genuine nonzero-cutoff truncation, not the full-capacity64/cutoff0 backend. It does not establish a universal43 rank requirement. Complete-T3 adaptive-headroom validation is in reports/finitechi-t3-headroom-20261115 and must be read before declaring the old fine-grid discrepancy closed. No43 training was started.

Sources, alternatives and test decision log: reports/FINITECHI-INVESTIGATION-20261115.md.

## What transfers directly

- MPS states/MPO costs, spatial ordering, physical pulse interpolation R and its transpose, envelope shape chain, public LBFGSB, atomic best/returned/forward saves, raw bitstring contractions, sampling, independent-set checks and genuine classical lift.
- Checkpoint/recompute with bounded independent replay prefetch. Reverse cotangent propagation is sequential; time intervals cannot simply evolve independently.
- Exact QR/LQ for gauge movement. This does not remove physical truncation or authorize full-capacity N12 assumptions at N43.

## What still needs a decision

Finite-chi differentiation: the same saved T3 N12 point has an approximately8% directional mismatch even after fixed-rank/retry and exact replay checks. Do not relabel this as fixed merely because a short FD gate passes. An experimental composite truncated-matrix VJP is under test; default vendor VJP and successful full-capacity optimizer remain unchanged.

Forward cost: old43 cap32 was frequently binding and line-search trials had truncation error around1e-3. Low cost under that proxy is not validated quantum improvement. A useful implementation must record coarse training diagnostics, actual accepted iterations/evaluations and a separate fixed-best accuracy check.

Memory: choose checkpoint block using measured state storage AND per-interval tape storage and concurrency. sqrt(steps) balances equal-cost objects only; it is not a universal best block for AD tapes. exp/checkpoint_capacity_plan.jl provides an explicit storage-proxy calculation. It does not predict peak RSS or reserve model/allocator/workspace memory. Peak working set from owned-process sampling is separate evidence.

Measured43 saved-state two-interval evidence (not full T3): state proxy1.068MB, eager tape541.52MB/interval. New `MPSSVDAD.evaluate(...;star_checkpoint=true)` retains star-boundary states and replays one star at reverse time. Tape proxy34.29MB (~15.8x smaller), same paired cost/gradient exactly0. Two-interval FG21.61->30.41s in one process (first-use/JIT/load not controlled); no speedup claim. Whole-process peak3.53GiB includes baseline/warmup/new calls and GC; it is not isolated live-tape storage and did NOT demonstrate reduced peak RSS. Both probes had95 capped events/maxdiscard.0024194: no physical-accuracy or gradient-FD qualification for43.

The new measured proxy model suggests block10/7/5 for1/2/4 replay workers at3000intervals, versus2/2/1 for eager tapes; four-worker storage proxy5.36GB->1.33GB. This is an analytic extrapolation excluding transient replay workspaces, allocator/GC/model and rank growth, NOT measured full-run memory. Flags remain opt-in; no43 optimization starts automatically. Composite VJP and canonical-center norm are separate research variants, not part of this memory comparison.

## Bounded progression

1. DONE: saved-state two-interval43 resource probes, including nested star replay. Evidence and limits above. Next measure a single bounded parallel-replay configuration using the reduced tape; do not turn this into a thread/block sweep or infer physical accuracy.
2. Resolve or explicitly bound the finite-chi optimizer's gradient inconsistency at the existing N12 saved point. Avoid repeated epsilon/cutoff/thread sweeps that already failed to explain it.
3. Use measured43 resources to specify one finite-budget optimization with an explicit timestep/bond-dimension accuracy strategy and meaningful raw feasible-probability/weight statistics. A noise-tolerant alternative optimizer can be considered if evidence shows the truncation objective is unsuitable for LBFGSB, but it must be labeled a new method and compared on the same objective.
4. Deliver MPS_RESULT plus actual kernel-to-original lift correspondence; classical exact/best-known references must state evidence level. Original-graph probability must never be inferred from lift.

Independent Python RydOpt/Pulser optimization is delegated separately. It should tell us how much objective improvement is obtained per unit time; replay speed alone is not optimizer efficiency. Public RydOpt gate-fidelity and Pulser/external Bayesian APIs need explicit MWIS adapters and common controls/budgets before any fair ranking.
