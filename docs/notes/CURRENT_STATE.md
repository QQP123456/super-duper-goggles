# Current project state (authoritative navigation)

> **LATEST OVERRIDE (2026-12-21)**: 本项目主线已全面推进至 **真非 UDG 王棋格点 Gadget 辅助脉冲塑形（`v2_exact` 严格对角阻塞 $^{87}\text{Rb}\ 80S_{1/2},\ a=5.60\,\mu\text{m}$ + Ising 自旋中心化）** 及 **三后端 GPU/MPS 扩展引擎（`gadget-reduction/mps_gpu/`）**。
> - **最新研究进展总览**：见 [`docs/RESEARCH_PROGRESS.md`](../RESEARCH_PROGRESS.md)
> - **机器直出最新全套实验总表（`m0`–`m8`、`m1b`、`m5b`）**：见 [`results/revision_v2_exact/SUMMARY_V2_EXACT.md`](../../results/revision_v2_exact/SUMMARY_V2_EXACT.md)
> - 以下为 2026-11 原生 UDG / N12 / N43 阶段的历史运行记录，仅作追溯保留。

---

Updated 2026-11-17. Latest user instructions override historical notes. Full chronology: PROJECT_MEMORY.md; archived locations: DATA_LOCATIONS.md.

## Goal and confirmed results

UDG-preserving MWIS reduction -> preserved geometry/weights -> global three-channel MPS pulse optimization -> raw outcomes -> real lift -> independent verification/presentation.
Accepted N12:20accepted/22FG, fine feasible mass78.36%, Popt2.19%, kernel33->original64; independent Pulser replay passed. Formal optimization/propagation used MPS.
Failed43 archived:19accepted/29newFG, sampled feasible29.10%, highest observed legal kernel77 lifted118; reference kernel84/original125. Performance/sampling completion is not physical convergence or successful solve. Old hard-TSVD ~8% gradient issue was not globally closed; smooth-forward evidence is a different objective/path.

## Latest selected backend

**2026-11-25 N20 fixed-pulse check.** The gentler `n100_d16_006` kernel sampled the exact weight 55 in three refined hard-SVD runs. At χ16, 1500→3000 steps changed legal mass estimate 67.29%→91.19% and cost by 3.44. At 1500 steps, χ16→32 barely changed cost but shifted site density by up to 0.0695 and sum of optimum probabilities from 0.119% to 0.273%. Both single-axis convergence checks failed. No optimizer or 43-point job started. [Report and density figure](../reports/mid-size-udg-20261124/pilot20/REPORT.md).

**2026-11-25 N12 matched-start benchmark.** Strict common replay from the verified Bloqade pulse gave Popt 23.1943% at start, 48.6518% after four-parameter search (600 s), 4.5294% after 300-step MPS–GRAPE (599.252 s), and 73.9081% after 3000-step full-state GRAPE (100 FG, 89 accepted, 113.722 s). The 300-step exact vector reproduced the MPS starting cost (−4.550765) within 2e−12, while 3000 steps matched strict baseline −26.718313 within 0.000681. Use the comparison only for this instance and these budgets. [Report and Rydberg density figure](../reports/n12-matched-budget-20261125/REPORT.md).

**2026-11-25 truncation decision for evaluation.** Use hard SVD as the default for fixed-pulse forward evaluation and candidate acceptance. In the 8–9 site sweep it had lower same-grid full-state probability TV in 28/36 pairs (12/12 at χ=8). Smooth V4 remains an experimental training surrogate: its own AD agreed with its own FD, yet 4/9 tested directional derivatives had the opposite sign to the full-state target. This decision does not change the existing high-dimensional training backend. Evaluate each size and pulse with independent bond-cap and time-step refinement, and require stability in cost, legal-state mass and the probabilities used for the claim. Local discarded weight and cap hits are diagnostics. See [truncation sweep](../reports/truncation-sweep-20261124/REPORT.md).

train_prepared -> SpectralBackend -> Merged/Compact/Prepared -> generated smooth AD/fused steps.
Preserved exact per-star SVD/Parts cache, link remap, star lifetime compaction and spectralVJP workspace. New2026-11-17 merge: concrete finite-union cache records/function barriers plus Cheby-style spectrum-root scratch (no unused derivatives in bisection). Final derivative data remains owned. No production physics/vendor/propagation-order change.
Seven real matrix Parts exact, N4fullg passed,43saved-chi32/twointerval warmFG16.0202->14.8278s (-7.44%), allocation -1.67%, all3paired wins, cost/g/trace/stats unchanged. Earlier spectral-workspace short gain9.41% is separate, not multiplicatively extrapolated to fullT3. No new64FG/full43T3/FD/optimization. Report: reports/julia-discipline-20261117/REPORT.md; qualification same directory.
Residual dynamic containers: AD Vector{Function}, abstract trace rows. Nonparametric models with concrete fields are already acceptable. Mutable source-assembly strings are initialization metadata, not proven numeric global bottlenecks. Do not claim all Julia type issues are solved.

## Paused job (2026-11-18, resume available)

Same n100_d16_009 original100 ->43kernel/166edges, same geometry/RCM/scale/lambda11.
N12 ORIGINAL physical initial pulse (not optimized warmstart): delta -37.699 increasing to+37.699.
151nodes/150intervals/T3/dt.02, three physical controls:453entries,449free. Earlier restart prose saying903 was wrong; actual code/setup always used453.
User selected maxdim64/cap64; actual ranks1..64, cutoff1e-6; initial ground state.
Julia8/BLAS1/GC1/replay2, block1. Max20accepted/200newFG, NO training wall limit. Native convergence/failure/manual pause still apply. Full64 timing/RAM unmeasured; previous planning envelope30..60h assumes heavy64usage and ~30FG, not a promise.
Setup and checked_ready pass. Old preparation archived prepared-revision07. READY: reports/mps43-speed-20261116/READY.json. Qualification includes inherited backend/restart evidence and new local/N4/43short checks, NOT new64physical qualification.

## Durable pause/reboot/resume

User explicitly canceled default pause at10: pause-after0, manual only.
Scripts START_MPS43_PREPARED.cmd / PAUSE_MPS43_PREPARED.cmd / RESUME_MPS43_PREPARED.cmd.
Save complete L-BFGS-B arrays,x/f/g, pending/completedFG phase, counters/history/cache/stall/bestMPS and code/input/environment/library identity; checksum/temp replacement/previous generation. Pause finishes currentFG, exits child, then readout/lift/plots; SAFE_TO_SHUTDOWN.json covers owned job only. No OS shutdown is performed.
Resume creates a new run, preserves old evidence, retains curvature/line search and cumulative limits. InterruptedFG recomputes; no arbitrary-power-loss zero-loss guarantee. Do not edit/update sources/dependencies between pause and exact resume. Small real-LBFGSB fresh-process three-boundary tests passed bitwise; actual43setup roundtrip refreshed after this merge. No actual reboot or full43restart experiment.
Usage: reports/mps43-resume-20261117/USAGE.md. New backend does not change checkpoint schema or optimizer logic; checkpoint files will be created by the running job; inspect actual files rather than assume a completedFG.

## Closed explorations / data

Local parallel VJP: correct but no stable aggregate benefit; not merged.
Contraction order:774offline trees, theoretical saving0.000377743%, no peak reduction; no change.
Bumper arena vs existing scratch: local overall0.32% slower, no useful allocation gain; no change. Installed deps remain isolated, original environment unchanged.
Reports: mps43-parallel-20261116, mps43-contraction-order-20261117, mps43-arena-20261117.
Raw evidence: DATA/GRAPE/performance-archive-20261116 and -20261117; next real result DATA/GRAPE/43atoms/run-<timestamp>. Minimal runtime package remains separate from archived Python/GPU experiments.
Figures MUST use accepted N12 white3x2 MPS_RESULT and blue/orange/purple kernel/lift/reference panels, weights/probability scope clear. See RESULT_PRESENTATION_STANDARD.md.

User explicitly launched the long job2026-11-17. RUN output: D:\Desktop\DATA\GRAPE\43atoms\run-20261117-101255. Supervisor PID23204, Julia PID27440. Do not modify pinned sources or start a duplicate. Automatic supervisor logging/checkpoints/readout are active; no conversational continuous monitoring. No new agent delegated. User5h refers to Codex quota window, not automatic runtime deadline.

## Runtime synchronization (2026-11-17)
Fullpipeline now also has latest43code in D:/Desktop/code/全流程测试/mps43_runtime (README/source/setup verified), parent43latest launcher; N12 remains unchanged. Currentjob still uses originalengine, not thiscopy; no duplicate started. Originaljob exactresume must keep originalengine source/path. Generated kernels+18config fields equal; metadata I/O in copy explicitlyUTF8. Latest observed6FG/2accepted,7thbackward115 at5.44h; no sampled result yet. Report reports/mps43-runtime-sync-20261117/REPORT.md.

## LATEST OVERRIDE: safely PAUSED2026-11-18

2026-11-18 orderly pause complete, RUNpaused/SAFE ready.16FG/7accepted/14.2859h;bestFG16cost7.899192988(initial83.253580399),latestaccepted14.696125396. Actualcheckpoint553588B SHA8bc6713596d5350f565b421295c6c3699cc112f99de9cdc869176657de90d187 loaded/allLBFGSBfields restored,no solverstep;phasecall_solver/taskFG_LNSRCH;453variables,identities unchanged.4096samples/0legal,top10allinvalid,mostfrequentW88/p11.23518%/6conflicts,top10p47.73324%;NOlift/repair. OneknownclassicalW84bitstring p7.8753e-45 in approximateMPS only,not totalPopt orphysicaltruth;reference84/125. Bestcapped4016/6342=63.32%,maxlocalerror.0008351,physicsunconverged. N12stylecurrentfigures visually checked,inputhashesunchanged. Pinned oldrenderer hardcodedchi32/+1baseline/no-legalpath left unchanged for exactresume; newdisplay-onlyno-legalrenderer used. FirstPathfinalization imageattempt preserved; no sampling/evolution repeated. Logs/report reports/mps43-pause-20261118. Resume ORIGINAL scripts/RESUME_MPS43_PREPARED.cmd with D:\Desktop\DATA\GRAPE\43atoms\run-20261117-101255, cumulative20accepted/max200FG,manualpauseonly. Bothoriginalprocesses23204/27440 andverificationJulia exited,no newtraining/OSshutdown.


## N43 paused-result analysis 2026-11-18
Saved-state-only analysis complete; no new evolution/FG/training. Mean conflicting edges initial17.10695 -> best9.25721; initial/best4096shots each0legal, sample minimum conflicts8 ->4. Sample mean cost7.5173 agrees with objective7.8992 (-0.752SE). lambda11>maxweight10 ensures discrete global minimum legal, not optimizer success. Best capped4016/6342 (63.32%); N43 physical/gradient accuracy remains unqualified. Cannot predict time-to-useful-legal-result. At observed cadence ~26.5h MORE to20accepted only, NOT time-to-solution. Run remains PAUSED; exact-resume sources/checkpoint unchanged. Report: reports/mps43-result-analysis-20261118/REPORT.md; ANALYSIS.json/CONFLICTS_AND_COST.png.


## RESUMED by explicit user request 2026-11-18
Original Prepared launcher restored paused run run-20261117-101255 into new output D:/Desktop/DATA/GRAPE/43atoms/run-20261118-093842; supervisor17580/Julia17288. Source/input guards passed; checkpoint loaded and identity assertion passed before observed model_build. Retains16FG/7accepted; cumulative20accepted/max200newFG, no wall cutoff/manualpauseonly, chi64/cap64/cutoff1e-6/dt.02 unchanged. No duplicate or fresh-start optimization. Launcher maintains background logs/checkpoints/readout; no conversational continuous monitoring. Report reports/mps43-resume-20261118/LAUNCH.json.


## LATEST: power loss, recoverable but NOT RUNNING (2026-11-18)
User reported outage. Newest run D:/Desktop/DATA/GRAPE/43atoms/run-20261118-093842 has checkpoint verified, fallbackfalse/allLBFGSBfields restored/source-env-library unchanged/xfgfinite; sha c67d9312f1d184520ca77543d05dc9d026b73c60205d3448a6fcc733fd108808.19completeFG/8accepted/bestFG19cost7.729296609441118/latestacceptedFG16cost7.899192988; elapsed60121.147s. Phaseevaluate_fg/taskFG_LNSRCH; FG20interruptedforward7/150 mustrecompute. NoJulia before check; verifierexit0,noevolution/FG/training. OriginalRUNtraining stale fromoutage. Userrequestedcheckonly,notresumed. Nextresume ORIGINAL launcher with run-20261118-093842 (not previousgeneration). Report reports/mps43-powerloss-20261118/REPORT.md.


## LATEST: user requested result then RESUME 2026-11-18
FG19best readout once4096shots/0legal/minconflicts4/mean9.18823; top observedW88/6conflicts/p.1121549469; cost7.72930 vsFG16 7.89919, no material distribution improvement. Readout saved oldrun/interim-readout-20261118. Original Prepared launcher resumed newestcheckpoint run-20261118-093842 into D:/Desktop/DATA/GRAPE/43atoms/run-20261118-182159, supervisor26128/Julia21456. Source/input/checkpointidentity passed, cumulative19FG/8accepted retained; sameparams,20accepted/max200FG,no wall cutoff/manualpauseonly. Report reports/mps43-resume-after-powerloss-20261118/REPORT.md. EarlierNOT RUNNING entry superseded.
