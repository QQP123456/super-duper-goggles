# Julia discipline / Cheby workspace audit

Scope: current prepared43 path, not archived experimental scripts. No fullT3/43training/new physical reference. Preserve restart capability and existing ready path until candidate evidence supports a merge.

Cheby is QuantumPropagators.jl, not Julia stdlib. Installed ChebyWrk is parametric and owns three reusable state buffers; cheby! calls mul!/copyto!/axpy!/lmul!. A small full-state vector and dynamic-rank differentiable MPS have different storage/lifetime requirements. Do not overwrite captured SVD/MPS data retained by the adjoint.

Three audit dimensions: concrete container/field types, mutable global accesses, and reusable/in-place intermediates. Use actual loaded fields and code_warntype/code_typed on small kernels; distinguish init/diagnostic/optimizer scheduling from tensor hot loops. A nonparametric struct whose fields are concrete is fine; const module bindings/typed task-owned workspaces are not automatically defects. Do not mechanically replace Function[] with Any[] or remove necessary copy snapshots.

Two isolated changes to test: typed finite-union factor-cache records with a function barrier; reusable spectrum-bisection value/residual buffers, without computing unused derivatives inside the root search. Final g/gs/gt/dt remain owned by the tape. Preserve floating expressions and reduction order, rank/retry/trace/target. Exact equality requested on seven saved cases; output/input/task guards. Performance: nine alternating32-call batches vs selected backend, with first specialization separate; no thread/parameter scan.

If local correctness passes, oneN4 fullgradient comparison to existing data and one real43saved high-rank/two-interval paired group at32 (warmup+three pairs), not64/T3. Budget: local240s,N4180s,43short600s. No FD/optimization. Merge only if shortFG gives a stable net benefit without numerical/trace/cache regression; otherwise retain isolated changes/report. If merged, refresh pure64setup/restart roundtrip/source qualification without an FG; explicitly no new64physical qualification.

Outputs: REPORT.md, findings/inference/benchmark tables, instrumentation changelog, actual source snapshots and before/after hashes. Raw numerical data under DATA/GRAPE/performance-archive-20261117/julia-discipline-20261117/. This test does not promise to remove heterogeneous AD operation dispatch; inventory it with evidence for a separate rewrite if warranted.
