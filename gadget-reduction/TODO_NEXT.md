# Future Experiments & Notes (`udg_reduction_pipeline`)

## Plan B (Deferred for Later): Macro-Scale Noise & Hardware Survival Comparison
Compare **Route 0 (Direct Weighted Gadget)** vs **Route 2 (Reduce-First → Weighted Gadget)** on medium/large non-UDG instances (e.g., `core30_periph36_w` 2,960 vs 2,135 atoms; `er_n55_p14_w` 7,296 vs 5,898 atoms; BA scale-free instances 734–4,171 vs 0 atoms) without requiring full Hilbert-space simulation:
1. **No-defect survival probability**: $(1 - \epsilon)^{N_{\text{emb}}}$ across single-atom error rates $\epsilon \in [10^{-4}, 10^{-2}]$ and ARC-calibrated $^{87}\text{Rb}\ 70S_{1/2}$ blackbody-limited lifetime ($\tau \approx 150\,\mu\text{s}$ at 300 K).
2. **Monte Carlo defect-injection decoding robustness**: Inject random bit-flip / loss / ancilla-chain defects at rate $p_{\text{err}}$ into optimal King's-grid configurations, run `UnitDiskMapping.map_config_back` + `reduce_and_lift` lift, and compare:
   - Decoded original-graph legality rate (zero conflicting edges),
   - Decoded approximation ratio $w(S_G) / w^*$,
   - Impact of turning off edge-increasing `struction` before embedding (to check both atom count and minimum logical detuning resolution `1 / (2 * max_w)`).
3. **Fast classical double-lift verification for large Route 2 instances**: Solve the small abstract kernel $K_{\text{orig}}$ via HiGHS MILP (`<0.05s`) instead of 60s MILP on the 5,000+ atom King's grid to achieve 15/15 fast exact verification.
