# A N12 性能版正式运行结果复审

日期：2026-11-12
对象：`reports/n12-performance-job-20261112/RESULT-REPORT.md`、`RUN.json`、`train/training_summary.csv`、`train/history.csv`、`evaluation/methods.csv`、`accuracy.csv`、`top10.csv`、`INDEPENDENT-SUMMARY.json`、`evaluation/RUN.json`、`SOURCE-MANIFEST.json`、`evaluation/MPS_RESULT.png`、`evaluation/MPS_TOP10_SOLUTIONS.png`
范围：只读最终复审；未运行 Julia、未训练、未新计算、未改产品。

## 结论

- **PASS / ACCEPT。** 这是完整、可复核的 N12 满容量 MPS 优化结果：20 accepted / 22 FG / 22 requests / cache 0，stop = iteration limit（**非收敛**）；train wall **11024.610s**、内部 **10988.252s**；eval **363.109s**、plot exit0；source unchanged。
- **fine MPS（dt .0005）**：E **−21.1501020288**、Popt（权重33）**0.02194608993**、feasible **0.7836369166**；initial MPS（dt .001）E **−7.50034957356**、Popt **2.433522e-6**、feasible **0.0011530391**。
- **dt .001/.0005 门通过**：maxΔp **1.11167e-4 ≤1e-3**、ΔPopt **4.70531e-5 ≤5e-3**、cost diff **1.75013e-4**、norm 1；22 FG 全部 capped0/maxdiscard0；train peak **1.55610 GiB** / eval **1.32479 GiB**。
- **top10 全部合法**；最高概率态 `010000100110` 权重30、p **0.06028944**；最优权重33态 `011000100101` 排名第9、p **0.02194609**；top10 合计 **0.30802127**。**不是抽样10次保证，也不外推43。**
- **无硬阻塞**；有两处口径需保持：初值与 fine 不同网格、20/22 是单次运行计数。

## 1. 原始证据与计数

- `RUN.json`：train completed、exit0、**11024.610s**；evaluation completed、exit0、**363.109s**；plot_exit_code0；`frozen_unchanged=true`。
- `train/training_summary.csv`：initial **−7.500349573563333**、best **−21.149927015691546**、actual_iterations **20**、completed_unique_fg **22**、fg_requests **22**、cache_hits **0**、stop `STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`、内部 **10988.252s**、block32/χ64/cutoff0。
- `train/history.csv`：22 行；cost 从 −7.5003 降至 −21.1499；每行 capped0/maxdiscard0/maxlinkdim64/norm≈1；FG 480–530s；elapsed 10988.203s。
- **20 accepted / 22 FG 仅是本次计数**，不含跨实例/跨 seed 统计；`best` 可能是线搜索 trial，已与 `optimizer_returned.jls` 分开。

## 2. 数值与门

- `evaluation/methods.csv`：initial dt.001 **−7.500349573563327 / Popt 2.4335220359e-6 / feasible 0.0011530391**；best dt.001 **−21.149927015692 / 2.1899036796e-2 / 0.7837151511**；best dt.0005 **−21.150102028839 / 2.1946089931e-2 / 0.7836369166**；norm 均≈1。
- `accuracy.csv`：`passed=true`、maxΔp **1.1116709935e-4**、ΔPopt **4.7053134947e-5**、cost_difference **1.7501314755e-4**、max_discarded **0.0**、capped **0**、seconds **334.209**。与 REPORT 一致。
- 成本距下界 −33 仍有差距；Popt 2.19% 不是高概率最优制备；合法率 78.36% 与成本/最优概率分开报告，正确。

## 3. top10 与独立重算

- `evaluation/top10.csv`（fine）：10 个态全部 `independent=true`；权重 30/29/27/28/25/19/23/26/**33**/27；p 从 **6.02894443%** 到 **1.90365952%**；最优 `011000100101` 排名9、p **2.19460899%**；top10 合计 **0.30802127**。
- `evaluation/INDEPENDENT-SUMMARY.json`：p_sum **0.9999999999999999**；feasible **0.7836369166**；Popt **0.02194608993**；optimal_states 仅 `011000100101`；top10_all_feasible_count **10**；`graph_check_all_4096_passed=true`；`manifest_verified=true`；`all_train_capped_zero=true`；`max_train_discard=0.0`；pulse max changes 12.11757/11.44752/11.61836；train/eval peak 1.55610/1.32479 GiB；total wall 11387.719s。
- 我从 `best_mps_dt0005_probabilities.csv` 的 top10/权重/合法性/概率和与 `top10.csv`、`INDEPENDENT-SUMMARY` 对齐；未演化、未用向量训练。

## 4. 图

- `evaluation/MPS_RESULT.png`：optimized/initial 三条物理脉冲、22 个 completed FG 的 cost 历史、top10 概率、文字框（accepted 20 / completed FG 22 / stop iteration limit / grid PASS / max prob diff 0.000111 / 三种方法 cost-Popt-feasible）。与 CSV 一致。
- `evaluation/MPS_TOP10_SOLUTIONS.png`：10 个合法独立集图，权重/p 与 top10 一致；最优权重33在图#9。
- `evaluation/plot.log` 为空但 plot exit0；两图均非空、可读。图中的 Popt 百分比是四舍五入，精确值以 methods/CSV 为准。

## 5. 口径与边界（保持报告已声明）

1. **初值 dt .001 与 fine dt .0005 不同网格**；REPORT 的 Popt gain **9018.24×**、feasible gain **679.63×** 是“初值 dt.001 → fine dt.0005”的读数，不是严格同网格算法对照。若需严格比较，应用 initial dt.001 vs best dt.001（Popt gain≈9001×、feasible≈679.7×）；结论量级不变。
2. **20/22 是单次运行计数**；不是跨实例接受率，也不保证其他实例/seed；REPORT 已写明。
3. **top10 是从完整4096分布读出的枚举**；不是随机抽样10次必得，也不外推43；REPORT 已写明。
4. **Popt 2.19% / 最高态6.03%**：成本下降、合法率提高明显，但不是高概率最优态制备；不得称“求解成功/已收敛”。
5. 22 FG 均 capped0/discard0；满容量 χ64/cutoff0；无向量/Cheby/经典修复；43 不外推。
6. train/eval source manifest 未变；`RUN.frozen_unchanged=true`；`INDEPENDENT-SUMMARY.manifest_verified=true`。

## 6. 放行

- **结果复审：PASS / ACCEPT。** 无硬阻塞；数字、图、独立重算、身份与计数一致。
- **边界**：单次运行、初值/fine 不同网格、20/22 非跨实例、top10 非抽样保证、Popt 非高概率最优、43 不外推。
- 本复审未运行 Julia、未训练、未新计算、未改产品；仅新增本报告。
