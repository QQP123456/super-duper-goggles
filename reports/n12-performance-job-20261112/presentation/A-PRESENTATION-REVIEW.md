# A N12 性能版结果展示与真实lift复审

日期：2026-11-12
对象：`reports/n12-performance-job-20261112/presentation/` 的 `PRESENTATION-REPORT.md`、`lift_summary.json`、`kernel_original_mapping.csv`、`lift_run/result.json`、`MPS_RESULT.png`、`MPS_KERNEL_LIFT.png`、`INPUT-SHA-BEFORE.json`、`INPUT-SHA-AFTER.json`、`PRESENTATION-SOURCE-MANIFEST.json`、`REPLAY-COMMAND.json`；`notes/RESULT_PRESENTATION_STANDARD.md`
范围：只读展示验收；未运行 Julia、未训练、未新求解、未改产品。

## 结论

- **PASS / ACCEPT。** 新展示符合 `RESULT_PRESENTATION_STANDARD.md`：主图保留原版式并加 top10 W/%、经典核33/-33参考线、原图64参考；第二图三面板为12核→50原图真实lift→独立经典原图最优；映射0基、offset/权重恢复、概率scope、输入身份均正确。
- **无硬阻塞。** 映射/权重/经典最优引用/概率scope/展示偏好均核对一致；旧evaluation图保留，未新增MPS演化/训练/修复。
- 需保持的口径：**p=2.1946%是kernel MPS概率，不是50点原图量子概率**；**64=33+31，31=新增23+保留权重修正8，不能称新增顶点权重31**；**经典exact来自独立DP，不是bridge的optimality_proven**。

## 1. 核→原图映射与权重

- `kernel_original_mapping.csv`（0基）：k0→v0 w6/6、k1→v1 9/9、k2→v6 8/8、k3→v7 7/7、k4→v14 5/5、k5→v15 7/7、k6→v19 4/4、k7→v20 9/9、k8→v28 7/7、k9→v29 10/10、k10→v44 7/7、**k11→v45 2/10**。
- 选中核 `011000100101` → k1,k2,k6,k9,k11，核权重 **33**；top10 概率排名 **9**、p(kernel) **0.02194608993**。
- 真实lift `lifted_selected`=[1,6,8,19,27,29,38,45]；`direct_mapped_kernel_selected`=[1,6,19,29,45]，原权重 **41**；`restored_selected`=[8,27,38]，新增权重 **23**；**offset 31 = 23 + 8**（8 为 k11→v45 的 2→10 修正）；**lifted weight 64 = 33 + 31**。
- `lift_summary.selected_weight_changes` 记录 k11→v45 2→10；`retained_selected_original_weight=41`、`restored_selected_weight=23`；`lifted_independent=true`、`weight_identity=true`、`replayed_kernel_identical=true`。
- **不能写成“新增顶点权重31”**；报告与图已写明 offset=23+8。

## 2. 经典参考

- `classical_kernel`: exact memoized include/exclude DP，weight **33**，vertices [1,2,6,9,11]，memo 51。
- `classical_original`: exact DP，weight **64**，vertices [1,6,8,19,27,29,38,45]，**0.047s / 14332 memo**；与本次 lift 顶点集合**相同**（`matches_one_classical_optimum_vertex_set=true`）。
- 经典核/原图搜索未使用 MPS 概率或最优权重 hint；`lift_run/result.json` 的 `optimality_proven:false` 是 bridge/lift 的证明等级，不是这两个独立 DP 的结论。图/报告写“independent classical exact reference”，正确；不要把 bridge 的 false 与 DP exact 混写。

## 3. 概率scope

- `probability_scope`：kernel outcome probability；原50图未被量子演化。`MPS_KERNEL_LIFT` 底部明确写 “Probability belongs to the kernel outcome. The 50-vertex original graph was not quantum-evolved.”
- 主图 Popt 2.19% 是 kernel MPS 概率；经典64是原图经典参考，不是原图量子概率；没有把 2.19% 说成高概率最优制备。
- top10 是完整4096分布枚举，不是抽样10次保证；不外推43。

## 4. 展示与图

- `MPS_RESULT.png`：三行两列保留原版式；top10逐条 **bitstring/W/原始概率%**，全部绿色independent；右上实际优化历史（FG trial轴）加 **classical exact kernel 33 / cost −33** 参考线；右下文字含 accepted20 / completed FG22 / stop iteration limit / grid PASS / max prob diff 0.000111 / 三种方法 cost-Popt-feasible，并列出 **Classical exact kernel W=33、reference state 011000100101、lifted W=64=33+31、classical exact original W=64**。
- `MPS_KERNEL_LIFT.png`：左12核、中50原图lift、右独立经典原图最优；蓝=保留入选、橙=lift恢复新增8/27/38、紫=经典参考；底部列出 k1→v1、k2→v6、k6→v19、k9→v29、k11→v45（0基）、offset 31=added 23+retained correction 8、概率scope。与 CSV/JSON一致。
- 旧 `evaluation/MPS_TOP10_SOLUTIONS.png` 保留，但不再是主交付；主交付为新两张图，符合用户偏好。

## 5. 身份与无新计算

- `INPUT-SHA-BEFORE.json` 与 `INPUT-SHA-AFTER.json` 完全相同：train best_candidate/best_pulse、evaluation top10、原图 graph/coords、核 graph/mapping 均未变。
- `PRESENTATION-SOURCE-MANIFEST.json` 的 `present_n12_lift.py`/`plot_n12_performance.py` 当前与快照 SHA 一致（4925…/eb30…）。
- `REPLAY-COMMAND.json` 与 `bridge.stdout.log` 记录真实恢复：原图50/293边、UDG PASS、kernel 12/21、offset31、外部解5/12、lifted8点/weight64；`result.json` status ok，`kernel_induced`/`kernel_coords`/`weight_identity`/`lifted_independent` 全 true。
- 没有新增MPS演化/GRAPE训练/概率修复；展示脚本仅做经典DP、缩减lift和绘图；source快照是审计副本，不是独立运行包。

## 6. 遗留/边界

1. **bridge `optimality_proven:false`**：只说明 bridge 没有证明 lift 最优；两个 classical DP 是独立的 exact 参考。建议在 README/图注中保持“independent exact DP”措辞，不要写成 bridge 证明。
2. **p 为 kernel**；原图未量子演化；不得把 2.19% 写成原图量子概率或高概率最优制备。
3. **top10 枚举不是抽样10次**；20/22 是单次运行计数；初值 dt.001 与 fine dt.0005 不同网格；均已在旧报告声明，展示沿用。
4. **映射≠lift**：本次已在新目录确定性重放缩减、核权重/边/mapping 匹配后才提交 MPS 核解；未来其他实例必须显式适配，不能继承本 case 路径。
5. **DP 仅本N50实例**；不承诺大图性能，禁止自动枚举 2^N。
6. **展示偏好已落地**：主图版式、top10 W/%、经典参考、核→lift、停用10小图画廊；旧文件保留。

## 7. 放行

- **展示验收：PASS / ACCEPT。** 主图/第二图、映射、权重、经典参考、概率scope、身份均一致；无硬阻塞。
- 仅保留上述口径/边界；不重复旧训练审查。
- 本复审未运行 Julia、未训练、未新求解、未改产品；仅新增本报告。
