# 历史归档目录（`archive/`）

本目录集中存放已被当前唯一主线 **`v2_exact`（$^{87}\text{Rb}\ 80S_{1/2},\ a=5.60\,\mu\text{m}$ 严格对角阻塞 + Ising 自旋中心化）** 替代的早期实验脚本与历史数据，仅供追溯对比，**严禁与主线 `results/revision_v2_exact/` 混用**：

| 子目录 | 物理口径 | 归档原因 |
| :--- | :--- | :--- |
| `archive/legacy_70S_checks/` | $^{87}\text{Rb}\ 70S_{1/2},\ a=5.20\,\mu\text{m},\ \Delta_{\text{end}}=16\,\text{MHz}$ | $V_{\text{diag}}=5.45 < \Delta_{\text{end}}$，存在对角双激发泄漏；已由 `v2_exact` 替代 |
| `archive/revision_80S_v1/` | $^{87}\text{Rb}\ 80S_{1/2},\ a=6.50\,\mu\text{m},\ \Delta_{\text{end}}=20\,\text{MHz}$ | 首版 $80S$ 仍存在 $V_{\text{diag}}=6.90 < \Delta_{\text{end}}$；已由 `v2_exact` 替代（含原 `TODO_REVISION_80S.md`） |
| `archive/n55_mps_unconverged/` | $^{87}\text{Rb}\ 80S_{1/2},\ N=55$ MPS-GRAPE 探测 | 受限于 `chi=32` 截断噪声与 2D 纠缠 SVD 耗时（未收敛，`P_opt: 0.057%→2.98%`），不进入正文主表（原始产物位于 `D:\Desktop\DATA\gadget-runs\archive_n55_mps_unconverged\`） |

当前所有有效主线脚本与数据均位于：
- `scripts/revision_v2_exact/`
- `results/revision_v2_exact/`（完整中文分类目录见 [`results/DATA_INDEX.md`](../results/DATA_INDEX.md)）
