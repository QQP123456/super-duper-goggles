# MWIS 缩减 × UDG 保形 —— 研究工作目录

当前工程状态与启动准备见 [notes/CURRENT_STATE.md](notes/CURRENT_STATE.md)，数据迁移见 [notes/DATA_LOCATIONS.md](notes/DATA_LOCATIONS.md)。下文保留早期研究背景与当时的任务清单，不代表当前工程完成状态。

实验结果和复用证据从 [成果索引（2026‑11‑20）](notes/RESULTS_INDEX_20261120.md) 查看。Liu 摘要的 Nguyen 嵌入与辅助原子失谐验证见 [任务交接](reports/abstract-liu-20261120/HANDOFF.md)。本次工作区清理的可恢复归档和清单见 [CLEANUP.json](reports/abstract-liu-20261120/CLEANUP.json)。

> 建立于 2026-10-16。研究问题源自：把里德堡阵列求解 MWIS 的实例做经典缩减后，
> 图不再是非 UDG，重新嵌入的代价超过缩减收益。

## 问题陈述

里德堡硬件的原生图是 **UDG**（单位圆盘图）。用经典 branch-and-reduce 缩减 MWIS 实例
能大幅砍掉顶点，但缩减后的图**一般不再是 UDG**。把它嵌回 UDG 需要 gadget
（量子线、辅助原子），**加的原子比减掉的还多 —— 净亏**。

## 文献定位（已确认）

| 文献 | 结论 |
|---|---|
| Kombe & Pritchard 2026, arXiv:2605.07952 | 逐字就是本问题。给出判据 **ξ > ξ\* = 1 − 1/√N**；结论是"直接跑原生实例更实用" |
| Cazals et al. 2025, arXiv:2508.06130 | **定理**：任意图 → 单位圆盘图的任何多项式归约必然**顶点数二次膨胀**且破坏近似保证 |

**→ 在"精确 UDG"这条路上，"缩了再嵌"是被堵死的。**

## 核心假设（本工作要验证的）

> **判据 ξ\* 的前提是嵌入代价 ~O(n²)。但如果缩减只删除顶点，剩下的诱导子图
> 仍然是 UDG（坐标不变、阻塞半径不变），嵌入代价为零 —— 阈值根本不适用，
> 任何缩减都是净赚。**

于是问题变成：**只用「保 UDG 的规则」，能砍多少？**

- 若 ξ_deletion ≈ ξ_full → **白嫖缩减**，问题解决
- 若 ξ_deletion ≪ ξ_full → 得到一条**严格的负面结果**（保 UDG 的核化存在根本极限）

## 文献真空（两个独立子代理确认）

「保 UDG / 保几何的 branch-and-reduce 规则集」在文献里**是空的**。
MWIS 的约化规则体系（Großmann et al. 2024, arXiv:2412.09303）全部定义在**抽象图**上，
没有任何工作追踪或保持几何嵌入。

## 实验记录

实例用 `gen_udg_lattice.sh` 生成（L×L 格点，密度 ρ，阻塞半径 Rb）。

| 实例 | 顶点 | 删除型 ξ_free | LearnAndReduce ξ_full | 核大小 | ξ\*=1−1/√N |
|---|---|---|---|---|---|
| L20 ρ0.7 Rb2 | 264 | — | **1.00**（核空） | 0 | 0.938 |
| L20 ρ1.0 Rb2 | 400 | 0.007 | 0.31 | 275 | 0.950 |
| L20 ρ1.0 Rb3 | 400 | 0.037 | 0.19 | 324 | 0.950 |
| L30 ρ0.9 Rb2.5 | 809 | 0.057 | 0.31 | 559 | 0.965 |

注：ξ_free 用的只是 4 条**弱**删除型规则（孤立/度-1/单纯/闭邻域支配），
**未**包含 unconfined / satellite / critical-set 等强删除型规则，所以是**下界**。

**struction 的影响**（造新顶点，破坏 UDG）：

| 配置 | L20 ρ1.0 Rb2 核大小 |
|---|---|
| `--cyclicFast`（默认） | 275 |
| `--cyclicStrong` | **231** |

## 实验计划

- [x] **E0** 工作目录、可行性探查（WSL、编译工具、源码结构）
- [ ] **E1** 复刻源码基线编译（本目录 `src/`）
- [ ] **E2** 关掉造点规则（`struction_*` + `generalized_fold`）重编译，测 ξ
- [ ] **E3** 补全删除型规则集（unconfined / satellite / critical-set），得到可信的 ξ_free
- [x] **E4** 检查 LearnAndReduce 的核**是不是** UDG（验证"缩减破坏 UDG"）
      → **已实测：核确实不再是 UDG。"缩了再嵌"这条路判死。剩下的唯一窗口是纯删除型减缩。**
- [ ] **E5** λ-precision 检验：里德堡实例的原子最小间距比
- [ ] **E6** （若 E3 乐观）设计新的保 UDG 规则

## 已知的坑

- `deploy/reduce` **必须从 `LearnAndReduce-ACDA25` 目录运行** —— GNN 模型走相对路径
  `models/*.lr_gcn`，从别处跑会段错误（exit 139）。
- 编译产物是 Linux ELF，只能在 WSL 里跑（Ubuntu 26.04 / GLIBC 2.43）。

## 目录

```
src/     LearnAndReduce 源码副本（派生自 D:\Desktop\LearnAndReduce，已 gitignore）
exp/     实验脚本
data/    实例与结果
refs/    文献笔记
notes/   随手记
```


## 当前MPS计算入口（2026-11-12）

N12性能版正式接入、后端适用范围和截断接口见 [MPS后端说明](MPS-UDG-Framework/BACKENDS.md)。最新完整MPS结果及真实lift展示见 [N12交付报告](reports/n12-performance-job-20261112/RESULT-REPORT.md)。上文早期研究计划保留为历史记录。
