# 数据分类与文件标签总索引（`results/DATA_INDEX.md`）

> **一眼看懂怎么找数据**：
> - **【当前主线 — 论文唯一采用】**：全部集中在 `results/revision_v2_exact/`（物理口径：$^{87}\text{Rb}\ 80S_{1/2},\ a=5.60\,\mu\text{m}$ 严格对角阻塞 + $c_{\text{tail}}=1/2$ 静态尾校准），并已同步一份副本到论文写作区 `D:\Desktop\学习课件\论文撰写\data\revision_v2_exact\`。
> - **【历史归档 — 严禁混入正文主表】**：已全部移至仓库 `archive/` 及本地数据盘 `D:\Desktop\DATA\gadget-runs\archive_70S_a520\`、`runs_80S_safe\`。

---

## 一、论文主线汇总数据（`results/revision_v2_exact/`）

### 1. 总表与原子物理校验
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`SUMMARY_V2_EXACT.md`](revision_v2_exact/SUMMARY_V2_EXACT.md) | `【总表】` | 机器直出零手抄全套 Markdown 汇总总表（对应论文全部表格） | 涵盖 `m0`–`m8`、`m1b`、`m5b`、`m5c` |
| [`m0_arc_80S_audit.json`](revision_v2_exact/m0_arc_80S_audit.json) | `【原子谱】` | ARC 精确计算的 $^{87}\text{Rb}\ 80S_{1/2}$ 常数、Förster 失谐与各向异性 | $C_6/2\pi=4161.72\ \text{GHz}\cdot\mu\text{m}^6$，$\tau=203.71\,\mu\text{s}$，$|\Delta E_F|=0.4461\ \text{GHz}$，面内各向异性 `0.0%` |

### 2. 主实验表 I & 表 II（封闭 + 开放 MCWF + 解码 + SPAM）
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`m1_table12_decoded_and_paired_stats.json`](revision_v2_exact/m1_table12_decoded_and_paired_stats.json) | `【主表I/II】` | `K23`（7 方案×2 时长）与 `C5`（6 方案×2 时长）全部 26 组封闭/开放 MCWF（$N_{\text{cond}}=256$ CRN 配对）、4,096 shots 原图解码、配对 $t$/Wilcoxon 检验与 SPAM 敏感度 | `K23` 9ch 闭 `95.66%` / 开 `76.00%` / 原图 `82.69%`；`C5` 10ch 闭 `90.39%` / 开 `71.61%` / 原图 `79.93%` |
| [`m1b_k23_gadget_T2_deep_opt.json`](revision_v2_exact/m1b_k23_gadget_T2_deep_opt.json) | `【收敛诊断】` | `K23` 9ch $T=2\,\mu\text{s}$ 的 5 起点 150 步深度优化记录（证明旧 40 步未收敛，并将最优平滑脉冲晋升进 `m1`） | 5 起点均达 `92.73%–95.66%` 闭；最优 `95.66%` 闭 / `76.00%` 开（放松正则达 `97.15% / 77.73%`） |

### 3. 全阵列零对角截断验证（硬阻塞近似校验）
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`m2_full_array_nodiag_verify.json`](revision_v2_exact/m2_full_array_nodiag_verify.json) | `【零对角验证】` | 30 原子 `C5`（9.07M 维）与 31 原子 `K23`（24.18M 维）不截断对角双激发的 GPU 直接演化 | `C5` 10ch 泄漏 `0.17%`、全空间 `63.58%`；`K23` 9ch 泄漏 `12.77%`、全空间 `48.61%`（26ch `73.79%`） |

### 4. 强基线、30 种子随机分组与样本外大拓扑
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`m3_strong_baselines_and_30seed.json`](revision_v2_exact/m3_strong_baselines_and_30seed.json) | `【基线+随机】` | 合并总文件：16 参全局 CMA-ES、$T=6,8\,\mu\text{s}$ 长扫描、静态斜率缩放、及 `K23`/`C5` 各 30 种子随机分组分布 | 强基线开放均 $\le 8.58\%$；`C5` 随机 22/30 归零 vs 原语 `90.39%`；`K23` 随机均值 `95.68%` vs 原语 `95.66%` |
| [`m3_strong_baselines_and_30seed_k23.json`](revision_v2_exact/m3_strong_baselines_and_30seed_k23.json) | `【分拓扑原件】` | `m3` 的 `K23` 分拓扑原始 JSON（已合并入上表 `m3_strong_baselines_and_30seed.json`） | — |
| [`m3_strong_baselines_and_30seed_c5.json`](revision_v2_exact/m3_strong_baselines_and_30seed_c5.json) | `【分拓扑原件】` | `m3` 的 `C5` 分拓扑原始 JSON（已合并入上表 `m3_strong_baselines_and_30seed.json`） | — |
| [`m4_out_of_sample_topo3_3p45M.json`](revision_v2_exact/m4_out_of_sample_topo3_3p45M.json) | `【第3拓扑】` | 样本外 32 原子 / 3.45M 维 `topo3_large_turn` 的 5 方案封闭 + $N_{\text{cond}}=256$ MCWF 结果 | `baseline` `15.70%` → `parity_role` `57.45%` / `gadget_role` `55.83%` / `per_ancilla` `59.65%` |

### 5. 无态矢纯采样硬件闭环与平滑波形 CSV
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`m5_adaptive_crab_closedloop.json`](revision_v2_exact/m5_adaptive_crab_closedloop.json) | `【纯采样CRAB】` | `K23` 9ch 36 参全窗 `CRAB_B4`（精确 L-BFGS-B 上界 + 自适应 $\alpha$ 纯采样 CVaR-CMA-ES） | 纯采样 36p 闭 `40.35%` / 开 `32.91% ± 0.72%` |
| [`m5b_hardware_closedloop_enhanced.json`](revision_v2_exact/m5b_hardware_closedloop_enhanced.json) | `【纯采样扩展】` | `C5` (10ch) & `K23` (9ch) 的 `WinKnot_B4/B6` 与 `CRAB_B6` 精确上界 + `CRAB_B6` 纯采样闭环 | `C5` 60p 纯采样闭 `41.22%` / 开 `34.14% ± 0.65%`；`K23` 54p 纯采样 `18.09% / 15.66%` |
| [`m5c_winknot_closedloop.json`](revision_v2_exact/m5c_winknot_closedloop.json) | `【模拟纯采样同预算】` | 衰减隔离 + 同预算（`2,580 evals × 1,024 shots`）多随机种子对照（原件在 `m5c_runs/*.json`，含 `1,068 evals` 里程碑） | `K23` 36p ($n=3$) `WinKnot` 闭 **`75.34% ± 5.43%`** / 开 **`59.24% ± 5.30%`** vs `CRAB` `59.29% / 46.16%`；`C5` 40p ($n=1$) `CRAB` `40.19% / 30.91%` vs `WinKnot` `31.82% / 24.72%` |
| `m5_k23_crab36_{shot_closedloop,exact_lbfgsb}_channels.csv` | `【波形CSV】` | `K23` 9 通道平滑 CRAB 脉冲（401 点宽表 `t_us, ch_MHz`，直接画 Backup 波形图） | $\max|\delta|=7.66 / 4.03\,\text{MHz}$ |
| `m5b_c5_crab60_{shot_closedloop,exact_lbfgsb}_channels.csv` | `【波形CSV】` | `C5` 10 通道平滑 CRAB 脉冲（401 点宽表，直接画图） | $\max|\delta|=7.09 / 4.92\,\text{MHz}$ |
| `m5b_k23_crab54_exact_lbfgsb_channels.csv` | `【波形CSV】` | `K23` 9 通道 6 模态平滑 CRAB 精确上界脉冲（401 点宽表） | $\max|\delta|=9.06\,\text{MHz}$ |

### 6. 物理机理、噪声相图与跨权重边界诊断
| 文件名 | 标签 | 里面是什么数据 | 关键实测数字 |
| :--- | :---: | :--- | :--- |
| [`m6_spectrum_and_counterfactual.json`](revision_v2_exact/m6_spectrum_and_counterfactual.json) | `【能谱+反事实】` | `K23` 与 `C5` 瞬时 Lanczos 低 5 态能谱 + 16 组时间窗反事实因果消融 | 挖除 `[0.75, 1.35] us` 令开放成功率由 `76.00% → 0.96%` (`K23`)、`71.61% → 7.22%` (`C5`) |
| [`m7_noise_deph_crosstalk_transfer.json`](revision_v2_exact/m7_noise_deph_crosstalk_transfer.json) | `【噪声+迁移】` | $\gamma_{\text{deph}}$ / $\tau$ / $f_{\to g}$ 扫描、AC Stark 串扰、开/闭位置与拉比/失谐抖动、16 实例跨权重迁移 | 5% 串扰保持 `95.3%`；同解分支开 `59.49%`、翻转分支 `0.00%` |
| [`m10_rydberg_densities_v2_exact.json`](revision_v2_exact/m10_rydberg_densities_v2_exact.json) | `【里德堡密度】` | `K23`（13 组脉冲）与 `C5`（10 组脉冲）逐原子精确里德堡密度 $\langle n_i \rangle$ 及 6 时刻演化快照 | 配套 8 组 300 dpi PNG/PDF 空间密度图见 `results/revision_v2_exact/figures_rydberg_density/` |

---

## 二、外部原始数据盘地图（`D:\Desktop\DATA\gadget-runs\`，不入 Git）

| 目录 | 标签 | 存放内容 |
| :--- | :---: | :--- |
| `runs_80S_v2_exact/` | `【主线原始产物】` | 26 组逐切片脉冲 CSV、26×4,096 原始投影比特串、30 种子脉冲原件、`large_mps_candidates/`（48/55/61 原子核图）、40-iter 旧版脉冲归档 |
| `planA_v2_cyclic/` & `planA_v3_c5/` | `【拓扑原件】` | `K23`（31 原子）与 `C5`（30 原子）的坐标 `.coords.tsv`、`.metis` 与原语角色表 `atom_roles.json` |
| `planB_runs/` | `【宏观经典】` | Core30-P36 等大规模经典图核化、Struction 消融与 200 次 MC 噪声数据 |
| `runs_80S_safe/` | `【历史归档v1】` | 旧版 $a=6.50\,\mu\text{m}$ 运行产物（仅 `topo3_large_turn/` 拓扑坐标被主线沿用） |
| `archive_70S_a520/` | `【历史归档70S】` | 早期 $70S_{1/2}$ 全部原始运行产物 |
| `archive_n55_mps_unconverged/` | `【已归档未收敛】` | `N=55` MPS-GRAPE 探测产物（`chi=32` 未收敛，已移出主线，不入正文主表） |

## 三、关联最新进度报告（Word 版）
- [`reports/Rydberg_Gadget_Progress_Report_20261223.docx`](../reports/Rydberg_Gadget_Progress_Report_20261223.docx)：汇总当前 `v2_exact` 最新核心指标、全部里德堡空间密度图、同预算 `m5c` 与零对角截断对比图（仅配简短说明）。
