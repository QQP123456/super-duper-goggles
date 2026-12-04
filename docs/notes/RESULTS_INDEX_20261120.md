# 研究成果与可复用证据（2026‑11‑20）

| 成果 | 已核实的结果 | 可用证据与使用边界 |
|---|---|---|
| 保几何缩减与还原 | 随机 UDG 200/200 次缩减成功，169 空核、31 非空核，40–50 点核 3 个。选定的 50→12 实例还原满足 64＝33＋31，独立经典求解确认核 33、原图 64。 | [随机实验汇总](../reports/RANDOM-UDG-KERNEL-SUMMARY-20261103.md) · [N12 还原验收](../reports/n12-performance-job-20261112/presentation/A-PRESENTATION-REVIEW.md)。随机结果属于测试的参数和早停策略。 |
| 12 点 MPS 全局 GRAPE | 20 次接受、22 次 FG，训练约 3.06 小时，χ64 满容量。固定最佳脉冲的细网格 MPS 回放合法率 78.3637%，唯一权重 33 的最优态概率 2.1946%。 | [N12 运行验收](../reports/n12-performance-job-20261112/A-RUN-RESULT-REVIEW.md) · [主结果图](../reports/n12-performance-job-20261112/presentation/MPS_RESULT.png)。本例到迭代上限。 |
| 同一 12 点脉冲的独立回放 | MPS、SciPy DOP853、Pulser/QuTiP 的最优态概率约 2.194%，合法率约 78.36–78.37%。 | [对照主图](D:/Desktop/43点计算结果图/07_N12_Pulse_Solver_Comparison/GRAPE_INDEPENDENT_REPLAYS.png)。验证的是保存脉冲和同模型的末态分布。 |
| 12 点外部优化和官方编码 | 改编 Pulser 教程的 GP＋原生传播完成 77 次评估，最佳脉冲独立回放合法率 43.15%、最优态 1.28%。RydOpt 原生初值传播通过，梯度资格超时，Adam 0 步。Pulser 官方 DMM＋QAA 的 4 原子示例目标态 96.67%，12 点固定几何的末端编码未能把 W33 设为基态。 | [对照图文件夹](D:/Desktop/43点计算结果图/08_N12_Official_Methods) · 归档 `D:/Desktop/DATA/GRAPE/reference-archive-20261116/independent_reference_n12/`。各路线的目标和参数化需分别报告。 |
| 43 点实验与计算边界 | 旧 χ32 最佳成本 −51.3254，1192/4096 合法，观测最佳核权重 77，原图还原 118。χ64 在 FG37 达 −10.3987，累计 38 FG / 18 次接受，4096 次采样零合法，已按用户要求结束。两次初始脉冲不同。 | [χ32 图](D:/Desktop/43点计算结果图/01_Chi32_Final/MPS_RESULT.png) · [χ64 停止记录](../reports/mps43-restart-20261119/REPORT.md) · [FG37 采样](../reports/mps43-fg37-readout-20261119/summary.toml)。用于报告规模和精度边界。 |
| 平滑截断、持久恢复和性能 | 43 点使用局部 SVD 平滑谱截断、固定容量上限和梯度检查；检查点实际经历断电恢复和续跑。近期短测 16.020→14.828 秒只针对 χ32 两步 FG；完整 χ64 未做同条件提速对照。 | [43 点实现和资格记录](../reports/mps43-speed-20261116/READY.json) · [恢复验证](../reports/mps43-pause-20261119/CHECKPOINT.toml)。 |

## 和 Liu 摘要对接

摘要待验证的核心结果是：Nguyen 嵌入之后，在固定全局脉冲下只调辅助原子共享失谐，能否提高解码后的原图 MIS 概率。按 [交接方案](../reports/abstract-liu-20261120/HANDOFF.md) 追踪。以上 MPS、经典还原和独立回放是可复用工具与对照。图 1(a) 的边表可构造为 UDG，应修正图注或另加真正非 UDG 的验证例。

运行入口、数据归档和旧结果样式见 [数据位置](DATA_LOCATIONS.md)、[执行路径](MPS43_EXECUTION_PATH.md) 和 [结果图格式](RESULT_PRESENTATION_STANDARD.md)。
