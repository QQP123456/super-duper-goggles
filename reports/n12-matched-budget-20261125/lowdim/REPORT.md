# N12 同起点同墙钟实验 A

A 使用 Bloqade.jl 的 4096 维完整空间，保留 12 点原序和全部 66 对有限相互作用，C6 = 5517711.009961534 rad·μs⁻¹·μm⁶，初态全基态，T = 3 μs。目标是 D = −W + 11×冲突边数的期望。四参数坐标搜索、边界与停止规则见 [预注册](PREREGISTRATION.md)。模型保持固定零相位。

起点评分使用共享输入 CSV；候选在相同时刻生成，并按 301 个物理节点做分段线性插值。Bloqade 端使用 Δ_B = −Δ。搜索线程配置为 Julia 1、BLAS 1，使用旧项目的只读环境及仅本实验可写的 depot 层。 [共享起点](../input/start_pulse.csv) · [验证过的环境锁](../../../exp/n12_bloqade_compare_20261124/Manifest.toml)

## A 已完成

| 搜索容差下的独立记录 | 期望 D | 合法率 | Popt（W = 33） | 最高概率合法态 |
|---|---:|---:|---:|---|
| 共享起点，评估 0 | −26.71831327 | 79.413720% | 23.194305% | 011000100101，W = 33 |
| 按最低成本选出的候选 25 | −27.96330521 | 62.007710% | 48.651836% | 011000100101，W = 33 |

四参数重建和共享 CSV 在 Ωre、Ωim、+Δ 的最大绝对差分别为 1.0658e−14、0、0 rad/μs。最佳参数为 [31.132741228718345, 25.132741228718345, 38.77404760876945, 0.38]。阈值内刷新最优 9 次，步长保持预注册首轮值。候选 28 的 Popt 略高，候选 25 的 D 更低，因此选择 25。

计时从起点评分前开始，起点于 19.9934 s 完成。共启动 30 次候选评估，完成 29 次，最后一个完整候选于 595.4028 s 计分。第 30 个候选遇到墙钟截止被积分回调中止，未参与选优。观察到停止时为 600.000914 s，记录的落盘尾部约 0.005 s，端到端 786.515 s。Julia 退出 0 后启动器已原子写入完成标记。 [逐次评估](evaluations.csv) · [停止元数据](summary.toml) · [原始日志](search.log) · [完成标记](FINISHED.txt)

只读验证脚本核对了 30 行已完成记录（含起点）、选择规则、共享 CSV 哈希以及两个原序 4096 态分布，并从复幅度与图结构复算了两路搜索读数。 [起点物理波形](baseline_pulse.csv) · [起点分布](baseline_distribution.csv) · [最佳物理波形](best_pulse.csv) · [最佳分布](best_distribution.csv) · [起点一致性记录](identity.toml)

## 已执行的搜索命令

```powershell
python -B exp/n12-matched-budget-20261125/lowdim/run.py search
python -B exp/n12-matched-budget-20261125/lowdim/verify.py
```

## 交接给负责人执行的共同回放入口

下面一条命令在同一 Julia 进程依次回放起点、A、B 的物理波形。若 B 尚未交付，可只传已有的 label=path。三路统一先对物理实部、虚部逐段线性插值，再转为幅度和相位，支持非零 Ωim。严格容差为 reltol 1e−10、abstol 1e−12，并在全部 299 个内部控制节点停步。

```powershell
python -B exp/n12-matched-budget-20261125/lowdim/run.py replay baseline=reports/n12-matched-budget-20261125/input/start_pulse.csv lowdim=reports/n12-matched-budget-20261125/lowdim/best_pulse.csv gradient=reports/n12-matched-budget-20261125/gradient/best_pulse.csv
```

入口读取列 `t,omega_re,omega_im,delta`，其中 delta 为项目 +Δ。每路写入本目录下的 `common_replay/<label>_distribution.csv` 与 `<label>_score.toml`。分布按原序位串（顶点 0 为最左位）从 000000000000 到 111111111111，含原始概率、复幅度、权重、冲突与 D。评分含期望 D、合法率、唯一 W=33 态概率、最高概率合法态及权重。A 未运行这条严格回放命令。 [启动器](../../../exp/n12-matched-budget-20261125/lowdim/run.py) · [原生传播实现](../../../exp/n12-matched-budget-20261125/lowdim/matched.jl)
