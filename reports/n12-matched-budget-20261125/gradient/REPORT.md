# N12 同起点同墙钟实验 B

已完成一次 600 秒窗口内的搜索，并导出 [best_pulse.csv](best_pulse.csv) 供共同严格评分。B 的 Δt=0.01 μs 网格上，目标成本由 −4.55076544 下降至 −11.84435976，改善 7.29359432。最佳为第 14 个完成的 FG。

| 实际计数与耗时 | 数值 |
|---|---:|
| 完成 FG，包括共享起点 | 14 |
| FG 请求 | 15 |
| L-BFGS-B 接受更新 | 11 |
| active wall | 599.252 s |
| 首次 FG 用时 | 42.846 s |
| 启动和依赖加载 | 95.966 s |
| 模型建造及输入核查 | 23.074 s |
| 短梯度核查 | 22.487 s |
| Julia 进程墙钟，含启动、搜索及收尾 | 743.806 s |

停止原因为 active_wall_limit。第 15 次请求在剩余窗口内被中断，未计入完成数或最佳候选。Julia 退出码为 0。14 次已完成 FG 的最大键维均为 64，最大丢弃权重为 0，触顶截断均为 0。首尾端点与共享起点逐值一致，输入和 7 个复用后端源码文件的 SHA-256 前后核对通过。 [逐次历史](history.csv) · [停止统计](training_summary.toml) · [执行日志](search.log) · [启动记录](launch.json) · [核验记录](verified.toml)

## 实验设置

B 使用现有 full-capacity MPS–GRAPE 解析伴随和 L-BFGS-B。实例为 n050_d16_010 的 12 点核，使用归档几何、RCM 站点顺序、12 原子全基态和全部 66 对有限 C₆/r⁶ 相互作用。目标成本 D 为末态对负核权重加 11 倍冲突边数的期望。总时长 3 μs，Δt=0.01 μs，共 300 步、301 个物理控制节点。χ=64、cutoff=0，复用 full-capacity fused Strang 前向及 checkpoint 解析伴随，phase star 走无秩投影的 QR/LQ 路径。

起点直接取 [共享物理脉冲](../input/start_pulse.csv) 的 301 行。首次 FG 逐值使用该三通道物理矩阵。优化只变动 299 个内点的幅度、相位与项目 +Δ，共 897 个参数。各内点范围分别为 [0,32] rad/μs、[−π,π] rad、[−40,45] rad/μs。两端点三列逐值固定，直接传物理控制给前向与伴随。

幅相映射为 Ω_re=A cosφ、Ω_im=A sinφ。局部哈密顿量中，激发态对角项为 +Δ，非对角矩阵元约定为 H_gr=(Ω_re+iΩ_im)/2，H_rg 是其共轭。链式回传使用 g_A=cosφ·g_re+sinφ·g_im 和 g_φ=A(cosφ·g_im−sinφ·g_re)，g_Δ 保持原值。方向差分取实际 N12 模型上的六步短片段，在内点放入正负相位，一次解析伴随加每通道两次短前向，用于核对符号和链式映射。

| 方向 | 解析投影 | 中心差分 ε=10⁻⁴ | 绝对差 |
|---|---:|---:|---:|
| 幅度 | −0.034611450801 | −0.034611450932 | 1.31×10⁻¹⁰ |
| 相位 | −1.218484682451 | −1.218484682672 | 2.21×10⁻¹⁰ |
| 失谐 | −0.003540647895 | −0.003540647837 | 5.76×10⁻¹¹ |

局部门的矩阵约定检查误差为 0。所有已完成 FG 均以 fg_001.jls 至 fg_014.jls 保留物理控制、幅相坐标、物理梯度及链式梯度。 [短梯度原始记录](short_gradient_check.csv) · [模型、线程与文件哈希](setup.toml)

## 计时口径

启动器轮询 lowdim/FINISHED.txt。检测到标记后才启动 Julia，单 Julia 线程、单 BLAS 线程。依赖加载、模型建造与六步梯度核查在 active 窗口之前，分别计时。单调时钟从调用 L-BFGS-B 前启动，600 秒预算包含一次完整基线 FG 和后续全部搜索及其保存操作。为让最后一次局部演化调用有时间返回，协作截止从 599 秒起生效。停止时只将完成且通过检查的 FG 纳入选优。

本报告的优化成本属于 B 的 Δt=0.01 μs 搜索网格。A 的四参数脉冲有固有包络与零相位约束，B 的内点幅相与失谐各自可调并固定首末端点。统一严格评分和密度展示由负责人基于导出的物理 CSV 另行执行。

## 共享起点的离散评分差

逐数值复核 A 的基线导出与共享 CSV 一致。B 的首个 FG 直接用同一物理矩阵，在预定网格得到 D=−4.55076544。A 的完整空间 Vern8 搜索基线为 D=−26.71831327。共享起点的搜索评分已出现约 22.17 的差异。该几何最强相互作用约为 10104.21 rad/μs，最强边在 B 的单步间隔内累积约 101.04 rad 的相互作用相位，66 对中有 7 对的 VΔt 超过 π。这给出了粗时间网格需要核查的尺度。B 保持预定步长完成搜索，当前记录未分离各误差来源。两条路线的物理脉冲须由共同严格评分器重评，局部梯度核验仅支持 B 的离散目标。 [A 搜索记录](../lowdim/evaluations.csv) · [66 对耦合数据](../../n12-bloqade-native-opt-20261124/pair_check.csv)

## 复现命令

从项目根目录运行。搜索启动器会在完成标记出现后调用 Julia，并将实际子进程命令记入日志。静态检查和结果核验仅读取归档数据与源码。

```powershell
& 'C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe' --startup-file=no exp/n12-matched-budget-20261125/gradient/static_check.jl
python -B exp/n12-matched-budget-20261125/gradient/run.py
python -B exp/n12-matched-budget-20261125/gradient/verify.py
& 'C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe' --startup-file=no --compiled-modules=existing --pkgimages=existing exp/n12-matched-budget-20261125/gradient/static_check.jl --saved
```

两种归档核验都通过。Julia 额外检查第一个 FG 的物理矩阵等于共享起点，并逐个比对链式梯度；最佳 CSV 逐值等于第 14 个 FG 的物理矩阵。
