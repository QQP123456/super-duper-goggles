# 当前默认：自适应 MPS 与固定脉冲精度对照（2026-11-02）

本节覆盖下文旧版中“默认复用优化态、仅固定 maxdim”的说明。

入口仍为 `run.cmd`，图路径和 Rb 输入不变。非空核依次经过：图的 RCM 排序 → 自适应 MPS-GRAPE → 固定脉冲独立高精度传播 → 从验算态采样 → 修复与 lift。不会在验算阶段重新优化脉冲。

`--maxdim` 是每次压缩的初始维度上限；`--adaptive-maxdim` 是优化阶段硬上限，默认前者两倍。压缩读取实际局部丢弃权重，超出 `--cutoff` 就提高上限、重新压缩同一份未截断张量；达到硬上限仍超标会记录，不冒称达到精度。实际保留维度由谱决定。该算法使用精确 MPO 乘积后 SVD，耗时与旧 densitymatrix 路径不同，旧耗时不能直接沿用。

默认只做一次固定脉冲高精度验算：`--verify-maxdim` 默认优化硬上限两倍，`--verify-dt` 默认优化步长一半，cutoff 自动严格十倍。默认是经验一致性检查，不是严格误差界；未收敛仍可交付经过验证的图可行解，但不能据此宣称量子模拟准确或解最优。

新输出（均在本次 runs 目录）：

| 文件 | 含义 |
|---|---|
| `optimizer_site_order.csv` | 内部 MPS 排列到原核顶点的映射，不改变物理坐标 |
| `optimization_accuracy.csv` | 最终被接受脉冲的逐步范数、局部最大/累计丢弃权重、触顶次数 |
| `verification_accuracy.csv` | 独立高精度传播的同类误差记录 |
| `verification_occupations.csv` | 两档设置下逐原子占据率，顶点编号为核的0起始编号 |
| `pulse_verification.txt` | 固定脉冲的成本差、占据率差、状态重叠和判定条件 |
| `auto_result.json` 的 `accuracy` | 与图可行性分开的精度检查结论 |

`consistent_at_checked_settings` 表示：两次传播均未因硬上限违反局部误差目标，成本差除以总权重≤0.001，最大占据率差≤0.01，态重叠≥0.99。它不是“准确率99%”。`not_converged` 表示未满足对照条件；`not_checked` 表示跳过对照。局部误差、时间步误差和全局演化误差不同。

case413 建议命令（预算示例，尚未完整实测，不会自动启动）：

```cmd
run.cmd --graph examples\representative_case413\case413.metis --rb 101026 --max-grape-n 192 --grape-iters 1 --grape-dt 0.05 --maxdim 32 --adaptive-maxdim 64 --cutoff 1e-7 --verify-maxdim 128 --verify-dt 0.025 --samples 256 --julia-threads 20 --blas-threads 1 --grape-workers 2 --total-timeout 86400 --grape-timeout 43200 --mps-timeout 43200
```

这里先用2个候选工作线程限制同时增长维度的内存/计算争用，20个候选仍全部评估。不是已经证明最优的线程配置。较高维度与更细网格可能明显增加时间；本机曾测得原排序192点的单步128维耗时约14分钟，不能承诺该命令数小时完成。

诊断时可用 `--skip-pulse-verification` 直接采样优化态，结果会标记未检查精度；`--site-order nearest` 保留旧排序；`--mps-replay` 保留旧独立 TDVP 路径，此路径也不等于上述两档固定脉冲对照。GRAPE 的梯度仍忽略截断导数。按用户保存完整最终结果的要求，验算完成后保存 verification_state.jls，并在 pulse_verification.txt 中记录其哈希；不保存逐步断点。



# Windows 直接运行版

先看 [HTML 使用说明](使用说明.html)（用浏览器打开）；项目原理、规则、文件格式和限制见 [完整项目描述](PROJECT.md)。

双击 **run.cmd** 进入自动 GRAPE + 真实 MPS 链：无参会提示 `.metis` 路径并自动生成 `runs/auto_<唯一名>`；只给 `--graph` 也会补 `--out-dir`；Rb 可留空读同名 JSON，否则会提示。想先看一遍完整闭环，双击 **demo.cmd**（N=25 小图，约 2 分钟）。

不需要 Linux、WSL、编译器或手动启动 LearnAndReduce。
需要本机已有的 Python（使用标准库，无需 pip 安装）。
完整规则引擎已编译在 `bin/reduce_and_lift.exe` 中，运行时由工具自动调用。

## 你实际怎么用

### 自动链（推荐，2026-11-01 起）

```text
python udg.py auto --graph data/mygraph.metis --out-dir runs/auto1 --rb 2 --grape-iters 2 --samples 32 --dt-fine 0.01
```

自动完成：几何验证 → 保 UDG 缩减 → 按当前核与权重跑 GRAPE → 真实 MPS/TDVP → `sample!` 采样 → 加权可行修复 → 原子写 `kernel_solution.txt` → 存活引擎 lift → 独立校验。结果汇总在 `runs/auto1/auto_result.json`，核心产物在 `runs/auto1/bridge/`。

默认使用 MPS-GRAPE：MPS 状态、MPO 成本、键维2的相位MPO和伴随梯度，不再构造稠密控制矩阵。优化结束保存 `optimized_state.jls`，采样阶段直接复用该真实MPS态，避免重复演化；加 `--mps-replay` 才会独立TDVP回放。`--grape-backend dense` 可调用旧实现作历史对照（旧梯度异常尚未修复）。

多核寻优可加 `--julia-threads 20 --grape-workers 20 --blas-threads 1`：20个工作任务共享模型，并行评估20组步长/控制方向，选成本最低的可接受更新。单条MPS前向/反向有顺序依赖，不能保证所有阶段都占满20核，也不表示整链20倍加速。

限制：
- MPS 后端默认运行护栏 `N<=64`，可用 `--max-grape-n` 调整；64 不是已验证容量。实际耗时受键维、纠缠和全对相互作用影响。dense 后端默认 10，并无固定 12 点硬上限。
- `--grape-dt 0.01`（默认）控制优化的 Strang 时间步，默认采样使用同一时步得到的MPS态。`--dt-fine` 仅在独立回放时生效；状态复用不会冒称做过细网格回放。`--maxdim`/`--cutoff` 控制张量截断；伴随梯度不对 SVD 截断求导，强截断时只是近似。
- `optimization_history.csv` 记录优化成本；`pulse_meta.txt` 的 `initial_task_cost`、`optimizer_jt`、`optimization_improved` 表示优化阶段收益。最终回放以 `mps_meta.txt` 和可选概率诊断为准。
- 控制通道只有全局 `Ω_re/Ω_im/Δ`；核权重进入优化成本（`weights_in_objective=true`），**不进入**传播哈密顿量（`weights_in_evolution=false`）。
- 解是 MPS 采样 + 加权修复的**可行解**，`optimality_proven=false`。
- 核坐标按平均边长缩放到 `R_target=6.0`，`scale`/`Rb_physical` 写入 `pulse_meta.txt` 和 `auto_result.json`。
- 每次核变化都重新跑 GRAPE；`pulse_meta.txt` 的 `geometry_sha256` 与 MPS 端校验绑定。

### 手动文件接口（仍保留）

1. 生成图：`python udg.py generate ...`，得到 `.metis`、坐标和参数文件。
2. 缩减图：`python udg.py reduce --graph ... --out-dir runs/myrun`，保留这个窗口。
3. 将输出目录的 `kernel.kernel_graph` 和 `kernel.coords.tsv` 交给你的 MPS。
4. MPS 按核顶点顺序，每行一个0或1，写入同目录的 `kernel_solution.txt`。
5. 工具自动恢复，原图的0/1解在 `lifted.sol`；校验结果在 `result.json`。

MPS 必须使用 **kernel.kernel_graph 中的新权重**，不能用原图权重或坐标表中的原始权重。
建议先写临时文件，再改名为 `kernel_solution.txt`，避免读到未写完的解。
如果核已经为空，程序直接恢复，不需要 MPS。

## 命令行用法（PowerShell或cmd，每条一行）

先进入本目录。

```text
python udg.py generate --mode poisson --n 400 --density 1 --rb 2 --seed 1 --weights uniform --wmax 10 --out data/mygraph
python udg.py reduce --graph data/mygraph.metis --out-dir runs/myrun --wait-seconds 86400
```

第二条会等待。你的MPS完成后，在另一个窗口写入或复制 `runs/myrun/kernel_solution.txt`。
MPS给近似可行解也能恢复；工具不会把它标为最优解。

完成后可单独复核：

```text
python udg.py verify --run-dir runs/myrun --rb 2
```

输出目录必须新建或为空；重复运行请换一个目录名。
取消可按 Ctrl+C，或在运行目录创建名为 `CANCEL` 的空文件。

## 为什么还要保留窗口

这与 Linux 无关。完整缩减规则需要一串恢复记录，目前保存在运行中的 Windows 引擎内。
MPS在另一个程序中运行完全没问题，但关闭这个控制窗口会丢失恢复记录。
因此支持“外部MPS求解”，暂不支持“关掉所有程序，过几天再恢复”。

## 文件说明

- `udg.py`：统一入口（`auto`/`menu`/`generate`/`reduce`/`verify`）。
- `mps_pipeline.py`：自动链调度（阶段、超时、取消、清理、加权修复、原子写解）。
- `grape_optimize.jl`：按当前核与权重跑 target-free GRAPE，写 `pulse.csv`/`pulse_meta.txt`。
- `mps_solve.jl`：真实 `evolve_mps` + `sample!`，写 `samples.csv`/`mps_meta.txt`。
- `adapter_common.jl`：几何/脉冲/代价共用函数。
- `udg_gen.py`：随机、方格或抖动图生成器。
- `bridge.py`：缩减、等待解、lift 及独立校验。
- `bin/reduce_and_lift.exe`：原生 Windows 完整规则引擎。
- `mps_stub.py`：接口测试用贪心桩，不能冒充真实 MPS。
- `manifest.json`：交付文件哈希（自动链新增文件未列入旧 manifest）。
- `run_summary.py`：负责人维护的只读汇总工具；`python run_summary.py runs/auto1 runs/auto2 --json`。

坐标和诱导边验证针对理想UDG；真实原子硬件仍需检查最小间距、失谐范围等约束。
