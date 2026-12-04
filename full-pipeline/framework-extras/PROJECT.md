# UDG Windows：保几何图缩减与原图解恢复工具

2026-11-02 更新：自动入口现默认使用 MPS-GRAPE（MPS 状态、MPO 成本、局部门伴随梯度），不再默认调用本文历史章节的稠密 GRAPE。当前参数与证据入口见 README.md、使用说明.html；旧稠密后端仅保留作对照。64 点运行护栏不是已验证容量。代表性历史示例为 case413：500→192（固定点非空核缩减率中位数61.60%），小核 case16 仅作数值校准。

更新日期：2026-11-01。本文描述当前已交付的 Windows 版本；新自动 GRAPE/MPS 链见第 0 节。

浏览器使用说明：[使用说明.html](使用说明.html)。简短入口：[README.md](README.md)。


## 0. 2026-11-01 自动 GRAPE + 真实 MPS 链

```text
输入/生成 → 几何验证 → 保 UDG 缩减 → 按当前核与权重跑 GRAPE
          → 真实 MPS/TDVP 传播 → sample! 采样 → 加权可行修复
          → 原子写 kernel_solution.txt → 存活引擎 lift → 独立校验
```

双击 `run.cmd` 直接进入自动链（无参时提示输入 `.metis` 路径）；`demo.cmd` 用 N=25、Rb=2、seed=2 的小图跑一遍真实闭环。

命令行：

```text
python udg.py auto --graph data/mygraph.metis --out-dir runs/auto1 --rb 2     --grape-iters 2 --samples 32 --dt-fine 0.01
```

- 自动链使用本机 Julia 1.12.7 与 `@v1.12` 环境；不安装新依赖。
- GRAPE 是稠密 `2^N` 传播：默认核 `N<=10`，硬上限 `--max-grape-n 12`；N 更大时明确拒绝，保留手动文件接口。
- 控制通道只有全局 `Ω_re(t), Ω_im(t), Δ(t)`；核权重进入优化成本 `weights_in_objective=true`，但**不进入传播哈密顿量** `weights_in_evolution=false`。最终解是 MPS 采样 + 加权修复的可行解，`optimality_proven=false`。
- 尺度显式：核坐标按平均边长缩放到 `R_target=6.0`（与 GRAPE 标定一致），`scale`、`R_target`、`Rb_physical` 写入 `pulse_meta.txt`/`auto_result.json`。
- 每次核变化都重新优化脉冲；`pulse_meta.txt` 记录 `geometry_sha256`，MPS 端校验不一致即拒绝。
- 手动文件接口仍可用：`python udg.py reduce --graph ...` 只缩减并等待 `kernel_solution.txt`。
- 运行汇总可用负责人维护的 `python run_summary.py runs/auto1 --json`（只读，不启动求解器）。

### 0.1 自动链产物

| 文件 | 内容 |
|---|---|
| `bridge/` | 原 bridge 产物：`kernel.*`、`lifted.sol`、`result.json` |
| `geometry.tsv` | 核顺序、核权重、坐标、Rb、缩放 |
| `pulse.csv` / `pulse_meta.txt` | GRAPE 脉冲与 sidecar（含 `weights_in_objective/evolution`、`cost_min`） |
| `samples.csv` / `mps_meta.txt` | MPS 采样结果与元数据 |
| `auto.log` / `grape.log` / `mps.log` | 阶段日志 |
| `auto_result.json` | 阶段耗时、退出码、线程配置、lift 与校验汇总 |

## 1. 项目解决什么问题

我们希望把一个较大的最大权重独立集问题，先用经典规则缩小，再交给 MPS 求解器求解，最后恢复成原图上的解。

独立集的意思是：选出一些顶点，任意两个被选顶点之间都没有边。最大权重独立集（MWIS）的目标，是让选中顶点的权重总和尽可能大。所有权重都相同时，就是最大独立集（MIS）。

输入限定为单位圆盘图（UDG）的几何表示：每个顶点有二维坐标，两点距离不超过同一个阈值 Rb 时连边。Rb 与坐标使用同一长度单位。

一般图缩减规则可能增加顶点或修改剩余顶点之间的边，破坏原来的几何表示。本项目使用受保护的规则和安全分支，只删除顶点、必要时改写权重，保留剩余顶点的坐标和诱导边。

因此，如果原图确实是给定坐标下的 UDG，缩减后的核仍然是同一坐标系、同一距离阈值下的 UDG。

## 2. 当前能做什么

```text
生成或读取 UDG
    ↓
Windows 原生完整规则引擎缩减
    ↓
输出核图、核坐标、权重和映射
    ↓
外部 MPS 读取核，返回逐顶点 0/1 解
    ↓
存活的缩减引擎执行完整恢复
    ↓
校验原图独立性和权重，输出原图 0/1 解
```

- 日常使用不需要 Linux、WSL、CMake 或 C++ 编译器。
- 需要 Windows x64 和 Python 3.10 或更新版本；本机使用 Python 3.12.10。
- Python 控制端只使用标准库，无需 pip 安装额外库。
- 已编译引擎在 `bin/reduce_and_lift.exe`；工具会自动启动它。
- 2026-11-01 起内置自动 GRAPE + 真实 MPS 适配（稠密 GRAPE 仅支持小核，见第 0 节），同时保留外部 MPS 文件接口。
- `mps_stub.py` 的贪心演示只能测试接口，不能替代真实 MPS 结果。

## 3. 最简单的使用方式

### 3.1 先试一遍

双击 `demo.cmd`。程序生成 N=25 小图，走完整自动链（缩减 → GRAPE → 真实 MPS → 采样修复 → lift），约 2 分钟；不是 400 点贪心演示。

每次结果放在新的 `runs/demo_…/` 目录，旧结果不会被复用。

### 3.2 用自己的图和 MPS

双击 `run.cmd` 直接进入自动链；无参时提示输入 `.metis` 路径。`python udg.py menu` 仍提供四项菜单：

1. 自动求解已有图（推荐）。
2. 生成小图并自动求解（演示）。
3. 仅缩减，等待手动 MPS（保留文件接口）。
4. 生成自己的随机 UDG。

选择第3项后，保持这个窗口打开，在另一个程序中运行 MPS。具体读写约定见第6节。

## 4. 命令行完整示例

在 PowerShell 或 cmd 中进入当前工具目录；下面每条命令均为一整行。

```text
cd D:\Desktop\code\ARIS-lab\mwis-reduction\UDG-Windows
```

生成400点、权重1–10、随机种子1的图：

```text
python udg.py generate --mode poisson --n 400 --density 1 --rb 2 --seed 1 --weights uniform --wmax 10 --out data/mygraph
```

缩减并等待外部 MPS 最多一天：

```text
python udg.py reduce --graph data/mygraph.metis --out-dir runs/myrun --wait-seconds 86400
```

将 MPS 解写到 `runs/myrun/kernel_solution.txt`。程序随后自动恢复。完成后可再次复核：

```text
python udg.py verify --run-dir runs/myrun --rb 2
```

`runs/myrun` 必须是新目录或空目录；再次运行请换名字。与数据生成有关的参数不是缩减器参数，不能放错命令。

## 5. 图生成器

### 5.1 三种排布

| 模式 | 排布方式 | 主要参数 |
|---|---|---|
| `poisson` | 指定数量的点在正方形内均匀随机分布 | `--n`、`--density`、`--min-dist` |
| `lattice` | 方格点按占据概率保留 | `--L`、`--rho` |
| `jitter` | 方格基础上加入坐标抖动 | `--L`、`--rho`、`--jitter` |

这里 `poisson` 是代码沿用的模式名：默认固定点数，并不从泊松分布抽取点数。设置最小间距后使用拒绝采样，分布也随之改变。

### 5.2 常用参数

| 参数 | 默认值/要求 | 含义 |
|---|---|---|
| `--mode` | `poisson` | 几何排布 |
| `--out` | 必填 | 文件名前缀，例如 `data/mygraph` |
| `--rb` | 必填，建议正数 | 连边距离阈值，与坐标同单位 |
| `--n` | `400` | 随机模式目标点数 |
| `--density` | `1.0`，使用正数 | 随机模式下每单位面积的点数 |
| `--seed` | `1` | 复现实例的随机种子 |
| `--weights` | `uniform` | `uniform` 为整数随机权重；`unit` 为全1 |
| `--wmax` | `100`，使用正整数 | 随机权重范围1至wmax |
| `--min-dist` | `0` | 随机模式的最小间距，0表示不限制 |
| `--L` | `20` | 方格每边的格点数 |
| `--rho` | `1.0` | 方格占据概率，取0至1 |
| `--jitter` | `0` | 抖动标准差；抖动模式建议设正数 |

默认随机模式中，区域边长按 √(n/density) 设置。图的实际平均度由排布、边界效应和 Rb 共同决定，不等于密度参数。

最小间距限制过严时可能无法放入目标数量的点；应检查实际输出的 `n`，不能只看命令中的 `--n`。`--min-dist` 目前只用于随机模式，不是所有模式通用的约束。

抖动示例：

```text
python udg.py generate --mode jitter --L 20 --rho 0.9 --jitter 0.15 --rb 2 --weights unit --seed 2 --out data/jitter_case
```

### 5.3 生成文件

| 文件 | 内容 |
|---|---|
| `mygraph.metis` | 原始图的权重及邻接关系 |
| `mygraph.coords.tsv` | 原始坐标、权重、度数；索引从0开始 |
| `mygraph.json` | Rb、种子、实际顶点数/边数、几何自检等参数 |

请把三个同名前缀文件一起保留。默认入口会寻找坐标和 JSON，自动获得几何检查所需的 Rb。

## 6. MPS 对接约定

### 6.1 MPS 读取哪些文件

缩减完成后，运行目录会出现：

| 文件 | MPS如何使用 |
|---|---|
| `kernel.kernel_graph` | 核的加权METIS，读取边和**缩减后的新权重** |
| `kernel.coords.tsv` | 核顶点坐标，顺序与核图一致 |
| `kernel.ready.json` | 核文件已写完的标记，可用于自动等待 |

当前桥接的坐标表列为 `kernel_vertex, original_vertex, x, y, original_weight`，以制表符分隔，两个顶点编号都从0开始。`original_weight` 只用于追踪原始数据，**不能用于核的 MWIS 目标**。

权重可能在缩减中被改写，MPS必须使用 `kernel.kernel_graph` 的权重。读取核时，MPS自行选择的站点排列也必须记录逆排列，输出时换回核文件原有顺序。

### 6.2 MPS 输出什么

默认写到当前运行目录的 `kernel_solution.txt`：每个核顶点对应一个0或1，按核图文件的顶点顺序排列。

```text
0
1
0
1
```

这表示在4点核中选择第2和第4个顶点。文件应有恰好 k 个值，其中 k 是核顶点数。选择的顶点必须构成独立集；相邻的两个顶点不能同时为1。

建议先写临时文件，然后在同一目录中改名替换最终文件，避免程序读到半个结果。例如 Julia 端可以这样保存已排回核顺序的向量：

```julia
using DelimitedFiles
target = "D:/Desktop/code/ARIS-lab/mwis-reduction/UDG-Windows/runs/myrun/kernel_solution.txt"
tmp = target * ".tmp"
@assert all(x -> x == 0 || x == 1, bits)
writedlm(tmp, Int.(bits))
mv(tmp, target; force=true)
```

`bits` 由你的 MPS 求解器提供。量子态振幅、测量概率和期望占据数不能直接当成0/1解文件；先得到一个合法的经典选择向量。

默认禁止误用启动前就存在且没有更新的解文件。如果希望遇到错误向量时不退出、继续等修正，可以这样启动：

```text
python udg.py reduce --graph data/mygraph.metis --out-dir runs/myrun2 --on-invalid wait --wait-seconds 86400
```

### 6.3 如何理解恢复结果

| 文件/字段 | 含义 |
|---|---|
| `lifted.sol` | 原图顺序的0/1向量，长度等于原图顶点数 |
| `result.json → status` | `ok` 表示本轮完成并通过运行时校验 |
| `result.json → backend` | Windows入口为 `native` |
| `result.json → lifted.weight_original` | 用原图权重计算的总权重 |
| `result.json → optimality_proven` | 当前外部解统一记录为 `false` |
| `verify.json → verified` | 单独执行verify后的复核结果 |

`status=ok` 证明文件、独立性及记账关系检查通过，不是 MPS 已求得全局最优的证明。

## 7. 文件格式与编号

### 7.1 加权 METIS

示例：3个顶点，第3个顶点分别连接前两个，权重为15、15、20。

```text
3 2 10
15 3
15 3
20 1 2
```

首行是顶点数、无向边数和格式10（顶点带权）。后面每行对应一个顶点：先权重，再列出从1开始的邻居编号。一条无向边在两个端点的邻接行里各出现一次，但首行边数只计一次。

### 7.2 编号总表

| 文件/接口 | 编号约定 |
|---|---|
| METIS 邻居编号 | 从1开始 |
| 生成器 `.coords.tsv` 的 `idx` | 从0开始 |
| 核坐标表两个顶点编号 | 从0开始 |
| `kernel.mapping.csv` 两列编号 | 从1开始，以表头及metadata为准 |
| `kernel_solution.txt` | 按核文件行顺序，逐顶点给0/1，不写顶点编号 |
| `lifted.sol` | 按原图文件行顺序，逐顶点给0/1 |

不要把 Python 旧版 `udg_restore.py` 的编号列表格式与本工具的默认0/1向量格式混用。

## 8. 规则范围与保 UDG 的依据

Windows版使用交付源码中的 `--preserve_udg --udg_full_sweeps`，不是把完整引擎换成早期的少数 Python 规则。

受保护路径保留14个安全规则项及fold2的安全分支，共15项。其安全性依据是原有 MWIS 规则的数学条件加上结构保护；运行时再检查核是否与映射顶点的诱导子图一致。

| 规则/组 | 保护模式行为 |
|---|---|
| neighborhood、domination、single_edge、extended_single_edge | 按条件选入/排除顶点，不改变剩余边 |
| fold1、simplicial_vertex/clique | 允许删点与权重转移，记录恢复操作 |
| fold2 | 只启用不改剩余拓扑的安全分支，关闭改边的V形分支 |
| twin、extended_twin | 保留满足安全条件的删点/权重合并或选点操作 |
| clique_neighborhood_fast、unconfined | 安全选点或排除 |
| critical_set | 使用辅助网络判断，保持主图诱导拓扑 |
| heavy_set、heavy_set3 | 用辅助子问题判断后选点，默认保留 |
| cut_vertex | 允许删分量及改写割点权重，需条件恢复 |
| struction、funnel、generalized_fold、extended_domination及reverse | 保护模式禁用相关改结构规则 |

并非每个实例都会触发全部规则，也没有证明每个规则内部子分支都已被测试。全扫描的“稳定”是当前规则、候选及辅助求解预算下的一轮无变化，不表示对所有可能约化都不可再缩。

## 9. 为什么不能只保存 mapping 和 offset

部分规则改变了权重，恢复时被删顶点是否入选取决于核解，不能预先固定为一个 included 集合。

例如，叶子A权重2，邻居B权重5。一种安全变换是删除A，把B权重改为3，offset加2。恢复时：核解选B，则不选A；核解不选B，则补选A。

完整引擎记录这些变换及顺序，在核解回来后逆序恢复。有效性检查包括：

```text
原图恢复解权重 = offset + 核图所选顶点的新权重总和
```

这个等式是记账关系，本身不证明核解最优。当前完整恢复栈只在存活的 Windows 进程中，不支持结束进程后离线恢复。不要关闭控制窗口；MPS可在另一个程序运行。

## 10. 缩减与运行参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--graph` | 必填 | 输入METIS |
| `--coords` | 按同名前缀寻找 | 显式指定坐标 |
| `--rb` | 优先读同名JSON | 显式指定几何距离阈值 |
| `--out-dir` | 必填 | 新建或空的运行目录 |
| `--time-limit` | `5`秒 | 引擎缩减墙钟预算，不是MPS预算 |
| `--threads` | `2` | 引擎OpenMP线程数 |
| `--wait-seconds` | CLI为3600秒 | 等外部解的上限；菜单第3项为86400秒 |
| `--on-invalid` | `abort` | 错解立即结束；`wait`则等修正 |
| `--solution-file` | 运行目录下固定文件 | 指定外部解路径 |
| `--stable-ms` | `500`毫秒 | 文件保持稳定后再读取 |
| `--reduce-timeout` | 自动计算 | 控制端等待缩减阶段的上限 |
| `--lift-timeout` | `120`秒 | 接受核解后等待恢复的上限 |
| `--no-full-sweeps` | 默认不关闭 | 关闭全候选完整扫描，供对照实验 |

整体预算在规则边界检查，可能略有超过，且含辅助求解预算；改变机器负载可能影响最后得到的核。顶点缩减率不等于求解时间加速倍数。

可透传的少量额外开关有白名单，例如 `--extra-arg=--disable_heavy_set`。关闭耗时规则的最终收益尚未做同图消融，默认不要据此声称加速或保持同样缩减率。

## 11. 运行产物目录

```text
runs/myrun/
├── input.metis                       冻结的原图副本
├── input.coords.tsv                  原图坐标副本（若提供）
├── kernel.kernel_graph               缩减后的图与新权重
├── kernel.coords.tsv                 对应的核坐标
├── kernel.mapping.csv                核与原图编号映射
├── kernel.metadata.json              计数、offset、编号约定
├── kernel.ready.json                 核已生成的握手标记
├── kernel_solution.template.txt      解格式提示
├── kernel_solution.txt               你的MPS写入的向量
├── kernel_solution.normalized.txt    工具规范化后的向量
├── lifted.sol                        恢复出的原图向量
├── result.json                       本轮运行结论及检查
├── verify.json                       单独复核时生成
├── bridge.log                        控制端日志
└── child.log                         完整规则引擎日志
```

空核场景不需要外部解，因此部分核解文件可能不存在。`kernel.ready.json`只是文件握手标记，不包含完整恢复栈，也不代表这轮已经完成。

## 12. 项目结构与两份工作如何整合

### 12.1 用户直接运行目录

```text
UDG-Windows/
├── run.cmd                           中文交互菜单入口
├── demo.cmd                          一键演示
├── udg.py                            统一命令入口
├── udg_gen.py                        三种几何模式的图生成器
├── bridge.py                         原生引擎控制、MPS对接与验证
├── mps_stub.py                       演示贪心求解器
├── bin/reduce_and_lift.exe            Windows原生完整引擎
├── 使用说明.html                     离线使用指南
├── PROJECT.md                        本文：完整项目描述
├── VALIDATION.md                     验收摘要
├── manifest.json                     交付文件SHA256
├── LICENSE-*.txt                     第三方许可
├── data/                             用户生成图时创建
└── runs/                             演示及正式运行时创建
```

### 12.2 开发与研究工作区

| 位置（相对mwis-reduction） | 定位 |
|---|---|
| `UDG-Windows/` | 当前推荐的Windows运行版 |
| `udg-bridge/` | 整合开发源码、构建脚本、单元测试、独立验收记录 |
| `udg-bridge/vendor/learnandreduce-udg/` | 原交付源码的独立工作副本 |
| `udg-bridge/build-native/` | Windows编译产物与构建日志 |
| `udg-bridge/build-tools/` | 开发时使用的便携编译工具，不影响运行包 |
| `pipeline/` | 早期纯Python规则及可离线恢复工具，作为简化实现保留 |
| `udg-400-800-20261019/` | 原1000图交付、源码快照、CSV和研究报告，作为原始证据保留 |
| `src/`、`src-strict/` | 早期复现实验及严格配置副本，不是Windows用户入口 |

整合关系：保留Python生成器和易用文件接口，采用完整规则引擎的保护模式与真正lift，再补上Windows原生程序、进程保持、文件等待和独立校验。

## 13. 验证结果与数字应怎样理解

| 验证 | 实际结果 |
|---|---|
| Windows引擎回归 | UDG结构、fold2危险改边回归、精确小图与lift通过 |
| Codex独立12张加权小图 | Windows恢复答案全部等于原图精确答案 |
| Python桥接单元测试 | 13项通过 |
| 实际接口 | 正常解、含空格路径、错误解拒绝、超时、旧文件检测、主动取消、错误解等待时限通过 |
| 负面复核 | 缺失lift、非法token、相邻核解等被明确拒绝 |
| 中文与空格目录 | 实际运行和恢复通过 |
| 迁移整个工具目录 | 在新目录一键演示通过，未调用WSL |
| 动态依赖检查 | 原生EXE只依赖Windows自带KERNEL32.dll与msvcrt.dll |

已实测的一键演示：400点、密度1、Rb=2、种子1、权重1–10，得到128点核。贪心核解选择33点，恢复后原图选择67点，总权重553 = offset 285 + 核解权重268。

这个例子证明了完整运行链路，不证明“所有400点图都缩到128点”，也不证明553是最优值。

原1000图研究报告属于另一批次，含不同规模、疏密、权重、时间预算和空核；不能与演示结果直接混成一个平均值。历史“理论封死缩减”等过强论断已经撤回，当前工具不依赖这些论断。

## 14. 错误与排查

| 现象 | 先检查 |
|---|---|
| 找不到python或弹出商店 | 使用真实 `python`；本机不要使用Windows商店占位 `python3` |
| 提示输出目录非空 | 更换 `--out-dir`，不要覆盖上一轮 |
| 没找到坐标或Rb | 保留同名前缀三个输入文件，或显式给 `--coords`、`--rb` |
| 程序一直等解 | 核是否已生成；MPS是否写入了本轮指定文件 |
| 向量长度错误 | 必须恰好k个0/1，k是核顶点数 |
| 向量存在相邻顶点 | MPS后处理须保证独立性，不能直接把所有高概率顶点设为1 |
| 提示旧文件 | MPS应更新本轮文件，建议写临时文件再替换 |
| 恢复后权重不一致 | 核权重、核编号/站点顺序、运行目录是否混用 |
| 已关闭窗口，想继续恢复 | 当前完整规则链无法离线继续；需新建一轮重新缩减 |

主要退出码：0成功，2参数/预检问题，3外部解错误，4等待解超时，5缩减失败，6恢复或复核失败，130取消。具体原因看 `result.json` 和日志。

## 15. 已知限制与后续工作

1. 尚未把用户的MPS算法直接嵌入工具；已定义并验证文件接口。
2. 完整恢复栈尚未实现跨进程序列化。不能关掉控制端后仅凭mapping、offset和固定included恢复。
3. 缩减引擎的保最优依据来自安全规则的数学条件；小图测试和检查不能替代所有输入上的形式化证明。
4. 外部近似核解可恢复为原图可行解；全局最优还依赖核解最优性及规则正确性。
5. 同一图不同权重、规则顺序、候选扫描和预算可能给出不同核，不应承诺固定缩减率。
6. 保留理想UDG表示不等于已满足真实硬件约束；还需检查最小间距、失谐可调范围及相互作用模型。
7. 本次Windows迁移未重新完成全部1000图实验或完整800点基准；heavy规则消融仍待做。
8. 当前原生二进制在本机Windows x64上构建验收，未进行所有Windows版本和CPU的兼容矩阵测试。

后续优先项：实际MPS求解器接入、完整恢复栈检查点、同图规则消融、物理相关几何分布以及更大规模的精确/近似求解对照。

## 16. 维护和重建

普通使用者不需要重建。开发者在源工作区中可用：

```text
python mwis-reduction/udg-bridge/scripts/build_windows.py
python mwis-reduction/udg-bridge/scripts/package_windows.py
```

第一条使用项目内已经准备好的便携GCC和CMake，编译并运行引擎回归；第二条把运行文件复制到本目录并更新哈希清单。编译工具的来源与SHA256记录在 `udg-bridge/build-tools/`。

修改规则后，应同时检查：原图与核的精确最优值关系、每一种恢复分支、非最优可行解的恢复、核的诱导边及坐标、空核与错误输入。只比较offset或核大小不足以验证正确性。

## 17. 来源与证据位置

- 原交付源码快照：`../udg-400-800-20261019/handoff/learnandreduce-udg-source.zip`。
- 原交付入口：`../udg-400-800-20261019/HANDOFF.md`。
- 原实验口径：`../udg-400-800-20261019/reports/REPORT.md`。
- 原规则政策：`../udg-400-800-20261019/data/rule_policy.csv`。
- 整合交付记录：`../udg-bridge/DELIVERY.md`。
- 独立验收：`../udg-bridge/acceptance-codex/`。
- Windows运行验收摘要：[VALIDATION.md](VALIDATION.md)。
- 第三方许可随运行包提供，见 `LICENSE-*.txt`。

上述开发及原始证据路径用于追溯，复制Windows运行目录到别处后可能不再可用；不影响生成、缩减、MPS对接及恢复。


## 2026-11-02 自适应精度流程
默认RCM排序，自适应SVD按局部丢弃权重增长至硬上限；默认一次固定脉冲高精度独立传播后采样。参数、文件与精度状态见README最新章节。未收敛与图可行性分别报告，非全局误差保证。未增加断点。
