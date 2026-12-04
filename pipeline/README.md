# UDG 缩减工具链（可直接用）

三个脚本，一条流水线：

```
udg_gen.py  →  udg_reduce.py  →  （你的求解器）  →  udg_restore.py
  生成 UDG       保 UDG 缩减        解核              还原到原始图
```

**核心保证**：缩减**只删顶点**，不新增、不挪位、不改边。
所以缩完的图 = 原图的**诱导子图**，按原坐标摆回去就是同一个 UDG —— **零辅助原子**。
这个保证**不是口头承诺**：`udg_reduce.py` 每次运行都会验证（边集一致 + 坐标子集），
不通过就报错退出。

---

## 快速开始（照抄即可）

```bash
cd D:/Desktop/code/ARIS-lab/mwis-reduction/pipeline

# 1) 生成一张随机撒的 UDG（400 个原子，阻塞半径 2.0）
python udg_gen.py --mode poisson --n 400 --density 1.0 --rb 2.0 --seed 1 --out demo/inst

# 2) 保 UDG 缩减
python udg_reduce.py --metis demo/inst.metis --coords demo/inst.coords.tsv --out demo/red

# 3a) 用现成的精确求解器解核 + 还原（一条命令）
python udg_restore.py --reduction demo/red.reduction.json --reduced demo/red.metis \
    --solve --solver-path D:/Desktop/LearnAndReduce/solve_kernel.py --out demo/sol

# 3b) 或者：用你自己的 MPS 求解器解核，只把「选了哪些顶点」交回来
python udg_restore.py --reduction demo/red.reduction.json --solution my_solution.txt --out demo/sol
```

**实测结果**（demo）：400 原子 → 核 270 → 解出 64 → 还原到原图 69 个原子，
总权重 **5135**；直接解原图也是 **5135** —— 逐位吻合。

---

## 各脚本说明

### `udg_gen.py` —— 生成 UDG（**不限方格**）

| 模式 | 含义 | 对应硬件 |
|---|---|---|
| `poisson` | 随机撒点 | 不重排的随机装载 |
| `lattice` | L×L 格点按密度占据 | 重排成晶格 |
| `jitter` | 格点 + 坐标抖动 | 重排但不完美 |

```bash
python udg_gen.py --mode poisson --n 400 --density 1.0 --rb 2.0 --seed 1 --out inst
python udg_gen.py --mode lattice --L 20 --rho 1.0 --rb 2.0 --out lat
python udg_gen.py --mode jitter  --L 20 --rho 1.0 --rb 2.0 --jitter 0.15 --out jit
python udg_gen.py --mode poisson --n 400 --rb 2.0 --min-dist 0.5 --out lam   # 强制最小间距
```

**输出三个文件**：
- `inst.metis` —— 加权 METIS，**可直接喂 `deploy/reduce` 和 `solve_kernel.py`**
- `inst.coords.tsv` —— `idx  x  y  weight  degree`（**坐标是验证保 UDG 的唯一依据，别删**）
- `inst.json` —— 参数 + 统计 + UDG 自检结果

> 长度单位随你（硬件上就是 µm）。距离判据是 `d <= rb`。

### `udg_reduce.py` —— 保 UDG 的加权缩减

```bash
python udg_reduce.py --metis inst.metis --coords inst.coords.tsv --out red
```

用到的规则（**全部是加权版，且都只删顶点**，证明写在脚本开头的注释里）：

| 规则 | 条件 | 动作 |
|---|---|---|
| R0 加权支配 | `w(v) >= Σ w(邻居)` | 选入 v，排除邻居 |
| R1 孤立点 | 无邻居 | 选入 v |
| R2 度-1 | 唯一邻居 u 且 `w(v) >= w(u)` | 选入 v，排除 u |
| R3 单纯点 | 邻居两两相邻且 `w(v) >= max w(邻居)` | 选入 v，排除邻居 |
| R4 支配 | `N[u] ⊆ N[v]`、`u~v`、`w(u) >= w(v)` | 排除 v |
| R5 LP（可选） | LP 最优解里 `x*_v = 0` | 排除 v（**只在权重全相等时可用**，否则脚本拒绝） |

**输出**：
- `red.metis`、`red.coords.tsv` —— 缩减后的图（同样能直接喂求解器）
- `red.reduction.json` —— **还原所需的一切**：
  `included`（强制入选的原始顶点）、`excluded`、`offset`（入选部分的权重和）、
  `kernel_to_original`（核的第 i 个顶点 = 原始图的第几个顶点）

> ⚠️ `--lp` 只在**所有权重相等**时成立（Nemhauser–Trotter 的半整数性是对无权的）。
> 权重不等时脚本会**拒绝**，不会偷偷用。

### `udg_restore.py` —— 还原

**还原为什么这么简单**：因为只删顶点、没有折叠，所以

```
原始解 = included  ∪  (核上的解，按 kernel_to_original 映射回原编号)
总权重 = offset + 核上解的权重
```

不需要 LearnAndReduce 那套「撤销折叠栈」。

**安全网**（每次都会跑）：
1. 还原出的顶点在**原始图**中两两不相邻；
2. 总权重 == `offset + 核最优`；
任一项不符就报错退出 —— 索引错位（0/1-based）会被立刻抓住。

---

## 给你的 MPS 求解器的接口

解完核之后，你只要给我**「选了核里的哪些顶点」**，格式随便（空格 / 逗号 / 一行一个都行）：

```
# my_solution.txt    （默认 0-based；如果你的求解器是 1-based，加 --base 1）
0
3
17
...
```

然后：
```bash
python udg_restore.py --reduction red.reduction.json --solution my_solution.txt --base 0 --out sol
```

输出 `sol.solution.tsv`（原始图里每个被选中的原子：编号 / 权重 / 来路），
和 `sol.solution.json`（含校验结果）。

**核的图**（要喂给 MPS）就是 `red.metis`，外加 `red.coords.tsv` 里的坐标——
它和原图是**同一套坐标**（只是少了一些点），所以 MPS 那边不需要重新标定位置。

---

## 正确性是怎么保证的

| 检查 | 覆盖面 |
|---|---|
| `python selftest.py --trials 300` | 272 张小图（含 UDG 与一般图），**无权 + 加权**都覆盖：验证「保 UDG」「offset + 核最优 == 真值」「还原出的集合独立且权重正确」 |
| 端到端对照 | 400 原子实例：流水线给 5135，直接解原图也是 5135 |

**这道自检真的抓到过 bug**（早前度-1 规则方向写反，反例是星形图 K₁,₃）。
改任何规则之后**请重跑 `selftest.py`**，别相信「看起来对」。

---

## 一个必须说明的局限

**本缩减器比 LearnAndReduce 弱。**

| | 缩减率 ξ（400 原子，随机撒，rb=2） |
|---|---|
| 本工具链 | **0.325** |
| LearnAndReduce 的 `udg_preserving_strict` | **0.565** |

原因：LearnAndReduce 还有 `unconfined`、`critical_set`、`heavy_set` 等更强的删除型规则，本脚本尚未实现。

新版 LearnAndReduce 的 `reduce_and_lift` 可以输出原图解，但需要保留同一个进程的恢复栈。
本工具的离线 JSON 仅适用于本工具产出的核，不可代替新版 LearnAndReduce 的恢复栈。

## 2026-10-28 更新：可离线恢复的权重改写

```powershell
python udg_reduce.py --metis demo/inst.metis --coords demo/inst.coords.tsv --weight-fold --out demo/red_v2
# MPS 按 red_v2.metis 的顶点顺序输出每行一个 0/1：
python udg_restore.py --reduction demo/red_v2.reduction.json --solution mps_solution.txt --solution-format vector --out demo/restored_v2
python test_recovery.py
```

`--weight-fold` 是可选增强：叶子权重小于邻居时，删叶子、从邻居权重扣除叶子权重，
并记录操作。恢复时逆序执行：若邻居未选，就补选叶子。图的边和坐标仍取原图诱导子图。
JSON v2 保存完整的本工具操作序列、核权重以及原图/核文件 SHA256。
恢复时拒绝已被更改的文件，并检查原图独立性和权重恒等式。
默认参数保留旧版行为；不建议用不同版本的缩减文件相互混搭。

外部 MPS 解只声明为可行解。只有精确求解器完成且未超时，输出才标记最优性已证明。
0/1 向量与顶点编号列表必须明确区分；向量用 `--solution-format vector`。

对比工具已修正平均度公式。默认仅抽取对方非空且未超时实例，因此不能当总体均值；
使用 `--include-all` 可纳入空核和超时实例；`--weight-fold` 可测新规则。

历史文档中的“理论封死”“关闭 heavy_set 不影响缩减率”“只补 included 就能恢复新版”
均已撤回。heavy_set 必须做同图消融，不能把直接删除量当作独立贡献。
坐标保留保证理想 UDG 的几何关系；实际硬件还需满足间距、失谐范围和相互作用等条件。
