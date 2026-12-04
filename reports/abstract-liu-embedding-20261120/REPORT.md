# Liu 摘要图 1 的 gadget 复现

已用官方 UnitDiskMapping.jl 复现图 1(b) 的 **27 个格点及四个带编号的代表原子**，并穷举验证 **34 条王棋阻塞边**下的映射和解码。图 1(a) 是 UDG，唯一的 MIS 为 **{1,4}**。图 1(b) 的原图像还画了四条跨两格的弦，若把它们也当作阻塞边，沿用同一组映射权重会使最优态解码为 {3}。

## 图 1(a) 的几何见证

直接从桌面原 DOCX 的嵌入图核对边表，交叉处无顶点。五条边为 (1,2)、(1,3)、(2,3)、(2,4)、(3,4)。令 1、2、3、4 的坐标依次为 (0,0.65)、(−0.3,0)、(0.3,0)、(0,−0.65)，阈值取 1。四条斜边的距离平方均为 0.5125，(2,3) 的距离平方为 0.36，唯一的非边 (1,4) 的距离平方为 1.69。穷举 16 个原图配置得到 6 个独立集，唯一大小为 2 的独立集是 {1,4}。摘要图注可将 “Arbitrary non unit-disk graph of 4 vertices” 改为 “Four-vertex input graph used to illustrate the gadget mapping.” [原图](image1.png) · [坐标见证](source_vertices.csv) · [距离核对](source_udg_witness.csv) · [原图边表](source_edges.csv)

## 图 1(b) 的格点与描线

Nguyen 等人在论文第 V.1–V.2 节给出 copy line、交叉格与 crossing-with-edge gadget 的构造，附录 A 给出顶点重排和局部简化。这里使用官方库的 `Weighted()` 路径与默认简化规则。`MinhThiTrick()` 自动得到 `[4,3,2,1]`，我采用反向的显式顺序 `[1,2,3,4]`，使图中四个数字标签与库的代表原子逐一对齐。库半径为 1.5 格，覆盖轴向及对角相邻点。库坐标 `(row,col)` 经 `图列 = row − 3`、`图行 = 16 − col` 后，与图 1(b) 数字化的 27 个格点和 4 个标签逐一重合。独立比对确认 34 条格点王棋边与库输出完全一致。原图像提供布局参照，CSV 中的权重来自库。 [Nguyen 等人论文](https://doi.org/10.1103/PRXQuantum.4.010316) · [论文全文](https://arxiv.org/html/2209.03965) · [官方映射教程](https://queracomputing.github.io/UnitDiskMapping.jl/dev/generated/tutorial/)

按图中可见连线逐段记录，在原子处拆分相接线段，共读出 38 条线。相对 34 条王棋边，多出的四条是右上与左下两个端部菱形各自的水平弦和垂直弦。它们均长两格，超出库半径。若按这些描线增加四条约束并保留本次库权重，独立穷举得到最优值 **22.5**，全部最优态只解码为 `0010`（{3}）。本次重建图展示经验证的 34 条王棋边。 [重建图](gadget_reproduction.png) · [图中格点与编号](figure1b_digitized.csv) · [逐点对应](figure1b_isomorphism.csv) · [描线边表及王棋标记](figure1b_drawn_edges.csv) · [库阻塞边](blockade_edges.csv)

## 映射和解码验收

- Julia 1.12.7、Graphs.jl 1.15.0、UnitDiskMapping.jl 0.5.1。本地官方库检出提交 `86cb5f0e0963d0fb8af2a269b0da160c8a7fb056`，`src` 与 `Project.toml` 对该提交的差异检查通过。使用 `map_graph(Weighted(), g; vertex_order=[1,2,3,4])`、`graph_and_weights`、`trace_centers`、`map_weights` 与 `map_config_back` / `map_configs_back`。底板大小 17 × 17，`padding=2`，库记录 10 次 gadget 重写。 [版本和参数](mapping.toml) · [重写轨迹](gadget_rewrites.csv)
- 原顶点 1、2、3、4 的代表原子为嵌入序号 **1、6、18、23**，其余 23 个为辅助原子。`embedded_vertices.csv` 的 `atom` 与 `grid_graph.nodes` 的 1 基顺序一致。整数 mask 的第 `i−1` 位对应原子 `i`，`mapped_bits` 从原子 1 起向右排，`decoded_bits` 从原顶点 1 起向右排。检查了全部 27 个单激发态及全部阻塞态，库解码等于按原图顺序读上述四个代表位。 [嵌入坐标、权重与辅助掩码](embedded_vertices.csv)
- 原 MIS 计数为 2。采用等权 0.5 的归一化源偏置，因此原目标值为 1.0。偏置仅加在四个代表原子上。库给出 `mis_overhead=22`，嵌入最优权重为 **23.0 = 22 + 0.5 × 2**。唯一最优嵌入态的十进制 mask 为 `46967193`，按原子序的位串为 `100110011001010100110011010`，解码为 `1001`。
- 完整阻塞基底有 **249,220** 个态，其中 **184,382** 个合法解码，**12,636** 个合法解码到原图 MIS。这些是精确的状态计数。目标集合比嵌入 MWIS 单态更大。Python 用独立的包含／排除枚举及精确半整数权重，复核了每个 mask、位串、合法标记及目标标记。 [逐态数据](basis.csv) · [独立核查](independent_check.json)

## 项目原有代码的 UDG 复核

新增的调用脚本从已有 CSV 读取边表和坐标，将顶点从 1 基转换为 0 基，直接调用项目原有的 `bridge.verify_udg(g, coords, rb)`。生成图使用库返回的阈值 1.5，映射权重统一乘 2 以适配 `MetisGraph` 和 `Coords` 的整数权重字段，坐标和边表照原数据传入。实跑采用 `auto` 选择的 `pairwise` 后端。

| 输入 | Rb | 逐对检查数 | 最长边 | 最短非边 | 坏边／坏非边／阈值歧义 | verified |
|---|---:|---:|---:|---:|---:|---|
| 图 1(a) 五条边与坐标见证 | 1.0 | 6 | 0.7158910531638177 | 1.3 | 0／0／0 | true |
| UnitDiskMapping 生成图，27 点、34 边 | 1.5 | 351 | 1.4142135623730951 | 2.0 | 0／0／0 | true |
| 图 1(b) 的 38 条描线与数字化格点 | 1.5 | 351 | 2.0 | 2.0 | 4／0／0 | false |

前两项分别给出原图和生成图的 UDG 坐标证书。第三项的最长边和最短非边都等于 2。在这组数字化格点上，统一阈值无法实现 38 条描线的邻接关系。 [verify_udg 原始输出](framework_verify_udg.json)

项目的无坐标 CLI 对图 1(a) 和生成图均返回 `unknown`、`witness: null`、`complete: true`、`timed_out: false`，退出码均为 2。该筛查只检查诱导 K₁,₆ 反例，`unknown` 表示未找到反例。前两图的 UDG 结论来自上面的坐标证书。独立备选图 K₁,₆ 返回 `non_udg`、退出码 0，给出 0 基中心 `0`、叶子 `[1,2,3,4,5,6]` 的诱导星见证。 [图 1(a) 筛查](figure1a.preflight.json) · [生成图筛查](unitdiskmapping_king_grid.preflight.json) · [K₁,₆ 筛查](candidate_k16.preflight.json)

以下命令已在项目根目录执行。第一条 Python 调用退出 0，并从现有 CSV 生成 CLI 使用的 0 基 JSON。随后三条 Python 调用的退出码依次为 2、2、0。

```powershell
$p = 'reports/abstract-liu-embedding-20261120'
python -B exp/abstract_liu_embedding_20261120/verify_framework_geometry.py $p | Set-Content -Encoding Ascii "$p/framework_verify_udg.json"
python -B MPS-UDG-Framework/udg_geometry.py --json "$p/figure1a.edges0.json" --output "$p/figure1a.preflight.json"
python -B MPS-UDG-Framework/udg_geometry.py --json "$p/unitdiskmapping_king_grid.edges0.json" --output "$p/unitdiskmapping_king_grid.preflight.json"
python -B MPS-UDG-Framework/udg_geometry.py --json "$p/candidate_k16.edges0.json" --output "$p/candidate_k16.preflight.json"
```

## 复跑

从项目根目录运行。第二条命令需要 Python 3.12 和 Pillow，实跑用 Pillow 12.3.0。

```powershell
python -B exp/abstract_liu_embedding_20261120/run_julia.py mapping --log-tag final
python -B exp/abstract_liu_embedding_20261120/check_evidence.py reports/abstract-liu-embedding-20261120
```

两条命令均已退出 0，最后一次 Julia 运行耗时 32.024 秒，含加载与结果写入。桌面 DOCX 的初读和终读 SHA-256 一致，均为 `b61d210c3dc4b1000028bd7e3dcd0f21e937237c37be4a996fde828690bac513`。代码和证据均新增在交接指定的两个目录。按用户收窄后的范围，本次交付截止于 gadget、图像和解码验证。此前隔离目录的 Bloqade 依赖安装已退出 0，量子传播和 GRAPE 均未启动，当前没有量子成功概率。 [Julia 运行日志](mapping-final.log)
