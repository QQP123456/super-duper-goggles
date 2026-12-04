# L1 —— 几何核化文献landscape（UDG-MWIS 保形缩减）

- **建立日期**：2026-10-16
- **检索方式**：`/research-lit` + arXiv API / OpenAlex / WebSearch；13 篇入库 `research-wiki/`
- **一句话结论**：**「几何归约无人做过」这个前提太宽，撑不住；但我们要的那个具体空白仍然成立——需要精确措辞。**

---

## 1. 结论摘要：真空的边界被重新划定

`RESEARCH_BRIEF.md` 说「保 UDG / 保几何的 branch-and-reduce 规则集在文献里是空的」。
**周边不空，而且相当热闹。** 需要把命题收窄成三段：

| 命题 | 状态 | 依据 |
|---|---|---|
| 任意图 → UDG 的通用 gadget 归约会二次膨胀 | **已被定理封死** | Cazals 2025（arXiv:2508.06130） |
| **盘图 → 盘图、保几何的核化/减缩** 存在且已成体系 | **不空！有 20 年文献** | Alber-Fiala 2004 → Jansen 2010 → Imani 2013 → Nederlof 2023 |
| **面向里德堡嵌入、零辅助原子的几何保形 branch-and-reduce** | **确实空** | 未检索到任何工作；de Oliveira 的量子线仍是「加原子，只是更少」 |

→ 叙事要改成：**「几何保形减缩在参数化复杂度里是成熟工具，但从未被搬到里德堡/零辅助原子的语境下，也从未以 ξ（减缩率）而非核大小为目标」**。这比「文献真空」诚实，也更难被审稿人一句话打翻。

---

## 2. 关键发现：λ-precision 就是那道闸门

这是本轮最大的收获，而且**直接改变 E5 的地位**。

**Alber & Fiala（J. Algorithms 52(2):134–151, 2004）**：
对 **λ-precision + 有界半径比**的盘图，独立集可以 **2^{O(√k)} + n^{O(1)}** 求解，
手段正是 **problem kernelization + 几何 √-separator 定理**。**归约只删顶点 → 天然保几何。**

**Marx（IWPEC 2006, LNCS 4169:154–165）**：
独立集在**一般** unit disk / unit square 上是 **W[1]-complete**
→ 不存在 f(k)·n^{O(1)} 算法 → **不存在 poly(k) 核**。

**这两条并不打架，而且解法本身就是答案**：

> **Imani 2013（SFU 博士论文）**给出 quasi-precision UDG 上的核化框架，
> 核大小是 **O(k) 线性于解大小，但多项式于 λ**。
> 那个 **λ 因子**正是让 Alber-Fiala 的核与 Marx 的 W[1]-hard 共存的原因：
> **精度受限 → 有多项式核；精度不受限 → 连 FPT 都没有。**

**所以「保 UDG 的规则能砍多少」不是一个纯经验问题，它由实例的 λ 决定，而 λ 在里德堡硬件里是个物理参数**：

$$\lambda \sim \frac{d_{\min}}{d_{\max}},\qquad d_{\min}\ \text{由光镊分辨率 / 最近邻排斥决定},\ d_{\max}\ \text{由阻塞半径} \sim R_b$$

→ 前景：这给出一个**「硬件参数化的减缩理论」**——减缩能力是原子间距比的函数。
比「我们试了试，砍不动」高一个档次。

> ⚠️ 上述 λ 出现在核大小里的推断，来自检索摘录 + 我的推断，**尚未逐字核对 Imani 论文 §7.4.3 原文**。这是下一步第一件要读的东西。

---

## 3. 文献表（按簇）

### 簇 A —— 几何核化 / 参数化（核心，直接对手）
| 论文 | 出处 | 要点 |
|---|---|---|
| Alber & Fiala 2004 | J. Algorithms 52(2):134–151 | λ-precision 盘图 IS：2^{O(√k)}，靠核化 + 几何 √-separator |
| Marx 2006 | IWPEC, LNCS 4169:154–165 | 一般 UDG 上 MIS **W[1]-complete**；下界 |
| Imani 2013 | SFU 博士论文（导师 Qian-Ping Gu） | quasi-precision UDG **线性核**框架；§7.4.3 = Independent Set |
| Jansen 2010 | SWAT, LNCS 6139:310–321 | 盘图上**首个多项式核**（UDG 上 CVC 的 12k 顶点核） |
| Nederlof & Szilágyi 2023 | arXiv:2312.06377 | 有界 ply UDG 上的 **Turing 核**（预处理到 k^O(1)） |
| 综述 2025 | Computer Science Review | *Parameterized algorithms on geometric intersection graphs* |

### 簇 B —— 改几何来改图（路线 A 的正面对手）
| 论文 | 出处 | 要点 |
|---|---|---|
| Fomin, Golovach, Inamdar, Saurabh, Zehavi 2025 | **ITCS 2025**, LIPIcs 325:51；arXiv:2411.13171 | **disk scaling**：靠**缩放半径**修改交图（→edgeless/connected/acyclic），FPT + 核 |
| Honorato-Droguett, Kurita, Hanaka, Ono 2025 | arXiv:2502.12903 | **GGED**：靠**移动对象**修改交图；minimax 版在 UDG 上**强 NP-hard** |
| Pilipczuk et al. 2016 | arXiv:1611.06501 | 圆盘**收缩**下的几何 IS；显式搬运 Alber-Fiala 的核化，核 ≤ 16k/δ² |

→ **「改坐标来简化图」在参数化复杂度里是活跃题目。** 路线 A 需要一个精确表述来证明自己不是这三者的特例。

### 簇 C —— 实践减缩规则（找「保 UDG 规则」的候选库）
| 论文 | 出处 | 要点 |
|---|---|---|
| Hespe, Grossmann, Langedal, Schulz 2017 | arXiv:1708.06151 | **实用 branch-and-reduce 规则清单**：孤立点 / folding / twin / **unconfined**，分块应用 |
| Großmann, Langedal, Schulz 2024 | arXiv:2412.09303 | MWIS 数据减缩规则权威综述（**全部定义在抽象图上**） |
| 同上（GNN 版） | Zotero `2VTI42PV` | LearnAndReduce 本体 |

### 簇 D —— 里德堡 / 量子侧最新
| 论文 | 出处 | 要点 |
|---|---|---|
| Kombe & Pritchard 2026 | arXiv:2605.07952（**有 v2**） | 原生 2D-UDG 可减缩性；**ξ* = 1 − 1/√N** 判据 |
| de Oliveira et al. 2025/2026 | arXiv:2503.17115 → **Phys. Rev. Applied 2026** | 加权量子线；**quasi-UDG**（少数长程边）；10 顶点非 UDG 用 **20 原子** vs 标准 gadget **211 原子** |
| Ji et al. 2026 | arXiv:2608.12938 | 电路 SAT → 加权 **King-subgraph** MWIS；原子数比 CNF 基线降 **~22.4×** |
| Byun et al. 2026 | Obergurgl 报告 | MWIS 嵌入的纠错（parity / 交叉格 / 量子线） |
| PRA 113, 062420 | 3D 阵列嵌入 | O(min{mn, n²}) |

---

## 4. 五条可执行思路

**思路 1（最高优先，成本最低）：先做 E5 的 λ 测量。**
它不再是「顺手一测」，而是**决定正/负结果的枢纽**。
拿现有实例量 λ = d_min/d_max。有界 → 引 Alber-Fiala/Imani 的机器，可能**直接拿到现成的保几何规则**；
无界 → 引 Marx，**负结论直接是定理级**，不用自己「测出不行」。

**思路 2：候选规则从「网格/胞计数」类来。**
几何核化的经典手法是区域/胞计数（某区域顶点数超阈值 → 保最优地删）。这类规则**天然只删顶点 → 自动保 UDG**。
去 Imani §7.4.3 和 Alber-Fiala 原文把规则抠出来，就是「新的保 UDG 规则集」的第一批候选。

**思路 3：路线 A 必须重新表述，否则撞 NP-hard。**
minimax-GGED 在 UDG 上强 NP-hard（2502.12903）。若路线 A 写成「最小移动距离」→ 直接死。
但你的目标不是最小化移动，而是**「存在合法重排使 MWIS 可恢复且 ξ 提升」**——约束更松。
建议把它写成判定问题，并检查与 disk-scaling（缩半径）/ GGED（移对象）/ shrinking（缩圆盘）三者的关系。
**「以 MWIS 可恢复性为约束的几何重排」文献没做过 → 这就是 novelty 的落点。**

**思路 4：路线 B 已有实验级依据，可当 baseline。**
de Oliveira 的 quasi-UDG + 加权量子线（PRApplied 2026）**已实验做出来**。路线 B 不必再从零论证可行性。

**思路 5：把「零辅助原子」这个限定词提到标题级。**
de Oliveira 仍加原子（只是少）。**精确 UDG + 零辅助原子 + 只删顶点** 这个交集才是真空白，
而且它是**硬件约束逼出来的**，不是人为设定——审稿人喜欢这种。

---

## 5. 待验证 / 风险

1. **Imani §7.4.3 的原文规则**（未核对）——λ 进入核大小的具体形式，是本条线的地基。
2. **Alber-Fiala 的规则是否真的只删顶点**（「保几何」是我从「删除型」推断的，未逐字确认）。
3. **λ-precision 对里德堡实例是否真的成立**——E5 之前不能假定。
4. **Marx 的 W[1]-hard 是否覆盖 λ-precision 受限的情形**——若不覆盖，则正结果路线更宽；若覆盖，则精度假设要更小心。这是最需要在原文里确认的一条。
5. 检索来源：Semantic Scholar 返回 **403 Forbidden**（API key 缺失或限流），已改用 OpenAlex，覆盖可能略有偏。MCP 的 Zotero 分类 `MWIS-UDG缩减`（18 条）已核对，未重复入库。

---

## 6. wiki 状态

`research-wiki/`：13 篇（12 篇本轮 + Cazals 2025），4 条边。
边结构：`imani2013 → extends → alber2004`、`pilipczuk2016 → extends → alber2004`、
`jansen2010 → extends → alber2004`、`marx2006 → contradicts → alber2004`。
