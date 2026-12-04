# =============================================================================
#  Geometry.jl —— 全库唯一的几何入口
#  ---------------------------------------------------------------------------
#  「产生图」与「拿图求解」在这条缝上分开。求解器只认 `SiteLayout`，
#  不再认识 `R`、不再读全局 `Num_atoms`、也不再知道 `Spring` 的存在。
#
#  为什么要有这个文件：在此之前，同一张 7 原子图被**逐字复制在四个文件里**
#  （Getphase_MPS / Getphase / GRAPEoptmizition / grape_full_export），
#  边表和 7 个 initialpos 全是字面量。换一张图要改四处，漏一处就会出现
#  "两套几何各算各的"——2026-10-14 那次 3 号原子事故就是这么来的。
#
#  图是数据，不是代码：
#      graphs/<名字>.csv          source;target    边表，**0 起索引**
#      graphs/<名字>_coords.csv   id;x;y           坐标
#
#  关于 R：`Create_graph` 里的 `Spring(C = R)` 把**弹簧劲度系数**当成了 R，
#  而 R 在物理上应该是**边长**。弹簧只负责把图的"大概模样"产生出来，
#  真正决定距离的是缩放系数：
#
#      layout_for_R(base, R)  ⟹  d_mean = R  严格成立
#
#  于是相图横轴 X = c6/(R⁶Ω0) 就等于真实的近邻阻塞强度 c6/(d_mean⁶Ω0)。
#  （改之前 Spring(C=R) 会饱和，V_nn/X 从 0.97 漂到 16.57，最多脱钩 16.6 倍。）
#
#  归一化量取 **d_mean** 而不是 d_min：它是各边长的平均而非单个极值。
#  C=6 时两者只差 8%，但 C 大时布局会饱和、边长发散（C=13.5 时 max/min=1.72），
#  平均更稳。`bond_lengths` 会把 d_min/d_mean/d_max 一起给出来，发散始终可见。
# =============================================================================

using NetworkLayout, Graphs, LinearAlgebra, CSV, DataFrames, Printf

const GRAPH_DIR = joinpath(@__DIR__, "graphs")

"""
形状参数。`Spring(C = C0)` 里那个 C —— **只决定图的"大概模样"**，
不决定原子间距；间距由 `layout_for_R` 的缩放系数给出。
取 6 是因为现有数据就在这个形状下冻结的。
"""
const C0 = 6.0

# 当前这张图的边表（`layout_legacy` 用；新图一律走 `load_graph`）
const LEGACY_EDGES = [(1,2),(2,3),(2,5),(4,5),(5,6),(3,6),(6,7)]
const LEGACY_INITPOS = Dict(1 => (0.0,10.0), 2 => (0.0,5.0), 3 => (5.0,5.0),
                            4 => (-5.0,0.0), 5 => (0.0,0.0), 6 => (5.0,0.0),
                            7 => (10.0,0.0))

"""
    SiteLayout

一张图的几何。求解器唯一需要的输入。

- `N`：原子数
- `positions`：坐标，按原子序号排列
- `edges`：边表（决定哪些对算"键"）
- `label`：写进日志与文件名
- `R0`：基准**边长**（该形状下各条边的 d_mean）；`layout_for_R` 用它归一化
- `R`：**这个布局的扫描变量取值**，只用于文件名与日志。
  提交 1（结构拆分）里它 = 传给 `Spring` 的 C；提交 2（几何切换）里
  它 = 物理边长 R。分开存是因为缩放后的 `R0` 与请求的 `R` 会有浮点尾差，
  而文件名要对得上精确解基准（`{R}_{f}Ω0.csv`）。
"""
struct SiteLayout
    N         :: Int
    positions :: Vector{Vector{Float64}}
    edges     :: Vector{Tuple{Int,Int}}
    label     :: String
    R0        :: Float64
    R         :: Float64
end

# ---- 构造 ----------------------------------------------------------------

"各条**边**的平均长度 —— 归一化基准 R0 用的就是它。"
_mean_edge(edges, pos) = sum(norm(pos[i] - pos[j]) for (i, j) in edges) / length(edges)

"读 `graphs/<name>.csv` + `graphs/<name>_coords.csv`。"
function load_graph(name::String)
    ef = joinpath(GRAPH_DIR, name * ".csv")
    cf = joinpath(GRAPH_DIR, name * "_coords.csv")
    isfile(ef) || error("找不到边表: $ef")
    isfile(cf) || error("找不到坐标: $cf")

    e = CSV.read(ef, DataFrame; delim = ';')
    c = CSV.read(cf, DataFrame; delim = ';')

    # 边表是 0 起（照搬 LearnAndReduce 的约定），这里 +1 转 Julia 的 1 起。
    # ★ 全库唯一做这个转换的地方。
    edges = [(Int(r.source) + 1, Int(r.target) + 1) for r in eachrow(e)]

    N = nrow(c)
    pos = [zeros(Float64, 2) for _ in 1:N]
    for r in eachrow(c)
        pos[Int(r.id) + 1] = [Float64(r.x), Float64(r.y)]
    end

    m = _mean_edge(edges, pos)
    l = SiteLayout(N, pos, edges, name, m, m)
    check_layout(l)
    return l
end

"""
    layout_legacy(C = C0) -> SiteLayout

**逐字复现**当前硬编码的那张 7 原子图（边表 + 7 个 initialpos + pin=5）。
「结构拆分」这一步靠它保证数值不变。
"""
function layout_legacy(C::Real = C0)
    N = 7
    g = SimpleGraph(N)
    for (u, v) in LEGACY_EDGES
        add_edge!(g, u, v)
    end
    lay = Spring(C = C, initialtemp = 2.0, pin = Dict(5 => (0.0, 0.0)),
                 initialpos = LEGACY_INITPOS)
    lay(g)
    raw = lay(g)
    pos = [Float64[p[1], p[2]] for p in raw]
    l = SiteLayout(N, pos, copy(LEGACY_EDGES), "legacy",
                   _mean_edge(LEGACY_EDGES, pos), Float64(C))
    check_layout(l)
    return l
end

# ---- 缩放 ----------------------------------------------------------------

"所有坐标乘以 s；`R0` 跟着缩放，`R` 也按同一比例走。"
scale_layout(l::SiteLayout, s::Real) =
    SiteLayout(l.N, [p .* s for p in l.positions], l.edges, l.label,
               l.R0 * s, l.R * s)

"""
    layout_for_R(base, R) -> SiteLayout

把基准形状整体缩放，使 **d_mean = R 严格成立**。
`R` 就是物理上的边长；`X = c6/(R⁶Ω0)` 因此等于真实的近邻阻塞强度。
"""
function layout_for_R(base::SiteLayout, R::Real)
    s = R / base.R0
    # R 显式写死，不走 scale_layout 的 l.R * s —— 后者会有浮点尾差，
    # 而文件名要逐字对上精确解基准里的 R。
    return SiteLayout(base.N, [p .* s for p in base.positions], base.edges,
                      base.label, base.R0 * s, Float64(R))
end

# ---- 消费接口 -------------------------------------------------------------

"两两距离表，按**全部原子对**给出。取代原来的 `interaction_distances(R)`。"
function pair_distances(l::SiteLayout)
    d = Dict{Tuple{Int,Int},Float64}()
    for i in 1:l.N
        for j in i+1:l.N
            d[(i, j)] = norm(l.positions[i] - l.positions[j])
        end
    end
    return d
end

"(d_min, d_mean, d_max) —— 各条**边**的长度统计。"
function bond_lengths(l::SiteLayout)
    ds = [norm(l.positions[i] - l.positions[j]) for (i, j) in l.edges]
    return (minimum(ds), sum(ds) / length(ds), maximum(ds))
end

"(d_min, d_max) —— **全部原子对**的距离极值（守卫用）。"
function all_pair_extremes(l::SiteLayout)
    dmin, dmax = Inf, 0.0
    for i in 1:l.N
        for j in i+1:l.N
            d = norm(l.positions[i] - l.positions[j])
            d < dmin && (dmin = d)
            d > dmax && (dmax = d)
        end
    end
    return (dmin, dmax)
end

"""
    check_layout(l; min_ratio = 0.05)

近简并守卫：断言**任意两原子间**最短/最长距离之比不低于 `min_ratio`。

★ 用**全部原子对**而不是只查边 —— 这正是要挡的那件事的形状：
2026-10-14 的事故里 `points0[3] = [-6.4, 15.3]` 把 3 号原子压到 1 号旁边，
而 **(1,3) 根本不在边表里**，只查边的话这道守卫形同虚设。
后果是 d_min 从 6~9 掉到 2.4~6，单根键独占 99% 的相互作用权重，
系统退化成"强束缚二聚体 + 5 个旁观原子"。
"""
function check_layout(l::SiteLayout; min_ratio::Real = 0.05)
    dmin, dmax = all_pair_extremes(l)
    ratio = dmin / dmax
    if ratio < min_ratio
        error(@sprintf("几何退化：全部原子对的 d_min/d_max = %.4f < %.3f (d_min=%.4f, d_max=%.4f)。通常意味着某个原子被塞到了另一个旁边。",
                       ratio, min_ratio, dmin, dmax))
    end
    return (dmin, dmax)
end

# ---- 目标态 ---------------------------------------------------------------

"""
    index_to_bitstring(k, N; alphabet = :binary) -> String

1 起索引 → 长度 N 的串。约定与 `Create_x` 一致：**最左字符 = 原子 1**。

- `alphabet = :binary` → `"0101010"`（任务哈密顿量、打印用）
- `alphabet = :gr`     → `"grgrgrg"`（态标签、文件名用）

两种字母表**只在这里实现一次**。此前 `task_bitstring` 与 `Create_x` 各写了一遍
`lpad(string(k-1, base=2), N, '0')`，靠文档提醒"不要混用"。
"""
function index_to_bitstring(k::Integer, N::Integer; alphabet::Symbol = :binary)
    1 <= k <= 2^N || error("索引 $k 超出 1..$(2^N)")
    s = lpad(string(k - 1, base = 2), N, '0')
    alphabet === :binary && return s
    alphabet === :gr     && return replace(s, '0' => 'g', '1' => 'r')
    error("未知 alphabet = :$(alphabet)；可选 :binary / :gr")
end

"""
    bitstring_to_index(s) -> Int

`"grgrgrg"` 或 `"0101010"` → Julia 的 1 起索引。约定与 `Create_x` 一致：
最左字符 = 原子 1，`'g'/'0' → 0`、`'r'/'1' → 1`，全 g 是索引 1。

两种字母表都接受，但**一次调用里不能混用**（`"g1gr"` 会报错）。
用位串而不是整数索引：索引依赖比特顺序约定，换约定就失效；
位串肉眼可验，且与 `Create_x` 的输出直接对照。
"""
function bitstring_to_index(s::AbstractString)
    idx = 0
    α = nothing
    for ch in s
        v = ch == 'g' || ch == '0' ? 0 :
            ch == 'r' || ch == '1' ? 1 :
            error("位串只能含 g/r 或 0/1，收到 '$ch'")
        a = ch in ('g', 'r') ? :gr : :binary
        α === nothing && (α = a)
        α == a || error("位串混用了 g/r 与 0/1：\"$s\"")
        idx = 2idx + v
    end
    return idx + 1
end
