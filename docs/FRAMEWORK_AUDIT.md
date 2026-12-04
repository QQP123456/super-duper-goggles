# 第一轮独立审查

## 已核实的接口

- 当前用户工具位于 D:/Desktop/code/GraphReduce，原 UDG-Windows 目录已不存在；实现副本位于本目录的 MPS-UDG-Framework。
- MPS 的几何入口是 SiteLayout。原 load_graph 使用分号 CSV：边表 source;target（0起），坐标 id;x;y（0起）；内部 Julia 边表1起。适配层可直接构造 SiteLayout，避免往原 graphs 目录写文件。
- evolve_mps 返回 EvolutionResult，其中 ψ 是最终 MPS；用 save_full=false、显式 maxdim/cutoff 避免指数展开。默认 maxdim=2^N，不能照搬到大图。
- 原 evolve_mps 的 pulse_δ 是标量全局失谐；build_H1t 和 build_Ht_full 都把同一个 δ 应用于全部顶点。TaskHamiltonian 的 mwis 分支按顶点数量计分，并不支持不同权重。
- 不能仅把缩减权重写进CSV就声称加权物理模型已接入。可提供真实全局失谐量子候选采样，并按核权重选取/修复候选，但必须标明其物理演化未编码局部权重；若提供加权演化，需在独立适配层构造并验证局部项，原核心不变。
- 原核心使用全对 C6/r^6，非理想阈值图哈密顿量；保 UDG 不代表任意权重与距离都能精确物理实现。
- 本机 Julia 1.12.7 与所需 ITensors、ITensorMPS、CSV、DataFrames、NetworkLayout、Graphs、Interpolations 已真实加载成功。没有运行全量相图。

## UDG 工具比较

| 维度 | 外部 LearnAndReduce | 当前 GraphReduce | 建议 |
|---|---|---|---|
| 依赖 | NumPy/SciPy；检查额外 NetworkX | Python 标准库 | 基础流程保留无第三方依赖；性能路径可选 KDTree |
| 生成连边 | cKDTree.query_pairs | 空间网格 | 两者均可避免朴素全部点对；按同一导出坐标及阈值核对 |
| 坐标 | 采样后round到2位再连边 | 浮点连边后导出9位小数 | 外部舍入可能破坏最小间距；当前导出也可能改变临界边。统一高精度坐标，按实际导出值检验 |
| 过密最小间距 | 无限while循环 | 有尝试上限但允许少生成 | 达不到数量应明确失败，不能悄悄改变实例规模 |
| 文件格式 | .graph与_pos.csv | .metis与.coords.tsv | 统一内部格式，兼容读取两种外部格式 |
| 验证器 | 给定R下KDTree比较边集；METIS宽松 | 有原图/核映射与权重校验；阈值容差有漏洞 | 保留严格解析与恢复验证，修复阈值逻辑；KDTree可作独立交叉核对 |
| 无坐标UDG判断 | K1,6启发式只能找到部分反例 | 指定坐标可直接验证 | 未发现K1,6不代表UDG；核心验收只用给定坐标验证 |

## 必须修复的复现问题

`acceptance-boundary-defect.json`：3个点坐标(0,0)、(1,0)、(-1,0)，仅第一、第二点相连。边与非边最短距离都等于1。

当前 bridge.verify_udg 在 Rb=1 时通过；未知Rb的 separation_only 也通过。给定坐标实际上没有任何阈值能生成这张图。

修复要求：统一约定 d<=Rb 为边；非边距离必须严格大于Rb。未知Rb要求最大边长严格小于最小非边长。浮点临界情况可以明确报告不确定/要求参数确认，不能把容差带当作已证明有效。

## 实现与协作状态

实施计划已完成，源文件副本已准备，13个MPS原文件已记SHA256。首次本机Claude进程没有产出代码，已停止。随后申请带网络的Claude协作被自动审批拒绝，已向用户请求明确授权；未通过其他路径绕过。待授权后按计划继续实现与独立验收。
