# 当前执行链与原始程序的关系

用户询问：原始代码是否仍在阻碍运行，是否应全部重写。结论基于当前明日入口的真实include/call路径，不能由目录里还存在某文件推断它正在被调用。

## 当前43点优化

`train_prepared.jl → SmoothMPSBackendPrepared.evaluate → 生成的SmoothADPrepared / SmoothFusedPrepared → ITensors / LinearAlgebra`

- `MPS-UDG-Framework/mps_grape_core.jl`：构造模型、MPO和单点2×2门；当前入口直接调用实验后端，**不调用该文件中的legacy前向/近似反向或旧PGD候选搜索函数**。
- `mps_phase_mpo.jl`：构造相互作用星MPO。运行传播通过AD/Fused链执行；不是原TDVP循环。
- `mps_svd_ad.jl`：检查点、张量操作tape、重放与反向。实验后端以显式源码接线生成独立模块，加入平滑压缩和精确复用；原生产文件不修改。
- `smooth_spectral_parts.jl`、`projector_chart_compression_20261115.jl`、vendor pullback：当前平滑压缩/VJP。保留完整紧致谱、QR规范与丢弃方向导数。
- 保存态抽样/逐bitstring收缩：`mps_saved_readout_20261116.jl`，不再调用原TDVP作免费“独立回放”，也不展开2^43。

当前入口不include外部原始`Getphase_MPS.jl`、`Geometry.jl`、`grape_full_export.jl`，不调用原始`Solve_equation_opt_mps`。原始物理设置、初始脉冲和成功小图结果仍是验证依据；这不等于原始主循环仍在热点内。

## 其他保留入口

通用管线中的`mps_solve.jl`仍可include外部`Getphase_MPS.jl`，部分旧优化入口仍include`Geometry.jl`。这些文件的保留是兼容和独立参考，不能与当前43优化的调用路径混为一谈。删除这些参考文件不会减少当前FG分配。

## 对重写的决定

不按作者归属判断代码质量。当前重复分解、索引整理、tape存活和临时数组问题必须由当前实现负责，不能归咎用户原始程序。本轮实际替换的是有量测证据的热点实现；物理模型、参数、位序/映射与既有证据不变。完整同点成本/梯度/态验证通过才启用。

全部重写不是本轮必要条件，且会失去定位性能收益的对照。后续若需重写内层张量执行器，应保持小而稳定的model/evaluate接口，以已保存N12/43同点结果验收，逐层迁移；不重新发明SVD/QR数值库，也不把旧参考和科研原始资料删除当作优化。
