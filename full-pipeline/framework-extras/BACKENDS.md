# MPS优化后端与截断

## 正式入口

`mps_pipeline.py --mps-optimizer lbfgsb-fullcapacity` 现在可以从常规缩减→优化→固定脉冲验算→采样→lift流程调用已验证的N12性能后端。

参数示例（需替换图、坐标、Rb和输出目录）：

```powershell
python MPS-UDG-Framework/mps_pipeline.py --graph INPUT.metis --coords INPUT.coords.tsv --rb RB --out-dir NEW_RUN --mps-optimizer lbfgsb-fullcapacity --maxdim 64 --adaptive-maxdim 64 --cutoff 0 --grape-dt 0.001 --verify-dt 0.0005 --verify-maxdim 64 --grape-iters 20 --grape-timeout 21600 --mps-timeout 1800 --total-timeout 24000 --julia-threads 6 --blas-threads 1
```

要求缩减后的核恰为12点；满容量χ64/cutoff0。控制301节点、演化网格按整数q加密，shape在插值之前应用；梯度沿Rᵀ再乘shape返回903个envelope参数。默认原始ansatz，也可显式传`--initial-pulse`（需与shape零点/边界兼容）。物理边界是envelope×shape的像。

优化使用公共LBFGSB、融合相位、共享混合环境、block32 checkpoint。满容量相位默认用精确QR/LQ扫链，省去无实际截断的相位SVD；末端成本态仍用完整展开和全局SVD整理。`--mps-phase-backend svd`保留原方法对照。20是迭代上限，实际接受轮数与FG数分别保存在历史/metadata。best是已完成FG中成本最低候选，可能是线搜索trial；optimizer returned另存。每FG先保存完整前向，再保存梯度候选和当前best的可读脉冲/metadata。最终pulse.csv和optimized_state.jls对应best。

固定脉冲验算仍χ64/cutoff0，只细化dt，不要求不可能的“cutoff小于0”或“超过N12最大有效键维”。纯前向不建立反传checkpoint。

旧入口`--mps-optimizer legacy-pgd`保留为兼容默认，梯度忽略有损截断；它不是此次成功作业的LBFGSB流程。双击`N12性能版.cmd`会选择新后端并继续询问图路径和Rb，不会默认启动43点计算。

## 有限χ研究接口

`mps_grape_evaluate(...;gradient_backend=:svd,checkpoint_block=...,canonical_qr=true)`提供真实SVD压缩分支的反传。QR/LQ只做无损规范移动，真正压缩仍SVD。完整有限χ T3的历史FD尚需按当前专项报告解释，不以短门代替完整验证。

直接调用`MPSSVDAD.evaluate`可传：

- `compression_trace=NamedTuple[]`：记录每个压缩点的step/phase/star/attempt/bond、秩、谱边界和局部尾重。
- `fixed_ranks=MPSSVDAD.rank_plan(trace)`：固定保留秩和重试次数，用于同分支梯度判别；仍重新计算奇异子空间及其导数。

这是诊断接口，不是默认训练策略。固定分支结果不证明自然自适应分支处处可微。不能固定投影子空间却称为完整截断导数，也不能改变秩策略后悄悄沿用LBFGSB曲率历史。

## 误差与内存

`apply_phase_stars`返回`measured/scope`。没有policy的densitymatrix路径未测逐键丢弃量，数值字段为NaN；capped计数仅在measured=true时可用于精度判断。局部discarded weight不是全程概率误差界。

前向不保留反传checkpoint；SVD无反传tape每步释放无用中间节点；反向消费checkpoint后释放；预取只并发独立重算，梯度累加仍顺序执行。block选择依后端单步tape开销和实测RSS，不能认为同一个block对所有后端最优。

已完成运行及其source快照原位保留。`exp/mps_performance_backend.jl`为实验兼容入口，数值实现位于`mps_fullcapacity.jl`。没有把N12满容量方法自动推广到43点。
