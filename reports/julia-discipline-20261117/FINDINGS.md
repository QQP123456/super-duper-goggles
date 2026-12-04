# 按Julia语言纪律审查当前43点路径

范围：train_prepared → SpectralBackend → Merged/Compact/Prepared → 生成的SmoothADPrepared/SmoothFusedPrepared；同时检查模型/相位MPO、谱压缩、缓存、恢复入口。历史PGD等路径单列，不把未调用代码算成当前瓶颈。

| 要求 | 发现 | 处理/边界 |
|---|---|---|
| 避免Any容器 | 当前每颗星的精确分解缓存由`Any[]`存放SVD、压缩Parts、已消费nothing | 隔离候选改为具体SVDEntry、MemoEntry{Parts}及nothing的小Union，Frame{E}字段具体化；缓存函数内部加函数屏障 |
| 避免抽象字段 | Tape.backwards为Vector{Function}；compression_trace为Vector{NamedTuple}；可选split_pullback含Function | 这些确实仍有动态分发/装箱。Function[]不能靠改成Any[]或单一函数类型解决；不同操作的闭包类型不同，需独立设计具体操作记录/分派。未声称本轮已清空所有抽象容器 |
| 正确认识结构体 | MPSGrapeModel、PhaseStar、PhaseAccuracy、谱Scratch等没有类型参数，但各字段已有具体类型；Fused.Model{M,S}已参数化 | 不属于“字段未指定类型”的坏例子，不为了形式增加参数。小Union{Nothing,ITensor}等也不应直接判作性能错误 |
| 避免不稳定全局量 | 反射找到非const的core/fused/path/cachefile等String | 主要用于加载时源码组装、身份报告，未发现它们被逐矩阵热循环读取。参数/梯度通过函数参数传入；const模块引用、Atomic统计、task-owned工作区保留，不把所有global一律删除 |
| 预分配/原地 | spectrum最多55轮，每轮shrink创建g/gs/gt三向量，再创建s-g；中间gs/gt未被使用 | 新候选用具体SpectrumWorkspace复用值/残差，仅在最终阈值确定后保留独立g/gs/gt/dt。Float64路径保留原表达式和同类型sum归约，七个真实矩阵结果逐位一致 |
| 其他临时分配 | control逐行切片、local_unitary小矩阵、索引/ITensor乘法、VJP闭包、checkpoint/replay frames | 存在优化空间，但未把所有分配视为可删除垃圾。反向需要的旧状态/完整谱不能当作临时工作区覆盖；先定位生命周期再改 |
| 历史代码 | mps_grape_core中legacy PGD的Vector{Any}/Ref{Any}仍在 | 当前43入口不走该优化器/legacy演化，不把它们当作当前耗时证据，也不以删除它们冒充提速 |

实测推断：本例baseline_factor和candidate_factor的Body都是具体SVD类型，新spectrum返回具体四向量+标量元组。因此“见到Any[]就断言整个函数返回Any”不成立。inference.txt中的`Any[SVD{...}]`是Base.return_types诊断结果容器本身的显示，不是factor的返回类型。结构体字段反射见N4目录field_audit.csv；非const绑定见global_audit.csv。

## Cheby可借鉴的部分

实际安装QuantumPropagators0.9.0，src/cheby.jl的ChebyWrk{ST,CFS,FT}拥有v0/v1/v2与系数；cheby!用copyto!/mul!/axpy!/lmul!并轮换三个向量引用，循环不再创建这些工作缓冲。不是Julia标准库自带，且不保证用户提供的mul!内部不分配。

可以借鉴“具体类型的工作区+原地内核+明确所有权”。不能直接把其低内存现象搬到43点：ComplexF64全态向量N12仅64KiB/个，N43为128TiB/个；其三个同形工作向量也有实际内存成本。MPS用较小张量，但维度/索引会变，截断与梯度还要保存必要历史。当前已采用分解复用、单星生命周期控制、谱VJP工作区；本轮补阈值二分工作区，未更换传播算法或改变χ/目标。

官方依据：[Julia Performance Tips](https://docs.julialang.org/en/v1/manual/performance-tips/)、[QuantumPropagators Cheby API](https://juliaquantumcontrol.github.io/QuantumPropagators.jl/stable/api/quantumpropagators/)。项目判断以本机源码与实际调用链为主；官方方法描述不等于本项目实测提速。
