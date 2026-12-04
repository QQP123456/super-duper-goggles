# Julia纪律审查与Cheby式工作区：已合并有效改动

结论：可以借鉴Cheby的缓冲管理。本轮已将具体类型分解缓存、阈值二分工作区合并到当前SpectralBackend链，保留原有提速项及完整优化器恢复。真实43点短FG三组热配对均更快，中位耗时 **16.0202→14.8278秒（降低7.44%）**，累计分配降低1.67%。这不是完整43点T3或χ64实测；没有启动新优化。

## Cheby为什么显得省内存

实际使用的是第三方QuantumPropagators0.9.0，不是Julia标准库。ChebyWrk{ST,CFS,FT}预分配v0/v1/v2和系数，cheby!通过mul!/copyto!/axpy!/lmul!与引用轮换复用内存；不能据此保证用户提供的mul!内部也零分配。[官方API](https://juliaquantumcontrol.github.io/QuantumPropagators.jl/stable/api/quantumpropagators/)

可借鉴的是**具体类型工作区、原地内核、明确数据所有权**。不能直接把小图Cheby的内存表现外推到43点：ComplexF64全态向量N12为64KiB/个，N43为128TiB/个，三个工作向量并非免费。MPS避免全态展开，但维度/索引会变，伴随还须保留必要旧数据。当前已有谱VJP工作区，本轮补的是另一处尚未复用的阈值求解缓冲，没有换传播算法。

## 三项纪律检查

1. **具体类型**：当前热路的每星Any[]缓存已换成具体SVDEntry、MemoEntry{Parts}与nothing的小Union；Frame{E}及内核函数屏障使缓存内容具有明确类型。模型本身、相位星与谱Scratch字段原已具体，不因struct缺少类型参数就判错。仍有Tape.backwards::Vector{Function}、抽象诊断容器，未声称全部消除；其改造需要具体操作记录，而非简单换类型名字。
2. **全局量**：发现的非const String主要用于加载时源码生成/身份报告，未把它们当成数值热循环瓶颈。物理参数通过函数参数传入；const模块引用、Atomic统计和任务私有工作区不属未类型化可变数值global。没有为形式改写全部初始化代码。
3. **预分配/原地**：旧spectrum最多55轮二分，每轮创建g/gs/gt和残差，两个导数向量在中间步骤没有使用。新Float64路径复用值/残差缓冲，仅最终返回独立g/gs/gt/dt；保留原浮点表达式、归约和阈值逻辑。不能覆盖后续梯度需要的完整谱、状态或投影数据。[Julia官方性能建议](https://docs.julialang.org/en/v1/manual/performance-tips/)

完整审查和未改动项见FINDINGS.md，实际fieldtypes/global绑定见n4-field_audit.csv、n4-global_audit.csv。注意：baseline_factor本例已经能推断为具体SVD类型，所以不能说整个旧函数因Any[]返回Any；真实inference输出已保存。

## 测试与结果

| 检查 | 结果 |
|---|---|
| 七个真实矩阵，4032次计时调用 | Parts逐位一致；输入不变；输出不受后续复用覆盖；缓存重放和任务隔离通过 |
| 局部压缩准备 | 多个小矩阵耗时降低约15–20%，分配明显降低；64×64中位反而慢约3.7%，不单独宣传全面加速 |
| N4完整梯度/末态 | cost差0；gradient relative1.518e−15；fidelity1；stats一致；42次rank检查/mismatch0 |
| 43保存χ32高秩态/两区间 | 冷+三组热配对，共8FG；同点cost、完整gradient差0；trace/stats全部一致 |
| 合并验证 | 测试辅助文件逐字节一致；生成core只差缓存include路径；其余生成内核相同；实际Float64工作区方法已加载 |
| 明天64入口/恢复 | setup、453控制值（449自由）、实际优化器状态往返、checked_ready通过；默认不在10次暂停 |

热配对中位：

| 指标 | 当前基线 | 新版 | 降低 |
|---|---:|---:|---:|
| FG耗时 | 16.0202s | 14.8278s | 7.44% |
| 累计分配（十进制GB） | 14.2066 | 13.9697 | 1.67% |
| GC耗时 | 4.6160s | 4.5407s | 1.63% |

三组热运行总耗时47.7399→44.6279s，降低约6.5%；没有删除任何热样本。冷运行41.67/19.28s受先后编译影响，仅保留记录，不用来声称2倍提速。整个双后端测试进程采样峰值约2.43GiB，包含JIT和两套模型，不能当作新版生产内存对照。

本轮9次新完整FG仅包括1次N4和8次43两区间；0FD、0优化、0新完整43T3、0χ64FG。局部进程22.688s、N462.860s、短43进程192.985s。首次纯导入合并检查因等价dir/../路径拼写未规范化而断言失败，5.062s；修正检查工具后4.000s通过，没有重跑数值FG。每阶段显式源输入哈希均前后一致，失败与修正记录保留。

## 合并与边界

修改selected的factor_cache_parts_release.jl、smooth_spectral_parts.jl、smooth_backend_prepared.jl，新增spectrum_workspace.jl；run_prepared.py增加源固定及资格指针。原物理core/vendor/传播顺序/χ/cutoff/目标均未改。源码快照、MERGE.diff、INSTRUMENTATION.md完整记录。旧准备在prepared-revision07，旧结果不覆盖。

64/64、150步、N12原始递增失谐脉冲、20accepted/200新FG、无训练墙钟限额、用户手动暂停/关机恢复均保持。不能把本轮7.44%与前次9.41%相乘后声称完整43提速，也不能因此修正尚未测过的64完整耗时。

剩余较大工作是AD操作记录/ITensor中间对象的生命周期与分解/乘法输出复用；Vector{Function}是明确候选，但本轮没有证明它占GC的比例，不盲目重写。不要把必要的只读验证快照或反向历史全部当成垃圾删除。

原始证据：`D:/Desktop/DATA/GRAPE/performance-archive-20261117/julia-discipline-20261117/`。SUMMARY.json、QUALIFICATION.json及before/目录给出统计、资格边界和回退资料。当前无项目长计算在跑。
