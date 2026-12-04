# 43点结构复用与提速报告

已完成固定点完整FG验收，明天长训练没有启动。结果是效率/数值等价验证，不是新的脉冲求解结果。

## 主要变化

- 单星重放内精确复用SVD及平滑压缩/QR原语；矩阵、side、cap、cutoff匹配才复用，不跨FG/脉冲复用，消费后释放。
- 链索引替换从全42键列表缩为每站点实际相关的0–2键；仅元数据等价改动。
- 保持必要完整谱/VJP、原rank/阈值规则、原始χ32/150步设置；不靠加大截断或漏算导数提速。
- GC4作为辅助对照有短核收益；按用户强调减少垃圾的优先级，明日默认GC1，结构收益独立报告。
- 独立局部并行64×64单例有潜在收益但尾延迟/样本不足；不纳入明日默认。因子化投影单独没有稳定收益，也未启用。

## 完整固定点结果

- 组合版FG：887.154s；累计分配810.07GB；GC327.326s。
- 旧V4带剖析FG：998.595s；分配1395.91GB；GC355.929s。旧剖析前缀缓冲满，不能据其采样百分比代表全程。
- 旧带profile、新版无profile，且冷编译/并发条件不同；不把这两次墙钟比直接当严格提速倍数。历史原版同点FG1118.395s仅作旁证。
- 成本差0.0；完整g相对差0.0；fidelity1.0；缓存命中273612、miss0。
- 资格检查：{'completed': True, 'cost': True, 'gradient': True, 'state': True, 'replay': True, 'stats': True, 'cache_hits': True, 'cache_misses': True, 'source': True}。完整数据见SUMMARY.json。

## 范围和剩余证据

已做小谱108用例、矩阵投影26用例、N4完整g/末态/trace、43链映射、真实43短核配对与43完整固定点等价。没有43全梯度FD新资格或物理/高χ收敛结论。
没有为性能测试新跑长优化，因此新设置下接受率/多轮总耗时仍待明天实际记录，不外推20轮固定完成时间。
backend-ready01宽泛快照仅未加载的train_prepared.jl在测试期间修改；实际数值后端及vendor未变。最终完整FG源检查必须全通过才解锁，未追认早期失败。
不复制完整SVD矩阵到长期逐步checkpoint；复用缓存仅反向单星/预取窗口驻留，会增加瞬时内存，最大RSS见各RUN.json。

## 插桩清单

INSTRUMENTATION-CHANGELOG.csv逐项列出本任务新增的剖析/验证/实验源码；原生产、vendor、旧V4和正式结果均未修改。失败与修正现场保留，未用setup/静态分析冒充真实FG。

## Allocation / lifetime evidence

| Fixed43 implementation | FG seconds | Cumulative allocation GB | GC seconds |
|---|---:|---:|---:|
| V4 sampled profile | 998.595 | 1395.91 | 355.929 |
| Cap shortcut only | 1013.062 | 1379.64 | 354.546 |
| Cache + link remap / prefetch4 | 949.002 | 810.07 | 348.345 |
| Release after use / prefetch2 | 887.154 | 810.07 | 327.326 |

Final peak sampled working set: 2.553 GiB. GC1; Julia8; BLAS1; replay_workers2.
These are single complete same-point measurements, not a repeated controlled wholeFG speed ratio. Profile overhead and cold JIT differ. Allocation is cumulative, not simultaneous RAM.
The final cache consumes each entry immediately; this reduces live verification snapshots. It does not remove the factors needed by the reverse tape.
TENSOR-OWNERSHIP.md records cache scope, immutable values, release and future workspace priorities. CURRENT-CODE-PROVENANCE.md distinguishes original reference files from the active AD/Fused path.
No production/vendor/original reference deletion. No new long optimization today. Full43 gradient FD / physical convergence remains unqualified.
Raw evidence location: D:\Desktop\DATA\GRAPE\performance-archive-20261116\mps43-speed-20261116
