# 项目当前状态（优先阅读）

更新：2026-11-17。本页是当前导航；PROJECT_MEMORY.md其余内容为历史记录，不把旧暂停/旧路径当作当前事实。最新用户指令优先。

## 项目目标与理解

保UDG的经典MWIS规约 → 保留核几何/权重及恢复栈 → 全局三通道脉冲优化 → MPS演化/原始候选概率与权重 → 真实lift回原图 → 独立核验与展示。
用户要求实际结果优先，减少无交付的讨论/重复实测；不要把经典修复后的解冒充原始量子概率。生产、实验和历史冻结成果明确区分。

## 已有成果与边界

- N12正式MPS：20accepted/22FG，fine合法总概率78.36%、Popt2.19%；真实核33→原64；独立Pulser固定脉冲回放通过。完整训练/传播使用MPS，无向量结果替代。
- N43失败实验：19accepted/29新FG，合法抽样29.10%，最高观测合法核77概率0.00870574%，原图lift118。失败指效果未达预期，不是执行崩溃；未认证χ/dt/完整43梯度。
- 旧hard-TSVD约8%梯度偏差未闭环；新平滑目标N12方向门通过。数值等价门、梯度FD、物理精度、求解效果不是同一结论。

## 当前授权和工作

用户已授权效率优化并准备明天重跑，今日不启动新的长训练。优先合理分解与精确复用、减少临时对象，GC线程只作辅助对照。
合并前Prepared固定点完整FG已验收：887.154s，累计分配810.07GB，GC327.326s，峰值2.553GiB；成本/完整g/末态/trace均与旧点一致。其报告与原始988文件位置见 reports/mps43-speed-20261116/ 和DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116/。
当前状态：用户选定第1项谱梯度临时矩阵复用，已实现并接入43点默认SpectralBackend，保留此前全部合并项。真实7矩阵、N4完整g及43短FG通过，短FG中位17.3177→15.6883s（−9.41%）、分配−7.42%，完整g相对差约9e-15。选择8形状任务私有工作区；32MiB策略没有额外稳定时间收益，未默认启用。setup/累计资格/checked_ready通过，无长优化在跑。没有新完整43 T3/FD/物理精度结论，不外推全程。报告 reports/mps43-spectral-workspace-20261116/MERGE.md；第2/3项未实施。
右下角助手的梯度局部并行数学等价但实测整组吞吐未过门，未合并。单星清理短核约5.3%降时、GC约17.3%下降只作局部证据，不套算新的全程耗时。
新路径包含单星重放SVD/压缩原语精确缓存、站点局部链索引替换；必要完整谱/VJP保留，不改变χ/cutoff/目标。GC默认1，用于单独看结构收益。原生产/vendor/V4未修改。

2026-11-17官方手册/库/技能调研完成，未安装包或技能，未改变运行后端；仅读取配置的探针确认Julia8/BLAS1/Strided8、收缩序自动优化false。Strided对应路径对≤32768元素串行，不能据开关认定瓶颈。优先隔离研究TensorOperations+Bumper短命arena，然后局部收缩序；分解预分配MatrixAlgebraKit/Polyester/Enzyme分层评估。详情 reports/scientific-computing-survey-20261117/REPORT.md，全部提速潜力尚未在本项目实测。

## 明天配置

同一n100_d16_009的43点166边核、同几何/SCALE/site order，使用N12原始初始物理脉冲（非优化脉冲），Δ从−37.699递增到+37.699。
取消训练墙钟截止和按剩余时长拒绝新FG；轮数/调用数/原生收敛/异常/用户停止仍明确记录。当前准备默认20accepted上限、max200新FG，可显式配置；不承诺收敛。
入口 scripts/START_MPS43_PREPARED.cmd / scripts/launch_mps43_prepared.ps1；只有setup、数值资格与源哈希均通过才可训练。今日仅syntax/setup，未执行启动器。
数据默认DATA/GRAPE/43atoms/run-<时间>；输出图必须采用N12白底3×2与蓝橙紫三面板，最新版放结果顶层。见RESULT_PRESENTATION_STANDARD.md。

## 数据与历史

见DATA_LOCATIONS.md。全流程测试仅约2.08MiB运行主体，SDK实验/环境及GPU缓存已逐文件校验迁往DATA；当前验证证据在完成前保持原位。
完整失败结果、原始日志和源码快照保留。历史代码绝对路径有迁移映射，不批量伪造历史记录。
不自动启动助手，不高频找审批人；如需合作，按用户指示联系实时Herdr现有助手。当前未分配助手任务。Codex的5h指额度窗口，不是程序运行时限。


## Current code ownership decision (2026-11-16)

2026-11-17最终准备：可关机恢复的完整L-BFGS-B检查点已接入并验证，详见reports/mps43-resume-20261117/REPORT.md及USAGE.md。用户明确取消默认第10次暂停：pause-after默认为0，只按用户手动请求安全暂停。PAUSE脚本等待完整FG保存、计算退出及结果收尾；出现SAFE_TO_SHUTDOWN.json后可正常关机。RESUME脚本选择旧run目录，在新目录继续，保留线搜索/曲率历史及累计计数，不是warm-start。checksum+前一代文件；中途断电最多回到最后完整检查点，未完成FG重算。真实小型LBFGSB跨进程三边界逐位一致、4项supervisor模拟测试、真实43入口setup/903变量/动态库状态往返通过；0新MPS演化/物理FG/训练，未实际重启或关机。默认maxdim64/cap64、150步、20accepted/200FG、无训练墙钟上限不变；64完整数值/耗时仍待测。最新READY和资格文件已更新，旧准备保留revision06。当前暂停等待用户明确启动。

2026-11-17最新参数覆盖：用户明确要求maxdim=64、cap=64（实际各键仍1..64），已修改明天入口并完成setup/源哈希检查。旧32准备保留prepared-revision05。新资格记录reports/mps43-chi64-20261117/QUALIFICATION.json只表示继承后端工程证据+用户参数修改/setup放行，不代表新64数值精度/速度已验证。未跑新FG或训练，继续暂停。重度使用64时20accepted粗估30..60h，非实测或承诺；详细PLAN同目录。其他物理/脉冲/150步/20accepted/200FG/无训练墙钟上限保持不变。

2026-11-17补记：两项后续优化探索已关闭。右下角助手的站点收缩树离线分析774树，理论成本仅可省0.000377743%，负责人核对CSV/10源哈希后不接线。负责人arena测试4032次真实局部内核数值差0，但相对现有8形状工作区汇总中位慢0.32%，未过预写性能门，0新FG/FD/演化/优化，不合并。原默认后端/READY不变；此前43短FG约9.41%收益仍成立，仅限短测。报告分别reports/mps43-contraction-order-20261117/REPORT.md、reports/mps43-arena-20261117/REPORT.md。依赖仅隔离环境新增；无数值任务在跑。不得重复投入已否定的两条具体路径，除非有新证据或不同热点。
User authorized rewriting inefficient implementation when needed, while preserving physics/parameters. Current43 optimization does not call external Getphase_MPS.jl, original Solve_equation_opt_mps, or denseGRAPE. Hot execution is later AD/Fused/smooth/checkpoint code; do not blame original code or delete reference files as a performance fix. Prioritize exact decomposition reuse and shorter tensor lifetimes; GC1 remains default. Evidence: reports/mps43-speed-20261116/CURRENT-CODE-PROVENANCE.md and TENSOR-OWNERSHIP.md.
