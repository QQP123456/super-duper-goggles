# 数据位置导航

## 最小运行包

D:/Desktop/code/全流程测试/：约2.08MiB运行文件，保留小N12示例/EXE/核心/vendor/许可证。独立SDK环境不属于运行包。
未来该包默认运行输出：D:/Desktop/DATA/GRAPE/full-pipeline-runs/；显式--out-dir优先。

## 科研数据

- 43点失败实验：D:/Desktop/DATA/GRAPE/43atoms/failed-20261116/。新版白底规范图在结果子目录顶层，旧图仅historical-first-presentation/。
- 独立Python/Pulser/RydOpt实验及环境：D:/Desktop/DATA/GRAPE/reference-archive-20261116/independent_reference_n12/。
- 闲置GPU试验缓存：D:/Desktop/DATA/project-cache-archive/mwis-reduction-20261116/cache/。
- 明日43点新运行：D:/Desktop/DATA/GRAPE/43atoms/run-<实际启动时间>/；本日没有启动。
- CPU提速验证原始证据：D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116/（988文件逐项核验）；报告、资格与新运行准备：reports/mps43-speed-20261116/。历史命令/日志中的profile_output旧路径通过EVIDENCE-ARCHIVE.json解析，不篡改冻结日志。
- 后续局部并行/生命周期证据：同一performance-archive-20261116下的mps43-parallel-20261116/与mps43-workspace-20261116/，合计159文件已核验；工作区对应reports目录保留报告与迁移清单。
- 谱梯度工作区证据：同一performance-archive-20261116下的mps43-spectral-workspace-20261116/，所有新数据直接写DATA；选定版本、32MiB备选及全部测试均保留。
- 2026-11-17技能搜索的临时CLI缓存已归档 D:/Desktop/DATA/project-cache-archive/mwis-reduction-20261117/skills-search-cache/（659文件逐项校验），不属于程序运行依赖；调研报告留reports/scientific-computing-survey-20261117/。

历史报告中的旧code绝对路径不批量重写。迁移清单分别见reports/MPS43-FAILED-ARCHIVE-20261116.json与reports/runtime-data-cleanup-20261116/MANIFEST.json，所有原始资料保留。
