# 43点：保存、关机与继续

当前配置：maxdim64/cap64、150步、原N12初始脉冲、20次接受更新上限、200新FG上限，无训练墙钟限额。**不默认第10次暂停**；由用户决定何时暂停。

## 正常开始

双击 `D:\Desktop\code\ARIS-lab\mwis-reduction\scripts\START_MPS43_PREPARED.cmd`。

结果继续放在 `D:\Desktop\DATA\GRAPE\43atoms\run-<时间>\`。

## 要暂停并关机时

双击 `D:\Desktop\code\ARIS-lab\mwis-reduction\scripts\PAUSE_MPS43_PREPARED.cmd`，或直接告诉负责人安全暂停。它只提交暂停请求，不强杀进程。

若正在计算一次FG，需要等本次FG完成，然后保存优化器状态、退出Julia，进行采样/lift/出图并收尾。运行目录出现 `SAFE_TO_SHUTDOWN.json` 后，本任务的计算子进程已退出，可以正常关闭电脑。这个标记只涵盖本项目任务，不涵盖其他应用/服务。脚本不会执行操作系统关机。

## 下次开机继续

双击 `D:\Desktop\code\ARIS-lab\mwis-reduction\scripts\RESUME_MPS43_PREPARED.cmd`，粘贴**上一次运行目录**，例如 `D:\Desktop\DATA\GRAPE\43atoms\run-20261118-090000`，不要填train子目录或单个checkpoint文件。

会创建一个新的run目录，保持旧记录只读。新RUN.json记录resumed_from。第10次接受后暂停，再继续时是接着第11次推进，默认总目标仍20次接受，**不是额外再做20次**。FG/请求/接受计数、优化历史、线搜索、L-BFGS曲率历史都保留，不是重新初始化优化器。

## 保存什么、哪些情况需要重算

`train/optimizer_checkpoint.jls` 保存完整L-BFGS-B工作数组、当前x/f/g、反向通信阶段、边界、计数/历史、精确点缓存、停滞检测状态、最佳候选MPS及脉冲、输入/源码/环境/动态库身份。`.prev`保留前一代；`.writing`是尚未提交的临时文件。

每次完整FG之后、每次接受更新之后自动保存；开始计算新FG前也保存请求位置。使用临时文件替换和内容校验，读取时可回退到完整的前一代。正常暂停关机可保留这些完整状态。突然断电时，只能恢复最后成功落盘的一代，尚未完成的FG需要从头重算；不保存FG内部的全部张量/伴随轨迹，不承诺任意电源故障下零数据损失。

不要在暂停期间修改求解器源码、图/初值/参数或更新Julia/依赖。恢复时会检查身份，不一致会明确拒绝，不能偷偷变成warm-start。实际χ64的完整演化、耗时和精度仍待正式运行，不由检查点测试代替。

## 已完成的验证

- 真实LBFGSB的4维经典Rosenbrock问题，分别在FG请求、FG完成、接受更新三个位置退出，使用新Julia进程恢复。三组后续全部FG点/成本/梯度、20次接受轨迹、最终结果与不中断运行逐位一致。
- 所有优化器字段恢复一致；校验损坏时回退到前一代；输入身份不符拒绝。
- 真实43点入口只执行setup，实际903变量及动态库身份/状态序列化通过；0模型构建/0MPS演化/0物理FG。
- 四项Python supervisor模拟子进程测试覆盖手动暂停、首次FG前暂停、恢复路径、源码变化拒绝；没有启动真实43点计算。

本次验证使用不同进程模拟重启，**未实际重启或关闭电脑**。


2026-11-17 correction: this43 prepared driver has151 nodes x3=453 physical control entries (449free), not903. Earlier restart prose reused the N12 301-node count incorrectly. Actual setup/restart serialization always used length(cfg.controls)=453 and shape(151,3), so optimizer allocation, restored state and numerical settings were correct. restart_setup.toml and SUMMARY.json are authoritative. No computation or parameter changed for this correction.
