# 明天运行 N12 MPS 性能版

今天仅准备和测试；本目录 RUN.json 应保持 prepared，train/ 与 evaluation/ 尚不存在。

项目目录：D:\Desktop\code\ARIS-lab\mwis-reduction

启动命令：

```powershell
python exp/run_n12_performance_job.py --run
```

也可双击 `D:\Desktop\code\ARIS-lab\mwis-reduction\exp\start_n12_performance.cmd`。不要再运行 --prepare，不要启动两份。用户明天发“开始跑”后，由负责人启动即可。

## 固定设置

- 原12点核 n050_d16_010，原始stage3脉冲起步；不热启动旧vector20或candidate003。
- MPS χ64/cutoff0/cap64；满容量解析伴随、融合Strang、共享收缩环境。
- T3，训练dt .001，301控制节点→3001演化节点；checkpoint block32。
- 原LBFGSB，最多20接受轮、40 FG、训练6小时；三项任一先到就停止，不能保证20接受轮。
- Julia6线程，BLAS1。不声称CPU满载。
- 训练后只回放保存的best：MPS dt .0005，一次，限1800秒；不自动扫描、重训或追加候选。

## 保存与读取

- train/history.csv：每次完成FG的成本、梯度范数、时间、截断诊断。行数不是接受轮数。
- train/training_summary.csv：实际接受轮数、FG、停止原因、总耗时。
- train/latest_forward.jls：最近完成的前向，梯度可能未完成，不自动采用它。
- train/candidate_*.jls：已完成FG的MPS态、复脉冲、梯度、诊断。
- train/best_candidate.jls / best_pulse.csv：最低有限成本的完整候选，可能是线搜索试探点。
- train/optimizer_returned.jls：优化器正式返回点，与best分开。
- evaluation/fine_mps.jls：固定best的细步长MPS末态，先保存再后处理。
- evaluation/methods.csv、accuracy.csv：初始/最终MPS成本、Popt、可行总概率和步长一致性。
- evaluation/top10.csv：概率最高10态及概率最高10个合法独立集，附权重和原核顶点编号。
- evaluation/MPS_RESULT.png：优化历史、初始/优化复脉冲、概率分布。
- evaluation/MPS_TOP10_SOLUTIONS.png：10个合法独立集的图示、权重与原始概率。
- 各阶段 run.log、memory.jsonl、RUN.json；总 FINISHED.txt 表示程序收尾，不表示高质量解。

全部优化与演化由MPS计算；4096态只在N12末态读取时展开以统计概率。没有全向量传播，没有经典修复替代量子概率。最优33只用于评估；成本改善不等于最优态概率提高，最终以原始概率与合法性分别报告。

## 精度边界

每次满容量传播要求maxdim≤64、maxdiscard≤1e-12、capped0；失败保留历史候选停止。末态dt .001/.0005一致性门：maxΔp≤1e-3、ΔPopt≤5e-3、norm误差≤1e-8。未通过则结果标记精度未收敛，不自动加算。

明天入口会校验完整资格测试 passed=true、冻结source SHA、已通过的backend SHA；没通过就拒绝训练。当前最终测试状态以资格测试和验收报告为准。

## 运行结束后的默认呈现更新

正式运行已结束并验收，勿再次启动本目录。按用户最新展示偏好，主要查看 presentation/MPS_RESULT.png（含前10态权重与经典参考）及 presentation/MPS_KERNEL_LIFT.png（选中核解→原图lift→原图经典最优）。原evaluation/MPS_TOP10_SOLUTIONS.png仅保留为历史交付，不再默认推荐。
