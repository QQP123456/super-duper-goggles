# MPS结果增强展示与真实lift

用户展示偏好已写入 `notes/RESULT_PRESENTATION_STANDARD.md` 和项目记忆。新的主交付是本目录 MPS_RESULT.png 和 MPS_KERNEL_LIFT.png，保留原evaluation图与全部冻结数值运行。

## 完成

- 保留原MPS_RESULT的脉冲/历史/概率/汇总布局，前10态补上权重和百分比。
- 用图结构独立经典计算核最大权重33（状态011000100101），加入成本下界参考线和文字参考。
- 本次选前10高概率合法态中权重最高的核态：权重33、概率2.19460899%、概率排名9。
- 在新lift_run目录确定性重放经典缩减，验证12核的权重/边/映射与已演化的核相同，然后将该bitstring提交到真实恢复栈。bridge status=ok，原图独立性和权重恒等式均通过。
- lift原图权重64=核33+offset31。新增入选原顶点8/27/38权重合23；保留入选顶点1/6/19/29/45原权重合41，其中k11→v45权重2→10。offset由23+8构成。
- 独立对原50点图运行精确include/exclude memoized DP，0.047秒/14332 memo states，最大权重64；本次lift顶点集合也与这一经典最优参考相同：1/6/8/19/27/29/38/45（0基）。经典核/原图搜索未使用MPS概率或最优权重hint。
- 主第二图依次展示12核解、50原图lift解、原图经典最优参考，附核→原索引映射、恢复顶点与颜色说明。

## 范围与证据

没有新增MPS演化/GRAPE训练，没有修改已有训练候选/脉冲/概率或冻结source。只做经典参考、缩减lift和重绘；输入SHA前后相同，见INPUT-SHA-BEFORE/AFTER.json。

lift_run/result.json、lifted.sol与REPLAY-COMMAND.json保存真实恢复证据；lift_summary.json、kernel_original_mapping.csv保存权重与映射。图中p是核态概率，不是50点原图量子演化概率。最优权重参考不会把2.19%变成高概率态制备。

展示脚本最初把五列kernel.coords.tsv当成通用coords读入，坐标身份检查立即拒绝，未启动缩减/演化。已改为读取原图坐标并按显式mapping核对训练输入，避免重复编写kernel坐标parser；随后真实lift和出图完成。经典DP扩展自项目已有gate_full_pipeline的include/exclude递推，增加argmax和最大剩余度选点；仅本N50实例参考，不承诺大图性能。

## 复用

```powershell
python exp/present_n12_lift.py reports/n12-performance-job-20261112 --case-dir reports/random-udg-kernels-20261103/cases/n050_d16_010 --render-only
```

原默认MPS_TOP10_SOLUTIONS历史文件保留，后续主交付由核与lift对照替代。其他实例需显式适配输入/恢复证据，不继承本case路径。

## 最终验收

A-PRESENTATION-REVIEW.md：PASS/ACCEPT，无硬阻塞。规范和项目记忆已更新；本次仅后处理、经典恢复和绘图，没有追加MPS演化/训练。经典DP的精确最优结论与bridge自身optimality_proven:false字段的范围分别说明；后者不替代或否定独立DP参考。
