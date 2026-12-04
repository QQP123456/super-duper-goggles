# 截断梯度后续文献核对（2026-11-15）

## 隐式微分：有研究基础，但不是可直接替换的求解器

Burgelman等，2026，*Implicit differentiation of tensor network algorithms*：
https://arxiv.org/html/2607.15030v1
作者实现：https://github.com/leburgel/ImplicitDifferentiationPEPS.jl

原文对象是PEPS的CTMRG及boundary-MPS环境收缩。用适当的特征方程和规范参数化，将求导化为线性方程，避免逐个子程序反传带来的不稳定性与嵌套迭代。可借鉴：对真正收敛的变分压缩写驻点方程、处理规范自由度，再做隐式VJP。不能直接复用：本文的环境特征方程不是有限长度MPS的逐时演化或单步MPO压缩方程。尚无我们模型的时间、内存、精度实测，不宣称可直接加速43点。

## 截断SVD的迭代求导

Naumann，2025，*Derivative of the truncated singular value and eigen decomposition*：
https://arxiv.org/html/2511.14651v1

原文区分“完整分解后截断”与“只迭代求保留谱”。后一种也必须计入被丢弃空间影响，可通过投影后的Sylvester方程处理，不是把丢弃谱导数置零。可借鉴：将来大矩阵只求部分谱时的正确反传设计。当前实现已经计算完整紧致谱并保留丢弃空间项，不能把这篇论文说成发现了我们漏掉同一项；近关闭的保留/丢弃谱隙仍会影响条件数。没有安装新库或迁移生产。

## 当前路线选择

先完成已启动的v2固定T3资格。若仍失败，应报告失败并利用同输入已保存结果定位，不再把“换SVD算法/增大cap”作为未经证据的通用解药。平滑谱是一个改变前向的独立候选；变分压缩+隐式求导是后续结构性候选，二者均不能沿用旧逆门伴随冒称精确梯度。
