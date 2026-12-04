# 中位数代表例 case413

加权 UDG：500点3610边；历史固定点核192点661边，offset188。
删除61.60%，正好为411个历史固定点非空核的缩减率中位数。
原始坐标/权重/连边不变，Rb=101026。几何已全对验证。

工具目录下只检查输入：
`python udg.py auto --graph examples/representative_case413/case413.metis --rb 0 --prepare-only`

192原子优化尚未实测，不能由6点校准推断已支持该规模。
当前MPS后端默认核护栏64，完整运行需要显式调整--max-grape-n及计算预算。
统计与选择说明见 reports/REPRESENTATIVE-UDG-SELECTION-20261102.md。
