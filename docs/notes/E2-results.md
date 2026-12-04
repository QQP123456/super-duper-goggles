# E2 结果：缩减能力从哪来？

**日期**：2026-10-16
**方法**：复制 LearnAndReduce 源码 → 加两个自定义配置 → 重编译 → 同实例对比

| 配置 | 关掉了什么 |
|---|---|
| `all_reductions` | 原版默认（struction `cyclicFast` 全开） |
| `udg_no_struction` | 关 struction（`disable_struction_decrease/plateau/blow_up`） |
| `udg_preserving` | 再关掉所有 folding（generalized_fold / fold1 / fold2 / v_shape_* / triangle_* / twin / extended_twin / funnel / funnel_fold） |

## 结果

| 实例 | 顶点 | `all_reductions` | `udg_no_struction` | `udg_preserving` |
|---|---|---|---|---|
| L20 ρ1.0 Rb2 | 400 | **275** (ξ=0.31) | 377 (ξ=0.058) | 379 (ξ=0.053) |
| L20 ρ1.0 Rb3 | 400 | **324** (ξ=0.19) | 364 (ξ=0.09) | 364 (ξ=0.09) |
| L30 ρ0.9 Rb2.5 | 809 | **559** (ξ=0.31) | 711 (ξ=0.12) | 716 (ξ=0.115) |

## 结论

1. **缩减能力几乎全部来自 struction。** 关掉它，ξ 从 ~0.31 塌到 ~0.06–0.12。
   而 struction（increasing transformation）**按定义会新增顶点** —— 正是它破坏 UDG。
2. **folding 几乎不贡献**：在 struction 之外再关掉全部 folding，ξ 只从 0.058→0.053
   （0.09→0.09，0.12→0.115）。也就是说「造点规则」里，struction 是唯一的重量级。
3. **这正是问题被量化的样子**：

   | | 能砍多少 ξ | 能不能直接用？ |
   |---|---|---|
   | 全规则 | 0.19–0.31 | ❌ 核非 UDG，重嵌入代价 ~n_K² 原子（N=400 时要 275²≈7.6万，远超 400） |
   | 保 UDG 规则 | 0.05–0.12 | ✅ 免费（还是 UDG，直接摆少了几个原子） |

   N=400 时 ξ\*=1−1/√N=0.95。**两条路都够不着阈值**，但保 UDG 那条是**纯赚不赔**的
   （400→379，省 21 个原子，零代价）。

## 遗留问题 / 下一步

- **E3**：`udg_preserving` 里保留的规则（critical_set / cut_vertex / unconfined /
  heavy_set / extended_domination …）**我尚未逐条证明是纯删除**。需要验证，
  否则「保 UDG」这个标签站不住。
- **E4**：直接检验 LearnAndReduce 的核**是不是** UDG（验证大前提）。
- **新想法（值得挖）**：UDG 由**坐标**定义 —— 意味着有 2N 个**连续自由度**。
  纯删除是浪费了这些自由度。**能不能在「重摆原子」的同时保持 MWIS 结构？**
  即「几何 struction」：不用造新顶点，改用**移动原子**来获得 struction 的削减力。
  这可能是把 ξ 从 0.1 拉回 0.3 的路子，且仍然零嵌入代价。
