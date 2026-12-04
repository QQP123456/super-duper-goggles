# 交付记录（第 1–3 轮修复后）

日期：2026-10-29。工作范围仅 `D:/Desktop/code/ARIS-lab/mwis-reduction/udg-bridge/`；
未修改 `udg-400-800-20261019` 原始交付、`D:/Desktop/LearnAndReduce` 或项目外文件。

## 交付文件

| 文件 | 说明 |
|---|---|
| `bridge.py` | 控制脚本：启动 WSL 内常驻 `reduce_and_lift`、等待核、等外部 0/1、喂回 lift、独立校验 |
| `vendor/learnandreduce-udg/` | 从 `handoff/learnandreduce-udg-source.zip` 解到全新目录的独立副本 |
| `vendor/.../app/reduce_and_lift.cpp` | 补丁：原子写 `kernel.ready.json`；解路径改用 `getline`（空格路径、拒绝空路径） |
| `vendor/.../lib/config/parse_parameters.h` | 补丁：恢复 `--disable_heavy_set` / `--disable_heavy_set3` 开关（仅开关，未做实验） |
| `scripts/build_wsl.sh` | WSL 内 CMake 构建（Release，产物落 `build-wsl/`） |
| `tools/mps_stub.py` | 演示/测试用外部解生成器（贪心/全 0，原子写，非最优证明） |
| `tests/test_bridge.py` | 13 项离线单元测试（解析器、路径转换、白名单、verify 失败闭合） |
| `README.md` | 中文使用说明 |
| `build-wsl/`、`data/` | 持久构建产物与全部运行记录 |

## 真实通过的测试

1. **构建**：WSL Ubuntu，g++ 15.2.0，cmake 4.2.3，Linux Release 二进制
   `build-wsl/reduce_and_lift`。
2. **引擎回归**：`udg_mode_test` 两条均 PASS：
   `PASS fold2 rewiring regression and preset override`、
   `PASS 40 random UDGs and 5 targeted graphs: induced topology, exact optimum, lifting`。
3. **Codex `acceptance-codex/check_bridge.py`**：本机复跑 4/4 通过
   （`valid space path` exit 0 且 verify 0；`invalid` 3；`timeout` 4；`stale` 4），
   产物 `acceptance-codex/bridge_cases_1793209970433461100/`。
   Codex 已独立复跑同样 4/4，并另做 `missing_lift` / `invalid_token` /
   `conflicting_kernel` 三个反例，`verify` 均返回 6。
4. **端到端（本项目自测）**：
   - `data/runs/empty80`：空核，无需外部解；`status=ok`，lift 出 19 个原图顶点，
     权重 143 = offset。
   - `data/runs/e2e400`：n=400 缩到核 128（404 边，offset 285）；外部全 0 向量；
     lift 37 个顶点，权重 285 = offset + 0。
   - `data/runs/e2e400g`：同图，外部贪心向量选 33/128；lift 67 个顶点，
     权重 553 = 285 + 268；`optimality_proven=false`。
5. **verify 失败闭合**：`bridge_small_1`（空核成功运行）verify 退出 0；
   `bridge_small_0`（无核文件）verify 退出 6 并列出缺失文件。
6. **单元测试**：`python -I -m unittest discover -s tests` → `Ran 13 tests ... OK`。
   覆盖：METIS 解析/边数校验、坐标 0/1-based、向量与索引格式、非法 token/短向量、
   `--extra-arg` 白名单、verify 基线通过，以及缺失 lift、非法 token、核上相邻解、
   权重恒等式破坏、缺坐标、核非诱导子图六种反例全部 `verified=false`。
7. **取消**：`data/runs/cancel1`，写入 `CANCEL` 后退出码 130，
   `status=cancelled`（恢复栈按设计丢失）。
8. **`--on-invalid wait`**：`data/runs/invalidwait`，先写全 1（核上相邻，被拒），
   1.5s 后改写贪心向量；退出码 0，lift 64 个顶点，权重 4890 = 2066 + 2824，
   期间超时/取消守卫未被 `continue` 绕过。

复跑命令：

```bash
cd D:/Desktop/code/ARIS-lab/mwis-reduction/udg-bridge
python -I -m unittest discover -s tests -v
python -I acceptance-codex/check_bridge.py      # Codex 的验收脚本
```

## 未做 / 明确不支持

- **完整恢复栈的跨进程序列化：未实现，也不声称支持。** 进程结束（包括取消、超时、
  错误向量终止）后无法离线 lift，只能重新缩减。
- 外部 MPS 解只按可行解处理；`original_optimality_proven` 恒为 false。
- `heavy_set` / `heavy_set3` 同图消融**未执行**；开关虽已加，但没有耗时或缩减收益结论。
- 未构建 Windows 原生二进制（本机无 MinGW/CMake；WSL 构建可用）。
- 未重跑 1000 图批次，未测试 800 顶点规模；大核仍是外部求解器的瓶颈。
- 真实硬件嵌入（间距、失谐、相互作用强度）不在本桥范围内；只保证理想 UDG 的
  诱导子图与坐标继承。
