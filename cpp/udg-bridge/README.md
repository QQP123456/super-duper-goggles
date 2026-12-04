# UDG 缩减 → 外部 MPS 0/1 解 → 原图 lift 桥

> **2026-10-29 更新：已提供 Windows 原生版，不再需要 WSL。**
> 直接进入 `../UDG-Windows/`，双击 `run.cmd`；一键试跑用 `demo.cmd`。
> 完整说明见 [Windows版说明](../UDG-Windows/README.md)。
> 当前 `bridge.py` 在Windows默认运行 `bin/reduce_and_lift.exe`。
> 下文的WSL构建说明保留作为旧版本技术记录；日常使用无需执行。

把 **完整 LearnAndReduce 规则**（`--preserve_udg --udg_full_sweeps`）和外部求解器接起来：

```
udg_gen.py  →  reduce_and_lift（常驻进程）  →  外部 MPS 写 0/1  →  同进程 lift  →  校验
```

**最重要的边界**：完整恢复栈（权重转移、折叠、条件恢复）只存在于
`reduce_and_lift` 进程内存里。**不支持关进程后离线 lift**；mapping + offset +
included 不足以恢复所有权重变换。bridge 的作用是让这个进程一直活着、把核交出去、
再把外部解喂回来。

## 目录

```
udg-bridge/
├── bridge.py                    # 控制脚本（Windows 端 Python）
├── vendor/learnandreduce-udg/   # 从 handoff 压缩包解出的独立副本（唯一被改的源码）
├── build-wsl/                   # WSL 构建产物（reduce_and_lift、udg_mode_test）
├── scripts/build_wsl.sh         # WSL 构建脚本
├── tools/mps_stub.py            # 演示/测试用外部解生成器（贪心或全 0，非最优证明）
├── tests/test_bridge.py         # 离线单元测试
└── data/                        # 所有中间与最终结果（持久目录）
```

对源码只做了三处最小改动（都在 vendor 副本里）：`reduce_and_lift` 写完核后原子写
`<kernel>.ready.json` 握手文件；解路径改用 `getline`（支持含空格路径、拒绝空路径）；
`--disable_heavy_set` / `--disable_heavy_set3` 开关从注释恢复（**本轮未做消融实验**）。

## 1. 构建（WSL）

本机没有 MinGW/CMake，WSL 里有 g++/cmake/make。WSL 调用需要提高权限的已授权进程。

```bash
cd D:/Desktop/code/ARIS-lab/mwis-reduction/udg-bridge
MSYS_NO_PATHCONV=1 wsl.exe --exec bash /mnt/d/Desktop/code/ARIS-lab/mwis-reduction/udg-bridge/scripts/build_wsl.sh Release 12
```

（`MSYS_NO_PATHCONV=1` 只在 Git Bash 下需要，防止 `/mnt/...` 被改写成 Windows 路径；
cmd/PowerShell 直接跑 `wsl.exe --exec bash /mnt/...`。）

产物：`build-wsl/reduce_and_lift`、`build-wsl/udg_mode_test`。
回归测试：

```bash
MSYS_NO_PATHCONV=1 wsl.exe --exec bash -c 'cd /mnt/d/Desktop/code/ARIS-lab/mwis-reduction/udg-bridge/build-wsl && OMP_NUM_THREADS=2 ./udg_mode_test'
```

## 2. 生成一张 UDG

```bash
python -I ../pipeline/udg_gen.py --mode poisson --n 400 --density 1.0 --rb 2.0 \
  --seed 1 --weights uniform --wmax 10 --out data/instances/demo400
```

会得到 `demo400.metis`、`demo400.coords.tsv`、`demo400.json`。bridge 默认自动找
`<同名>.coords.tsv`（或交付格式的 `.vertices.csv`），并用它独立验证输入确实是 UDG。

## 3. 运行 bridge（窗口必须保持打开）

```bash
python -I bridge.py run \
  --graph data/instances/demo400.metis \
  --out-dir data/runs/demo1 \
  --time-limit 5 --threads 2 --wait-seconds 3600
```

- `--out-dir` 必须是**新建或空目录**。
- bridge 启动 WSL 里的 `reduce_and_lift`，等它写完核并打印
  `<out-dir>/kernel.ready.json`；然后**阻塞等待**外部解。
- **不要关掉这个窗口/进程**：bridge 或子进程一死，恢复栈就丢了，只能重新缩减。
- 缩减完成后常用文件：

| 文件 | 内容 |
|---|---|
| `kernel.kernel_graph` | 核的加权 METIS（顶点顺序 = 外部解的顺序） |
| `kernel.coords.tsv` | 核顶点对应原图坐标（同一套坐标，可直接给硬件/可视化） |
| `kernel.mapping.csv` | 核顶点 → 原图顶点（1-based） |
| `kernel.metadata.json` | offset、顶点/边数、诱导子图核对标记 |
| `kernel.ready.json` | 握手标记（核已完整写出，进程开始等解） |
| `kernel_solution.template.txt` | 期望的 0/1 格式提示 |
| `result.json` / `bridge.log` / `child.log` | 结果、控制日志、引擎输出 |

## 4. 外部 MPS 写 0/1

核顶点顺序与 `kernel.kernel_graph` 一致，**每行一个 0/1**，写到
`<out-dir>/kernel_solution.txt`（或 `--solution-file` 指定的路径）：

```
0
1
0
...
```

建议**原子写**：先写 `kernel_solution.txt.tmp`，再改名覆盖。bridge 会等文件大小/修改时间
稳定（`--stable-ms`，默认 500ms）后才解析；文件在启动前就存在且未改写时会被当成旧解
拒绝（可用 `--allow-stale-solution` 显式放行）。

演示/测试可以用自带的替代求解器（贪心可行解，**不是最优证明**）：

```bash
python -I tools/mps_stub.py --kernel data/runs/demo1/kernel.kernel_graph \
  --out data/runs/demo1/kernel_solution.txt --mode greedy
```

自己的 MPS 只要输出同样格式即可，不需要和 bridge 同语言/同机器（同一台机器的 WSL
或 Windows 都行，只要路径可写）。

## 5. 恢复输出

bridge 收到合法向量后：

1. 先校验长度 = 核顶点数、只含 0/1、在核里两两不相邻；
2. 把路径喂给仍存活的 `reduce_and_lift`；
3. 子进程用**内存中的完整恢复栈** lift，写 `<out-dir>/lifted.sol`（原图顶点顺序的 0/1）；
4. bridge 独立复查：原图独立性、`原图权重 == offset + 核上所选顶点权重`；
5. 写 `result.json`，`status = "ok"`。

**外部 MPS 解只声明为可行解**；`result.json` 固定 `optimality_proven: false`。
只有恰好在核上完成精确求解并证明时，才能另作最优性声明（本工具不代劳）。

## 6. 空核

核为 0 顶点时（交付批次里很常见），子进程会立即 lift，**不需要外部 MPS**，
bridge 直接校验并结束，`kernel_solution.source = "empty_kernel"`。

## 7. 取消、超时与错误

| 情况 | 行为 | 退出码 |
|---|---|---|
| 正常完成（含空核） | 校验通过，写 `result.json` | 0 |
| 参数/预检失败、输入不是 UDG、`--extra-arg` 不在白名单 | 不启动或提前退出 | 2 |
| 外部向量长度错、含非 0/1、或核上相邻 | 默认立刻终止子进程（恢复栈丢失） | 3 |
| 等外部解超时（`--wait-seconds`） | 终止子进程 | 4 |
| 缩减失败/超时 | 终止子进程 | 5 |
| lift 失败、权重恒等式不过、其它异常 | 终止子进程，`result.json` 记录 | 6 |
| 取消（Ctrl+C 或创建 `<out-dir>/CANCEL`） | 终止子进程 | 130 |

取消/超时/错误向量都会**丢掉恢复栈**：本轮不会留下可离线 lift 的记录，只能重新缩减。
想继续等修正后的向量，用 `--on-invalid wait`（超时/取消检查仍在每轮循环开头生效）。

允许透传的额外参数只有白名单：`--disable_heavy_set`、`--disable_heavy_set3`、
`--verbose`、`--print_reduction_info`；其余（`--kernel`、`--output`、`--preserve_udg`、
`--weight_source` 等）会被拒绝，防止绕过 UDG 保证或覆盖输出路径。

## 8. 独立复核

```bash
python -I bridge.py verify --run-dir data/runs/demo1 --rb 2.0
```

重算：UDG 输入、核是否为映射顶点上的诱导子图、metadata/ready/METIS 计数与 offset 一致、
核解独立性、lift 解长度/独立性、权重恒等式。任何文件缺失、非法 token、相邻解都会
`verified=false` 且退出码 6（**失败闭合**，不会把缺失当通过）。

## 9. 已知限制

- 完整恢复栈不可序列化；**不支持关进程后离线 lift**。
- 外部 MPS 解不是最优性证明；大核不保证最优。
- 仅验证了 WSL Linux 二进制；本机没有可用的 Windows 原生工具链。
- 本轮的 heavy_set / heavy_set3 同图消融**未执行**；源码开关已恢复，但没有任何收益结论。
- 理想 UDG 几何已由坐标独立复核；真实硬件还需满足间距、失谐和相互作用强度等条件。

自测记录见 `DELIVERY.md`。
