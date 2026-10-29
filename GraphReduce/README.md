# Windows 直接运行版

先看 [HTML 使用说明](使用说明.html)（用浏览器打开）；项目原理、规则、文件格式和限制见 [完整项目描述](PROJECT.md)。

双击 **run.cmd**，按菜单操作。想先看一遍完整流程，双击 **demo.cmd**。

不需要 Linux、WSL、编译器或手动启动 LearnAndReduce。
需要本机已有的 Python（使用标准库，无需 pip 安装）。
完整规则引擎已编译在 `bin/reduce_and_lift.exe` 中，运行时由工具自动调用。

## 你实际怎么用

1. 生成图：菜单选2，得到 `.metis`、坐标和参数文件。
2. 缩减图：菜单选3，填入 `.metis` 路径，保留这个窗口。
3. 将输出目录的 `kernel.kernel_graph` 和 `kernel.coords.tsv` 交给你的 MPS。
4. MPS 按核顶点顺序，每行一个0或1，写入同目录的 `kernel_solution.txt`。
5. 工具自动恢复，原图的0/1解在 `lifted.sol`；校验结果在 `result.json`。

MPS 必须使用 **kernel.kernel_graph 中的新权重**，不能用原图权重或坐标表中的原始权重。
建议先写临时文件，再改名为 `kernel_solution.txt`，避免读到未写完的解。
如果核已经为空，程序直接恢复，不需要 MPS。

## 命令行用法（PowerShell或cmd，每条一行）

先进入本目录。

```text
python udg.py generate --mode poisson --n 400 --density 1 --rb 2 --seed 1 --weights uniform --wmax 10 --out data/mygraph
python udg.py reduce --graph data/mygraph.metis --out-dir runs/myrun --wait-seconds 86400
```

第二条会等待。你的MPS完成后，在另一个窗口写入或复制 `runs/myrun/kernel_solution.txt`。
MPS给近似可行解也能恢复；工具不会把它标为最优解。

完成后可单独复核：

```text
python udg.py verify --run-dir runs/myrun --rb 2
```

输出目录必须新建或为空；重复运行请换一个目录名。
取消可按 Ctrl+C，或在运行目录创建名为 `CANCEL` 的空文件。

## 为什么还要保留窗口

这与 Linux 无关。完整缩减规则需要一串恢复记录，目前保存在运行中的 Windows 引擎内。
MPS在另一个程序中运行完全没问题，但关闭这个控制窗口会丢失恢复记录。
因此支持“外部MPS求解”，暂不支持“关掉所有程序，过几天再恢复”。

## 文件说明

- `udg.py`：统一入口和菜单。
- `udg_gen.py`：随机、方格或抖动图生成器。
- `bridge.py`：缩减、等待MPS解、恢复及独立校验。
- `bin/reduce_and_lift.exe`：原生Windows完整规则引擎。
- `mps_stub.py`：一键演示用的贪心求解器，不能冒充实际MPS结果。
- `manifest.json`：交付文件哈希。

坐标和诱导边验证针对理想UDG；真实原子硬件仍需检查最小间距、失谐范围等约束。
