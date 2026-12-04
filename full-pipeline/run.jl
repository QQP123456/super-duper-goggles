# 在 VS Code 打开本文件。设置下面的参数，然后点击右上角的运行按钮。

GRAPH = ""                      # 必填：METIS 图路径，例如 raw"D:\我的数据\graph.metis"
COORDS = ""                     # 留空：查找同名坐标文件，再尝试搜索可验证坐标
RB = 0.0                        # 0：读取同名 JSON 或从坐标推断
OUTPUT_ROOT = raw"D:\Desktop\DATA\GRAPE\full-pipeline-runs"
PREPARE_ONLY = false            # true：只归档并验证输入坐标

GRAPE_ITERS = 20                # L-BFGS-B 允许接受的迭代数上限
OPTIMIZATION_DT = 0.001         # 优化演化的时间步长，单位 μs
VERIFICATION_DT = 0.0005        # 固定脉冲独立复算的步长，单位 μs
SAMPLES = 64                    # 从复算得到的 MPS 采样的次数
SEED = 1                        # 采样随机种子
MAX_BOND_DIM = 64               # MPS 键维预算，按实际核大小决定是否需要截断
TRUNCATION_CUTOFF = 1e-8        # 只在键维预算不足以容纳满容量时使用

# 本机环境和计算预算。Julia 子进程沿用正在运行本文件的解释器。
PYTHON = "python"
JULIA_PROJECT = "@v1.12"
JULIA_THREADS = 6
GRAPE_TIMEOUT_SECONDS = 21600
VERIFICATION_TIMEOUT_SECONDS = 1800

# 以下由入口组装参数。计算模块位于 src/。
using Dates: now, format, DateFormat
using UUIDs: uuid4

function launch_workflow()
    isempty(strip(GRAPH)) && error("请先在 run.jl 顶部填写 GRAPH 图文件路径，再点击运行。")
    graph = abspath(@__DIR__, GRAPH)
    isfile(graph) || error("找不到图文件：$graph")
    output_id = "run_" * format(now(), DateFormat("yyyymmdd-HHMMSS")) * "_" * string(uuid4())[1:8]
    output = joinpath(abspath(@__DIR__, OUTPUT_ROOT), output_id)
    driver = joinpath(@__DIR__, "src", "workflow.py")
    julia = first(Base.julia_cmd().exec)
    arguments = [
        "--graph", graph, "--out-dir", output, "--rb", string(RB),
        "--grape-iters", string(GRAPE_ITERS), "--grape-dt", string(OPTIMIZATION_DT),
        "--verify-dt", string(VERIFICATION_DT), "--samples", string(SAMPLES),
        "--max-bond-dim", string(MAX_BOND_DIM), "--truncation-cutoff", string(TRUNCATION_CUTOFF),
        "--seed", string(SEED), "--julia", julia, "--julia-project", JULIA_PROJECT,
        "--julia-threads", string(JULIA_THREADS), "--grape-timeout", string(GRAPE_TIMEOUT_SECONDS),
        "--mps-timeout", string(VERIFICATION_TIMEOUT_SECONDS),
    ]
    isempty(COORDS) || append!(arguments, ["--coords", abspath(@__DIR__, COORDS)])
    PREPARE_ONLY && push!(arguments, "--prepare-only")
    println("本次输出目录：", output)
    cmd = addenv(`$PYTHON -B $driver $arguments`, "PYTHONIOENCODING" => "utf-8",
                 "PYTHONDONTWRITEBYTECODE" => "1")
    process = run(ignorestatus(cmd))
    success(process) || error("流程未完成（退出码 $(process.exitcode)）。请查看 $output 中的日志。")
end

launch_workflow()
