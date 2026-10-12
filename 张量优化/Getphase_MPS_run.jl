# =============================================================================
#  Getphase_MPS_run.jl —— 跑相图扫描的入口
#  ---------------------------------------------------------------------------
#  用法（都在 D:\Desktop\code\张量优化\ 目录下）：
#
#    julia --project=@v1.12 -t 12 Getphase_MPS_run.jl help     # 打印所有 mode
#    julia --project=@v1.12 -t 12 Getphase_MPS_run.jl          # 全量 380 点（dt=2e-3）
#    julia --project=@v1.12 -t 12 Getphase_MPS_run.jl fine     # 全量，dt=1e-3（更准，约 1.7 倍慢）
#    julia --project=@v1.12 -t 12 Getphase_MPS_run.jl smoke    # 只跑 3 个点冒烟
#    julia --project=@v1.12 -t 12 Getphase_MPS_run.jl agg      # 只做聚合
#    julia --project=@v1.12 Getphase_MPS_run.jl opt            # GRAPE 优化脉冲，R=6 单点
#    julia --project=@v1.12 Getphase_MPS_run.jl opt 1e-3 6.0   #   ↑ dt 与 R 可覆盖
#
#  -t 是线程数。这台机器是 i7-14700KF（20 物理核 / 28 逻辑核）。
#  BLAS 已在模块里锁成单线程，避免和 @threads 抢核。
#  已存在的点默认跳过（skip_existing），中断后重跑会接着做。
#
#  ★ 线程数别开太大，实测（20 个点，dt=1e-2）：
#      4 线程  267.5 s     20 线程  130.5 s     10 进程  129.3 s
#     10 线程  149.1 s     28 线程  133.1 s     20 进程  130.5 s
#    10 → 20 → 28 线程几乎不变，而且换成 20 个独立进程（各自独立 GC）
#    墙钟也一模一样 —— 说明这里撞的是内存/缓存/分配器这个共享资源的天花板
#    （约 0.15 点/秒），不是并行方式的问题。再多的核也吃不下。
#    推荐 -t 12 左右：贴着天花板，机器还留得下余量给别的活干。
#    另外 20 进程实测占 21.5 GB 内存，32 GB 机器上不建议走多进程。
#
#  实测单点开销（单线程，R=5.92 最难的角落）：
#      dt=1e-3 : 299 s，与精确解 max|Δψ| = 8.0e-6
#      dt=2e-3 : 175 s，与精确解 max|Δψ| = 2.0e-5   ← 默认
#  误差随 dt 只按 ~dt^1.3 下降而非 dt³，因为主要来自 Ω(t) 在 t=0.3 的阶跃，
#  不是光滑段的离散化。想更准就改小 dt，但收益递减。
# =============================================================================

const MODES = ("full", "fine", "smoke", "agg", "opt", "help")

function print_help()
    println("""
    用法:  julia --project=@v1.12 -t 12 Getphase_MPS_run.jl <mode> [参数...]

      (不给 mode)        等价于 full
      full               全量 380 点扫描，dt=2e-3（约 4 小时）
      fine               全量，dt=1e-3（更准，约 1.7 倍慢）
      smoke              只跑 3 个点，验证管线通不通
      agg                不计算，只把已有的 CSV 聚合成 total2.csv / total_obs.csv
      opt [dt] [R]       GRAPE 优化脉冲单点，默认 dt=1e-3, R=6.0
      help               显示这段说明

    改 mode 就是改命令行第 1 个参数，不用编辑本文件。
    要加新 mode：在下面 if/elseif 链里加一个分支，并把它加进 MODES。
    """)
end

# ★ 显式列出合法 mode。以前是 `isempty(ARGS) ? "full" : ARGS[1]` + 落到 else，
#   这样打错一个字（比如 full1）会静默启动 4 小时的全量扫描。
#   校验放在 include 之前，所以 help / 打错字都是秒回，不用等 ITensors 加载。
mode = isempty(ARGS) ? "full" : ARGS[1]
if !(mode in MODES)
    println("未知 mode: \"$(mode)\"")
    print_help()
    exit(1)
end
if mode == "help"
    print_help()
    exit(0)
end

include("Getphase_MPS.jl")

if mode == "smoke"
    ts = scan_tasks()[1:3]
    println("冒烟测试：只跑 $(length(ts)) 个点")
    getphase_mps(; tasks = ts, skip_existing = false)
    total_csv_mps()
    total_obs_csv()

elseif mode == "fine"
    getphase_mps(; dt_fine = 1e-3)
    total_csv_mps()
    total_obs_csv()

elseif mode == "agg"
    total_csv_mps()
    total_obs_csv()

elseif mode == "opt"
    # GRAPE 优化脉冲那条路（对应 Getphase.jl 的 Solve_equation_opt），R=6 单点。
    # 输出到 mps_data_path 下的 My_result_deltaabs_mps.csv / _obs.csv，
    # 不碰 D:\Desktop\DATA\GRAPE_opt\ 里的任何东西。
    dt = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1e-3
    R  = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 6.0
    println("GRAPE 优化脉冲路径：R=$R, dt_fine=$dt")
    Solve_equation_opt_mps(R; dt_fine = dt)

else   # "full"
    getphase_mps(; dt_fine = 2e-3)
    total_csv_mps()
    total_obs_csv()
end
