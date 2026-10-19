# =============================================================================
#  Getphase_MPS_run.jl —— 运行入口
#  ---------------------------------------------------------------------------
#  【VS Code 点 ▶ 运行键】改下面「配置区」的 MODE 就行，不需要任何命令行参数。
#
#  【终端】第 1 个参数可以覆盖 MODE，后面的参数按 mode 含义跟着给：
#      julia --project=@v1.12 Getphase_MPS_run.jl smoke
#      julia --project=@v1.12 Getphase_MPS_run.jl opt 5e-4 6.0
#
#  【关于并行】VS Code 点运行键时 Julia 默认只有 1 个线程，-t 传不进去。
#  好在实测这份计算在 ~10 个并发就跑满了（10/20/28 线程、10/20 进程，
#  墙钟都是 ~130 s，见 README 式注释），所以这里默认走「多进程」：
#  自己 addprocs，不依赖 -t，点运行键也能跑满。
#  10 个 worker 实测占约 10.5 GB 内存，32 GB 机器上放心用。
# =============================================================================

using Distributed, Printf          # stdlib，秒级加载；必须写在顶层，
                                   # 放进 if 块里不会导入到 Main

# ============================== 配置区 ======================================
const MODE   = "smoke"   # full | fine | smoke | agg | opt | help
                         #
                         #   smoke  只跑 3 个点，试管线通不通（第一次先跑这个）
                         #   full   全量 380 点，dt=2e-3     （约 4 小时）
                         #   fine   全量 380 点，dt=1e-3     （更准，约 1.7 倍慢）
                         #   agg    不计算，只把已有 CSV 聚合成 total2.csv / total_obs.csv
                         #   opt    用 GRAPE 脉冲演化 R=6 单点
                         #   grape  按 TASK 任务哈密顿量跑 target-free GRAPE
                         #   help   打印用法
const NPROCS = 20        # 多进程 worker 数；0 = 不用多进程（就用当前进程的线程）
                         # 上限由内存定，不是由核数：实测每个 worker 常驻约 1 GB
                         # （主要是 ITensors 那套包的加载成本）。本机 31.8 GB 总量、
                         # 25 GB 可用 → 20 个 worker ≈ 20 GB，留约 5 GB 余量，可以。
                         # 28 个就是 ~28 GB > 可用，会换页，反而更慢。
                         # 注：worker 数是**进程**不是线程。线程共享堆、GC 会互相卡，
                         # 进程各有独立堆，所以"线程加到 20 没收益"不能套到进程上。
const DT_FINE = nothing  # nothing = 按 MODE 的默认；也可以写 1e-3 / 2e-3 硬指定
const OPT_R   = 6.0      # opt 模式的 R
const OPT_DT  = nothing  # opt 模式的 dt；nothing = 用 DEFAULT_DT（与扫描同一个默认值）

# ===== GRAPE 的任务哈密顿量（不再填目标态）=====
# 优化是 target-free 的：J_T = <psi(T)| H_task |psi(T)>，不需要预先知道解。
#   "maxcut" : H = -Σ_{(i,j)∈E} (1 - Z_i Z_j)/2
#   "mwis"   : H = -Σ_i n_i + λ Σ_{(i,j)∈E} n_i n_j   (λ > 1，基态是 MWIS)
#   "custom" : 用 TASK_DIAG 直接给 2^N 个对角元
const TASK        = "maxcut"
const TASK_LAMBDA = 2.0
const TASK_DIAG   = Float64[]     # 仅 "custom" 用；长度必须是 2^N
const GRAPE_ITERS = 20            # GRAPE 迭代次数（target-free 通常 20–50）

# 注：图名（GRAPE 用的也是同一张）定在 Getphase_MPS.jl 顶部的 `const GRAPH`,
# 因为 data_dir()/plots_dir() 的默认值取自它，必须只有一处。
# ===========================================================================

const MODES = ("full", "fine", "smoke", "agg", "opt", "grape", "help")

function print_help()
    println("""
    用法:
      VS Code      改本文件顶部的 MODE / NPROCS，然后点 ▶
      终端         julia --project=@v1.12 Getphase_MPS_run.jl <mode> [参数...]

      mode:
        smoke              只跑 3 个点（第一次先跑这个）
        full               全量 380 点，dt=2e-3（约 4 小时）
        fine               全量，dt=1e-3（更准，约 1.7 倍慢）
        agg                不计算，只聚合已有 CSV
        opt [dt] [R]       用 GRAPE 脉冲演化单点，默认 dt=DEFAULT_DT, R=6.0
        grape [迭代数]     按 TASK 任务哈密顿量跑 target-free GRAPE，导出脉冲
                           TASK = maxcut | mwis | custom（见文件顶部配置区）
        help               显示这段说明

    输出（都在 DATA\\MPSresult\\ 下）:
      扫描数据          <图名>\\data\\{R}_{f}Ω0.csv 与 _obs.csv
      聚合结果          <图名>\\data\\total2.csv, total_obs.csv
      图                <图名>\\plots\\*.png
      grape 脉冲        grape_pulse_full.csv + grape_task.txt
      opt 结果          <图名>\\data\\My_result_grape_full.csv
    """)
end

# ---- 命令行参数优先于配置区（终端里跑时用）----
mode_str = length(ARGS) >= 1 ? ARGS[1] : MODE
nprocs_cfg = NPROCS
dt_fine_cfg = DT_FINE
opt_r_cfg, opt_dt_cfg = OPT_R, OPT_DT

if length(ARGS) >= 1 && ARGS[1] == "opt"
    length(ARGS) >= 2 && (opt_dt_cfg = parse(Float64, ARGS[2]))
    length(ARGS) >= 3 && (opt_r_cfg = parse(Float64, ARGS[3]))
    dt_fine_cfg = opt_dt_cfg
end

if !(mode_str in MODES)
    println("未知 mode: \"$(mode_str)\"")
    print_help()
    exit(1)
end
if mode_str == "help"
    print_help()
    exit(0)
end

# ============================ 加载模块 ======================================
# 只有需要跑扫描的 mode 才开多进程；agg / opt 单点用不着
need_mp = nprocs_cfg > 0 && mode_str in ("full", "fine", "smoke")

const SRC = joinpath(@__DIR__, "Getphase_MPS.jl")

if need_mp
    if nworkers() == 1                 # 已经用 -p 起过就不重复加
        addprocs(nprocs_cfg; exeflags = "--project=" * dirname(Base.active_project()))
    end
    @everywhere include($SRC)          # 本地和所有 worker 都加载
                                       # （$SRC 插值：SRC 只在主进程定义）
    println("多进程模式：$(nworkers()) 个 worker")
else
    include(SRC)
end

# ============================== 分发 ========================================

if mode_str == "agg"
    dt_agg = dt_fine_cfg === nothing ? DEFAULT_DT : Float64(dt_fine_cfg)
    println("聚合 dt=$(dt_agg) 的数据")
    total_csv_mps(dt = dt_agg)
    total_obs_csv(dt = dt_agg)

elseif mode_str == "opt"
    dt_opt = opt_dt_cfg === nothing ? DEFAULT_DT : Float64(opt_dt_cfg)
    println("GRAPE 优化脉冲路径：R=$(opt_r_cfg), dt_fine=$(dt_opt)")
    Solve_equation_opt_mps(opt_r_cfg; dt_fine = dt_opt)

elseif mode_str == "grape"
    iters = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : GRAPE_ITERS
    println("target-free GRAPE：TASK=$(TASK), iters=$(iters), R=$(OPT_R)")
    include(joinpath(@__DIR__, "grape_full_export.jl"))
    # 几何只从 geometry_for 来 —— 与 opt 模式同一个入口
    grape_full_export(geometry_for(OPT_R);
                      opt_step = iters,
                      task = TASK,
                      task_lambda = TASK_LAMBDA,
                      task_diag = TASK_DIAG)

else
    # smoke / full / fine 三条都是"跑一批点"
    issmoke = mode_str == "smoke"
    dt = dt_fine_cfg === nothing ?
         (mode_str == "fine" ? 1e-3 : DEFAULT_DT) : Float64(dt_fine_cfg)
    tasks = issmoke ? scan_tasks()[1:3] : scan_tasks()
    # smoke 是纯管线测试：强制重算、写到临时目录、不聚合 ——
    # 否则"点已存在就跳过"会让它啥也不干（真跑起来只要 0.1 分钟）。
    do_skip = !issmoke                        # 别叫 skip：Base 里已有 skip 函数
    outdir  = issmoke ? mktempdir() : data_dir()   # 非默认 dt 会在文件名加后缀，不会相撞

    println("mode=$(mode_str)  dt_fine=$(dt)  共 $(length(tasks)) 个点")
    issmoke && println("  （smoke 模式：强制重算到临时目录 $(outdir)，不碰真实数据）")

    t_start = time()
    if need_mp
        # 在 worker 上定义包装：返回值故意设成 nothing，
        # 免得把整个 MPS 从 worker 序列化回主进程。
        @everywhere function _solve_one(R, Δf, dt, do_skip, outdir)
            do_skip && isfile(joinpath(outdir, "$(result_stem(R, Δf)).csv")) && return nothing
            Solve_equation_mps(geometry_for(R), Δf;
                               dt_fine = dt, quiet = false, outdir = outdir)
            return nothing
        end
        pmap(t -> _solve_one(t[1], t[2], dt, do_skip, outdir), tasks)
        rmprocs(workers())
    else
        getphase_mps(; tasks = tasks, dt_fine = dt, skip_existing = do_skip)
    end
    println("扫描完成，用时 $(round((time() - t_start) / 60, digits = 1)) 分钟")

    if issmoke
        n = length(filter(f -> endswith(f, "Ω0.csv"), readdir(outdir)))
        println("临时目录里有 $(n) 个全分布 CSV：$outdir")
        println("管线通了。要跑正式的就把顶部 MODE 改成 \"full\"。")
    else
        total_csv_mps(dt = dt)
        total_obs_csv(dt = dt)
    end
end
