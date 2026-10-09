# =============================================================================
#  Getphase_MPS_run.jl —— 跑相图扫描的入口
#  ---------------------------------------------------------------------------
#  用法（都在 D:\Desktop\code\张量优化\ 目录下）：
#
#    julia --project=@v1.12 -t 14 Getphase_MPS_run.jl          # 全量 380 点（dt=2e-3）
#    julia --project=@v1.12 -t 14 Getphase_MPS_run.jl fine     # 全量，dt=1e-3（更准，约 1.7 倍慢）
#    julia --project=@v1.12 -t 14 Getphase_MPS_run.jl smoke    # 只跑 3 个点冒烟
#    julia --project=@v1.12 -t 14 Getphase_MPS_run.jl agg      # 只做聚合
#
#  -t 是线程数。这台机器是 i7-14700KF（20 物理核 / 28 逻辑核），
#  开满 28 线程会因超订 + 内存带宽争抢反而更慢，实测 14 左右最划算。
#  BLAS 已在模块里锁成单线程，避免和 @threads 抢核。
#  已存在的点默认跳过（skip_existing），中断后重跑会接着做。
#
#  实测单点开销（单线程，R=5.92 最难的角落）：
#      dt=1e-3 : 299 s，与精确解 max|Δψ| = 8.0e-6
#      dt=2e-3 : 175 s，与精确解 max|Δψ| = 2.0e-5   ← 默认
#  误差随 dt 只按 ~dt^1.3 下降而非 dt³，因为主要来自 Ω(t) 在 t=0.3 的阶跃，
#  不是光滑段的离散化。想更准就改小 dt，但收益递减。
# =============================================================================

include("Getphase_MPS.jl")

mode = isempty(ARGS) ? "full" : ARGS[1]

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

else
    getphase_mps(; dt_fine = 2e-3)
    total_csv_mps()
    total_obs_csv()
end
