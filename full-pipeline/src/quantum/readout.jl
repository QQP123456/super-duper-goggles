# 固定优化后的脉冲，细网格重新传播，再按原核位序输出采样。
using CSV, DataFrames, Interpolations, LinearAlgebra, Random, Serialization
include("model/load.jl")
include("verify_pulse.jl")

function main(args=ARGS)
    BLAS.set_num_threads(parse(Int,get(ENV,"OPENBLAS_NUM_THREADS","1")))
    out = arg_value(args,"--out-dir",nothing)
    out === nothing && error("--out-dir is required")
    n_samples = parse(Int,arg_value(args,"--samples","64"))
    seed = parse(Int,arg_value(args,"--seed","1"))
    dt = parse(Float64,arg_value(args,"--dt-fine","0.0005"))
    geom_path = joinpath(out,"geometry.tsv")
    pulse_path = joinpath(out,"pulse.csv")
    state_path = joinpath(out,"optimized_state.jls")
    g = read_geometry(geom_path)
    meta = read_kv(joinpath(out,"pulse_meta.txt"))
    parse(Int,meta["N"]) == g.N || error("pulse graph size mismatch")
    meta["geometry_sha256"] == sha256_hex(geom_path) || error("pulse geometry mismatch")
    meta["solver"] == "mps-lbfgsb" || error("unrecognized optimizer")
    meta["weights_in_evolution"] == "false" || error("expected global controls")
    0 < dt < parse(Float64,meta["dt_opt"]) || error("verification dt must be smaller than optimizer dt")

    layout, _, _ = build_layout(g)
    ordered, order = spatial_site_order(layout;method=meta["site_order_method"])
    min_distance, _ = all_pair_extremes(ordered)
    min_distance > 0 || error("geometry contains coincident atoms")
    cap=parse(Int,meta["adaptive_maxdim"])
    cutoff=parse(Float64,meta["cutoff"])
    (;phase_backend)=bond_settings(g.N,cap,cutoff)
    String(phase_backend)==meta["phase_backend"] || error("pulse bond policy mismatch")
    verification = verify_fixed_pulse(ordered,g,order,meta,pulse_path,state_path,out;
        dt_requested=dt,initial_dim=cap,cap,cutoff,phase_backend)

    psi = verification.psi
    nrm = norm(psi)
    normalize!(psi)
    Random.seed!(seed)
    samples = Matrix{Int}(undef,n_samples,g.N)
    for row in 1:n_samples
        # MPS 测量索引以 1 为基。转为 0/1 并还原核图顶点顺序。
        samples[row,order] = sample!(psi) .- 1
    end
    table = DataFrame(samples,[Symbol("b$i") for i in 0:(g.N-1)])
    insertcols!(table,1,:sample=>collect(1:n_samples))
    CSV.write(joinpath(out,"samples.csv"),table)
    write_kv(joinpath(out,"mps_meta.txt"),[
        "solver"=>"mps-fixed-pulse-verification-sampling",
        "N"=>g.N,"n_samples"=>n_samples,"seed"=>seed,
        "geometry_sha256"=>sha256_hex(geom_path),"pulse_sha256"=>sha256_hex(pulse_path),
        "dt_fine"=>verification.dt,"maxdim"=>cap,"cutoff"=>cutoff,
        "maxlinkdim"=>maxlinkdim(psi),"norm_before_normalization"=>nrm,
        "site_order"=>join(order.-1,","),"weights_in_evolution"=>"false",
        "mps_expected_task_cost"=>verification.cost,
        "verification_status"=>verification.report["status"],
    ])
    println("Saved $n_samples samples to ", joinpath(out,"samples.csv"))
end

main()
