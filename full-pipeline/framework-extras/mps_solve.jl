# =============================================================================
#  mps_solve.jl — sample the optimized MPS, or independently replay with TDVP
#  ---------------------------------------------------------------------------
#  Reads geometry.tsv and pulse.csv/pulse_meta.txt from --out-dir, verifies the
#  pulse was optimized for this exact geometry. With --reuse-optimized-state it
#  samples the saved real MPS directly; otherwise it independently replays TDVP.
#
#  It does NOT write into the external MPS tree and does not expand 2^N in the
#  production path.  --write-probs is a small-N validation/diagnostic option.
# =============================================================================

using CSV, DataFrames, Interpolations, Printf, LinearAlgebra, Random
using ITensors, ITensorMPS
using Serialization

const HERE = @__DIR__
const MPS_CORE_DIR = get(ENV, "MPS_CORE_DIR", "D:/Desktop/code/张量优化/MPS")
if !@isdefined(SiteLayout)
    include(joinpath(MPS_CORE_DIR, "Getphase_MPS.jl"))
end
include(joinpath(HERE, "adapter_common.jl"))
include(joinpath(HERE, "mps_cached_evolution.jl"))
include(joinpath(HERE, "pulse_verification.jl"))
BLAS.set_num_threads(parse(Int,get(ENV,"OPENBLAS_NUM_THREADS","1")))

function main()
    args = ARGS
    geo_path = arg_value(args, "--geometry", nothing)
    pulse_path = arg_value(args, "--pulse", nothing)
    meta_path = arg_value(args, "--pulse-meta", nothing)
    out_dir = arg_value(args, "--out-dir", nothing)
    (geo_path === nothing || pulse_path === nothing || meta_path === nothing ||
     out_dir === nothing) &&
        error("usage: mps_solve.jl --geometry G --pulse P --pulse-meta M --out-dir D [--samples N] [--seed S] [--maxdim M] [--cutoff C] [--dt-fine dt] [--write-probs]")

    n_samples = parse(Int, arg_value(args, "--samples", "64"))
    seed = parse(Int, arg_value(args, "--seed", "1"))
    maxdim_arg = parse(Int, arg_value(args, "--maxdim", "64"))
    cutoff = parse(Float64, arg_value(args, "--cutoff", "1e-10"))
    dt_fine = parse(Float64, arg_value(args, "--dt-fine", "0.002"))
    write_probs = has_flag(args, "--write-probs")
    state_path = arg_value(args,"--reuse-optimized-state",nothing)
    verify_pulse=has_flag(args,"--verify-fixed-pulse")
    verify_state_path=arg_value(args,"--optimizer-state",joinpath(out_dir,"optimized_state.jls"))
    verify_cap=parse(Int,arg_value(args,"--verify-maxdim",string(4maxdim_arg)))

    g = read_geometry(geo_path)
    meta = read_kv(meta_path)
    haskey(meta, "geometry_sha256") ||
        error("pulse metadata has no geometry_sha256; refusing to reuse an unbound pulse")
    meta["geometry_sha256"] == sha256_hex(geo_path) ||
        error("pulse was optimized for a different geometry (sha256 mismatch)")
    haskey(meta, "weights_in_evolution") && meta["weights_in_evolution"] == "true" &&
        error("this adapter only supports global controls; weights_in_evolution must be false")
    lambda = parse(Float64, meta["lambda"])

    t, re, im, d = read_pulse(pulse_path)
    itp_re = linear_interpolation(t, re, extrapolation_bc = Line())
    itp_im = linear_interpolation(t, im, extrapolation_bc = Line())
    itp_d  = linear_interpolation(t, d,  extrapolation_bc = Line())

    l, mean_orig, scale = build_layout(g)
    l, order = spatial_site_order(l;method=get(meta,"site_order_method","nearest"))
    # Random UDGs can have a small global d_min/d_max without malformed coordinates.
    # Keep physical singularities invalid, but do not apply the old seven-atom shape heuristic.
    all(p->all(isfinite,p),l.positions) || error("geometry contains nonfinite coordinates")
    d_min,d_max=all_pair_extremes(l)
    d_min>0 || error("geometry contains coincident atoms")
    @printf("geometry pair distances: min=%.8g max=%.8g ratio=%.8g\n",d_min,d_max,d_min/d_max)
    mkpath(out_dir)

    N = g.N
    maxdim = N < 30 ? min(maxdim_arg, 2^N) : maxdim_arg
    @printf("MPS: N=%d edges=%d maxdim=%d cutoff=%.1e dt_fine=%.4f t_end=%.2f\n",
            N, length(g.edges), maxdim, cutoff, dt_fine, Float64(τ))
    @printf("geometry: scale=%.6f mean_edge=%.6f -> %.6f, rb=%.6f\n",
            scale, mean_orig, mean_edge(l), g.rb)

    t0 = time()
    verification=nothing
    res = if verify_pulse
        dt_fine<parse(Float64,meta["dt_opt"]) || error("verification dt must be smaller than optimizer dt")
        fullcapacity=get(meta,"solver","")=="mps-lbfgsb-fullcapacity"
        (fullcapacity ? N==12 && verify_cap==64 && cutoff==0. : verify_cap>parse(Int,get(meta,"adaptive_maxdim",meta["maxdim"]))) || error("verification cap must exceed optimizer cap")
        (fullcapacity || cutoff<parse(Float64,meta["cutoff"])) || error("verification cutoff must be tighter than optimizer cutoff")
        verification=verify_fixed_pulse(l,g,order,meta,pulse_path,verify_state_path,out_dir;
            dt_requested=dt_fine,initial_dim=maxdim_arg,cap=verify_cap,cutoff)
        (;ψ=verification.psi)
    elseif state_path !== nothing
        meta["state_sha256"]==sha256_hex(state_path) || error("optimized MPS state hash mismatch")
        saved=deserialize(state_path)
        saved.geometry_sha256==sha256_hex(geo_path) || error("optimized MPS state geometry mismatch")
        saved.pulse_sha256==sha256_hex(pulse_path) || error("optimized MPS state pulse mismatch")
        saved.order==order || error("optimized MPS site order mismatch")
        println("Reusing the actual optimized MPS state for sampling; no second evolution. State dt=$(saved.dt_opt)")
        (;ψ=saved.psi)
    elseif N > 32
        evolve_cached_mps(l;dt_fine,maxdim,cutoff,t_end=Float64(τ),
            pulse_ω=t->itp_re(t),pulse_ω_im=t->itp_im(t),pulse_δ=t->itp_d(t))
    else
        evolve_mps(l, 0.0;
        dt_fine = dt_fine,
        maxdim = maxdim,
        cutoff = cutoff,
        save_full = write_probs,
        t_end = Float64(τ),
        pulse_ω = t -> itp_re(t),
        pulse_ω_im = t -> itp_im(t),
        pulse_δ = t -> itp_d(t),
        quiet = false)
    end
    secs = time() - t0
    ψ = res.ψ
    norm_before_normalization = norm(ψ)
    normalize!(ψ)
    norm_err = abs(norm(ψ) - 1)
    mld = maxlinkdim(ψ)
    task_os=OpSum()
    for i in 1:N
        task_os += -Float64(g.weights[order[i]]),"ProjDn",i
    end
    for (i,j) in l.edges
        task_os += lambda,"ProjDn",i,"ProjDn",j
    end
    expected_task_cost=real(inner(ψ',MPO(task_os,siteinds(ψ)),ψ))
    @printf("MPS done in %.1f s; |norm-1|=%.3e maxlinkdim=%d\n", secs, norm_err, mld)

    Random.seed!(seed)
    samples = Vector{Vector{Int}}()
    for s in 1:n_samples
        x = sample!(ψ)          # site indices: 1=|g>=0, 2=|r>=1
        length(x) == N || error("sample! returned $(length(x)) sites, expected $(N)")
        mps_bits = [v == 2 ? 1 : (v == 1 ? 0 : error("bad site index $(v)")) for v in x]
        bits = zeros(Int,N)
        bits[order] = mps_bits
        push!(samples, bits)
    end
    costs = [sample_cost(bits, g.weights, g.edges, lambda) for bits in samples]

    cols = Dict{String,Vector{Any}}("sample" => Any[i for i in 1:n_samples])
    for i in 1:N
        cols["b$(i - 1)"] = Any[s[i] for s in samples]
    end
    CSV.write(joinpath(out_dir, "samples.csv"), DataFrame(cols))

    probs_meta = ""
    if write_probs
        vec_ordered = mps_to_vector(ψ, siteinds(ψ))
        vec = similar(vec_ordered)
        for k in eachindex(vec_ordered)
            ordered_bits = task_bitstring(k,N)
            original_bits = fill('0',N)
            original_bits[order] = collect(ordered_bits)
            original_k = parse(Int,String(original_bits);base=2)+1
            vec[original_k] = vec_ordered[k]
        end
        probs = abs2.(vec)
        cd = cost_diag_weighted(N, g.weights, g.edges, lambda)
        E = sum(probs .* cd)
        best = argmax(probs)
        CSV.write(joinpath(out_dir, "final_probs.csv"),
                  DataFrame(index = collect(1:2^N),
                            bitstring = [task_bitstring(k, N) for k in 1:2^N],
                            prob = probs,
                            cost = cd))
        write_kv(joinpath(out_dir, "mps_probs_meta.txt"), [
            "mps_expected_task_cost" => E,
            "mps_best_bitstring" => task_bitstring(best, N),
            "mps_best_probability" => probs[best],
            "mps_cost_min" => minimum(cd),
        ])
        probs_meta = "dense_probs_written=true"
        @printf("full-prob check: E=%.6f (min %.6f), best=%s p=%.6f\n",
                E, minimum(cd), task_bitstring(best, N), probs[best])
    end

    pairs = [
        "solver" => (state_path===nothing ? "mps-tdvp" : "mps-grape-state-sampling"),
        "state_reused" => (state_path!==nothing),
        "geometry_sha256" => sha256_hex(geo_path),
        "pulse_sha256" => sha256_hex(pulse_path),
        "N" => N,
        "edges" => length(g.edges),
        "rb" => g.rb,
        "r_target" => g.r_target,
        "scale" => scale,
        "mean_edge_before" => mean_orig,
        "mean_edge_after" => mean_edge(l),
        "minimum_pair_distance" => d_min,
        "maximum_pair_distance" => d_max,
        "lambda" => lambda,
        "t_end" => Float64(τ),
        "dt_fine" => (state_path===nothing ? dt_fine : parse(Float64,meta["dt_opt"])),
        "requested_replay_dt" => dt_fine,
        "maxdim" => maxdim,
        "cutoff" => cutoff,
        "n_samples" => n_samples,
        "seed" => seed,
        "elapsed_seconds" => secs,
        "norm_error" => norm_err,
        "norm_before_normalization" => norm_before_normalization,
        "min_step_retained_norm" => (verify_pulse ? verification.report["min_retained_norm"] : state_path!==nothing ? "see_optimizer_log" : N>32 ? res.min_retained_norm : norm_before_normalization),
        "propagator" => (state_path!==nothing ? "optimized-strang-MPS-state" : N>32 ? "cached-mpo-tdvp" : "external-core-tdvp"),
        "site_order" => join(order.-1,","),
        "maxlinkdim" => mld,
        "weights_in_evolution" => "false",
        "control_channels" => "global_omega_re,global_omega_im,global_delta",
        "sample_mean_cost" => sum(costs) / max(1, length(costs)),
        "mps_expected_task_cost" => expected_task_cost,
        "sample_min_cost" => isempty(costs) ? NaN : minimum(costs),
    ]
    if verify_pulse
        # Sampling uses the independently propagated higher-precision state.
        for (key,value) in ["solver"=>"mps-fixed-pulse-verification-sampling",
                "state_reused"=>false,"dt_fine"=>verification.dt,
                "maxdim"=>verify_cap,"propagator"=>"adaptive-strang-fixed-pulse",
                "verification_status"=>verification.report["status"],
                "min_step_retained_norm"=>verification.report["min_retained_norm"]]
            filter!(pair->pair.first!=key,pairs);push!(pairs,key=>value)
        end
    end
    write_probs && push!(pairs, "dense_probs_written" => "true")
    write_kv(joinpath(out_dir, "mps_meta.txt"), pairs)

    @printf("wrote %s (%d samples)\n", joinpath(out_dir, "samples.csv"), n_samples)
end

main()
