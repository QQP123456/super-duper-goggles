# Extract exact full 2^N MPS probability distributions & site densities from a full-pipeline run.
# Does NOT modify any files in --run-dir; writes read-only evaluation CSV/JSON to --out-dir.
using CSV, DataFrames, ITensors, ITensorMPS, LinearAlgebra, Serialization

function to_json(x)
    if x isa Dict
        items = ["\"$(k)\": $(to_json(v))" for (k, v) in sort(collect(x), by=first)]
        return "{\n  " * join(items, ",\n  ") * "\n}"
    elseif x isa AbstractVector
        return "[" * join([to_json(v) for v in x], ", ") * "]"
    elseif x isa AbstractString
        return "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
    elseif x isa Bool
        return x ? "true" : "false"
    else
        return string(x)
    end
end

function parse_arg(args, key, default=nothing)
    for i in 1:length(args)-1
        if args[i] == key
            return args[i+1]
        end
    end
    return default
end

function read_geometry_tsv(path)
    verts = Tuple{Int,Int,Float64,Float64}[]
    edges = Tuple{Int,Int}[]
    scale = 1.0
    for ln in eachline(path)
        s = strip(ln)
        isempty(s) && continue
        t = split(s)
        if t[1] == "SCALE"
            scale = parse(Float64, t[2])
        elseif t[1] == "V"
            push!(verts, (parse(Int, t[2]), parse(Int, t[3]), parse(Float64, t[4]), parse(Float64, t[5])))
        elseif t[1] == "E"
            push!(edges, (parse(Int, t[2]), parse(Int, t[3])))
        end
    end
    sort!(verts, by=first)
    return verts, edges, scale
end

function exact_distribution(psi_in, order, weights, edges, lambda)
    psi = copy(psi_in)
    nrm = norm(psi)
    normalize!(psi)
    N = length(psi)
    N <= 16 || error("Exact 2^N contraction only intended for N <= 16 (got N=$N)")
    sites = siteinds(psi)
    # Contract MPS to full tensor in MPS site order (1..N)
    T = psi[1]
    for k in 2:N
        T = T * psi[k]
    end
    arr = Array(T, sites...)  # dims = (2, 2, ..., 2); index 1 -> 0 (Up), index 2 -> 1 (Dn)
    @assert length(arr) == (1 << N)

    # Verify site densities via ITensor expect
    exp_occ_mps = real.(expect(psi, "ProjDn"))
    exp_occ_orig = zeros(Float64, N)
    for s in 1:N
        exp_occ_orig[order[s]] = exp_occ_mps[s]
    end

    # Enumerate all 2^N states indexed in original kernel vertex order (bit 0 = MSB)
    probs = zeros(Float64, 1 << N)
    bitstrings = Vector{String}(undef, 1 << N)
    ws = Vector{Int}(undef, 1 << N)
    conflicts = Vector{Int}(undef, 1 << N)
    costs = Vector{Float64}(undef, 1 << N)

    idx_mps = Vector{Int}(undef, N)
    bits_orig = Vector{Int}(undef, N)
    for mask in 0:(1 << N - 1)
        for v in 0:(N-1)
            bits_orig[v + 1] = (mask >> (N - 1 - v)) & 1
        end
        for s in 1:N
            idx_mps[s] = bits_orig[order[s]] + 1
        end
        amp = arr[idx_mps...]
        p = abs2(amp)
        w = 0
        for v in 1:N
            w += weights[v] * bits_orig[v]
        end
        conf = 0
        for (u, v) in edges
            if bits_orig[u + 1] == 1 && bits_orig[v + 1] == 1
                conf += 1
            end
        end
        k_idx = mask + 1
        probs[k_idx] = p
        bitstrings[k_idx] = string(mask; base=2, pad=N)
        ws[k_idx] = w
        conflicts[k_idx] = conf
        costs[k_idx] = -Float64(w) + lambda * Float64(conf)
    end

    @assert isapprox(sum(probs), 1.0; atol=1e-10) "Norm sum mismatch: $(sum(probs))"

    # Cross-check marginal densities against ITensor expect(psi, "ProjDn")
    dens_from_probs = zeros(Float64, N)
    for mask in 0:(1 << N - 1)
        p = probs[mask + 1]
        for v in 0:(N-1)
            if ((mask >> (N - 1 - v)) & 1) == 1
                dens_from_probs[v + 1] += p
            end
        end
    end
    max_dens_err = maximum(abs.(dens_from_probs .- exp_occ_orig))
    @assert max_dens_err < 1e-10 "Bit-order density cross-check failed: max_err=$max_dens_err"

    # Classical exact optimum over all legal states
    legal_idx = findall(==(0), conflicts)
    opt_w = maximum(ws[legal_idx])
    opt_idx = [i for i in legal_idx if ws[i] == opt_w]
    opt_bits = bitstrings[opt_idx]

    exp_cost = dot(probs, costs)
    feas_mass = sum(probs[legal_idx])
    popt = sum(probs[opt_idx])

    df = DataFrame(
        bitstring = bitstrings,
        weight = ws,
        conflicts = conflicts,
        independent = [c == 0 ? "true" : "false" for c in conflicts],
        cost = costs,
        probability = probs,
    )
    sort!(df, [:probability, :bitstring], rev=[true, false])

    return (;
        df,
        probs,
        densities = dens_from_probs,
        exp_cost,
        feas_mass,
        popt,
        opt_w,
        opt_bits,
        norm_before = nrm,
        max_dens_crosscheck_err = max_dens_err,
    )
end

function main()
    run_dir = parse_arg(ARGS, "--run-dir")
    out_dir = parse_arg(ARGS, "--out-dir")
    (run_dir === nothing || out_dir === nothing) && error("Usage: --run-dir DIR --out-dir DIR")
    mkpath(out_dir)

    verts, edges, scale = read_geometry_tsv(joinpath(run_dir, "geometry.tsv"))
    N = length(verts)
    weights = [v[2] for v in verts]
    lambda = Float64(maximum(weights) + 1)

    cand1 = deserialize(joinpath(run_dir, "candidate_001.jls"))
    best = deserialize(joinpath(run_dir, "best_candidate.jls"))
    verif = deserialize(joinpath(run_dir, "verification_state.jls"))

    # Export initial pulse (301 nodes) matching pulse.csv format
    times = collect(range(0.0, 3.0; length=size(cand1.physical301, 1)))
    CSV.write(joinpath(out_dir, "initial_pulse.csv"), DataFrame(
        t = times,
        omega_re = cand1.physical301[:, 1],
        omega_im = cand1.physical301[:, 2],
        delta = cand1.physical301[:, 3],
    ))

    r_init = exact_distribution(cand1.psi, cand1.order, weights, edges, lambda)
    r_opt  = exact_distribution(best.psi,  best.order,  weights, edges, lambda)
    r_fine = exact_distribution(verif.psi, verif.order, weights, edges, lambda)

    # Cross-check expected costs against saved optimizer costs
    @assert isapprox(r_init.exp_cost, cand1.cost; atol=1e-7) "init cost mismatch: $(r_init.exp_cost) vs $(cand1.cost)"
    @assert isapprox(r_opt.exp_cost,  best.cost;  atol=1e-7) "opt cost mismatch: $(r_opt.exp_cost) vs $(best.cost)"

    # Max single-state probability difference between opt grid and fine grid
    max_delta_p = maximum(abs.(r_fine.probs .- r_opt.probs))
    tv_opt_fine = 0.5 * sum(abs.(r_fine.probs .- r_opt.probs))

    CSV.write(joinpath(out_dir, "exact_dist_init.csv"), r_init.df)
    CSV.write(joinpath(out_dir, "exact_dist_opt.csv"),  r_opt.df)
    CSV.write(joinpath(out_dir, "exact_dist_fine.csv"), r_fine.df)

    # Density table in original kernel vertex order
    dens_df = DataFrame(
        kernel_vertex = [v[1] for v in verts],
        weight = weights,
        x_um = [v[3] * scale for v in verts],
        y_um = [v[4] * scale for v in verts],
        density_init = r_init.densities,
        density_opt  = r_opt.densities,
        density_fine = r_fine.densities,
    )
    CSV.write(joinpath(out_dir, "rydberg_density.csv"), dens_df)

    summary = Dict(
        "N" => N,
        "edges" => length(edges),
        "lambda" => lambda,
        "scale" => scale,
        "classical_exact_kernel_weight" => r_fine.opt_w,
        "classical_exact_kernel_states" => r_fine.opt_bits,
        "max_delta_p_fine_vs_opt" => max_delta_p,
        "tv_fine_vs_opt" => tv_opt_fine,
        "initial_mps" => Dict(
            "cost" => r_init.exp_cost,
            "popt" => r_init.popt,
            "feasible_mass" => r_init.feas_mass,
            "densities" => r_init.densities,
        ),
        "best_mps_opt" => Dict(
            "cost" => r_opt.exp_cost,
            "popt" => r_opt.popt,
            "feasible_mass" => r_opt.feas_mass,
            "densities" => r_opt.densities,
        ),
        "best_mps_fine" => Dict(
            "cost" => r_fine.exp_cost,
            "popt" => r_fine.popt,
            "feasible_mass" => r_fine.feas_mass,
            "densities" => r_fine.densities,
        ),
    )
    open(joinpath(out_dir, "exact_eval_summary.json"), "w") do io
        write(io, to_json(summary) * "\n")
    end
    println("EXACT_EXTRACT_OK N=$N opt_w=$(r_fine.opt_w) Popt_fine=$(round(100*r_fine.popt; digits=4))% feas_fine=$(round(100*r_fine.feas_mass; digits=2))% max_dp=$max_delta_p")
end

main()
