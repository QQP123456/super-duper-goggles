using LinearAlgebra, ITensors, ITensorMPS, CSV, TOML, SHA, InteractiveUtils

include(joinpath(@__DIR__, "..", "smooth_mps_backend_v4_20261116.jl"))
const Smooth = SmoothMPSBackendV4

# Keep the project forward driver and center moves. Replace only finite-cap
# splits in this process-local module. No existing methods are overwritten.
module Hard
const Smooth = Main.Smooth
const GridBackend = Smooth.GridBackend

core = Smooth.replace_once(Smooth.core, "module SmoothADV4", "module HardAD")
core = Smooth.replace_once(core, """    if maxdim!=typemax(Int)
        return getfield(parentmodule(@__MODULE__),:SmoothSpectralV4).split_smooth!(t,a,matrix,F,li,ri,side,maxdim,cutoff)
    end
""", "")
core = Smooth.replace_once(core, "    A=t.values[a];li=collect(left);ri=collect(setdiff(inds(A),li))", """    A=t.values[a];li=collect(left);ri=collect(setdiff(inds(A),li))
    if maxdim!=typemax(Int)
        return getfield(parentmodule(@__MODULE__),:split_itensor!)(t,a,li,ri,side,maxdim,cutoff)
    end""")
include_string(@__MODULE__, core, Smooth.core_path)

fused = Smooth.replace_once(Smooth.fused, "module SmoothFusedV4", "module HardFused")
fused = Smooth.replace_once(fused, ":SmoothADV4", ":HardAD")
include_string(@__MODULE__, fused, Smooth.fused_path)

using ITensors, LinearAlgebra

function split_itensor!(t, a, li, ri, side, cap, cutoff)
    @assert !t.recording
    A = t.values[a]
    factors = ITensors.svd(A, li...; maxdim=cap, cutoff)
    U, S, V, spec, u, _ = factors
    r = dim(u)
    p = min(prod(dim, li; init=1), prod(dim, ri; init=1))
    loss = truncerror(spec)
    L, R = side === :right ? (U*S, V) : (U, S*V)
    if t.compression_trace !== nothing
        measured = (norm(A - L*R) / norm(A))^2
        @assert isapprox(measured, loss; atol=1e-15, rtol=1e-8)
        push!(t.compression_trace, (; key=t.context, rank=r, capacity=p, ceiling=cap,
            discarded=loss, reconstructed_loss=measured))
    end
    t.svds += 1
    t.discarded = max(t.discarded, loss)
    t.discarded_sum += loss
    HardAD.leaf!(t, L), HardAD.leaf!(t, R)
end
end

# An independent dense circuit. Site 1 is the least significant bit, matching
# Julia's column-major flattening of array(psi, site1, site2, ...).
function dense_forward(model, controls, diagonal, n)
    dt = model.dt
    half = cis.(-dt/2 .* diagonal)
    full = cis.(-dt .* diagonal)
    state = zeros(ComplexF64, length(diagonal))
    state[1] = 1
    state .*= half
    for k in 1:(size(controls, 1)-1)
        x, y, d = (controls[k,:] + controls[k+1,:])/2
        U = exp(-im*dt*ComplexF64[0 (x+im*y)/2; (x-im*y)/2 d])
        for site in 1:n
            stride = 1 << (site-1)
            for base in 1:(2stride):length(state), j in base:(base+stride-1)
                a, b = state[j], state[j+stride]
                state[j] = U[1,1]*a + U[1,2]*b
                state[j+stride] = U[2,1]*a + U[2,2]*b
            end
        end
        state .*= k == size(controls, 1)-1 ? half : full
        state ./= norm(state)
    end
    state
end

function statevector(result, sites)
    vec(array(prod(collect(result.state)), sites...))
end

function forward(method, model, controls; trace=nothing)
    if method === :hard
        return Hard.HardAD.evaluate(model, controls; gradient=false, block=1,
            canonical_qr=true, compression_trace=trace)
    end
    Smooth.evaluate(model, controls; gradient=false, block=1, compression_trace=trace)
end

function main(out)
    BLAS.set_num_threads(1)
    mkpath(out)
    positions = [[Float64(x), Float64(y)] for y in 0:1 for x in 0:3]
    weights = [2, 1, 3, 2, 1, 3, 2, 1]
    n = length(weights)
    pairs = [(i, j) for i in 1:n for j in i+1:n]
    distances = [norm(positions[i] - positions[j]) for (i,j) in pairs]
    edges = pairs[distances .<= 1.0]
    lambda, c6, dt, steps, cap, cutoff = 5.0, 5.0, 0.08, 36, 2, 1.0e-6
    controls = Matrix{Float64}(undef, steps+1, 3)
    for k in 0:steps
        u = k/steps
        controls[k+1,:] = [4.5*sinpi(u), 1.3*sinpi(2u), 3.5-7u]
    end
    m = Smooth.build_model(positions, weights, edges, lambda;
        dt, c6, maxdim=cap, cap, cutoff)
    hard = Hard.HardFused.Model(m.model, m.full_stars)
    unlimited = Smooth.SmoothFusedV4.Model(
        Smooth.GridBackend.MPSGrapeModel(m.sites, m.initial, m.cost, m.controls,
            m.half_stars, m.inverse_half_stars, m.dt, typemax(Int), 0., false, nothing),
        m.full_stars)
    sites = m.sites
    bits = [isodd(mask >> (i-1)) for mask in 0:(2^n-1), i in 1:n]
    diagonal = [sum(c6/d^6 * row[i]*row[j] for ((i,j),d) in zip(pairs, distances))
        for row in eachrow(bits)]
    conflicts = [sum(row[i]*row[j] for (i,j) in edges) for row in eachrow(bits)]
    values = bits*weights
    legal = conflicts .== 0
    best = maximum(values[legal])
    optimal = legal .& (values .== best)
    cost = -values + lambda*conflicts
    @assert all(optimal .== (cost .== minimum(cost)))

    identity = Smooth.source_identity()
    probe = m.initial[1]
    library_method = @which ITensors.svd(probe, sites[1])
    smooth_method = only(methods(Smooth.SmoothSpectralV4.split_smooth!))
    sourcefile = Base.find_source_file(String(library_method.file))
    metadata = Dict(
        "dt"=>dt, "steps"=>steps, "maxdim"=>cap, "cap"=>cap, "cutoff"=>cutoff,
        "c6"=>c6, "lambda"=>lambda, "unit_disk_radius"=>1.0,
        "site_order"=>collect(1:n), "mw_is_weight"=>best,
        "optimal_masks"=>findall(optimal) .- 1, "legal_masks"=>count(legal),
        "julia_version"=>string(VERSION), "itensors_version"=>string(pkgversion(ITensors)),
        "itensormps_version"=>string(pkgversion(ITensorMPS)),
        "julia_threads"=>Threads.nthreads(), "blas_threads"=>BLAS.get_num_threads(),
        "project"=>Base.active_project(),
        "itensors_svd"=>string(library_method.file, ":", library_method.line),
        "itensors_svd_file_sha"=>bytes2hex(sha256(read(sourcefile))),
        "smooth_split"=>string(smooth_method.file, ":", smooth_method.line),
        "source_sha"=>identity.source_sha, "generated_smooth_core_sha"=>identity.generated_core_sha,
        "generated_smooth_fused_sha"=>identity.generated_fused_sha,
        "generated_hard_core_sha"=>bytes2hex(sha256(Hard.core)),
        "generated_hard_fused_sha"=>bytes2hex(sha256(Hard.fused)))
    open(io->TOML.print(io, metadata; sorted=true), joinpath(out, "metadata.toml"), "w")
    CSV.write(joinpath(out, "geometry.csv"),
        [(; site=i, x=p[1], y=p[2], weight=weights[i]) for (i,p) in enumerate(positions)])
    CSV.write(joinpath(out, "pairs.csv"), [(; i, j, distance=d, edge=d<=1.0, interaction=c6/d^6)
        for ((i,j),d) in zip(pairs, distances)])
    CSV.write(joinpath(out, "pulse.csv"), [(; time=k*dt, x=controls[k+1,1],
        y=controls[k+1,2], detuning=controls[k+1,3]) for k in 0:steps])

    function timed(run)
        run() # Compile and warm the same full grid, then measure three runs.
        result = nothing
        samples = Float64[]
        for _ in 1:3
            GC.gc()
            elapsed = @elapsed result = run()
            push!(samples, elapsed)
        end
        (; result, samples)
    end

    dense = timed(() -> dense_forward(m, controls, diagonal, n))
    ref = dense.result
    p_ref = abs2.(ref)
    summary = NamedTuple[]
    timing = NamedTuple[]
    all_traces = NamedTuple[]
    stats = NamedTuple[]
    state_rows = NamedTuple[]
    expected_splits = (steps+1)*sum(1:n-1)
    for (method, model) in ((:dense, m), (:untruncated, unlimited), (:hard, hard), (:smooth, m))
        println("running ", method)
        flush(stdout)
        split_trace = NamedTuple[]
        run = method === :dense ? dense : timed(() -> forward(method, model, controls))
        v = method === :dense ? ref : statevector(run.result, sites)
        if method !== :dense
            append!(stats, [(;method, row...) for row in run.result.stats])
            traced = forward(method, model, controls; trace=split_trace)
            @assert norm(statevector(traced, sites) - v) < 1e-10
            @assert length(split_trace) == (method === :untruncated ? 0 : expected_splits)
            @assert all(row.ceiling == cap && row.rank <= cap for row in split_trace)
        end
        for row in split_trace
            step, phase, star, attempt, site = row.key
            push!(all_traces, (;method, step, phase, star, attempt, site,
                row.rank, row.capacity, row.ceiling, local_relative_error=row.discarded,
                reconstructed_loss=get(row, :reconstructed_loss, missing),
                retained_input_sv=get(row, :retained, missing),
                next_input_sv=get(row, :next, missing), max_input_sv=get(row, :scale, missing)))
        end
        norm_v = norm(v)
        @assert abs(norm_v-1) < 1e-10
        p = abs2.(v ./ norm_v)
        expected_cost = dot(p, cost)
        method === :dense || @assert isapprox(expected_cost, run.result.value; atol=1e-10)
        if method === :untruncated
            @assert norm(v - ref) < 1e-10
        elseif method in (:hard, :smooth)
            @assert any(row.rank == cap < row.capacity && row.discarded > cutoff for row in split_trace)
            @assert norm(v - ref) > 1e-6
        end
        for (trial, seconds) in enumerate(run.samples)
            push!(timing, (;method, trial, seconds))
        end
        for i in eachindex(v)
            push!(state_rows, (;method, mask=i-1, real=real(v[i]), imag=imag(v[i]),
                probability=p[i], legal=legal[i], optimal=optimal[i], weight=values[i], cost=cost[i]))
        end
        push!(summary, (;method, norm=norm_v, vector_l2=norm(v-ref),
            fidelity=abs2(dot(ref, v))/(norm(ref)^2*norm_v^2),
            max_p_error=maximum(abs.(p-p_ref)), total_variation=sum(abs, p-p_ref)/2,
            popt=sum(p[optimal]), legal_rate=sum(p[legal]), cost=expected_cost,
            cost_bias=expected_cost-dot(p_ref,cost),
            peak_step_link=method === :dense ? missing : maximum(row.maxlinkdim for row in run.result.stats),
            finite_splits=length(split_trace),
            rank_reduced=count(row->row.rank<row.capacity, split_trace),
            rank_at_cap=count(row->row.rank==cap, split_trace),
            rank_at_cap_with_headroom=count(row->row.rank==cap<row.capacity, split_trace),
            splits_over_budget=count(row->row.discarded>cutoff, split_trace),
            stars_over_budget=method === :dense ? missing : sum(row.capped_stars for row in run.result.stats),
            max_local_error=maximum((row.discarded for row in split_trace);init=0.),
            median_seconds=sort(run.samples)[2]))
    end
    CSV.write(joinpath(out, "summary.csv"), summary)
    CSV.write(joinpath(out, "compression.csv"), all_traces)
    CSV.write(joinpath(out, "steps.csv"), stats)
    CSV.write(joinpath(out, "timing.csv"), timing)
    CSV.write(joinpath(out, "amplitudes.csv"), state_rows)
    foreach(println, summary)
end

main(only(ARGS))
