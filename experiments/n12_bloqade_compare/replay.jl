using LinearAlgebra
using BloqadeExpr: rydberg_h, storage_size
using BloqadeLattices: BloqadeLattices
using BloqadeMIS: blockade_subspace
using BloqadeODE: BloqadeODE, SchrodingerProblem, Vern8, solve
using YaoSubspaceArrayReg: zero_state, statevec

const ROOT = dirname(dirname(@__DIR__))
const JOB = joinpath(ROOT, "reports", "n12-performance-job-20261112")
const OUT = joinpath(ROOT, "reports", "n12-bloqade-compare-20261124")
const C6 = 5517711.009961534

function read_geometry()
    rows = split.(readlines(joinpath(JOB, "input", "geometry.tsv")))
    attr(key) = only(row[2] for row in rows if row[1] == key)
    scale = parse(Float64, attr("SCALE"))
    vertices = [parse.(Int, row[2:end]) for row in rows if row[1] == "V"]
    @assert first.(vertices) == collect(0:11)
    atoms = [(scale * x, scale * y) for (_, _, x, y) in vertices]
    edges = [(i + 1, j + 1) for (i, j) in (parse.(Int, row[2:3]) for row in rows if row[1] == "E")]
    return atoms, edges, parse(Int, attr("RB")) * scale
end

function read_controls()
    lines = readlines(joinpath(JOB, "train", "best_pulse.csv"))
    @assert first(lines) == "t,omega_re,omega_im,delta"
    rows = [Tuple(parse.(Float64, split(line, ','))) for line in lines[2:end]]
    return first.(rows), complex.(getindex.(rows, 2), getindex.(rows, 3)), last.(rows)
end

function linear(t, times, values)
    left = clamp(searchsortedlast(times, t), 1, length(times) - 1)
    fraction = (t - times[left]) / (times[left + 1] - times[left])
    return (1 - fraction) * values[left] + fraction * values[left + 1]
end

function check_rhs(prob, masks, atoms, drive, delta, times, name)
    n = length(atoms)
    index = Dict(mask => row for (row, mask) in enumerate(masks))
    u = zeros(ComplexF64, length(masks))
    du = similar(u)
    pairs = [(i, j, C6 / hypot((atoms[i] .- atoms[j])...)^6)
             for i in 1:n for j in i+1:n]
    selected_times = [times[1], times[33], (times[97] + times[98]) / 2, 2.1957, times[end]]
    control_error = 0.0
    pair_error = 0.0
    retained_pairs = 0
    for t in selected_times
        complex_drive = drive(t)
        for mask in (0, 1 << 8, 1 << 11)
            row = index[mask]
            u[row] = 1
            prob.f(du, u, nothing, t)
            u[row] = 0
            expected = zeros(ComplexF64, length(masks))
            expected[row] = count_ones(mask) * delta(t)
            for i in 0:n-1
                target = get(index, xor(mask, 1 << i), 0)
                target == 0 && continue
                expected[target] = (iszero(mask & (1 << i)) ? conj(complex_drive) : complex_drive) / 2
            end
            control_error = max(control_error, maximum(abs, im * du - expected))
        end
    end
    open(joinpath(OUT, "$(name)_rhs_pairs.csv"), "w") do io
        println(io, "i,j,expected_V,actual_V")
        t = selected_times[3]
        for (i, j, v) in pairs
            mask = (1 << (i - 1)) | (1 << (j - 1))
            row = get(index, mask, 0)
            row == 0 && continue
            u[row] = 1
            prob.f(du, u, nothing, t)
            u[row] = 0
            actual = real(im * du[row]) - 2 * delta(t)
            @assert abs(imag(im * du[row])) < 1e-12
            retained_pairs += 1
            pair_error = max(pair_error, abs(actual - v))
            println(io, join((i - 1, j - 1, v, actual), ','))
        end
    end
    @assert control_error < 1e-10 && pair_error < 1e-9
    @assert retained_pairs == (startswith(name, "full") ? 66 : 45)
    println((; control_error, pair_error, retained_pairs))
    flush(stdout)
end

function replay(name, atoms, reduced, times, drives, detunings)
    isfull = startswith(name, "full")
    tight = endswith(name, "_tight")
    n = length(atoms)
    reg = isfull ? zero_state(n) : zero_state(reduced)
    masks = isfull ? collect(0:(1 << n)-1) : reduced.subspace_v
    @assert eltype(statevec(reg)) == ComplexF64
    @assert length(masks) == length(statevec(reg)) && first(masks) == 0
    @assert isone(first(statevec(reg))) && all(iszero, statevec(reg)[2:end])
    drive(t) = linear(t, times, drives)
    delta(t) = linear(t, times, detunings)
    h = rydberg_h(atoms; C=C6, Ω=t -> abs(drive(t)), ϕ=t -> angle(drive(t)), Δ=t -> -delta(t))
    reltol, abstol = tight ? (1e-10, 1e-12) : (1e-8, 1e-10)
    algo = Vern8()
    build = @timed SchrodingerProblem(
        reg, (first(times), last(times)), h; algo, reltol, abstol,
        tstops=times[2:end-1], maxiters=150_000, save_on=true, save_end=true,
    )
    prob = build.value
    println((; name, dimension=length(masks), reltol, abstol, build_seconds=build.time,
             build_allocated_bytes=build.bytes, state_payload_bytes=sizeof(statevec(reg)),
             hamiltonian_storage_bytes=storage_size(prob.f.f.hamiltonian)))
    flush(stdout)
    check_rhs(prob, masks, atoms, drive, delta, times, name)
    GC.gc()
    result = @timed solve(prob, algo)
    sol = result.value
    @assert BloqadeODE.SciMLBase.successful_retcode(sol)
    @assert length(sol.t) == 1 && only(sol.t) == last(times)
    final = only(sol.u)
    @assert abs(sum(abs2, final) - 1) < 1e-6
    println((; retcode=sol.retcode, time=only(sol.t), norm_squared=sum(abs2, final),
             solve_seconds=result.time, solve_allocated_bytes=result.bytes,
             accepted=sol.stats.naccept, rejected=sol.stats.nreject,
             process_peak_rss_bytes=Sys.maxrss()))
    flush(stdout)
    open(joinpath(OUT, "$(name)_state.csv"), "w") do io
        println(io, "basis_index,native_mask,bitstring,real,imag")
        for (i, (mask, amplitude)) in enumerate(zip(masks, final))
            bits = reverse(string(mask; base=2, pad=n))
            println(io, join((i, mask, bits, real(amplitude), imag(amplitude)), ','))
        end
    end
end

function main(modes)
    println((; julia=VERSION, expr=pkgversion(BloqadeODE.BloqadeExpr),
             lattices=pkgversion(BloqadeLattices), ode=pkgversion(BloqadeODE),
             solver=pkgversion(BloqadeODE.OrdinaryDiffEq)))
    flush(stdout)
    BLAS.set_num_threads(1)
    atoms, edges, radius = read_geometry()
    basis = @timed blockade_subspace(atoms, radius)
    reduced = basis.value
    expected = [mask for mask in 0:(1 << length(atoms))-1
                if all(iszero(mask & (1 << (i - 1))) || iszero(mask & (1 << (j - 1))) for (i, j) in edges)]
    @assert reduced.subspace_v == expected
    println((; radius, native_basis_dim=length(reduced), basis_seconds=basis.time,
             basis_allocated_bytes=basis.bytes))
    times, drives, detunings = read_controls()
    for name in modes
        replay(name, atoms, reduced, times, drives, detunings)
    end
end

main(ARGS)
