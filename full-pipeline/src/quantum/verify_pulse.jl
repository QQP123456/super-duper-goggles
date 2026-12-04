# Compare the optimized state with an independent finer-grid replay.
function verify_fixed_pulse(layout,g,order,meta,pulse_path,state_path,out_dir;
                            dt_requested,initial_dim,cap,cutoff,phase_backend,cost_tol=1e-3,occupation_tol=1e-2)
    t,re,im,d=read_pulse(pulse_path)
    tend=parse(Float64,meta["t_end"])
    steps=ceil(Int,tend/dt_requested);dt=tend/steps
    times=collect(range(0,tend;length=steps+1))
    controls=hcat([linear_interpolation(t,v).(times) for v in (re,im,d)]...)
    model=mps_grape_model(layout.positions,g.weights[order],layout.edges,
        parse(Float64,meta["lambda"]);dt,c6=RYDBERG_C6,maxdim=initial_dim,cutoff,
        adaptive_maxdim=cap,progress=true)
    started=time()
    full=phase_star_mpos(layout.positions,model.sites,dt,RYDBERG_C6)
    cost,_,psi,rows=MPSEvolution.evaluate(model,controls;full_stars=full,
        inverse_full_stars=nothing,gradient=false,phase_backend)
    saved=deserialize(state_path)
    saved.order==order || error("verification state order mismatch")
    saved.geometry_sha256==meta["geometry_sha256"] || error("verification state geometry mismatch")
    saved.pulse_sha256==sha256_hex(pulse_path) || error("verification state pulse mismatch")
    meta["state_sha256"]==sha256_hex(state_path) || error("verification state hash mismatch")
    reference=replace_siteinds(saved.psi,siteinds(psi));normalize!(reference)
    occupations=real.(expect(psi,"ProjDn"))
    old_occupations=real.(expect(reference,"ProjDn"))
    cost_delta=abs(cost-parse(Float64,meta["optimizer_jt"]))
    relative_cost_delta=cost_delta/max(1,sum(g.weights))
    occupation_delta=maximum(abs.(occupations-old_occupations))
    fidelity=clamp(abs2(inner(reference,psi)),0.,1.)
    cap_hits=sum(row.capped_stars for row in rows)
    local_met=cap_hits==0 && get(meta,"accuracy_target_met","false")=="true"
    consistent=local_met && relative_cost_delta<=cost_tol && occupation_delta<=occupation_tol && fidelity>=.99
    final_state_path=joinpath(out_dir,"verification_state.jls")
    serialize(final_state_path,(;psi,order,geometry_sha256=meta["geometry_sha256"],
        pulse_sha256=sha256_hex(pulse_path),dt_opt=dt,
        accuracy_status=consistent ? "consistent_at_checked_settings" : "not_converged"))
    report=Pair{String,Any}[
        "status"=>(consistent ? "consistent_at_checked_settings" : "not_converged"),
        "scope"=>"one_higher_precision_fixed_pulse_comparison_not_rigorous_error_bound",
        "pulse_sha256"=>sha256_hex(pulse_path),"geometry_sha256"=>meta["geometry_sha256"],
        "state_file"=>basename(final_state_path),"state_sha256"=>sha256_hex(final_state_path),
        "optimizer_dt"=>saved.dt_opt,"verification_dt"=>dt,
        "optimizer_cap"=>get(meta,"adaptive_maxdim",meta["maxdim"]),
        "verification_cap"=>cap,"verification_cutoff"=>cutoff,
        "optimizer_cost"=>meta["optimizer_jt"],"verification_cost"=>cost,
        "absolute_cost_difference"=>cost_delta,"cost_difference_per_total_weight"=>relative_cost_delta,
        "max_occupation_difference"=>occupation_delta,"state_overlap_fidelity"=>fidelity,
        "cost_tolerance_per_total_weight"=>cost_tol,"occupation_tolerance"=>occupation_tol,
        "state_overlap_threshold"=>.99,"local_targets_met"=>local_met,
        "capped_stars"=>cap_hits,"min_retained_norm"=>minimum(row.retained_norm for row in rows),
        "elapsed_seconds"=>time()-started,"optimality_proven"=>false]
    CSV.write(joinpath(out_dir,"verification_accuracy.csv"),DataFrame(rows))
    CSV.write(joinpath(out_dir,"verification_occupations.csv"),DataFrame(
        kernel_vertex=order.-1,optimizer=old_occupations,verification=occupations))
    write_kv(joinpath(out_dir,"pulse_verification.txt"),report)
    println("Fixed-pulse verification: $(report[1].second); cost_delta=$cost_delta occupation_delta=$occupation_delta fidelity=$fidelity capped_stars=$cap_hits")
    flush(stdout)
    return (;psi,cost,report=Dict(report),dt)
end
