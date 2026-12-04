function audit_reflection(out,backend)
    base=backend.BASE.CompactBackend.BASE;ss=base.SmoothSpectralParts;cache=base.SmoothADPrepared.FactorCache
    structs=[base.SmoothADPrepared.Tape,base.GridBackend.MPSGrapeModel,ss.SpectrumWorkspace,ss.SpectrumPool,
        cache.SVDEntry,cache.MemoEntry{ss.Parts},typeof(cache.Frame(:write,cache.items(ss.Parts),0,current_task()))]
    rows=NamedTuple[]
    for T in structs
        for (name,ft) in zip(fieldnames(T),fieldtypes(T))
            et=ft<:AbstractArray ? eltype(ft) : nothing
            union_ok=et!==nothing && et isa Union && all(isconcretetype,Base.uniontypes(et))
            push!(rows,(type=string(T),field=string(name),field_type=string(ft),concrete_field=isconcretetype(ft),
                array_eltype=et===nothing ? "n/a" : string(et),abstract_array_element=et!==nothing&&!isconcretetype(et)&&!union_ok))
        end
    end
    CSV.write(joinpath(out,"field_audit.csv"),DataFrame(rows))
    globals=NamedTuple[]
    for mod in (base,ss,cache,backend)
        for name in names(mod;all=true,imported=false)
            isdefined(mod,name) || continue
            v=getfield(mod,name)
            if !isconst(mod,name) && !(v isa Module) && !(v isa Function)
                push!(globals,(module_name=string(mod),name=string(name),value_type=string(typeof(v)),
                    scope="source assembly / identity metadata; not automatically a numeric hot-loop defect"))
            end
        end
    end
    CSV.write(joinpath(out,"global_audit.csv"),DataFrame(globals))
end
