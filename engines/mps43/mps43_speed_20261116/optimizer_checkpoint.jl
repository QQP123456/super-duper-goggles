"""Persistent reverse-communication L-BFGS-B state, with one previous generation."""
module OptimizerCheckpoint
using Serialization,SHA
const FORMAT=1
function pack(o)
    names=fieldnames(typeof(o))
    NamedTuple{names}(Tuple(v isa AbstractArray ? copy(v) : v for v in (getfield(o,k) for k in names)))
end
function restore(lbfgsb,s)
    o=lbfgsb.L_BFGS_B(s.nmax,s.mmax)
    for k in fieldnames(typeof(o))
        v=getfield(o,k);saved=getproperty(s,k)
        if v isa AbstractArray
            copyto!(v,saved)
        else
            @assert v==saved
        end
    end
    o
end
function save(path,payload)
    io=IOBuffer();serialize(io,payload);bytes=take!(io)
    envelope=(;format=FORMAT,julia=string(VERSION),sha256=bytes2hex(sha256(bytes)),bytes)
    mkpath(dirname(path))
    open(path*".writing","w") do stream
        serialize(stream,envelope);flush(stream)
    end
    if isfile(path)
        cp(path,path*".prev.writing";force=true)
        mv(path*".prev.writing",path*".prev";force=true)
    end
    mv(path*".writing",path;force=true)
    (;sha256=envelope.sha256,bytes=filesize(path))
end
function load(path)
    errors=String[]
    for candidate in (path,path*".prev")
        isfile(candidate) || continue
        try
            e=deserialize(candidate)
            e.format==FORMAT || error("checkpoint format mismatch")
            e.julia==string(VERSION) || error("Julia version mismatch")
            bytes2hex(sha256(e.bytes))==e.sha256 || error("checkpoint checksum mismatch")
            return (;payload=deserialize(IOBuffer(e.bytes)),path=candidate,fallback=candidate!=path)
        catch e
            push!(errors,candidate*": "*sprint(showerror,e))
        end
    end
    error("No valid optimizer checkpoint: "*join(errors,"; "))
end
function assert_identity(saved,current)
    isequal(saved,current) || error("Checkpoint source/input/environment/solver identity mismatch; no warm-start substitution")
end
end
