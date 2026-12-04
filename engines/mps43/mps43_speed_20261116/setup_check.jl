# Runs the actual43 driver setup only; never builds/evolves an MPS model.
length(ARGS)==1 || error("expected setup output directory")
push!(ARGS,"setup")
include("train_prepared.jl")
cfg=deserialize(joinpath(OUT,"config.jls"))
@assert cfg.maxdim==64 && cfg.cap==64 && cfg.dt==.02
@assert size(cfg.controls)==(151,3)
@assert cfg.controls[1,3]==-6*2pi && cfg.controls[end,3]==6*2pi
id=restart_identity(cfg)
o=LBFGSB.L_BFGS_B(length(cfg.controls),10)
o.nbd.=2;o.l.=cfg.lower;o.u.=cfg.upper;o.task[1:5]=b"START"
path=joinpath(OUT,"setup_optimizer_roundtrip.jls")
OC.save(path,(;identity=id,optimizer=OC.pack(o),x=vec(copy(cfg.controls)),phase=:call_solver))
saved=OC.load(path).payload
OC.assert_identity(saved.identity,id)
restored=OC.restore(LBFGSB,saved.optimizer)
@assert all(isequal(getfield(o,k),getfield(restored,k)) for k in fieldnames(typeof(o)))
toml_atomic(joinpath(OUT,"restart_setup.toml"),Dict("passed"=>true,"maxdim"=>cfg.maxdim,"cap"=>cfg.cap,
    "variables"=>length(cfg.controls),"phase"=>string(saved.phase),"physical_FG"=>0,"model_builds"=>0,
    "solver_library_sha"=>id.solver_library_sha,"pause_after_default"=>0))
println("RESTART_SETUP_PASS; actual43 config/source/library/optimizer roundtrip; 0FG/model/evolution")
