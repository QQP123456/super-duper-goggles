"""Copy only the matrix-free kernels. The historical entry point is never loaded."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def section(path, start, stop):
    source = (ROOT / path).read_text(encoding="utf-8")
    lo = source.index(start)
    return source[lo:source.index(stop, lo)].strip()


local = section("MPS-UDG-Framework/mps_grape_core.jl",
                "const MPS_GRAPE_CONTROLS =", "\nlocal_gate(")
core = section("exp/recovery_n12_vector20.jl", "function local_vector!", "\nfunction atomic_save")
core = core.replace("V20.local_unitary", "local_unitary")
core = core.replace("controls;gradient=true)", "controls;gradient=true, check=()->nothing)")
core = core.replace("for k in 1:steps\n", "for k in 1:steps\n        check()\n")
core = core.replace("for k in steps:-1:1\n", "for k in steps:-1:1\n        check()\n")
interp = section("MPS-UDG-Framework/adapter_common.jl", "function control_interpolation(", "\nend") + "\nend"
assert core.count("check()") == 2 and "main(" not in core
(HERE / "vector_core.jl").write_text(
    "# Isolated copies of the frozen local unitary, vector adjoint and interpolation.\n"
    + local + "\n\n" + core + "\n\n" + interp + "\n", encoding="utf-8"
)
