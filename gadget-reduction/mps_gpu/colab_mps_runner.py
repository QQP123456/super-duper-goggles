#!/usr/bin/env python3
"""
gadget-reduction/mps_gpu/colab_mps_runner.py

Ready-to-run Google Colab NVIDIA GPU (T4 / L4 / A100) launcher for MPSGadgetV2
with CUDA.jl + ITensorMPS (NDTensors.cu).

Usage on Colab (after cloning super-duper-goggles):
    python gadget-reduction/mps_gpu/colab_mps_runner.py --mode verify
    python gadget-reduction/mps_gpu/colab_mps_runner.py --mode bench50 --maxdim 128
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MPS_DIR = Path(__file__).resolve().parent


def ensure_julia_deps():
    cmd = [
        "julia",
        "-e",
        (
            "using Pkg; "
            'for p in ["ITensors", "ITensorMPS", "LBFGSB", "CUDA"]; '
            "  try @eval import $(Symbol(p)) catch; Pkg.add(p) end; "
            "end; "
            "using CUDA; println(\"CUDA device: \", CUDA.name(CUDA.device()))"
        ),
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Run MPSGadgetV2 on NVIDIA CUDA GPU (Colab)")
    ap.add_argument("--mode", choices=["verify", "bench50"], default="verify")
    ap.add_argument("--maxdim", type=int, default=64)
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    if not args.skip_install:
        ensure_julia_deps()

    env = os.environ.copy()
    env["MPS_BACKEND"] = "cuda"
    env["MPS_BENCH_MAXDIM"] = str(args.maxdim)
    env["MPS_VERIFY_MODE"] = args.mode

    script = MPS_DIR / "verify_mps_gpu.jl"
    cmd = ["julia", "--threads=4", str(script)]
    print(f"[colab_mps_runner] Executing: {' '.join(cmd)} (MPS_BACKEND=cuda)")
    rc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT)).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
