"""Produce a runtime folder without WSL, compiler or pip dependencies."""
import hashlib
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dest = root.parent / "UDG-Windows"
dest.mkdir(exist_ok=True)
(dest / "bin").mkdir(exist_ok=True)
files = {
    root / "bridge.py": dest / "bridge.py",
    root.parent / "pipeline/udg_gen.py": dest / "udg_gen.py",
    root / "tools/mps_stub.py": dest / "mps_stub.py",
    root / "bin/reduce_and_lift.exe": dest / "bin/reduce_and_lift.exe",
    root / "vendor/learnandreduce-udg/LICENSE": dest / "LICENSE-LearnAndReduce.txt",
    root / "vendor/learnandreduce-udg/extern/argtable3-3.2.2/LICENSE": dest / "LICENSE-argtable3.txt",
    root / "build-tools/w64devkit/COPYING.MinGW-w64-runtime.txt": dest / "LICENSE-MinGW-runtime.txt",
}
for source, target in files.items():
    shutil.copy2(source, target)
manifest = {str(target.relative_to(dest)): hashlib.sha256(target.read_bytes()).hexdigest()
            for target in dest.rglob("*") if target.is_file()
            and not any(part in ("runs", "data", "__pycache__") for part in target.relative_to(dest).parts)
            and target.name != "manifest.json"}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Windows runtime packaged:", dest)
