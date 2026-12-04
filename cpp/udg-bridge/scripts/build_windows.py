"""Rebuild Windows executables with project-local portable GCC and CMake."""
import json,os,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];tools=root/"build-tools"
cmakes=list(tools.glob("cmake-*-windows-x86_64/bin/cmake.exe"))+list(tools.glob("cmake-wheel/cmake/data/bin/cmake.exe"))
if not cmakes:raise SystemExit("Portable CMake missing in build-tools")
cmake=cmakes[0];gcc=tools/"w64devkit/bin/gcc.exe";gxx=gcc.with_name("g++.exe");make=gcc.with_name("make.exe")
if not gcc.exists():raise SystemExit("Portable GCC missing in build-tools")
build=root/"build-native";build.mkdir(exist_ok=True)
env=dict(os.environ);env["PATH"]=str(gcc.parent)+os.pathsep+env.get("PATH","")
args=[str(cmake),"-S",str(root/"vendor/learnandreduce-udg"),"-B",str(build),"-G","MinGW Makefiles","-DCMAKE_C_COMPILER="+gcc.as_posix(),"-DCMAKE_CXX_COMPILER="+gxx.as_posix(),"-DCMAKE_MAKE_PROGRAM="+make.as_posix(),"-DCMAKE_BUILD_TYPE=Release","-DBUILD_CHILS=OFF","-DUDG_BUILD_TESTS=ON","-DCMAKE_EXE_LINKER_FLAGS=-static","-DCCACHE_PROGRAM=CCACHE_PROGRAM-NOTFOUND"]
for name,cmd in [("configure",args),("build",[str(cmake),"--build",str(build),"--target","reduce_and_lift","udg_mode_test","-j","8"])]:
 with open(build/(name+".log"),"w",encoding="utf-8") as log:
  ret=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
 if ret:print((build/(name+".log")).read_text(encoding="utf-8",errors="replace")[-10000:]);raise SystemExit(ret)
 print(name,"passed",flush=True)
bin=root/"bin";bin.mkdir(exist_ok=True)
for name in ["reduce_and_lift.exe","udg_mode_test.exe"]:
 shutil.copy2(build/name,bin/name)
 subprocess.run([str(gcc.with_name("strip.exe")),str(bin/name)],check=True,env=env)
subprocess.run([str(bin/"udg_mode_test.exe")],env=dict(env,OMP_NUM_THREADS="2"),check=True)
print("Windows native engine ready:",bin)
