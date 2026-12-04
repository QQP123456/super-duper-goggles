#!/usr/bin/env bash
# Build the vendored LearnAndReduce UDG copy inside WSL.
# Usage: wsl.exe --exec bash /mnt/d/.../scripts/build_wsl.sh [build_type] [jobs]
# All outputs stay inside the ARIS-lab project (build-wsl/).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$HERE/vendor/learnandreduce-udg"
BUILD="$HERE/build-wsl"
BUILD_TYPE="${1:-Release}"
JOBS="${2:-8}"

mkdir -p "$BUILD"
echo "== source : $SRC"
echo "== build  : $BUILD ($BUILD_TYPE, -j$JOBS)"
echo "== compiler: $(g++ --version | head -1)"

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DBUILD_CHILS=OFF \
  -DUDG_BUILD_TESTS=ON \
  > "$BUILD/configure.log" 2>&1 || { tail -40 "$BUILD/configure.log"; exit 10; }

cmake --build "$BUILD" --target reduce_and_lift udg_mode_test -j "$JOBS" \
  > "$BUILD/build.log" 2>&1 || { tail -60 "$BUILD/build.log"; exit 11; }

echo "== built:"
ls -l "$BUILD/reduce_and_lift" "$BUILD/udg_mode_test"
echo "== ok"
