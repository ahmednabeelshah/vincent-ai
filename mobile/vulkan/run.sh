#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="${VINCENT_VK_BUILD:-$HOME/.cache/vincent-vulkan}"
mkdir -p "$BUILD"
if command -v glslangValidator >/dev/null; then
  glslangValidator -V --target-env vulkan1.1 "$ROOT/matmul.comp" -o "$BUILD/matmul.spv"
elif command -v glslang >/dev/null; then
  glslang -V --target-env vulkan1.1 "$ROOT/matmul.comp" -o "$BUILD/matmul.spv"
elif command -v glslc >/dev/null; then
  glslc --target-env=vulkan1.1 "$ROOT/matmul.comp" -o "$BUILD/matmul.spv"
else
  echo "Missing shader compiler; install glslang" >&2; exit 1
fi
"${CXX:-clang++}" -std=c++17 -O2 -fPIC -shared -pthread "$ROOT/backend.cpp" -lvulkan -o "$BUILD/libvincent_vk.so"
rm -f "$BUILD/receipt.json"
timeout 180s python3 "$ROOT/smoke.py" --build "$BUILD" --output "$BUILD/receipt.json" "$@"
