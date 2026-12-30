#!/usr/bin/env bash
set -euo pipefail

# Reproducibly clones (if missing) and builds Apache-2.0 dkaraush/tinyasr
# as a C-API shared library (libtinyasr.so) WITHOUT touching upstream Cargo.toml.
#
# Note: upstream Cargo.toml declares crate-type = ["rlib", "staticlib"], so we
# invoke rustc directly with --crate-type cdylib using the exact release flags
# from Cargo.toml ([profile.release]: opt-level=3, lto=thin, codegen-units=1,
# panic=abort) and features "std" + "c-api".
#
# NEVER install or use crates.io tinyasr (GPL-3.0); this script strictly builds
# from https://github.com/dkaraush/tinyasr (Apache-2.0).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
NATIVE_DIR="${TINYASR_NATIVE_DIR:-${REPO_ROOT}/tinyasr_work/tinyasr_native}"
OUT_DIR="${TINYASR_OUT_DIR:-${NATIVE_DIR}/build}"
UPSTREAM_URL="https://github.com/dkaraush/tinyasr.git"

if [[ ! -d "${NATIVE_DIR}/.git" ]]; then
  echo "Cloning Apache-2.0 dkaraush/tinyasr into ${NATIVE_DIR}..."
  mkdir -p "$(dirname "${NATIVE_DIR}")"
  git clone --depth 1 "${UPSTREAM_URL}" "${NATIVE_DIR}"
fi

# Verify license is Apache-2.0 before compiling.
if ! grep -q 'license = "Apache-2.0"' "${NATIVE_DIR}/Cargo.toml"; then
  echo "ERROR: ${NATIVE_DIR}/Cargo.toml does not declare license = \"Apache-2.0\"" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_SO="${OUT_DIR}/libtinyasr.so"

echo "Building libtinyasr.so (edition=2024, features=std,c-api, release, cdylib)..."
rustc \
  --edition 2024 \
  --crate-name tinyasr \
  --crate-type cdylib \
  -C opt-level=3 \
  -C lto=thin \
  -C codegen-units=1 \
  -C panic=abort \
  --cfg 'feature="std"' \
  --cfg 'feature="c-api"' \
  "${NATIVE_DIR}/src/lib.rs" \
  -o "${OUT_SO}"

if [[ ! -f "${OUT_SO}" ]]; then
  echo "ERROR: Expected shared library not found at ${OUT_SO}" >&2
  exit 1
fi

echo "Built shared library: ${OUT_SO}"
ls -lh "${OUT_SO}"

if command -v nm >/dev/null 2>&1; then
  echo "Exported tinyasr_* and tinylid_* symbols:"
  nm -D --defined-only "${OUT_SO}" | grep -E ' T (tinyasr|tinylid)_' || true
fi
