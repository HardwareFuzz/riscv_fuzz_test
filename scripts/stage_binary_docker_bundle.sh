#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist/docker-binary"
BUILD_ARTIFACTS=0
RISCV_ROOT="${RISCV:-/opt/riscv}"
CX_ARTIFACT_DIR="${CX_RISCV_CORES_ARTIFACT_DIR:-${ROOT_DIR}/../cx-riscv-cores/artifacts}"

require_tool() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: missing required host tool '$1'" >&2
    exit 1
  }
}

sync_dir() {
  local src="$1"
  local dst="$2"
  install -d "${dst}"
  rsync -a --delete "${src}/" "${dst}/"
}

usage() {
  cat <<'EOF'
Usage: ./scripts/stage_binary_docker_bundle.sh [options]

Stage a source-free runtime bundle under dist/docker-binary/ for the Ubuntu 24
binary Docker image. The bundle contains:

  - riscv_fuzz_test
  - riscv-fuzz-web
  - built React and Vue frontend assets
  - plugin shared libraries
  - configs/
  - the local RISC-V GNU toolchain and Spike
  - host runtime helper binaries required by Spike
  - local cx-riscv-cores artifacts
  - the generated CX_RISCV_CORES_* env file
  - host shared libraries needed by the native binaries

By default this script does not compile and does not download anything. It
packages the existing local binaries as-is.

Options:
  --build                  Rebuild local Rust binaries, plugin shared libraries, and frontend assets first
  --no-build               Package existing local outputs as-is (default)
  --riscv-root DIR         Local RISC-V toolchain root (default: $RISCV or /opt/riscv)
  --cx-artifact-dir DIR    Local cx-riscv-cores artifact dir
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)
      BUILD_ARTIFACTS=1
      shift
      ;;
    --no-build)
      BUILD_ARTIFACTS=0
      shift
      ;;
    --riscv-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --riscv-root requires a value" >&2; exit 1; }
      RISCV_ROOT="$2"
      shift 2
      ;;
    --riscv-root=*)
      RISCV_ROOT="${1#*=}"
      shift
      ;;
    --cx-artifact-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --cx-artifact-dir requires a value" >&2; exit 1; }
      CX_ARTIFACT_DIR="$2"
      shift 2
      ;;
    --cx-artifact-dir=*)
      CX_ARTIFACT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ "${BUILD_ARTIFACTS}" -eq 1 ]]; then
  cargo build --locked --release -p riscv_fuzz_test -p riscv-fuzz-web
  "${ROOT_DIR}/scripts/build_plugin_bundle.sh" --release --locked
  npm --prefix "${ROOT_DIR}/frontend" ci
  npm --prefix "${ROOT_DIR}/frontend" run build
  npm --prefix "${ROOT_DIR}/frontend-react" ci
  npm --prefix "${ROOT_DIR}/frontend-react" run build
fi

BIN_PATH="${ROOT_DIR}/target/release/riscv_fuzz_test"
WEB_BIN_PATH="${ROOT_DIR}/target/release/riscv-fuzz-web"
PLUGIN_DIR="${ROOT_DIR}/riscv_fuzz_plugins"
VUE_FRONTEND_DIR="${ROOT_DIR}/frontend/dist"
REACT_FRONTEND_DIR="${ROOT_DIR}/frontend-react/dist"
SPIKE_PATH="${RISCV_ROOT}/bin/spike"
HOST_TOOLS=(dtc)

require_tool rsync

[[ -x "${BIN_PATH}" ]] || {
  echo "ERROR: missing binary: ${BIN_PATH}" >&2
  exit 1
}
[[ -x "${WEB_BIN_PATH}" ]] || {
  echo "ERROR: missing web backend binary: ${WEB_BIN_PATH}" >&2
  echo "Hint: run ./scripts/stage_binary_docker_bundle.sh --build" >&2
  exit 1
}
[[ -d "${PLUGIN_DIR}" ]] || {
  echo "ERROR: missing plugin directory: ${PLUGIN_DIR}" >&2
  exit 1
}
[[ -f "${REACT_FRONTEND_DIR}/index.html" ]] || {
  echo "ERROR: missing built React frontend: ${REACT_FRONTEND_DIR}" >&2
  echo "Hint: run ./scripts/stage_binary_docker_bundle.sh --build" >&2
  exit 1
}
[[ -f "${VUE_FRONTEND_DIR}/index.html" ]] || {
  echo "ERROR: missing built Vue frontend: ${VUE_FRONTEND_DIR}" >&2
  echo "Hint: run ./scripts/stage_binary_docker_bundle.sh --build" >&2
  exit 1
}
[[ -n "${SPIKE_PATH}" && -x "${SPIKE_PATH}" ]] || {
  echo "ERROR: missing spike: ${SPIKE_PATH}" >&2
  exit 1
}
[[ -d "${RISCV_ROOT}" ]] || {
  echo "ERROR: missing RISC-V toolchain root: ${RISCV_ROOT}" >&2
  exit 1
}
[[ -x "${RISCV_ROOT}/bin/riscv64-unknown-elf-gcc" ]] || {
  echo "ERROR: missing toolchain binary: ${RISCV_ROOT}/bin/riscv64-unknown-elf-gcc" >&2
  exit 1
}
[[ -d "${CX_ARTIFACT_DIR}" ]] || {
  echo "ERROR: missing cx-riscv-cores artifact dir: ${CX_ARTIFACT_DIR}" >&2
  exit 1
}

STAGE_TMP="$(mktemp -d)"
trap 'rm -rf "${STAGE_TMP}"' EXIT
BIN_STAGE="${STAGE_TMP}/bin"
HOST_BIN_STAGE="${STAGE_TMP}/host-bin"
HOST_LIB_STAGE="${STAGE_TMP}/host-libs"

install -d \
  "${OUT_DIR}" \
  "${OUT_DIR}/bin" \
  "${OUT_DIR}/plugins" \
  "${OUT_DIR}/configs" \
  "${OUT_DIR}/frontend/react" \
  "${OUT_DIR}/frontend/vue" \
  "${OUT_DIR}/host-bin" \
  "${OUT_DIR}/riscv" \
  "${OUT_DIR}/cx-riscv-cores/artifacts" \
  "${OUT_DIR}/host-libs" \
  "${BIN_STAGE}" \
  "${HOST_BIN_STAGE}" \
  "${HOST_LIB_STAGE}"

find "${OUT_DIR}" -mindepth 1 -maxdepth 1 \
  ! -name bin \
  ! -name plugins \
  ! -name configs \
  ! -name frontend \
  ! -name host-bin \
  ! -name riscv \
  ! -name cx-riscv-cores \
  ! -name host-libs \
  ! -name manifest.sha256 \
  -exec rm -rf {} +
find "${OUT_DIR}/cx-riscv-cores" -mindepth 1 -maxdepth 1 \
  ! -name artifacts \
  ! -name env.sh \
  -exec rm -rf {} +
find "${OUT_DIR}/frontend" -mindepth 1 -maxdepth 1 \
  ! -name react \
  ! -name vue \
  -exec rm -rf {} +

install -m 755 "${BIN_PATH}" "${BIN_STAGE}/riscv_fuzz_test"
install -m 755 "${WEB_BIN_PATH}" "${BIN_STAGE}/riscv-fuzz-web"
for tool in "${HOST_TOOLS[@]}"; do
  tool_path="$(command -v "${tool}" || true)"
  [[ -n "${tool_path}" && -x "${tool_path}" ]] || {
    echo "ERROR: missing host runtime helper '${tool}' in PATH" >&2
    exit 1
  }
  install -m 755 "$(readlink -f "${tool_path}")" "${HOST_BIN_STAGE}/${tool}"
done

sync_dir "${BIN_STAGE}" "${OUT_DIR}/bin"
sync_dir "${PLUGIN_DIR}" "${OUT_DIR}/plugins"
sync_dir "${ROOT_DIR}/configs" "${OUT_DIR}/configs"
sync_dir "${REACT_FRONTEND_DIR}" "${OUT_DIR}/frontend/react"
sync_dir "${VUE_FRONTEND_DIR}" "${OUT_DIR}/frontend/vue"
sync_dir "${RISCV_ROOT}" "${OUT_DIR}/riscv"
sync_dir "${CX_ARTIFACT_DIR}" "${OUT_DIR}/cx-riscv-cores/artifacts"
sync_dir "${HOST_BIN_STAGE}" "${OUT_DIR}/host-bin"

chmod 755 "${OUT_DIR}/bin/riscv_fuzz_test"
chmod 755 "${OUT_DIR}/bin/riscv-fuzz-web"
find "${OUT_DIR}/plugins" -maxdepth 1 -type f -name '*.so' -exec chmod 755 {} +
if [[ -d "${OUT_DIR}/riscv/bin" ]]; then
  find "${OUT_DIR}/riscv/bin" -maxdepth 1 -type f -perm /111 -exec chmod 755 {} +
fi
find "${OUT_DIR}/cx-riscv-cores/artifacts" -maxdepth 1 -type f ! -name '*.json' -perm /111 -exec chmod 755 {} +

artifact_env_name() {
  local name="$1"
  name="${name^^}"
  name="${name//-/_}"
  name="${name//./_}"
  printf 'CX_RISCV_CORES_%s\n' "${name}"
}

emit_export() {
  local name="$1"
  local value="$2"
  printf 'export %s=%q\n' "${name}" "${value}"
}

{
  printf '# Generated by stage_binary_docker_bundle.sh for the container image\n'
  emit_export "CX_RISCV_CORES_ROOT" "/opt/cx-riscv-cores"
  emit_export "CX_RISCV_CORES_ARTIFACT_DIR" "/opt/cx-riscv-cores/artifacts"
  while IFS= read -r -d '' path; do
    base="$(basename "${path}")"
    emit_export "$(artifact_env_name "${base}")" "/opt/cx-riscv-cores/artifacts/${base}"
  done < <(find "${CX_ARTIFACT_DIR}" -maxdepth 1 -type f ! -name '*.json' -print0 | sort -z)
  emit_export "CX_RISCV_CORES_SPIKE" "/opt/riscv/bin/spike"
} > "${OUT_DIR}/cx-riscv-cores/env.sh"

collect_host_libs() {
  local path="$1"
  { ldd "${path}" 2>/dev/null || true; } \
    | awk '/=>/ { print $(NF - 1) } /^[[:space:]]*\// { print $1 }' \
    | while IFS= read -r lib; do
        case "$(basename "${lib}")" in
          ld-linux*.so.*|libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*|libutil.so.*|libresolv.so.*)
            ;;
          *.so|*.so.*)
            real_lib="$(readlink -f "${lib}")"
            cp -a "${real_lib}" "${HOST_LIB_STAGE}/$(basename "${real_lib}")"
            if [[ "$(basename "${real_lib}")" != "$(basename "${lib}")" ]]; then
              ln -sf "$(basename "${real_lib}")" "${HOST_LIB_STAGE}/$(basename "${lib}")"
            fi
            ;;
        esac
      done
}

collect_host_libs "${BIN_PATH}"
collect_host_libs "${WEB_BIN_PATH}"
collect_host_libs "${SPIKE_PATH}"
while IFS= read -r -d '' tool; do
  collect_host_libs "${tool}"
done < <(find "${OUT_DIR}/host-bin" -maxdepth 1 -type f -perm /111 -print0 | sort -z)
while IFS= read -r -d '' plugin; do
  collect_host_libs "${plugin}"
done < <(find "${PLUGIN_DIR}" -maxdepth 1 -type f -name '*.so' -print0 | sort -z)
while IFS= read -r -d '' tool; do
  collect_host_libs "${tool}"
done < <(find "${RISCV_ROOT}/bin" -maxdepth 1 -type f -perm /111 -print0 | sort -z)
while IFS= read -r -d '' artifact; do
  collect_host_libs "${artifact}"
done < <(find "${CX_ARTIFACT_DIR}" -maxdepth 1 -type f ! -name '*.json' -print0 | sort -z)

sync_dir "${HOST_LIB_STAGE}" "${OUT_DIR}/host-libs"

(
  cd "${OUT_DIR}"
  find . -type f ! -name manifest.sha256 -print0 \
    | sort -z \
    | xargs -0 sha256sum > manifest.sha256
  find . -type l -print0 \
    | sort -z \
    | while IFS= read -r -d '' link; do
        printf 'symlink %s -> %s\n' "${link}" "$(readlink "${link}")"
      done >> manifest.sha256
)

echo "Staged Docker runtime bundle at ${OUT_DIR}"
