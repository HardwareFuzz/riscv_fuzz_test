#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
command -v python3 >/dev/null || { echo "python3 is required to read Cargo artifacts" >&2; exit 1; }

profile="debug"
declare -a cargo_args=()
declare -a crates=()

discover_plugin_crates() {
    find crates/plugins \
        -mindepth 1 \
        -maxdepth 1 \
        -type d \
        -name 'riscv-fuzz-core-*' \
        -print0 \
        | while IFS= read -r -d '' crate_dir; do
            manifest="${crate_dir}/Cargo.toml"
            if [[ -f "${manifest}" ]] && awk '
                BEGIN {
                    in_lib = 0
                    in_crate_type = 0
                    found = 0
                }
                /^\[/ {
                    in_lib = ($0 == "[lib]")
                    in_crate_type = 0
                }
                in_lib && /^[[:space:]]*crate-type[[:space:]]*=/ {
                    in_crate_type = 1
                }
                in_lib && in_crate_type && /"cdylib"/ {
                    found = 1
                }
                in_crate_type && /\]/ {
                    in_crate_type = 0
                }
                END {
                    exit(found ? 0 : 1)
                }
            ' "${manifest}"; then
                basename "${crate_dir}"
            fi
        done \
        | sort
}

while (($# > 0)); do
    case "$1" in
        --release)
            profile="release"
            cargo_args+=(--release)
            shift
            ;;
        --locked)
            cargo_args+=(--locked)
            shift
            ;;
        --offline)
            cargo_args+=(--offline)
            shift
            ;;
        *)
            crates+=("$1")
            shift
            ;;
    esac
done

if ((${#crates[@]} == 0)); then
    while IFS= read -r crate; do
        crates+=("${crate}")
    done < <(discover_plugin_crates)
fi

if ((${#crates[@]} == 0)); then
    echo "no plugin crates found under crates/plugins/riscv-fuzz-core-*" >&2
    exit 1
fi

case "$(uname -s)" in
    Linux)
        dyn_ext="so"
        ;;
    Darwin)
        dyn_ext="dylib"
        ;;
    MINGW*|MSYS*|CYGWIN*)
        dyn_ext="dll"
        ;;
    *)
        echo "unsupported host OS: $(uname -s)" >&2
        exit 1
        ;;
esac

echo "building plugin crates (${profile})..."
declare -a package_args=()
for crate in "${crates[@]}"; do
    package_args+=(-p "${crate}")
done
# Resolve features and schedule shared dependencies once for the entire bundle.
# Cargo's artifact records also handle configured targets and target directories.
build_manifest="$(mktemp)"
trap 'rm -f "${build_manifest}"' EXIT
cargo build "${cargo_args[@]}" "${package_args[@]}" \
    --message-format=json-render-diagnostics > "${build_manifest}"

out_dir="riscv_fuzz_plugins"
echo "staging plugin libraries into ${out_dir}/ ..."
python3 - "${build_manifest}" "${out_dir}" "${dyn_ext}" "${crates[@]}" <<'PY_STAGE'
import filecmp
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

manifest, destination, extension, *crates = sys.argv[1:]
artifacts = {}
for line in Path(manifest).read_text().splitlines():
    message = json.loads(line)
    if message.get("reason") == "compiler-artifact":
        for filename in message["filenames"]:
            if filename.endswith("." + extension):
                artifacts[message["target"]["name"]] = Path(filename)

output = Path(destination)
output.mkdir(parents=True, exist_ok=True)
for crate in crates:
    source = artifacts.get(crate.replace("-", "_"))
    if source is None or not source.is_file():
        raise SystemExit(f"missing plugin artifact for {crate}")
    target = output / source.name
    if target.is_file() and filecmp.cmp(source, target, shallow=False):
        continue
    # Atomic publication keeps libraries mapped by running processes intact.
    fd, temporary = tempfile.mkstemp(prefix=f".{source.name}.", dir=output)
    os.close(fd)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
PY_STAGE

echo
echo "done."
echo "dynamic plugins staged in ${out_dir}/"
echo "recommended runtime setup:"
echo "  export RISCV_FUZZ_PLUGIN_DIRS=\"\$PWD/${out_dir}\""
echo
echo "then validate the environment with:"
echo "  cargo run --release -- plugin doctor"
