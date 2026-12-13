#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="riscv-fuzz-test:ubuntu24"
STAGE_BUNDLE=0
STAGE_BUILD=0
UBUNTU_BASE="ubuntu:24.04@sha256:c4a8d5503dfb2a3eb8ab5f807da5bc69a85730fb49b5cfca2330194ebcc41c7b"
declare -a docker_args=()

usage() {
  cat <<'EOF'
Usage: ./scripts/build_binary_docker_ubuntu24.sh [--stage|--stage-build] [--tag IMAGE] [docker build args...]

Build the Ubuntu 24 binary runtime image. The Dockerfile consumes only
dist/docker-binary and does not compile or download anything inside Docker.

Options:
  --stage             Refresh dist/docker-binary from existing local build outputs
  --stage-build       Rebuild local Rust/plugin/frontend outputs before staging
  --tag IMAGE         Image tag (default: riscv-fuzz-test:ubuntu24)
  --base-image IMAGE  Local Ubuntu 24 base image ref to use
  -h, --help          Show this help

The base image must already exist locally. This wrapper rejects docker build
args that could pull from the network, enable build-step networking, or
override UBUNTU_BASE outside the local image check.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE_BUNDLE=1
      shift
      ;;
    --stage-build|--build-stage)
      STAGE_BUNDLE=1
      STAGE_BUILD=1
      shift
      ;;
    --tag)
      [[ $# -ge 2 ]] || { echo "ERROR: --tag requires a value" >&2; exit 1; }
      IMAGE_TAG="$2"
      shift 2
      ;;
    --tag=*)
      IMAGE_TAG="${1#*=}"
      shift
      ;;
    --base-image|--ubuntu-base)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 1; }
      UBUNTU_BASE="$2"
      shift 2
      ;;
    --base-image=*|--ubuntu-base=*)
      UBUNTU_BASE="${1#*=}"
      shift
      ;;
    --pull|--pull=*|--network|--network=*)
      echo "ERROR: refusing docker build arg that can use network or alter pull behavior: $1" >&2
      exit 1
      ;;
    --build-arg)
      [[ $# -ge 2 ]] || { echo "ERROR: --build-arg requires a value" >&2; exit 1; }
      case "$2" in
        UBUNTU_BASE=*)
          echo "ERROR: use --base-image so the local base image check still applies" >&2
          exit 1
          ;;
      esac
      docker_args+=("$1" "$2")
      shift 2
      ;;
    --build-arg=UBUNTU_BASE=*)
      echo "ERROR: use --base-image so the local base image check still applies" >&2
      exit 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      docker_args+=("$1")
      shift
      ;;
  esac
done

if [[ "${STAGE_BUNDLE}" -eq 1 ]]; then
  if [[ "${STAGE_BUILD}" -eq 1 ]]; then
    "${ROOT_DIR}/scripts/stage_binary_docker_bundle.sh" --build
  else
    "${ROOT_DIR}/scripts/stage_binary_docker_bundle.sh" --no-build
  fi
fi

if ! docker image inspect "${UBUNTU_BASE}" >/dev/null 2>&1; then
  cat >&2 <<EOF
ERROR: Docker base image is not available locally:
  ${UBUNTU_BASE}

This build intentionally does not pull from the network. Load or tag the
Ubuntu 24 base image locally first, then rerun this script.
EOF
  exit 1
fi

docker build \
  --pull=false \
  --network=none \
  --build-arg "UBUNTU_BASE=${UBUNTU_BASE}" \
  -f "${ROOT_DIR}/docker/ubuntu24/Dockerfile" \
  -t "${IMAGE_TAG}" \
  "${docker_args[@]}" \
  "${ROOT_DIR}"
