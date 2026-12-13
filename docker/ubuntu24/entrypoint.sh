#!/usr/bin/env bash
set -euo pipefail

if [[ -f /opt/cx-riscv-cores/env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/cx-riscv-cores/env.sh
fi

if [[ -f /opt/riscv-fuzz/runtime-env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/riscv-fuzz/runtime-env.sh
fi

run_web() {
  local frontend="${RISCV_FUZZ_FRONTEND:-react}"
  local frontend_dist="${RISCV_FUZZ_FRONTEND_DIST:-}"

  if [[ -z "${frontend_dist}" ]]; then
    case "${frontend}" in
      react)
        frontend_dist="/opt/riscv-fuzz/frontend-react"
        ;;
      vue)
        frontend_dist="/opt/riscv-fuzz/frontend-vue"
        ;;
      /*)
        frontend_dist="${frontend}"
        ;;
      *)
        echo "ERROR: unknown RISCV_FUZZ_FRONTEND '${frontend}', expected react, vue, or an absolute path" >&2
        exit 1
        ;;
    esac
  fi

  exec /opt/riscv-fuzz/bin/riscv-fuzz-web \
    --bind "${RISCV_FUZZ_WEB_BIND:-0.0.0.0:8333}" \
    --service-config "${RISCV_FUZZ_WEB_SERVICE_CONFIG:-/work/web-runs/service.toml}" \
    --frontend-dist "${frontend_dist}" \
    --run-root "${RISCV_FUZZ_WEB_RUN_ROOT:-/work/web-runs}" \
    --workspace-root "${RISCV_FUZZ_WEB_WORKSPACE_ROOT:-/opt/riscv-fuzz}" \
    "$@"
}

if [[ $# -eq 0 ]]; then
  exec /bin/bash --login
fi

case "$1" in
  web|serve)
    shift
    run_web "$@"
    ;;
esac

exec "$@"
