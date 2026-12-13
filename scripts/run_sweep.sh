#!/usr/bin/env bash
# Run the strict CPU-vs-Spike sweep for the two-hart CPU profiles. The common
# RAM planner and Spike's final ELF layout validation certify each mapping.
#
# Each profile runs its own diff-spike subprocess (which internally parallelizes
# its cases up to max_cases=5). We cap external parallelism at PROFILES_IN_FLIGHT
# to avoid the 128-core oversubscription starvation seen previously
# (rocket/openc910/xiangshan all-fail = resource starvation, not bugs).
set -uo pipefail

WORKTREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKTREE"

export RISCV_FUZZ_PLUGIN_DIRS="$PWD/riscv_fuzz_plugins"
BIN="$PWD/target/debug/riscv_fuzz_test"
OVERLAY="$PWD/configs/overlays/reporting_emit_full.toml"
NO_REDUCTION_OVERLAY="$PWD/configs/overlays/diff_spike_no_reduction.toml"
ROOT="${SWEEP_ROOT:-$PWD/artifacts/diff-spike-dualhart-$(date +%Y%m%d-%H%M%S)-$$}"
MAX_CASES="${MAX_CASES:-5}"
PROFILES_IN_FLIGHT="${PROFILES_IN_FLIGHT:-1}"
CORE_CONCURRENCY="${CORE_CONCURRENCY:-30}"

# Enforce the requested host CPU budget at process launch so child simulators
# and Tokio workers inherit the same affinity. The machine may expose a
# restricted CPU set (for example 24-191), so do not assume IDs start at zero.
CPU_AFFINITY_SET="${CPU_AFFINITY_SET:-$(python3 - <<'PY'
import os
available = sorted(os.sched_getaffinity(0))
count = max(1, len(available) // 2)
print(",".join(str(cpu) for cpu in available[:count]))
PY
)}"

mkdir -p "$ROOT"

default_profiles=(
    boom_rv64
    cva6_rv32
    cva6_rv64
    ibex_rv32
    kronos_rv32
    openc910_rv64
    picorv32_rv32
    rocket_rv32
    rocket_rv64
    vex_rv32
    xiangshan_rv64
)

# Set SWEEP_PROFILES to a comma-separated list to replace the default allowlist,
# for example: SWEEP_PROFILES=kronos_rv32,vex_rv32,xiangshan_rv64.
if [[ -n "${SWEEP_PROFILES+x}" ]]; then
    IFS=',' read -r -a requested_profiles <<< "$SWEEP_PROFILES"
    if ((${#requested_profiles[@]} == 0)) || [[ -z "${requested_profiles[0]}" ]]; then
        echo "SWEEP_PROFILES was set but is empty; provide comma-separated profile names." >&2
        exit 2
    fi
else
    requested_profiles=("${default_profiles[@]}")
fi

declare -A config_by_profile=()
declare -A is_selected=()
for cfg in "$PWD"/configs/sweep/*_dual_hart_sweep.toml; do
    base="$(basename "$cfg" .toml)"
    profile="${base%_dual_hart_sweep}"
    config_by_profile["$profile"]="$cfg"
done

profiles=()
for profile in "${requested_profiles[@]}"; do
    # Trim surrounding whitespace to make shell environment overrides forgiving.
    profile="${profile#"${profile%%[![:space:]]*}"}"
    profile="${profile%"${profile##*[![:space:]]}"}"
    [[ -n "$profile" ]] || continue
    if [[ -z "${config_by_profile[$profile]+x}" ]]; then
        echo "Unknown sweep profile '$profile'; expected a *_dual_hart_sweep.toml profile name." >&2
        exit 2
    fi
    case "$profile" in
        spike_*)
            echo "Spike reference profile '$profile' cannot be a CPU target." >&2
            exit 2
            ;;
    esac
    if [[ -n "${is_selected[$profile]+x}" ]]; then
        echo "Duplicate sweep profile '$profile'." >&2
        exit 2
    fi
    is_selected["$profile"]=1
    core="${profile%%_rv32*}"
    core="${core%%_rv64*}"
    cfg="${config_by_profile[$profile]}"
    profiles+=("$profile|$core|$cfg")
done

if ((${#profiles[@]} == 0)); then
    echo "No sweep profiles selected." >&2
    exit 2
fi

# A selection override does not establish lack of hardware support or RAM.
# Record omitted profiles as unselected; execution reports diagnose failures.
{
    echo "# Profiles not selected for this sweep; no execution result."
    for cfg in "$PWD"/configs/sweep/*_dual_hart_sweep.toml; do
        base="$(basename "$cfg" .toml)"
        profile="${base%_dual_hart_sweep}"
        case "$profile" in
            spike_*) continue ;;
        esac
        if [[ -z "${is_selected[$profile]+x}" ]]; then
            printf '%s\t%s\n' "$profile" 'not selected by SWEEP_PROFILES'
        fi
    done
} > "$ROOT/sweep.excluded"

echo "Sweep root: $ROOT"
echo "Comparable profiles selected: ${#profiles[@]}"
if [[ -n "${SWEEP_PROFILES+x}" ]]; then
    echo "Profile selection: explicit SWEEP_PROFILES override"
else
    echo "Profile selection: all two-hart CPU profiles"
fi
echo "Unselected profiles (not pass/fail):"
if [[ -s "$ROOT/sweep.excluded" ]]; then
    while IFS= read -r line; do
        [[ "$line" == \#* ]] || echo "  $line"
    done < "$ROOT/sweep.excluded"
fi
echo "Unselected list: $ROOT/sweep.excluded"
echo "Profiles in flight: $PROFILES_IN_FLIGHT"
echo "Max cases per profile: $MAX_CASES"
echo "Core concurrency per profile: $CORE_CONCURRENCY"
echo "CPU affinity (50% host-allowed set by default): $CPU_AFFINITY_SET"
echo

pids=()
for entry in "${profiles[@]}"; do
    name="${entry%%|*}"
    rest="${entry#*|}"
    core="${rest%%|*}"
    cfg="${rest#*|}"
    out="$ROOT/$name"
    mkdir -p "$out"
    printf 'running\n' > "$out/exit_status"
    echo "[launch] $name (config: $(basename "$cfg")) -> $out"
    (
        taskset -c "$CPU_AFFINITY_SET" "$BIN" diff-spike \
            --config "$cfg" \
            --overlay "$OVERLAY" \
            --overlay "$NO_REDUCTION_OVERLAY" \
            --run-dir "$out" \
            --core "$core" \
            --concurrency "$CORE_CONCURRENCY" \
            --max-cases "$MAX_CASES" \
            > "$out/$name.run.log" 2>&1
        profile_status=$?
        printf '%s\n' "$profile_status" > "$out/exit_status"
        echo "[done] $name exit=$profile_status" >> "$ROOT/sweep.progress"
        exit "$profile_status"
    ) &
    pids+=("$!")
    # Keep at most PROFILES_IN_FLIGHT running.
    while ((${#pids[@]} >= PROFILES_IN_FLIGHT)); do
        new_pids=()
        for pid in "${pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                new_pids+=("$pid")
            fi
        done
        pids=("${new_pids[@]}")
        [[ ${#pids[@]} -ge PROFILES_IN_FLIGHT ]] && sleep 5
    done
done

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo
echo "=== sweep complete ==="
echo "Progress log: $ROOT/sweep.progress"
echo "Summary: $PWD/scripts/summarize_sweep.py $ROOT"

failed_profiles=0
for entry in "${profiles[@]}"; do
    name="${entry%%|*}"
    profile_status="missing"
    read -r profile_status < "$ROOT/$name/exit_status" || profile_status="missing"
    if [[ "$profile_status" != 0 ]]; then
        echo "[failed] $name exit=$profile_status" >&2
        failed_profiles=$((failed_profiles + 1))
    fi
done
if ((failed_profiles != 0)); then
    echo "$failed_profiles profile(s) failed or did not finish." >&2
    exit 1
fi
