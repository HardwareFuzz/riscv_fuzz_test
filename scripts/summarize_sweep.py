#!/usr/bin/env python3
"""Summarize a dual-hart diff-spike sweep.

Scans the sweep output root for per-core run directories, parses each
`<core>.run.log`, and reports per-core case outcomes (pass / failure /
reduction / timeout) plus any written diff failure reports.
"""
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/matrix-diff-dualhart-20260813"


def parse_run_log(path):
    outcomes = {"pairs": 0, "cases_started": 0, "cases_passed": 0, "cases_failed": 0}
    failures = []
    with open(path) as f:
        for line in f:
            if "Starting diff-analysis runner" in line:
                outcomes["pairs"] += 1
            m = re.search(r"starting diff analysis in (.+)", line)
            if m:
                outcomes["cases_started"] += 1
            if "worker 00] diff analysis failed" in line or "all .* case(s) failed" in line:
                outcomes["cases_failed"] += 1
            if "case(s) failed for" in line and "all" in line:
                outcomes["cases_failed"] += 1
            if "completed successfully" in line:
                m2 = re.search(r"(\d+) case\(s\) failed for", line)
                m3 = re.search(r"(\d+) completed successfully", line)
                if m3:
                    outcomes["cases_passed"] = int(m3.group(1))
            if "diff_analysis_failure" in line:
                failures.append(line.strip())
    return outcomes, failures


def main():
    print(f"Sweep root: {ROOT}\n")
    rows = []
    for entry in sorted(os.listdir(ROOT)):
        log = os.path.join(ROOT, entry, f"{entry}.run.log")
        if not os.path.isfile(log):
            log = os.path.join(ROOT, f"{entry}.run.log")
        if not os.path.isfile(log):
            continue
        outcomes, failures = parse_run_log(log)
        rows.append((entry, outcomes, failures))
    if not rows:
        print("No per-core run logs found.")
        return
    print(f"{'profile':<28} {'pairs':>5} {'started':>8} {'passed':>7} {'failed':>7}")
    print("-" * 64)
    for name, o, _ in rows:
        print(
            f"{name:<28} {o['pairs']:>5} {o['cases_started']:>8} "
            f"{o['cases_passed']:>7} {o['cases_failed']:>7}"
        )
    for name, o, failures in rows:
        if failures:
            print(f"\n--- {name} failures ---")
            for fl in failures[:10]:
                print("  " + fl[:200])


if __name__ == "__main__":
    main()
