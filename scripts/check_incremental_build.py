#!/usr/bin/env python3
"""Warm a Cargo build, then fail if an identical build runs rustc or a build script.

Works with either workspace. Run from its root or supply --manifest-path.
Additional Cargo build arguments follow --, e.g. -- --release --workspace.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def cargo_messages(output):
    # With -vv Cargo can interleave [package] build-script output with JSON.
    # Those lines are diagnostics, not compiler-artifact records.
    for line in output.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict):
            yield message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", type=Path, default=Path("Cargo.toml"))
    parser.add_argument("cargo_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    manifest = args.manifest_path.resolve()
    extra = args.cargo_args
    if extra[:1] == ["--"]:
        extra = extra[1:]
    command = [
        "cargo", "build", "--manifest-path", str(manifest), "--locked", "--offline",
        "--message-format=json", "-vv", *extra,
    ]
    environment = dict(os.environ, CARGO_TERM_COLOR="never")
    for label in ("warm", "noop"):
        start = time.monotonic()
        result = subprocess.run(
            command, cwd=manifest.parent, env=environment, text=True, capture_output=True,
        )
        elapsed = time.monotonic() - start
        messages = list(cargo_messages(result.stdout))
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            for message in messages:
                if message.get("reason") == "compiler-message":
                    print(message["message"].get("rendered", ""), file=sys.stderr)
            return result.returncode
        artifacts = [m for m in messages if m.get("reason") == "compiler-artifact"]
        rebuilt = [m["target"]["name"] for m in artifacts if not m["fresh"]]
        # Cargo replays build-script-executed JSON events for FRESH scripts too.
        # -vv's Running records detect actual script executions and rustc calls.
        running = [line for line in result.stderr.splitlines() if line.lstrip().startswith("Running ")]
        print(f"{label}: {elapsed:.3f}s, {len(artifacts)} artifacts, "
              f"{len(rebuilt)} rebuilt, {len(running)} processes")
        if label == "noop" and (not artifacts or rebuilt or running):
            print(result.stderr, file=sys.stderr)
            print(f"FAIL: identical build was not fresh: {rebuilt}", file=sys.stderr)
            return 1
    print("PASS: identical build reused every artifact and ran no build scripts.")
    print("This checks Cargo freshness; source/input invalidation needs separate probes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
