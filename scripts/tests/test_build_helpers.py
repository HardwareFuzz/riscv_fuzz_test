"""Regression tests for build input tracking and plugin bundle publication."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class BuildHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiled = tempfile.TemporaryDirectory()
        cls.build_script = Path(cls.compiled.name) / "build-script"
        subprocess.run([
            "rustc", "--edition=2024", str(ROOT / "crates/riscv-fuzz-cli/build.rs"),
            "-o", str(cls.build_script),
        ], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.compiled.cleanup()

    def test_optional_missing_paths_are_never_watched(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace"
            package = workspace / "crates/riscv-fuzz-cli"
            (package / "src/nested").mkdir(parents=True)
            (package / "src/nested/example.rs").write_text("fn example() {}")
            (workspace / "Cargo.lock").write_text("version = 4\n")
            env = dict(os.environ, CARGO_MANIFEST_DIR=str(package))
            for configured in (False, True):
                config = workspace / ".cargo/config.toml"
                if configured:
                    config.parent.mkdir()
                    config.write_text("[build]\nincremental = true\n")
                result = subprocess.run([str(self.build_script)], env=env, text=True,
                                        capture_output=True, check=True)
                watched = [Path(line.split("=", 1)[1]) for line in result.stdout.splitlines()
                           if line.startswith("cargo:rerun-if-changed=")]
                self.assertTrue(watched)
                self.assertTrue(all(path.exists() for path in watched))
                self.assertEqual(config in watched, configured)
                self.assertIn(package / "src", watched)
                self.assertEqual(len(watched), len(set(watched)))

    def test_freshness_checker_handles_verbose_output_and_rejects_rebuilds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text("[workspace]\nmembers = []\n")
            cargo = root / "cargo"
            cargo.write_text('''#!/usr/bin/env python3
import json, os, sys
mode = os.environ.get("TEST_CARGO_MODE", "fresh")
print("[fixture 0.1.0] cargo:rerun-if-changed=proto")
print(json.dumps({"reason": "compiler-artifact", "target": {"name": "fixture"},
                  "fresh": mode != "compile"}))
if mode == "script":
    print("     Running `build-script-build`", file=sys.stderr)
''')
            cargo.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}")
            command = ["python3", str(ROOT / "scripts/check_incremental_build.py"),
                       "--manifest-path", str(root / "Cargo.toml")]
            for mode in ("fresh", "compile", "script"):
                result = subprocess.run(command, env=dict(env, TEST_CARGO_MODE=mode),
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0 if mode == "fresh" else 1,
                                 result.stdout + result.stderr)
                self.assertIn("PASS:" if mode == "fresh" else "FAIL:",
                              result.stdout + result.stderr)

    def test_plugin_build_is_batched_and_unchanged_outputs_keep_their_inode(self):
        with tempfile.TemporaryDirectory(prefix="plugin build ") as directory:
            root = Path(directory)
            scripts = root / "scripts"
            scripts.mkdir()
            script = scripts / "build_plugin_bundle.sh"
            shutil.copy2(ROOT / "scripts/build_plugin_bundle.sh", script)
            for name in ("a", "b"):
                package = root / f"crates/plugins/riscv-fuzz-core-{name}"
                package.mkdir(parents=True)
                (package / "Cargo.toml").write_text('[lib]\ncrate-type = ["cdylib"]\n')
            binary_dir = root / "bin"
            binary_dir.mkdir()
            cargo = binary_dir / "cargo"
            cargo.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ["TEST_ROOT"])
with (root / "calls.jsonl").open("a") as out:
    out.write(json.dumps(sys.argv[1:]) + "\\n")
if os.environ.get("TEST_BUILD_FAIL"):
    sys.exit(17)
for name in ("a", "b"):
    target = "riscv_fuzz_core_" + name
    artifact = root / "custom target" / "release" / ("lib" + target + ".so")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes((target + " shared library").encode())
    print(json.dumps({"reason": "compiler-artifact", "target": {"name": target},
                      "filenames": [str(artifact)]}))
''')
            cargo.chmod(0o755)
            env = dict(os.environ, TEST_ROOT=str(root), PATH=f"{binary_dir}:{os.environ['PATH']}")
            command = ["bash", str(script), "--release", "--offline", "--locked"]
            subprocess.run(command, cwd="/tmp", env=env, check=True, capture_output=True)
            outputs = sorted((root / "riscv_fuzz_plugins").glob("*.so"))
            self.assertEqual(len(outputs), 2)
            before = [(p.stat().st_ino, p.stat().st_mtime_ns) for p in outputs]
            subprocess.run(command, cwd="/tmp", env=env, check=True, capture_output=True)
            self.assertEqual(before, [(p.stat().st_ino, p.stat().st_mtime_ns) for p in outputs])
            calls = [json.loads(line) for line in (root / "calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0].count("-p"), 2)
            for flag in ("--release", "--offline", "--locked"):
                self.assertIn(flag, calls[0])
            result = subprocess.run(command, env=dict(env, TEST_BUILD_FAIL="1"), capture_output=True)
            self.assertEqual(result.returncode, 17)
            self.assertEqual(before, [(p.stat().st_ino, p.stat().st_mtime_ns) for p in outputs])


if __name__ == "__main__":
    unittest.main()
