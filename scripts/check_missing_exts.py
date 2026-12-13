#!/usr/bin/env python3
"""Verify that every extension the per-core sweep configs set to 0 is a
composite/group extension that owns no directly-issued instructions for that
ISA (per the instruction catalog). Any extension that DOES own instructions
but was zeroed would silently starve that instruction family from the sweep."""
import json
import os
from pathlib import Path
import sys

default_catalog = (
    Path(__file__).resolve().parents[2]
    / "riscv-instruction-crates"
    / "assets"
    / "riscv_instructions.json"
)
catalog_path = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get("RISCV_INSTRUCTIONS_JSON", default_catalog)
)

with catalog_path.open(encoding="utf-8") as f:
    catalog = json.load(f)

owning = set()
for inst in catalog:
    for b in inst["isa_bases"]:
        owning.add((b, inst["extension"].lower()))

# (config key, [extensions the generator zeroed because they weren't bearing])
checks = {
    "boom_rv64": ["c"],
    "cva6_rv32": ["b", "c", "u", "zihpm"],
    "cva6_rv64": ["b", "c", "u", "zihpm"],
    "ibex_rv32": ["b", "c"],
    "openc910_rv64": ["c"],
    "picorv32_rv32": ["c"],
    "rocket_rv32": ["b", "c"],
    "rocket_rv64": ["b", "c"],
    "vex_rv32": ["c"],
    "xiangshan_rv64": ["b", "c", "zbkc", "zkn"],
}

bad = False
for key, exts in checks.items():
    core, isa = key.split("_", 1)
    isa = isa.upper()
    for e in exts:
        bears = (isa, e) in owning
        print(f"{key}: {e} instruction-bearing for {isa}? {bears}")
        if bears:
            bad = True

print()
if bad:
    print("FAIL: at least one zeroed extension owns instructions — fix generator")
    raise SystemExit(1)
print("OK: all zeroed extensions are non-instruction-bearing composites")
