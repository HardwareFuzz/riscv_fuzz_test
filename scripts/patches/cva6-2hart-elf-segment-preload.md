# CVA6 two-hart ELF preload repair

The `cx-2hart-build` CVA6 testbench used to preload only a `PT_LOAD` segment
whose physical address was exactly `0x80000000` (or `0x84000000` for user
memory). A normal linked program has a separate writable segment starting at
`0x80001000`. Its initialized `.data` bytes were therefore left as zero in
the simulated SRAM. This can turn a deterministic shared-memory load into an
`EXECUTION_FAILURE`; for example, an ELF containing `ff ff` at `0x80002080`
gave CVA6's first `lhu` result `0x0000` while Spike returned `0xffff`.

Apply [cva6-2hart-elf-segment-preload.patch](cva6-2hart-elf-segment-preload.patch)
from a checkout of the CVA6 `cx-2hart-build` branch:

```sh
git -C "$CVA6_2HART_WORKTREE" apply /absolute/path/to/riscv_fuzz_test/scripts/patches/cva6-2hart-elf-segment-preload.patch
```

The patch copies every ELF load segment into SRAM at its offset from the
memory base. It rejects segments outside the preloaded 16 MiB windows or
crossing their ends. Rebuild the affected `rv32f` and `rv64fd` two-hart
configurations with `build.sh --isa rv32f --isa rv64fd --cores 2 --no-coverage
--out-dir <staging-directory>`. Stage the resulting binaries at the paths
selected by `CX_RISCV_CORES_CVA6_RV32F_2C` and
`CX_RISCV_CORES_CVA6_RV64FD_2C`, respectively. Keep the prior binaries until
the rebuilt simulator passes the nonzero `.data` regression and strict diff.
