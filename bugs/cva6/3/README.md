已经有人提交issue:https://github.com/openhwgroup/cva6/issues/2449

# CVA6 Drops NaN Payload Bits in `fsqrt.h`

This report captures a divergence between CVA6 and the reference implementations (Spike and Rocket) when executing a half-precision square root. With the round-to-nearest-even mode, CVA6 clears the NaN payload bits that Spike and Rocket preserve, violating the RV64 NaN-boxing rules for floating-point registers.

## Instruction Sequence (self-contained)

```asm
li x2, 0x4000000000000000
fmv.d.x f19, x2
li x2, 0xffffffffffff7e00
fmv.d.x f21, x2
fsqrt.h f21, f19, rne
```

## Observed vs. Expected Behavior
- `f21` starts as the NaN-boxed half-precision pattern `0xffffffffffff7e00`.
- `f19` receives the raw pattern `0x4000000000000000`, which is not a NaN-boxed half-precision value. Per the spec, the operation should therefore behave as if a canonical NaN was supplied.
- Spike and Rocket both retire `f21 = 0xffffffffffff7e00`, leaving the canonical NaN intact.
- CVA6 retires `f21 = 0xffffffffffff0000`, zeroing the payload bits and effectively de-NaN-boxing the result.

This shows that CVA6 is not preserving the mandated NaN-boxing semantics for half-precision results when the source operand fails the NaN-boxing check.

## How to Reproduce
1. Change into the reproduction folder:  
   `cd /mnt/disk1/shared/git/riscv_fuzz_test_repo/riscv_fuzz_test/bugs/cva6/3/verify`
2. Assemble and run `input.S` (or use the provided `program.elf`) on Spike/Rocket and on CVA6 using your usual flows.
3. Inspect the final value of `f21` after `fsqrt.h`. The reference simulators leave `f21 = 0xffffffffffff7e00`, while CVA6 produces `f21 = 0xffffffffffff0000`.

The directory already contains captured traces (`CVA6/trace_hart_0.dasm`, `CVA6/trace_rvfi_hart_00000000.dasm`) and execution reports confirming the mismatch.
