已经有人提交issue:https://github.com/openhwgroup/cva6/issues/2449

## CVA6 `fsqrt.s` NaN Canonicalization Bug

This report captures a divergence where CVA6 produces a NaN-boxed zero while Spike and Rocket both return the canonical single-precision NaN (`0xffffffff7fc00000`). The issue appears when executing `fsqrt.s f19, f18, dyn` with the registers initialized to:

- `f18 = 0x7ff8000000000000` (quiet NaN that is **not** NaN-boxed for single-precision)
- `f19 = 0xffffffff7fc00000` (destination preloaded with canonical single-precision NaN)

Expected behavior (per Spike and Rocket): `f19` is written with the canonical NaN pattern `0xffffffff7fc00000`.  
Observed on CVA6: `f19` is written with `0xffffffff00000000`, i.e., a NaN-boxed +0 that violates the mandated canonicalization when the operand fails the NaN-boxing check.

To reproduce, assemble and run the snippet in `bugs/cva6/5/verify/input.S` (or use the following inline sequence) on Spike, Rocket, and CVA6:

```asm
li x2, 0x7ff8000000000000
fmv.d.x f18, x2
li x2, 0xffffffff7fc00000
fmv.d.x f19, x2
fsqrt.s f19, f18, dyn
```

Inspect the final value of `f19` after `fsqrt.s`. Reference simulators canonicalize the NaN to `0xffffffff7fc00000`, while CVA6 clears the payload to `0xffffffff00000000`, leading to architectural divergence whenever a non-NaN-boxed NaN reaches `fsqrt.s`.
