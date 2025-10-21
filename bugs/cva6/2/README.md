已经有人提交issue:https://github.com/openhwgroup/cva6/issues/2449


# CVA6 NaN-Boxing Violation in `fdiv.s`

This bug tracks a divergence between CVA6 and reference implementations (Spike and Rocket) when executing a single-precision divide with round-toward-zero (`fdiv.s ..., rtz`). The assembly sequence that triggers the issue is reproduced below so the report remains self-contained:

```asm
li x2, 0xfa7d3198c1ddd216
fmv.d.x f17, x2
li x2, 0x7ce6e743bae084b4
fmv.d.x f23, x2
fdiv.s f21, f17, f23, rtz
```

## What happens
- The test loads raw 64-bit patterns into `f17` and `f23` using `li` + `fmv.d.x`.
- These patterns are not NaN-boxed (their upper 32 bits are not all ones), so the operands should be treated as canonical NaNs in RV64 as mandated by the spec.
- Spike and Rocket detect the missing NaN-boxing and retire `f21 = 0xffffffff7fc00000`.
- CVA6 ignores the missing NaN-boxing, interprets the lower 32 bits directly, and returns `f21 = 0xffffffff467cec8b`.

## Why it is wrong
RV64 requires that single-precision values held in 64-bit floating-point registers be NaN-boxed. When an operand fails this check, the operation must behave as if a canonical NaN was supplied. CVA6 currently skips this validation path for `fdiv.s`.

## Reproducing
1. Assemble and run the instruction sequence above on Spike/Rocket and on CVA6.
2. Observe that only CVA6 produces the finite value `0xffffffff467cec8b`; the reference simulators produce the canonical NaN `0xffffffff7fc00000`.

Fixing the bug likely requires wiring NaN-boxing checks into the CVA6 single-precision divide path before operands reach the FP pipeline.
