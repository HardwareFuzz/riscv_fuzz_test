我提交了issue：https://github.com/openhwgroup/cva6/issues/3122

# CVA6 FPU-to-Integer Trace Mislogging / CVA6 浮点写回日志误标

## 摘要 (中文)
- 浮点比较或转换指令（如 `flt.h`、`fcvt.wu.h`）实际把结果写入整数寄存器，但执行日志仅显示浮点寄存器被更新，导致调试线索与真实硬件状态不符。
- 文末包含两个可独立运行的最小汇编片段，可在任何能输出寄存器写回信息的环境中重现该问题。

## Summary (English)
- Mixed float-to-integer instructions (e.g., `flt.h`, `fcvt.wu.h`) correctly update an integer register, yet the execution log records the write against the floating-point register instead.
- Two self-contained assembly snippets are provided so the misreported updates can be reproduced anywhere that emits register writeback traces.

## 中文说明

### 问题总结
- 在 CVA6 的执行报告中，涉及浮点寄存器和整数寄存器的混合指令（例如 `flt.h`、`fcvt.wu.h`）写回整数寄存器时，被错误记录为写入浮点寄存器。
- 实际硬件行为仍然正确地更新了整数寄存器，随后的整数指令读取到了新值，但日志显示的更新对象与真实目标不符。

### 复现步骤
1. 准备两个最小汇编片段（下文的“案例一”和“案例二”）。
2. 在任何会生成寄存器写回日志的执行环境中回放这两个片段（例如通用指令重放脚本、仿真器或 fuzz 验证器）。
3. 在日志结尾查找 `flt.h` 和 `fcvt.wu.h` 指令的记录，并与下方给出的文字对照。

### 期望与实际
- **期望行为**：日志应在 “造成的变化” 栏标记整数寄存器（如 `x23`、`x21`）的更新，并给出正确的新值。
- **实际行为**：日志将更新归因到同索引的浮点寄存器（例如 `f23`、`f21`），整数寄存器仍显示旧值，导致追踪信息与真实执行不符。

### 证据
- 案例一的追踪记录在执行 `flt.h x23, f17, f19` 时，只记录了 “`f23` 被写成 `0x0`”，完全没有提到 `x23`。
- 紧接着的 `addi x19, x23, 0` 行将 `x19` 写成 0，说明整数通路读取到的确是更新后的 `x23`。
- 案例二的追踪记录显示 `fcvt.wu.h x21, f18, dyn` 将 “`f21` 写成 `0xffffffffffffffff`”，同样忽略了 `x21`。
- 随后的 `addi x19, x21, 0` 将 `x19` 写成 `0xffffffffffffffff`，进一步证明整数寄存器已被写入但日志归因错误。

- 案例一运行时，追踪输出给出的文字是：“`flt.h x23, f17, f19` → `f23=0x0`”，但接下来 `addi x19, x23, 0` 将 `x19` 写成 0。
- 案例二运行时，追踪输出写道：“`fcvt.wu.h x21, f18, dyn` → `f21=0xffffffffffffffff`”，而紧随其后的 `addi x19, x21, 0` 将 `x19` 写成 `0xffffffffffffffff`。

### 指令片段

**案例一：**

```asm
li x2, 0xfff0000000000000
fmv.d.x f17, x2
li x2, 0xffffffffffff7e00
fmv.d.x f19, x2
li x23, 0xfffffffe
li x19, 0x0
flt.h x23, f17, f19
addi x19, x23, 0
```

**案例二：**

```asm
li x2, 0xadf4a72d3abbcacf
fmv.d.x f18, x2
li x21, 0x0
li x19, 0x0
fcvt.wu.h x21, f18, dyn
addi x19, x21, 0
```

## English Summary

### Issue Overview
- In the CVA6 execution reports, mixed float/integer instructions such as `flt.h` and `fcvt.wu.h` are logged as if they wrote to the floating-point destination, even though they actually write to an integer register.
- The core still updates the correct integer register; subsequent integer instructions observe the new value, but the trace attributes the write to the wrong register file.

### Reproduction Steps
1. Use the two minimal assembly snippets listed below (Scenario A and Scenario B).
2. Replay them in any environment that produces register writeback logs (e.g., an instruction-replay script, ISS, or fuzz harness).
3. Inspect the tail of each log, locate the `flt.h` and `fcvt.wu.h` entries, and compare them with the descriptions in this report.

### Expected vs. Observed
- **Expected**: The trace should report an update to the integer destination register (`x23`, `x21`, …) with the correct value.
- **Observed**: The trace instead shows the corresponding floating-point register (`f23`, `f21`, …) being updated while the integer register retains its stale value in the log.

### Evidence
- Scenario A’s trace line for `flt.h x23, f17, f19` states that `f23` was written with `0x0`, and makes no mention of `x23`.
- The next line, `addi x19, x23, 0`, sets `x19 = 0`, proving that `x23` actually received the new value despite the missing log entry.
- Scenario B reports `fcvt.wu.h x21, f18, dyn` as writing `f21 = 0xffffffffffffffff`, again ignoring `x21`.
- The subsequent `addi x19, x21, 0` writes `x19 = 0xffffffffffffffff`, confirming that the integer register was updated while the trace misattributes the writeback.

- Scenario A’s log line states “`flt.h x23, f17, f19` → `f23=0x0`,” and the next line “`addi x19, x23, 0`” records `x19 = 0`.
- Scenario B’s log line states “`fcvt.wu.h x21, f18, dyn` → `f21=0xffffffffffffffff`,” followed immediately by “`addi x19, x21, 0`” recording `x19 = 0xffffffffffffffff`.

### Instruction Snippets

**Scenario A**

```asm
li x2, 0xfff0000000000000
fmv.d.x f17, x2
li x2, 0xffffffffffff7e00
fmv.d.x f19, x2
li x23, 0xfffffffe
li x19, 0x0
flt.h x23, f17, f19
addi x19, x23, 0
```

**Scenario B**

```asm
li x2, 0xadf4a72d3abbcacf
fmv.d.x f18, x2
li x21, 0x0
li x19, 0x0
fcvt.wu.h x21, f18, dyn
addi x19, x21, 0
```
