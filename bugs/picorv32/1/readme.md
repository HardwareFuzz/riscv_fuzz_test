```asm
li x11, 131038
lw x25, 0(x11) # misaligned trap fires but x25 still updates
```

## Issue Draft (English)

**Title** `CATCH_MISALIGN: misaligned load still writes destination register`

**Body**
```
### Overview
With CATCH_MISALIGN enabled, PicoRV32 raises the misaligned-load trap but still retires the bogus data into the destination register on the next cycle. Architectural state is corrupted even though a trap is taken.

### Expected vs. Observed
- Expected: once a misaligned `lw`/`lh`/`lb` is detected, the core should raise the trap and suppress the register writeback.
- Observed: after the trap message (`MISALIGNED WORD` or `MISALIGNED HALFWORD`), the following cycle still performs the register write because the writeback latch remains asserted.

### Reproduction
1. Run a short program that loads from an address with bits `[1:0] != 0`, e.g.:
   ```asm
   li x11, 0x1ffde
   lw x25, 0(x11)
   ```
2. Observe in simulation that the trap fires, yet the next cycle records a writeback to `x25` with the garbage bus data.

### Root Cause
The load pipeline asserts the writeback latch (`latched_store`, `latched_rd`, and the load-flavor flags) before performing the misalignment check. The misaligned path raises the trap but leaves those latches untouched, so the fetch stage still commits the register write.

### Suggested Fix
Clear the writeback latches as soon as a misaligned load is detected:
```verilog
if (CATCH_MISALIGN && resetn && mem_do_rdata && mem_wordsize == 0 && reg_op1[1:0] != 0) begin
    latched_store <= 0;
    latched_rd    <= 0;
    latched_is_lu <= 0;
    latched_is_lh <= 0;
    latched_is_lb <= 0;
    // existing trap/IRQ logic...
end
```
After gating the latches this way, the trap occurs without any register writeback.
```

## Issue Draft (中文)

**标题** `CATCH_MISALIGN：未对齐加载仍会写入目标寄存器`

**正文**
```
### 概览
启用 CATCH_MISALIGN 时，PicoRV32 虽然会触发未对齐加载陷阱，但下一拍仍把错误的数据写回目标寄存器。陷阱已经触发，可架构状态仍被破坏。

### 预期行为 vs. 实际行为
- 预期：一旦检测到未对齐的 `lw`/`lh`/`lb`，核心应触发陷阱并抑制寄存器写回。
- 实际：打印出 `MISALIGNED WORD` 或 `MISALIGNED HALFWORD` 后，写回锁存保持为高，下一拍依旧执行寄存器写回。

### 复现步骤
1. 运行一个从 `addr[1:0] != 0` 的地址加载的程序，例如：
   ```asm
   li x11, 0x1ffde
   lw x25, 0(x11)
   ```
2. 在仿真中可以看到陷阱触发，但下一拍仍记录了一次向 `x25` 的写回，写入的是总线返回的垃圾值。

### 根因分析
加载管线在进行未对齐检查之前就置位了写回锁存（`latched_store`、`latched_rd` 以及各类加载标志）。未对齐路径只触发陷阱，却没有清除这些锁存，导致取指阶段仍然提交写回。

### 修复建议
一旦检测到未对齐加载，就立即清除写回锁存：
```verilog
if (CATCH_MISALIGN && resetn && mem_do_rdata && mem_wordsize == 0 && reg_op1[1:0] != 0) begin
    latched_store <= 0;
    latched_rd    <= 0;
    latched_is_lu <= 0;
    latched_is_lh <= 0;
    latched_is_lb <= 0;
    // 保留已有的陷阱/中断处理逻辑
end
```
这样屏蔽写回后，陷阱触发时就不会再写入寄存器。
```
