```asm
li x4, 131047
sh x19, 0(x4) # misaligned trap fires but memory still changes
and x19, x24, x18
andi x17, x17, -1378
li x4, 131046
lb x17, 0(x4)
```

## Issue Draft (English)

**Title** `CATCH_MISALIGN: misaligned store still drives mem_wstrb on AXI-Lite`

**Body**
```
### Overview
For misaligned halfword/word stores, PicoRV32 asserts the misaligned-store trap yet still emits a bus transaction with non-zero `mem_wstrb`. The aligned address receives a partial write, corrupting memory even though the store should be discarded.

### Expected vs. Observed
- Expected: a misaligned `sh`/`sw` should trigger the trap and keep all write strobes deasserted.
- Observed: running `sh x19, 0(x4)` to an address with `addr[0] = 1` reports `MISALIGNED HALFWORD`, but the bus trace still shows a write with `mem_wstrb = 4'b1100`, overwriting the neighboring aligned word.

### Reproduction
1. Execute a store to an address with `addr[0] = 1` (for halfword) or `addr[1:0] != 0` (for word), e.g.:
   ```asm
   li x4, 0x1ffe7
   sh x19, 0(x4)
   ```
2. Inspect the memory or bus trace: despite the misalignment trap, the aligned word changes value.

### Root Cause
The store path aligns the address before issuing the bus command but forwards the original `mem_la_wstrb`. When misalignment is detected, nothing cancels those strobes; the AXI-Lite master therefore performs the masked write even though a trap is being raised.

### Suggested Fix
Gate the write strobes with a `store_misaligned` flag so no bus write occurs when misalignment is detected:
```verilog
wire store_misaligned = CATCH_MISALIGN && resetn &&
                        ((instr_sw && (reg_op1 + decoded_imm)[1:0] != 2'b00) ||
                         (instr_sh && (reg_op1 + decoded_imm)[0]    != 1'b0));

always @(posedge clk) begin
    if (mem_la_write)
        mem_wstrb <= store_misaligned ? 4'b0000 : mem_la_wstrb;
    // existing logic...
end
```
Masking `mem_wstrb` like this prevents the unintended AXI write; the trap fires and memory remains untouched.
```

## Issue Draft (中文)

**标题** `CATCH_MISALIGN：未对齐存储仍会在 AXI-Lite 上驱动 mem_wstrb`

**正文**
```
### 概览
对于未对齐的半字/字存储，PicoRV32 会触发未对齐存储陷阱，但仍发出 `mem_wstrb` 非零的总线写事务。对齐地址收到部分写入，即便存储应被丢弃，内存仍然被破坏。

### 预期行为 vs. 实际行为
- 预期：未对齐的 `sh`/`sw` 应触发陷阱并保持所有写选通讯号为 0。
- 实际：执行 `sh x19, 0(x4)` 并让 `addr[0] = 1` 时，日志打印 `MISALIGNED HALFWORD`，但总线追踪里仍能看到 `mem_wstrb = 4'b1100` 的写入，污染了相邻的对齐字。

### 复现步骤
1. 对 `addr[0] = 1`（半字）或 `addr[1:0] != 0`（字）的地址执行一次存储，例如：
   ```asm
   li x4, 0x1ffe7
   sh x19, 0(x4)
   ```
2. 观察内存或总线追踪：尽管捕获了未对齐陷阱，对齐的字还是发生了变化。

### 根因分析
存储路径在发出总线命令前会对齐地址，但会把原始的 `mem_la_wstrb` 直接透传。检测到未对齐后没有任何逻辑清除这些选通，因此即使正在触发陷阱，AXI-Lite 主设备仍执行了部分写。

### 修复建议
使用 `store_misaligned` 信号屏蔽写选通，确保检测到未对齐时不会发出总线写：
```verilog
wire store_misaligned = CATCH_MISALIGN && resetn &&
                        ((instr_sw && (reg_op1 + decoded_imm)[1:0] != 2'b00) ||
                         (instr_sh && (reg_op1 + decoded_imm)[0]    != 1'b0));

always @(posedge clk) begin
    if (mem_la_write)
        mem_wstrb <= store_misaligned ? 4'b0000 : mem_la_wstrb;
    // 保留现有逻辑
end
```
通过这样屏蔽 `mem_wstrb`，可以阻止意外的 AXI 写入；陷阱触发时内存保持不变。
```
