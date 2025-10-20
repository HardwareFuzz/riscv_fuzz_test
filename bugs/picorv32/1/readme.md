```asm
li x11, 131038
lw x25, 0(x11) # 触发了未对齐异常，但是x25的值还是被更新了
```

Codex生成:

Bug 报告：误对齐加载仍写回寄存器

影响范围：picorv32.v:1881-1909 / picorv32.v:1922-1935
问题描述：在 cpu_state_ldmem 状态里，流水线一进入就把 latched_store 设为 1 并准备写回寄存器（picorv32.v:1881）。如果随后检测到地址未对齐，只触发 bus-error IRQ 或陷阱（picorv32.v:1922-1935），却没有清除 latched_store，导致下一拍在 cpu_state_fetch 的 latched_store && !latched_branch 分支中仍将 reg_out 写入目的寄存器（picorv32.v:1503-1505）。结果是 misaligned load 虽触发异常，但错误值已经写进了寄存器。
复现步骤：执行一次对齐地址的初始化后，设置 x11 = 0x1ffde 并执行 lw x25,0(x11)；在仿真日志里可见 MISALIGNED WORD 之后紧接着 ST_RD: 25 0xd063ecc1，说明写回仍发生。
期望行为：捕获未对齐后应取消本次寄存器写回（清除 latched_store 等），或延迟到确认访问有效才设置写回信号。
建议修复：在 misalign 分支显式 latched_store <= 0; latched_is_lu/lh/lb <= 0;，或把设置 latched_store 的位置后移到确认数据有效的 mem_done 分支中。