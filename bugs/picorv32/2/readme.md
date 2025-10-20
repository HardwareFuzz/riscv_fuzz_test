```asm
li x4, 131047
sh x19, 0(x4) # 触发了 MISALIGNED_HALFWORD 异常，但是还是写入了mem
and x19, x24, x18
andi x17, x17, -1378
li x4, 131046
lb x17, 0(x4)
```

注意这个使用fix掉bug1之后的picorv32运行的

codex:

Bug 报告：未对齐写操作仍修改内存

影响范围：picorv32.v:581-584, picorv32.v:1414-1417
问题描述：指令 sh x19,0(x4) 访问地址 0x1ffe7 时，虽然 PicoRV32 捕获了半字未对齐异常，但 AXI-Lite 写请求仍携带 mem_wstrb=1100 发出，导致物理地址 0x1ffe4 的高两个字节被误写。随后的 lb x17,0(x4) 就从被污染的内存中读到 0xffffff83，与其他实现（Spike/Rocket/CVA6）期待的 0x3e 不一致。
复现步骤：在 verify/input.S 中执行给定程序，运行 verify/run_verify.sh 或 testbench_cli verify/PicoRV32/program.elf。观察 execution_report.md 中最后一条 lb 指令的结果为 0xffffff83，并在 picorv32_stdout.log 看到 WR: ADDR=0001ffe4 DATA=ab83ab83 STRB=1100。
原因分析：PicoRV32 将所有存储地址对齐到字边界后再发总线请求；若异常发生，流水线仍向总线发出 write strobes，因而写入与预期位置不同但仍修改了内存。
修复建议：在检测到未对齐的 store/load 时，仅触发异常而不对内存施加写操作。可在 picorv32.v:581-584 将 mem_wstrb 强制为 0（或取消 mem_do_wdata），并保留现有的 latched_store 清除逻辑 (picorv32.v:1984-2008)。
修复验证：修改后重新构建 testbench_cli 再运行相同 ELF，日志中不再出现写入 0x1ffe4 的条目，最终 lb 指令回写 x17 = 0x3e，与参考实现一致。