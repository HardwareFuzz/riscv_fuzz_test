li x19, 0x0
li x20, 0x14
li x2, 0x8fffffe4
li x3, 0x6d
sw x3, 0(x2)
amomaxu.w.rl x20, x20, (x2)
lw x19, 0(x2)
addi x19, x19, 1000
