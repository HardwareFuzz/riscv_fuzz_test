# 0 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/riscv_fuzz_test/temp/verify_picorv32/PicoRV32/program.S"
# 0 "<built-in>"
# 0 "<command-line>"
# 1 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/riscv_fuzz_test/temp/verify_picorv32/PicoRV32/program.S"
# 29 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/riscv_fuzz_test/temp/verify_picorv32/PicoRV32/program.S"
    .section .text
    .globl _start




_start:
    j start_code
    .balign 16




irq_vec:

    .word (((0b0000001) << 25) | ((0) << 20) | ((5) << 15) | ((0b010) << 12) | ((2) << 7) | ((0b0001011) << 0))
    .word (((0b0000001) << 25) | ((0) << 20) | ((6) << 15) | ((0b010) << 12) | ((3) << 7) | ((0b0001011) << 0))


    .word (((0b0000000) << 25) | ((0) << 20) | ((0) << 15) | ((0b100) << 12) | ((5) << 7) | ((0b0001011) << 0))


    andi t1, t0, 1
    bnez t1, 1f
    addi t0, t0, -4
    j 2f
1: addi t0, t0, -3
2:

    lhu t1, 0(t0)
    andi t1, t1, 0x3
    li t2, 0x3
    bne t1, t2, 3f

    addi t0, t0, 4
    j 4f
3:
    addi t0, t0, 2
4:

    lhu t1, 0(t0)
    andi t1, t1, 0x3
    li t2, 0x3
    bne t1, t2, 5f
    ori t0, t0, 0
    j 6f
5: ori t0, t0, 1
6:

    .word (((0b0000001) << 25) | ((0) << 20) | ((5) << 15) | ((0b010) << 12) | ((0) << 7) | ((0b0001011) << 0))


    .word (((0b0000000) << 25) | ((0) << 20) | ((2) << 15) | ((0b100) << 12) | ((5) << 7) | ((0b0001011) << 0))
    .word (((0b0000000) << 25) | ((0) << 20) | ((3) << 15) | ((0b100) << 12) | ((6) << 7) | ((0b0001011) << 0))


    .word (((0b0000010) << 25) | ((0) << 20) | ((0) << 15) | ((0b000) << 12) | ((0) << 7) | ((0b0001011) << 0))




start_code:

    .word (((0b0000011) << 25) | ((0) << 20) | ((0) << 15) | ((0b110) << 12) | ((0) << 7) | ((0b0001011) << 0))
    j user_code




user_code:
li x16, 0x36355ae3
li x17, 0x3630562b
li x18, 0xb7708d98
li x19, 0xdd2250d9
li x20, 0x5adaae1d
li x21, 0x9591a2d7
li x22, 0x25353d4e
li x23, 0xeae4a33b
li x24, 0xaf8ed6be
li x25, 0x9398995f
li x11, 0x1ffdc
li x12, 0xd063ecc1
sw x12, 0(x11)
li x12, 0xa94c4b20
sw x12, 4(x11)
li x12, 0x6361b19
sw x12, 8(x11)
li x12, 0xb41e375c
sw x12, 12(x11)
li x12, 0x12eeb7d7
sw x12, 16(x11)
li x12, 0x5bbc7acb
sw x12, 20(x11)
li x12, 0xed652cd
sw x12, 24(x11)
li x12, 0xfd80b592
sw x12, 28(x11)
li x10, 0
li x11, 0
li x12, 0
li x13, 0
li x14, 0
li x15, 0
li x11, 131038
lw x25, 0(x11)
addi x19, x25, 0
divu x24, x18, x25




exit:

    li t0, 123456789
    li t1, 0x20000000
    sw t0, 0(t1)


    li t0, -1
    .word (((0b0000011) << 25) | ((0) << 20) | ((5) << 15) | ((0b110) << 12) | ((5) << 7) | ((0b0001011) << 0))


    ebreak
