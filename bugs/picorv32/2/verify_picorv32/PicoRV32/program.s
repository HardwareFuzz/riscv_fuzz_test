# 0 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/bugs/picorv32/2/verify_picorv32/PicoRV32/program.S"
# 0 "<built-in>"
# 0 "<command-line>"
# 1 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/bugs/picorv32/2/verify_picorv32/PicoRV32/program.S"
# 29 "/mnt/disk1/shared/git/riscv_fuzz_test_crates/bugs/picorv32/2/verify_picorv32/PicoRV32/program.S"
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
li x16, 0xe38930eb
li x17, 0xe3e05c79
li x18, 0xfd81f852
li x19, 0x8c47ab83
li x20, 0x3779393
li x21, 0x364006e0
li x22, 0x56bd9570
li x23, 0x48c46562
li x24, 0xb61d24f8
li x25, 0x1b55dd6f
li x3, 0x1ffdc
li x4, 0xd54aaa65
sw x4, 0(x3)
li x4, 0xc97787fa
sw x4, 4(x3)
li x4, 0xcd3ed01f
sw x4, 8(x3)
li x4, 0xd19cd8b3
sw x4, 12(x3)
li x4, 0xf59c641
sw x4, 16(x3)
li x4, 0x847952ce
sw x4, 20(x3)
li x4, 0xe2150ce2
sw x4, 24(x3)
li x4, 0xff798e95
sw x4, 28(x3)
li x2, 0
li x3, 0
li x4, 0
li x4, 131047
sh x19, 0(x4)
and x19, x24, x18
andi x17, x17, -1378
li x4, 131046
lb x17, 0(x4)




exit:

    li t0, 123456789
    li t1, 0x20000000
    sw t0, 0(t1)


    li t0, -1
    .word (((0b0000011) << 25) | ((0) << 20) | ((5) << 15) | ((0b110) << 12) | ((5) << 7) | ((0b0001011) << 0))


    ebreak
