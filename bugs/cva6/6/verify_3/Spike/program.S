    .section .text
    .globl  _start

_start:
    la      t0, trap_handler
    csrw    mtvec, t0

    csrr    t0, mstatus
    li      t1, 0x00003000       # set FS field to Dirty (0b11) so FP regs usable
    or      t0, t0, t1
    csrw    mstatus, t0
    csrw    fcsr, x0             # clear floating-point status

    j       user_code

user_code:
csrr x19, mseccfg
csrr x19, pmpcfg0
csrr x19, pmpcfg2
csrr x19, pmpaddr0
csrr x19, pmpaddr1
csrr x19, pmpaddr2
csrr x19, pmpaddr3
csrr x19, pmpaddr4
csrr x19, pmpaddr5
csrr x19, pmpaddr6
csrr x19, pmpaddr7
li x2, 0x8fffffdc
li x3, 0x0
sb x3, 0(x2)
hlvx.hu x20, 0(x2)

exit:
    li      t0, 1                # report success
    la      t1, tohost
    sd      t0, 0(t1)
1:
    j       1b

    .align  2
trap_handler:
    csrr    t0, mepc             # faulting PC
    csrr    t1, mcause           # trap cause
    csrr    t4, mtval

    slli    t5, t1, 1            # strip interrupt bit
    srli    t1, t5, 1

    li      t2, 2                # default length assumes compressed
    li      t3, 2                # illegal instruction -> mtval holds encoding
    beq     t1, t3, use_mtval
    li      t3, 1                # instruction access fault
    beq     t1, t3, update_mepc
    li      t3, 12               # instruction page fault
    beq     t1, t3, update_mepc

    lhu     t4, 0(t0)
    j       decode_length

use_mtval:
    j       decode_length

decode_length:
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, compressed_len
    li      t2, 4                # standard 32-bit instruction
    j       update_mepc

compressed_len:
    li      t2, 2                # compressed instruction

update_mepc:
    add     t0, t0, t2           # skip offending instruction
    csrw    mepc, t0
    csrw    mcause, x0
    csrw    mtval, x0
    mret

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    .dword  0
fromhost:
    .dword  0