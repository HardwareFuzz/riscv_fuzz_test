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
li x16, 0x622440d782bcd7f0
li x17, 0x9f009371fe16ef57
li x18, 0xd6fefcaedce5213a
li x19, 0x21fd9ed503a37712
li x20, 0x27152aeb6b11765b
li x21, 0xb030de5a423eec55
li x22, 0xb3e94267665d1a95
li x23, 0x2f06af6470122e0e
li x24, 0xbd1132be72f6fe54
li x25, 0x9ddbc5a195c8792c
li x2, 0xed9dba91f4c85c10
fmv.d.x f16, x2
li x2, 0xb40edaa70fd98754
fmv.d.x f17, x2
li x2, 0x3ad7f76bfb307810
fmv.d.x f18, x2
li x2, 0x452d563db9632b9b
fmv.d.x f19, x2
li x2, 0x40d488dfb50b370a
fmv.d.x f20, x2
li x2, 0x3e77e1ca2dee2540
fmv.d.x f21, x2
li x2, 0x1472dad68f058e26
fmv.d.x f22, x2
li x2, 0x1870170e27c151b3
fmv.d.x f23, x2
li x2, 0x5830617f1554293f
fmv.d.x f24, x2
li x2, 0x8f6c1e835680b320
fmv.d.x f25, x2
li x3, 0x8fffffb8
li x4, 0x474e4af9acc93c13
sd x4, 0(x3)
li x4, 0x9331d7d7e7219703
sd x4, 8(x3)
li x4, 0xb5c5701ec398e5db
sd x4, 16(x3)
li x4, 0x39ff345727f6ab
sd x4, 24(x3)
li x4, 0xee0ffc6bba9c22a5
sd x4, 32(x3)
li x4, 0xee687651ea81598e
sd x4, 40(x3)
li x4, 0x27982f10dc4b48f0
sd x4, 48(x3)
li x4, 0xf870fe59f79aac9f
sd x4, 56(x3)
li x2, 0
li x3, 0
li x4, 0
li x2, 0x8fffffb8
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffb9
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffba
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffbb
li x3, 0x7f
sb x3, 0(x2)
li x2, 0x8fffffbc
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffbd
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffbe
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffbf
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc0
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc1
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc2
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc3
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc4
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc5
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc6
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc7
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc8
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc9
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffca
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffcb
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffcc
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffcd
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffce
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffcf
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffd0
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd1
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd2
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd3
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd4
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd5
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd6
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd7
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffd8
li x3, 0x3e
sb x3, 0(x2)
li x2, 0x8fffffd9
li x3, 0x59
sb x3, 0(x2)
li x2, 0x8fffffda
li x3, 0x35
sb x3, 0(x2)
li x2, 0x8fffffdb
li x3, 0xffffffffffffffef
sb x3, 0(x2)
li x2, 0x8fffffdc
li x3, 0x6b
sb x3, 0(x2)
li x2, 0x8fffffdd
li x3, 0xfffffffffffffffc
sb x3, 0(x2)
li x2, 0x8fffffde
li x3, 0xf
sb x3, 0(x2)
li x2, 0x8fffffdf
li x3, 0xffffffffffffffee
sb x3, 0(x2)
li x2, 0x8fffffe0
li x3, 0xffffffffffffff82
sb x3, 0(x2)
li x2, 0x8fffffe1
li x3, 0x4
sb x3, 0(x2)
li x2, 0x8fffffe2
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffe3
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffe4
li x3, 0x2
sb x3, 0(x2)
li x2, 0x8fffffe5
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffe6
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffe7
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffe8
li x3, 0x2
sb x3, 0(x2)
li x2, 0x8fffffe9
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffea
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffeb
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffec
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffed
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffee
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffef
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8ffffff0
li x3, 0x67
sb x3, 0(x2)
li x2, 0x8ffffff1
li x3, 0xffffffffffffffee
sb x3, 0(x2)
li x2, 0x8ffffff2
li x3, 0x40
sb x3, 0(x2)
li x2, 0x8ffffff3
li x3, 0x60
sb x3, 0(x2)
li x2, 0x8ffffff4
li x3, 0x59
sb x3, 0(x2)
li x2, 0x8ffffff5
li x3, 0xfffffffffffffffe
sb x3, 0(x2)
li x2, 0x8ffffff6
li x3, 0x70
sb x3, 0(x2)
li x2, 0x8ffffff7
li x3, 0xfffffffffffffff8
sb x3, 0(x2)
li x2, 0xffffffff7fc00000
fmv.d.x f16, x2
li x2, 0xffffffffffff7e00
fmv.d.x f17, x2
li x2, 0xffffffff7fc00000
fmv.d.x f18, x2
li x2, 0xffffffff7fc00000
fmv.d.x f19, x2
li x2, 0x7ff8000000000000
fmv.d.x f20, x2
li x2, 0xffffffffffff7e00
fmv.d.x f21, x2
li x2, 0xffffffffffff7e00
fmv.d.x f22, x2
li x2, 0xffffffff7fc00000
fmv.d.x f23, x2
li x2, 0xffffffffffff7e00
fmv.d.x f24, x2
li x2, 0xffffffffffff7e00
fmv.d.x f25, x2
li x2, 0x8fffffd7
li x3, 0x8ffffff0
li x4, 0x8fffffbc
li x16, 0x8000000000040000
li x17, 0x8000000000000000
li x18, 0x200000
li x19, 0x6040ee67
li x20, 0x7fffffff
li x21, 0x7fffffff
li x22, 0x7fffffffffffffff
li x23, 0xffffffffffffffff
li x24, 0x0
li x25, 0x807fffffff
amoand.w.aqrl x21, x20, (x4)
lw x17, 0(x4)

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