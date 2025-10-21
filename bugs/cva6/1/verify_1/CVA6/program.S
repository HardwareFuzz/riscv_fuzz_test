    .section .text
    .globl   _start

_start:
    la       t0, trap_handler
    csrw     mtvec, t0

    csrr     t0, mstatus
    li       t1, 0x00003000         # enable FPU (FS = 0b11)
    or       t0, t0, t1
    csrw     mstatus, t0
    csrw     fcsr, x0               # clear floating-point status

    j        user_code

user_code:
li x16, 0xaad12a195e10ba64
li x17, 0xfa201687be328eba
li x18, 0x7193b6d8bc37b1a
li x19, 0xa5de16e00d7066f9
li x20, 0x7e4685285857a0fb
li x21, 0xdb867fbdee0134e9
li x22, 0xc5cc88ec6415223a
li x23, 0xed29470c1ec4152c
li x24, 0xcf9f63fbc34a56dd
li x25, 0xf53067b10c4714df
li x2, 0x2b4600c8e6b6692f
fmv.d.x f16, x2
li x2, 0xfa02b1beba3e8674
fmv.d.x f17, x2
li x2, 0x1dfc2438f9203479
fmv.d.x f18, x2
li x2, 0xa10954ad81d93399
fmv.d.x f19, x2
li x2, 0xd8c7542e84877169
fmv.d.x f20, x2
li x2, 0xfcf14d2175ec8fdb
fmv.d.x f21, x2
li x2, 0xeef0102372fafe44
fmv.d.x f22, x2
li x2, 0x5a0e5d3772288b0a
fmv.d.x f23, x2
li x2, 0xdf980face8328d61
fmv.d.x f24, x2
li x2, 0x138f8808c50c3c59
fmv.d.x f25, x2
li x3, 0x8fffffb8
li x4, 0xdb8824f069e46ac6
sd x4, 0(x3)
li x4, 0xf9d3b967dd729ea7
sd x4, 8(x3)
li x4, 0x4fd757d093ecc5f4
sd x4, 16(x3)
li x4, 0x58613d2b80dd8cc9
sd x4, 24(x3)
li x4, 0xef70319ca494e537
sd x4, 32(x3)
li x4, 0x1f9dca6c35cc8ae3
sd x4, 40(x3)
li x4, 0x6b52184ce758bd46
sd x4, 48(x3)
li x4, 0x1b6d226baaf0bfb7
sd x4, 56(x3)
li x2, 0
li x3, 0
li x4, 0
li x2, 0x8fffffb8
li x3, 0xffffffffffffffc6
sb x3, 0(x2)
li x2, 0x8fffffb9
li x3, 0x6a
sb x3, 0(x2)
li x2, 0x8fffffba
li x3, 0xffffffffffffffe4
sb x3, 0(x2)
li x2, 0x8fffffbb
li x3, 0x69
sb x3, 0(x2)
li x2, 0x8fffffbc
li x3, 0xfffffffffffffff0
sb x3, 0(x2)
li x2, 0x8fffffbd
li x3, 0x24
sb x3, 0(x2)
li x2, 0x8fffffbe
li x3, 0xffffffffffffff88
sb x3, 0(x2)
li x2, 0x8fffffbf
li x3, 0xffffffffffffffdb
sb x3, 0(x2)
li x2, 0x8fffffc0
li x3, 0xffffffffffffffa7
sb x3, 0(x2)
li x2, 0x8fffffc1
li x3, 0xffffffffffffff9e
sb x3, 0(x2)
li x2, 0x8fffffc2
li x3, 0x72
sb x3, 0(x2)
li x2, 0x8fffffc3
li x3, 0xffffffffffffffdd
sb x3, 0(x2)
li x2, 0x8fffffc4
li x3, 0x67
sb x3, 0(x2)
li x2, 0x8fffffc5
li x3, 0xffffffffffffffb9
sb x3, 0(x2)
li x2, 0x8fffffc6
li x3, 0xffffffffffffffd3
sb x3, 0(x2)
li x2, 0x8fffffc7
li x3, 0xfffffffffffffff9
sb x3, 0(x2)
li x2, 0x8fffffc8
li x3, 0xfffffffffffffff4
sb x3, 0(x2)
li x2, 0x8fffffc9
li x3, 0xffffffffffffffc5
sb x3, 0(x2)
li x2, 0x8fffffca
li x3, 0xffffffffffffffec
sb x3, 0(x2)
li x2, 0x8fffffcb
li x3, 0xffffffffffffff93
sb x3, 0(x2)
li x2, 0x8fffffcc
li x3, 0xffffffffffffffd0
sb x3, 0(x2)
li x2, 0x8fffffcd
li x3, 0x57
sb x3, 0(x2)
li x2, 0x8fffffce
li x3, 0xffffffffffffffd7
sb x3, 0(x2)
li x2, 0x8fffffcf
li x3, 0x4f
sb x3, 0(x2)
li x2, 0x8fffffd0
li x3, 0xffffffffffffffc9
sb x3, 0(x2)
li x2, 0x8fffffd1
li x3, 0xffffffffffffff8c
sb x3, 0(x2)
li x2, 0x8fffffd2
li x3, 0xffffffffffffffdd
sb x3, 0(x2)
li x2, 0x8fffffd3
li x3, 0xffffffffffffff80
sb x3, 0(x2)
li x2, 0x8fffffd4
li x3, 0x2b
sb x3, 0(x2)
li x2, 0x8fffffd5
li x3, 0x3d
sb x3, 0(x2)
li x2, 0x8fffffd6
li x3, 0x61
sb x3, 0(x2)
li x2, 0x8fffffd7
li x3, 0x58
sb x3, 0(x2)
li x2, 0x8fffffd8
li x3, 0x37
sb x3, 0(x2)
li x2, 0x8fffffd9
li x3, 0xffffffffffffffe5
sb x3, 0(x2)
li x2, 0x8fffffda
li x3, 0xffffffffffffff94
sb x3, 0(x2)
li x2, 0x8fffffdb
li x3, 0xffffffffffffffa4
sb x3, 0(x2)
li x2, 0x8fffffdc
li x3, 0xffffffffffffff9c
sb x3, 0(x2)
li x2, 0x8fffffdd
li x3, 0x31
sb x3, 0(x2)
li x2, 0x8fffffde
li x3, 0x70
sb x3, 0(x2)
li x2, 0x8fffffdf
li x3, 0xffffffffffffffef
sb x3, 0(x2)
li x2, 0x8fffffe0
li x3, 0xffffffffffffffe3
sb x3, 0(x2)
li x2, 0x8fffffe1
li x3, 0xffffffffffffff8a
sb x3, 0(x2)
li x2, 0x8fffffe2
li x3, 0xffffffffffffffcc
sb x3, 0(x2)
li x2, 0x8fffffe3
li x3, 0x35
sb x3, 0(x2)
li x2, 0x8fffffe4
li x3, 0x6c
sb x3, 0(x2)
li x2, 0x8fffffe5
li x3, 0xffffffffffffffca
sb x3, 0(x2)
li x2, 0x8fffffe6
li x3, 0xffffffffffffff9d
sb x3, 0(x2)
li x2, 0x8fffffe7
li x3, 0x1f
sb x3, 0(x2)
li x2, 0x8fffffe8
li x3, 0x46
sb x3, 0(x2)
li x2, 0x8fffffe9
li x3, 0xffffffffffffffbd
sb x3, 0(x2)
li x2, 0x8fffffea
li x3, 0x58
sb x3, 0(x2)
li x2, 0x8fffffeb
li x3, 0xffffffffffffffe7
sb x3, 0(x2)
li x2, 0x8fffffec
li x3, 0x4c
sb x3, 0(x2)
li x2, 0x8fffffed
li x3, 0x18
sb x3, 0(x2)
li x2, 0x8fffffee
li x3, 0x52
sb x3, 0(x2)
li x2, 0x8fffffef
li x3, 0x6b
sb x3, 0(x2)
li x2, 0x8ffffff0
li x3, 0xffffffffffffffb7
sb x3, 0(x2)
li x2, 0x8ffffff1
li x3, 0xffffffffffffffbf
sb x3, 0(x2)
li x2, 0x8ffffff2
li x3, 0xfffffffffffffff0
sb x3, 0(x2)
li x2, 0x8ffffff3
li x3, 0xffffffffffffffaa
sb x3, 0(x2)
li x2, 0x8ffffff4
li x3, 0x6b
sb x3, 0(x2)
li x2, 0x8ffffff5
li x3, 0x22
sb x3, 0(x2)
li x2, 0x8ffffff6
li x3, 0x6d
sb x3, 0(x2)
li x2, 0x8ffffff7
li x3, 0x1b
sb x3, 0(x2)
li x2, 0x2b4600c8e6b6692f
fmv.d.x f16, x2
li x2, 0xfff0000000000000
fmv.d.x f17, x2
li x2, 0x43df91a14a1615e8
fmv.d.x f18, x2
li x2, 0xffffffffffff7e00
fmv.d.x f19, x2
li x2, 0xffffffff7fc00000
fmv.d.x f20, x2
li x2, 0xfcf14d2175ec8fdb
fmv.d.x f21, x2
li x2, 0xeef0102372fafe44
fmv.d.x f22, x2
li x2, 0xbff0000000000000
fmv.d.x f23, x2
li x2, 0xdf980face8328d61
fmv.d.x f24, x2
li x2, 0x138f8808c50c3c59
fmv.d.x f25, x2
li x2, 0x8ffffff0
li x3, 0x0
li x4, 0x8fffffc0
li x16, 0xe259af3d2b0b2a0b
li x17, 0xfffffdffffffdfff
li x18, 0x0
li x19, 0x0
li x20, 0x0
li x21, 0x0
li x22, 0x8000000000000000
li x23, 0xfffffffe
li x24, 0xfffffffe
li x25, 0xf53067b10c4714df
flt.h x23, f17, f19
addi x19, x23, 0

exit:
    li       t0, 1                  # always report success (exit code 0)
    la       t1, tohost
    sd       t0, 0(t1)
1:
    j        1b

    .align   2
trap_handler:
    csrr     t0, mepc               # offending PC
    csrr     t1, mcause             # trap cause
    slli     t5, t1, 1              # clear interrupt bit -> synchronous cause only
    srli     t1, t5, 1

    li       t2, 2                  # default length (compressed)
    li       t3, 2                  # illegal instruction -> mtval holds encoding
    beq      t1, t3, use_mtval
    li       t3, 1                  # instruction access fault
    beq      t1, t3, update_mepc
    li       t3, 12                 # instruction page fault
    beq      t1, t3, update_mepc

    lhu      t4, 0(t0)              # fetch lower half-word of instruction
    j        decode_length

use_mtval:
    csrr     t4, mtval              # mtval contains the faulting instruction

decode_length:
    andi     t4, t4, 3
    li       t3, 3
    bne      t4, t3, compressed_len
    li       t2, 4                  # standard 32-bit instruction
    j        update_mepc

compressed_len:
    li       t2, 2                  # compressed instruction

update_mepc:
    add      t0, t0, t2             # skip offending instruction
    csrw     mepc, t0
    csrw     mcause, x0
    csrw     mtval, x0
    csrw     mip, x0
    mret

    .section .tohost,"aw",@progbits
    .align   6
    .globl   tohost
    .globl   fromhost
tohost:
    .dword  0
fromhost:
    .dword  0
