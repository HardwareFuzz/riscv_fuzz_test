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
li x16, 0x251f04bec09fb0d2
li x17, 0x318f1075164148aa
li x18, 0x27cf19ef1fa87722
li x19, 0x26034feb2d14db3
li x20, 0x8a2b59e5a5d4c372
li x21, 0xb9407981c6e08521
li x22, 0x3a8a507935f8c96
li x23, 0xd3451a2330f25cdd
li x24, 0x40b540d5b9779fbb
li x25, 0xf6b11121d6b47a0f
li x2, 0x4685f6523ff42e7f
fmv.d.x f16, x2
li x2, 0xe560c63c1dcbbbff
fmv.d.x f17, x2
li x2, 0x7d68b7989cec1400
fmv.d.x f18, x2
li x2, 0xbda9dfa5a2da9e93
fmv.d.x f19, x2
li x2, 0xfd5628e0aebee33e
fmv.d.x f20, x2
li x2, 0x406a941c8ba9b90f
fmv.d.x f21, x2
li x2, 0x3841698c159619c4
fmv.d.x f22, x2
li x2, 0xd45c117863eba64e
fmv.d.x f23, x2
li x2, 0x2a4cda9ec5380ad4
fmv.d.x f24, x2
li x2, 0xfffa505182bf94a
fmv.d.x f25, x2
li x3, 0x8fffffb8
li x4, 0xb1f88bcd088e508d
sd x4, 0(x3)
li x4, 0x117f534f175841
sd x4, 8(x3)
li x4, 0xf6313544d9aed892
sd x4, 16(x3)
li x4, 0x92f57033d50652f9
sd x4, 24(x3)
li x4, 0x6cc027978836ba0
sd x4, 32(x3)
li x4, 0xc08009b140baf211
sd x4, 40(x3)
li x4, 0x9bd665adddc9ee74
sd x4, 48(x3)
li x4, 0x5e0caea85e2a3845
sd x4, 56(x3)
li x2, 0
li x3, 0
li x4, 0
li x2, 0x8fffffb8
li x3, 0xffffffffffffff8d
sb x3, 0(x2)
li x2, 0x8fffffb9
li x3, 0x50
sb x3, 0(x2)
li x2, 0x8fffffba
li x3, 0xffffffffffffff8e
sb x3, 0(x2)
li x2, 0x8fffffbb
li x3, 0x8
sb x3, 0(x2)
li x2, 0x8fffffbc
li x3, 0xffffffffffffffcd
sb x3, 0(x2)
li x2, 0x8fffffbd
li x3, 0xffffffffffffff8b
sb x3, 0(x2)
li x2, 0x8fffffbe
li x3, 0xfffffffffffffff8
sb x3, 0(x2)
li x2, 0x8fffffbf
li x3, 0xffffffffffffffb1
sb x3, 0(x2)
li x2, 0x8fffffc0
li x3, 0x41
sb x3, 0(x2)
li x2, 0x8fffffc1
li x3, 0x58
sb x3, 0(x2)
li x2, 0x8fffffc2
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc3
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc4
li x3, 0x53
sb x3, 0(x2)
li x2, 0x8fffffc5
li x3, 0x7f
sb x3, 0(x2)
li x2, 0x8fffffc6
li x3, 0x11
sb x3, 0(x2)
li x2, 0x8fffffc7
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffc8
li x3, 0xffffffffffffff92
sb x3, 0(x2)
li x2, 0x8fffffc9
li x3, 0xffffffffffffffd8
sb x3, 0(x2)
li x2, 0x8fffffca
li x3, 0xffffffffffffffae
sb x3, 0(x2)
li x2, 0x8fffffcb
li x3, 0xffffffffffffffd9
sb x3, 0(x2)
li x2, 0x8fffffcc
li x3, 0x44
sb x3, 0(x2)
li x2, 0x8fffffcd
li x3, 0x35
sb x3, 0(x2)
li x2, 0x8fffffce
li x3, 0x31
sb x3, 0(x2)
li x2, 0x8fffffcf
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffd0
li x3, 0xfffffffffffffff9
sb x3, 0(x2)
li x2, 0x8fffffd1
li x3, 0x52
sb x3, 0(x2)
li x2, 0x8fffffd2
li x3, 0x6
sb x3, 0(x2)
li x2, 0x8fffffd3
li x3, 0xffffffffffffffd5
sb x3, 0(x2)
li x2, 0x8fffffd4
li x3, 0x33
sb x3, 0(x2)
li x2, 0x8fffffd5
li x3, 0x70
sb x3, 0(x2)
li x2, 0x8fffffd6
li x3, 0xfffffffffffffff5
sb x3, 0(x2)
li x2, 0x8fffffd7
li x3, 0xffffffffffffff92
sb x3, 0(x2)
li x2, 0x8fffffd8
li x3, 0xffffffffffffffa0
sb x3, 0(x2)
li x2, 0x8fffffd9
li x3, 0x6b
sb x3, 0(x2)
li x2, 0x8fffffda
li x3, 0xffffffffffffff83
sb x3, 0(x2)
li x2, 0x8fffffdb
li x3, 0x78
sb x3, 0(x2)
li x2, 0x8fffffdc
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffdd
li x3, 0xffffffffffffffff
sb x3, 0(x2)
li x2, 0x8fffffde
li x3, 0xffffffffffffffcc
sb x3, 0(x2)
li x2, 0x8fffffdf
li x3, 0x6
sb x3, 0(x2)
li x2, 0x8fffffe0
li x3, 0x11
sb x3, 0(x2)
li x2, 0x8fffffe1
li x3, 0xfffffffffffffff2
sb x3, 0(x2)
li x2, 0x8fffffe2
li x3, 0xffffffffffffffba
sb x3, 0(x2)
li x2, 0x8fffffe3
li x3, 0x40
sb x3, 0(x2)
li x2, 0x8fffffe4
li x3, 0xffffffffffffffb1
sb x3, 0(x2)
li x2, 0x8fffffe5
li x3, 0x9
sb x3, 0(x2)
li x2, 0x8fffffe6
li x3, 0xffffffffffffff80
sb x3, 0(x2)
li x2, 0x8fffffe7
li x3, 0xffffffffffffffc0
sb x3, 0(x2)
li x2, 0x8fffffe8
li x3, 0x74
sb x3, 0(x2)
li x2, 0x8fffffe9
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8fffffea
li x3, 0xffffffffffffffc9
sb x3, 0(x2)
li x2, 0x8fffffeb
li x3, 0xffffffffffffffdd
sb x3, 0(x2)
li x2, 0x8fffffec
li x3, 0xffffffffffffffad
sb x3, 0(x2)
li x2, 0x8fffffed
li x3, 0x65
sb x3, 0(x2)
li x2, 0x8fffffee
li x3, 0xffffffffffffffd6
sb x3, 0(x2)
li x2, 0x8fffffef
li x3, 0x0
sb x3, 0(x2)
li x2, 0x8ffffff0
li x3, 0x45
sb x3, 0(x2)
li x2, 0x8ffffff1
li x3, 0x38
sb x3, 0(x2)
li x2, 0x8ffffff2
li x3, 0x2a
sb x3, 0(x2)
li x2, 0x8ffffff3
li x3, 0x5e
sb x3, 0(x2)
li x2, 0x8ffffff4
li x3, 0xffffffffffffffa8
sb x3, 0(x2)
li x2, 0x8ffffff5
li x3, 0xffffffffffffffae
sb x3, 0(x2)
li x2, 0x8ffffff6
li x3, 0xc
sb x3, 0(x2)
li x2, 0x8ffffff7
li x3, 0x5e
sb x3, 0(x2)
li x2, 0xffffffff7fc00000
fmv.d.x f16, x2
li x2, 0x7ff8000000000000
fmv.d.x f17, x2
li x2, 0xffffffffffff7e00
fmv.d.x f18, x2
li x2, 0xffffffffffff4600
fmv.d.x f19, x2
li x2, 0xffffffffffff0000
fmv.d.x f20, x2
li x2, 0xffffffffffc00000
fmv.d.x f21, x2
li x2, 0xffffffff00000000
fmv.d.x f22, x2
li x2, 0xffffffff50800000
fmv.d.x f23, x2
li x2, 0xffffffff40c00000
fmv.d.x f24, x2
li x2, 0x7fffffffffff7e00
fmv.d.x f25, x2
li x2, 0x8fffffe3
li x3, 0x8fffffc8
li x4, 0x8fffffcd
li x16, 0xffffff80
li x17, 0x0
li x18, 0x0
li x19, 0x0
li x20, 0x0
li x21, 0x1fffffe00
li x22, 0x400
li x23, 0x1fffffe01
li x24, 0x0
li x25, 0x0
sw x17, 0(x3)
amomaxu.w.rl x16, x23, (x3)
lw x17, 0(x3)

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
