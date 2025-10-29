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
li x16, 0x9a7be46c6799b4b8
li x17, 0xd48c6b772dacb6a4
li x18, 0x23d7108f588a46fb
li x19, 0x1172a12d34f5819b
li x20, 0x17fbdca72f907c83
li x21, 0xae93fe23b116b656
li x22, 0x514747595952989a
li x23, 0xdcee9441a09a9049
li x24, 0x263deccb189263a3
li x25, 0xd766ffe0c94708a3
li x2, 0x7702acd970226fde
fmv.d.x f16, x2
li x2, 0xbb9be674f06ffce6
fmv.d.x f17, x2
li x2, 0x7afbbb06cdbf2cbd
fmv.d.x f18, x2
li x2, 0x8afbccb1599b6972
fmv.d.x f19, x2
li x2, 0xec30672ba791868c
fmv.d.x f20, x2
li x2, 0x5ab1cdfc1782e63c
fmv.d.x f21, x2
li x2, 0xf001201fd97d8fca
fmv.d.x f22, x2
li x2, 0xe0e3d194a80a849c
fmv.d.x f23, x2
li x2, 0x5cfc0534310e534
fmv.d.x f24, x2
li x2, 0xb990a6aa01e36f45
fmv.d.x f25, x2
li x3, 0x8fffffb8
li x4, 0x3e13e8a95495272f
sd x4, 0(x3)
li x4, 0x49b969771e4da769
sd x4, 8(x3)
li x4, 0x9053b62d6485423b
sd x4, 16(x3)
li x4, 0x9acb2a125f328169
sd x4, 24(x3)
li x4, 0x3eb0b00475608533
sd x4, 32(x3)
li x4, 0x78bc20010aa09865
sd x4, 40(x3)
li x4, 0xba6d337881a1c8e7
sd x4, 48(x3)
li x4, 0x186bbfcd4175c587
sd x4, 56(x3)
li x2, 0
li x3, 0
li x4, 0
li x2, 0x8fffffb8
li x3, 0x2f
sb x3, 0(x2)
li x2, 0x8fffffb9
li x3, 0x27
sb x3, 0(x2)
li x2, 0x8fffffba
li x3, 0xffffffffffffff95
sb x3, 0(x2)
li x2, 0x8fffffbb
li x3, 0x54
sb x3, 0(x2)
li x2, 0x8fffffbc
li x3, 0xffffffffffffffa9
sb x3, 0(x2)
li x2, 0x8fffffbd
li x3, 0xffffffffffffffe8
sb x3, 0(x2)
li x2, 0x8fffffbe
li x3, 0x13
sb x3, 0(x2)
li x2, 0x8fffffbf
li x3, 0x3e
sb x3, 0(x2)
li x2, 0x8fffffc0
li x3, 0x69
sb x3, 0(x2)
li x2, 0x8fffffc1
li x3, 0xffffffffffffffa7
sb x3, 0(x2)
li x2, 0x8fffffc2
li x3, 0x4d
sb x3, 0(x2)
li x2, 0x8fffffc3
li x3, 0x1e
sb x3, 0(x2)
li x2, 0x8fffffc4
li x3, 0x77
sb x3, 0(x2)
li x2, 0x8fffffc5
li x3, 0x69
sb x3, 0(x2)
li x2, 0x8fffffc6
li x3, 0xffffffffffffffb9
sb x3, 0(x2)
li x2, 0x8fffffc7
li x3, 0x49
sb x3, 0(x2)
li x2, 0x8fffffc8
li x3, 0x3b
sb x3, 0(x2)
li x2, 0x8fffffc9
li x3, 0x42
sb x3, 0(x2)
li x2, 0x8fffffca
li x3, 0xffffffffffffff85
sb x3, 0(x2)
li x2, 0x8fffffcb
li x3, 0x64
sb x3, 0(x2)
li x2, 0x8fffffcc
li x3, 0x2d
sb x3, 0(x2)
li x2, 0x8fffffcd
li x3, 0xffffffffffffffb6
sb x3, 0(x2)
li x2, 0x8fffffce
li x3, 0x53
sb x3, 0(x2)
li x2, 0x8fffffcf
li x3, 0xffffffffffffff90
sb x3, 0(x2)
li x2, 0x8fffffd0
li x3, 0x69
sb x3, 0(x2)
li x2, 0x8fffffd1
li x3, 0xffffffffffffff81
sb x3, 0(x2)
li x2, 0x8fffffd2
li x3, 0x32
sb x3, 0(x2)
li x2, 0x8fffffd3
li x3, 0x5f
sb x3, 0(x2)
li x2, 0x8fffffd4
li x3, 0xffffffffffffffe9
sb x3, 0(x2)
li x2, 0x8fffffd5
li x3, 0x6c
sb x3, 0(x2)
li x2, 0x8fffffd6
li x3, 0x41
sb x3, 0(x2)
li x2, 0x8fffffd7
li x3, 0xffffffffffffffc2
sb x3, 0(x2)
li x2, 0x8fffffd8
li x3, 0x33
sb x3, 0(x2)
li x2, 0x8fffffd9
li x3, 0xffffffffffffff85
sb x3, 0(x2)
li x2, 0x8fffffda
li x3, 0x60
sb x3, 0(x2)
li x2, 0x8fffffdb
li x3, 0x75
sb x3, 0(x2)
li x2, 0x8fffffdc
li x3, 0x4
sb x3, 0(x2)
li x2, 0x8fffffdd
li x3, 0xffffffffffffffb0
sb x3, 0(x2)
li x2, 0x8fffffde
li x3, 0xffffffffffffffb0
sb x3, 0(x2)
li x2, 0x8fffffdf
li x3, 0x3e
sb x3, 0(x2)
li x2, 0x8fffffe0
li x3, 0x65
sb x3, 0(x2)
li x2, 0x8fffffe1
li x3, 0xffffffffffffff98
sb x3, 0(x2)
li x2, 0x8fffffe2
li x3, 0xffffffffffffffa0
sb x3, 0(x2)
li x2, 0x8fffffe3
li x3, 0xa
sb x3, 0(x2)
li x2, 0x8fffffe4
li x3, 0x1
sb x3, 0(x2)
li x2, 0x8fffffe5
li x3, 0x20
sb x3, 0(x2)
li x2, 0x8fffffe6
li x3, 0xffffffffffffffbc
sb x3, 0(x2)
li x2, 0x8fffffe7
li x3, 0x78
sb x3, 0(x2)
li x2, 0x8fffffe8
li x3, 0xffffffffffffffe7
sb x3, 0(x2)
li x2, 0x8fffffe9
li x3, 0xffffffffffffffc8
sb x3, 0(x2)
li x2, 0x8fffffea
li x3, 0xffffffffffffffa1
sb x3, 0(x2)
li x2, 0x8fffffeb
li x3, 0xffffffffffffff81
sb x3, 0(x2)
li x2, 0x8fffffec
li x3, 0x78
sb x3, 0(x2)
li x2, 0x8fffffed
li x3, 0x33
sb x3, 0(x2)
li x2, 0x8fffffee
li x3, 0x6d
sb x3, 0(x2)
li x2, 0x8fffffef
li x3, 0xffffffffffffffba
sb x3, 0(x2)
li x2, 0x8ffffff0
li x3, 0xffffffffffffff87
sb x3, 0(x2)
li x2, 0x8ffffff1
li x3, 0xffffffffffffffc5
sb x3, 0(x2)
li x2, 0x8ffffff2
li x3, 0x75
sb x3, 0(x2)
li x2, 0x8ffffff3
li x3, 0x41
sb x3, 0(x2)
li x2, 0x8ffffff4
li x3, 0xffffffffffffffcd
sb x3, 0(x2)
li x2, 0x8ffffff5
li x3, 0xffffffffffffffbf
sb x3, 0(x2)
li x2, 0x8ffffff6
li x3, 0x6b
sb x3, 0(x2)
li x2, 0x8ffffff7
li x3, 0x18
sb x3, 0(x2)
li x2, 0xc3c2fc36a9be4b00
fmv.d.x f16, x2
li x2, 0xbb9be674f06ffce6
fmv.d.x f17, x2
li x2, 0x7ff8000000000000
fmv.d.x f18, x2
li x2, 0xffffffffffff7e00
fmv.d.x f19, x2
li x2, 0xec30672ba791868c
fmv.d.x f20, x2
li x2, 0xffffffffffff7c00
fmv.d.x f21, x2
li x2, 0xffffffffffff7e00
fmv.d.x f22, x2
li x2, 0xffffffffffff7e00
fmv.d.x f23, x2
li x2, 0x5cfc0534310e534
fmv.d.x f24, x2
li x2, 0xffffffffffff7e00
fmv.d.x f25, x2
li x2, 0x8fffffd5
li x3, 0x8fffffc6
li x4, 0x8fffffcc
li x16, 0xda0792ad9cd5ae3a
li x17, 0xf766ffe0c94708a3
li x18, 0x2
li x19, 0xd48c6b772dacb6a4
li x20, 0xf817e3f2b1d1f9d0
li x21, 0x0
li x22, 0xd48c6b772dacb6a4
li x23, 0xda0792ac8369ffb2
li x24, 0x9a7be46f8cb5d744
li x25, 0xd766ffe0c94708a3
amominu.w.aq x21, x16, (x4)
lw x17, 0(x4)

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
