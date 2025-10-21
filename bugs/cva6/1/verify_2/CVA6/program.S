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
li x16, 0xe642214d85330a30
li x17, 0xa83f10c0efbbb067
li x18, 0xaffe4438116e0091
li x19, 0xdf9dad12b2fd63f0
li x20, 0x75555d3fc32c14f9
li x21, 0x45dd64285319dd2d
li x22, 0x813be3009eb338f
li x23, 0xdb8731f7cf17e2eb
li x24, 0xe9bc2ef2d8a2f525
li x25, 0xf09ed16216d01f19
li x2, 0xda2adea20640a7bf
fmv.d.x f16, x2
li x2, 0xe78bf0d82dd7aa72
fmv.d.x f17, x2
li x2, 0xadf4a72d3abbcacf
fmv.d.x f18, x2
li x2, 0x2694461fe6f9a0da
fmv.d.x f19, x2
li x2, 0x346cd9a6a9c41c6a
fmv.d.x f20, x2
li x2, 0xf9ba27b3efbdabb1
fmv.d.x f21, x2
li x2, 0x8c62049acefada5e
fmv.d.x f22, x2
li x2, 0xa2414a840ee3c041
fmv.d.x f23, x2
li x2, 0x664a703f0c3c3eed
fmv.d.x f24, x2
li x2, 0x79a0491b4db35065
fmv.d.x f25, x2
li x3, 0x8fffffb8
li x4, 0xdfec05392f46f140
sd x4, 0(x3)
li x4, 0xb149fba7b1d6ded5
sd x4, 8(x3)
li x4, 0xd2c32a2d0c31c565
sd x4, 16(x3)
li x4, 0xd11d0727cc743eb6
sd x4, 24(x3)
li x4, 0x9ca06dc46219d744
sd x4, 32(x3)
li x4, 0x4cfe39ee1f287251
sd x4, 40(x3)
li x4, 0x530e07d3d99259d6
sd x4, 48(x3)
li x4, 0x8be08706ebc8f160
sd x4, 56(x3)
li x2, 0
li x3, 0
li x4, 0
li x2, 0x8fffffb8
li x3, 0x40
sb x3, 0(x2)
li x2, 0x8fffffb9
li x3, 0xfffffffffffffff1
sb x3, 0(x2)
li x2, 0x8fffffba
li x3, 0x46
sb x3, 0(x2)
li x2, 0x8fffffbb
li x3, 0x2f
sb x3, 0(x2)
li x2, 0x8fffffbc
li x3, 0x39
sb x3, 0(x2)
li x2, 0x8fffffbd
li x3, 0x5
sb x3, 0(x2)
li x2, 0x8fffffbe
li x3, 0xffffffffffffffec
sb x3, 0(x2)
li x2, 0x8fffffbf
li x3, 0xffffffffffffffdf
sb x3, 0(x2)
li x2, 0x8fffffc0
li x3, 0xffffffffffffffd5
sb x3, 0(x2)
li x2, 0x8fffffc1
li x3, 0xffffffffffffffde
sb x3, 0(x2)
li x2, 0x8fffffc2
li x3, 0xffffffffffffffd6
sb x3, 0(x2)
li x2, 0x8fffffc3
li x3, 0xffffffffffffffb1
sb x3, 0(x2)
li x2, 0x8fffffc4
li x3, 0xffffffffffffffa7
sb x3, 0(x2)
li x2, 0x8fffffc5
li x3, 0xfffffffffffffffb
sb x3, 0(x2)
li x2, 0x8fffffc6
li x3, 0x49
sb x3, 0(x2)
li x2, 0x8fffffc7
li x3, 0xffffffffffffffb1
sb x3, 0(x2)
li x2, 0x8fffffc8
li x3, 0x65
sb x3, 0(x2)
li x2, 0x8fffffc9
li x3, 0xffffffffffffffc5
sb x3, 0(x2)
li x2, 0x8fffffca
li x3, 0x31
sb x3, 0(x2)
li x2, 0x8fffffcb
li x3, 0xc
sb x3, 0(x2)
li x2, 0x8fffffcc
li x3, 0x2d
sb x3, 0(x2)
li x2, 0x8fffffcd
li x3, 0x2a
sb x3, 0(x2)
li x2, 0x8fffffce
li x3, 0xffffffffffffffc3
sb x3, 0(x2)
li x2, 0x8fffffcf
li x3, 0xffffffffffffffd2
sb x3, 0(x2)
li x2, 0x8fffffd0
li x3, 0xffffffffffffffb6
sb x3, 0(x2)
li x2, 0x8fffffd1
li x3, 0x3e
sb x3, 0(x2)
li x2, 0x8fffffd2
li x3, 0x74
sb x3, 0(x2)
li x2, 0x8fffffd3
li x3, 0xffffffffffffffcc
sb x3, 0(x2)
li x2, 0x8fffffd4
li x3, 0x27
sb x3, 0(x2)
li x2, 0x8fffffd5
li x3, 0x7
sb x3, 0(x2)
li x2, 0x8fffffd6
li x3, 0x1d
sb x3, 0(x2)
li x2, 0x8fffffd7
li x3, 0xffffffffffffffd1
sb x3, 0(x2)
li x2, 0x8fffffd8
li x3, 0x44
sb x3, 0(x2)
li x2, 0x8fffffd9
li x3, 0xffffffffffffffd7
sb x3, 0(x2)
li x2, 0x8fffffda
li x3, 0x19
sb x3, 0(x2)
li x2, 0x8fffffdb
li x3, 0x62
sb x3, 0(x2)
li x2, 0x8fffffdc
li x3, 0xffffffffffffffc4
sb x3, 0(x2)
li x2, 0x8fffffdd
li x3, 0x6d
sb x3, 0(x2)
li x2, 0x8fffffde
li x3, 0xffffffffffffffa0
sb x3, 0(x2)
li x2, 0x8fffffdf
li x3, 0xffffffffffffff9c
sb x3, 0(x2)
li x2, 0x8fffffe0
li x3, 0x51
sb x3, 0(x2)
li x2, 0x8fffffe1
li x3, 0x72
sb x3, 0(x2)
li x2, 0x8fffffe2
li x3, 0x28
sb x3, 0(x2)
li x2, 0x8fffffe3
li x3, 0x1f
sb x3, 0(x2)
li x2, 0x8fffffe4
li x3, 0xffffffffffffffee
sb x3, 0(x2)
li x2, 0x8fffffe5
li x3, 0x39
sb x3, 0(x2)
li x2, 0x8fffffe6
li x3, 0xfffffffffffffffe
sb x3, 0(x2)
li x2, 0x8fffffe7
li x3, 0x4c
sb x3, 0(x2)
li x2, 0x8fffffe8
li x3, 0xffffffffffffffd6
sb x3, 0(x2)
li x2, 0x8fffffe9
li x3, 0x59
sb x3, 0(x2)
li x2, 0x8fffffea
li x3, 0xffffffffffffff92
sb x3, 0(x2)
li x2, 0x8fffffeb
li x3, 0xffffffffffffffd9
sb x3, 0(x2)
li x2, 0x8fffffec
li x3, 0xffffffffffffffd3
sb x3, 0(x2)
li x2, 0x8fffffed
li x3, 0x7
sb x3, 0(x2)
li x2, 0x8fffffee
li x3, 0xe
sb x3, 0(x2)
li x2, 0x8fffffef
li x3, 0x53
sb x3, 0(x2)
li x2, 0x8ffffff0
li x3, 0x60
sb x3, 0(x2)
li x2, 0x8ffffff1
li x3, 0xfffffffffffffff1
sb x3, 0(x2)
li x2, 0x8ffffff2
li x3, 0xffffffffffffffc8
sb x3, 0(x2)
li x2, 0x8ffffff3
li x3, 0xffffffffffffffeb
sb x3, 0(x2)
li x2, 0x8ffffff4
li x3, 0x6
sb x3, 0(x2)
li x2, 0x8ffffff5
li x3, 0xffffffffffffff87
sb x3, 0(x2)
li x2, 0x8ffffff6
li x3, 0xffffffffffffffe0
sb x3, 0(x2)
li x2, 0x8ffffff7
li x3, 0xffffffffffffff8b
sb x3, 0(x2)
li x2, 0x7ff8000000000000
fmv.d.x f16, x2
li x2, 0xffffffffffff7e00
fmv.d.x f17, x2
li x2, 0xadf4a72d3abbcacf
fmv.d.x f18, x2
li x2, 0x7ff8000000000000
fmv.d.x f19, x2
li x2, 0x346cd9a6a9c41c6a
fmv.d.x f20, x2
li x2, 0xffffffff7fc00000
fmv.d.x f21, x2
li x2, 0x8c62049acefada5e
fmv.d.x f22, x2
li x2, 0x664a703f0c3c3eed
fmv.d.x f23, x2
li x2, 0xf9a0491b4db35064
fmv.d.x f24, x2
li x2, 0xffffffffffff7e00
fmv.d.x f25, x2
li x2, 0x8fffffdc
li x3, 0x8fffffc5
li x4, 0x8fffffc4
li x16, 0x0
li x17, 0x0
li x18, 0x72a
li x19, 0xdf9dad12b2fd63f0
li x20, 0x1b
li x21, 0xfffffffffffff8ca
li x22, 0x0
li x23, 0xdf9dad12b2fd63f0
li x24, 0x72a
li x25, 0x1
fcvt.wu.h x21, f18, dyn
addi x19, x21, 0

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
