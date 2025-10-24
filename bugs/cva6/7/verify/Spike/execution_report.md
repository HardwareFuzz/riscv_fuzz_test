# Spike 执行输出详细报告

## 📋 基本信息

| 项目 | 值 |
|------|-----|
| RISC-V 实现 | Spike |
| ISA 基础 | Rv64 |
| 指令总数 | 278 |
| 异常总数 | 0 |
| 用户内存范围 | 0x0000000080002000 - 0x000000008fffffff |

## 📊 执行轨迹汇总

> 内存上文中的地址以 0 基偏移显示，相对于用户内存起始地址。

| 指令索引 | 指令 | 造成的变化 | 寄存器上文 | 内存上文 | 异常 |
|---------|------|-----------|------------|------------|------|
| 0 | `li x16, 0x251f04bec09fb0d2` | x16:?→0x251f04bec09fb0d2 | - | - |
| 1 | `li x17, 0x318f1075164148aa` | x17:?→0x318f1075164148aa | - | - |
| 2 | `li x18, 0x27cf19ef1fa87722` | x18:?→0x27cf19ef1fa87722 | - | - |
| 3 | `li x19, 0x26034feb2d14db3` | x19:?→0x26034feb2d14db3 | - | - |
| 4 | `li x20, 0x8a2b59e5a5d4c372` | x20:?→0x8a2b59e5a5d4c372 | - | - |
| 5 | `li x21, 0xb9407981c6e08521` | x21:?→0xb9407981c6e08521 | - | - |
| 6 | `li x22, 0x3a8a507935f8c96` | x22:?→0x3a8a507935f8c96 | - | - |
| 7 | `li x23, 0xd3451a2330f25cdd` | x23:?→0xd3451a2330f25cdd | - | - |
| 8 | `li x24, 0x40b540d5b9779fbb` | x24:?→0x40b540d5b9779fbb | - | - |
| 9 | `li x25, 0xf6b11121d6b47a0f` | x25:?→0xf6b11121d6b47a0f | - | - |
| 10 | `li x2, 0x4685f6523ff42e7f` | x2:?→0x4685f6523ff42e7f | - | - |
| 11 | `fmv.d.x f16, x2` | f16:?→0x4685f6523ff42e7f | x2=0x4685f6523ff42e7f | - |
| 12 | `li x2, 0xe560c63c1dcbbbff` | x2:0x4685f6523ff42e7f→0xe560c63c1dcbbbff | x2=0x4685f6523ff42e7f | - |
| 13 | `fmv.d.x f17, x2` | f17:?→0xe560c63c1dcbbbff | x2=0xe560c63c1dcbbbff | - |
| 14 | `li x2, 0x7d68b7989cec1400` | x2:0xe560c63c1dcbbbff→0x7d68b7989cec1400 | x2=0xe560c63c1dcbbbff | - |
| 15 | `fmv.d.x f18, x2` | f18:?→0x7d68b7989cec1400 | x2=0x7d68b7989cec1400 | - |
| 16 | `li x2, 0xbda9dfa5a2da9e93` | x2:0x7d68b7989cec1400→0xbda9dfa5a2da9e93 | x2=0x7d68b7989cec1400 | - |
| 17 | `fmv.d.x f19, x2` | f19:?→0xbda9dfa5a2da9e93 | x2=0xbda9dfa5a2da9e93 | - |
| 18 | `li x2, 0xfd5628e0aebee33e` | x2:0xbda9dfa5a2da9e93→0xfd5628e0aebee33e | x2=0xbda9dfa5a2da9e93 | - |
| 19 | `fmv.d.x f20, x2` | f20:?→0xfd5628e0aebee33e | x2=0xfd5628e0aebee33e | - |
| 20 | `li x2, 0x406a941c8ba9b90f` | x2:0xfd5628e0aebee33e→0x406a941c8ba9b90f | x2=0xfd5628e0aebee33e | - |
| 21 | `fmv.d.x f21, x2` | f21:?→0x406a941c8ba9b90f | x2=0x406a941c8ba9b90f | - |
| 22 | `li x2, 0x3841698c159619c4` | x2:0x406a941c8ba9b90f→0x3841698c159619c4 | x2=0x406a941c8ba9b90f | - |
| 23 | `fmv.d.x f22, x2` | f22:?→0x3841698c159619c4 | x2=0x3841698c159619c4 | - |
| 24 | `li x2, 0xd45c117863eba64e` | x2:0x3841698c159619c4→0xd45c117863eba64e | x2=0x3841698c159619c4 | - |
| 25 | `fmv.d.x f23, x2` | f23:?→0xd45c117863eba64e | x2=0xd45c117863eba64e | - |
| 26 | `li x2, 0x2a4cda9ec5380ad4` | x2:0xd45c117863eba64e→0x2a4cda9ec5380ad4 | x2=0xd45c117863eba64e | - |
| 27 | `fmv.d.x f24, x2` | f24:?→0x2a4cda9ec5380ad4 | x2=0x2a4cda9ec5380ad4 | - |
| 28 | `li x2, 0xfffa505182bf94a` | x2:0x2a4cda9ec5380ad4→0xfffa505182bf94a | x2=0x2a4cda9ec5380ad4 | - |
| 29 | `fmv.d.x f25, x2` | f25:?→0xfffa505182bf94a | x2=0xfffa505182bf94a | - |
| 30 | `li x3, 0x8fffffb8` | x3:?→0x8fffffb8 | - | - |
| 31 | `li x4, 0xb1f88bcd088e508d` | x4:?→0xb1f88bcd088e508d | - | - |
| 32 | `sd x4, 0(x3)` | mem([0x8fffffb8]:?→0x8d,[0x8fffffb9]:?→0x50,[0x8fffffba]:?→0x8e,[0x8fffffbb]:?→0x08,[0x8fffffbc]:?→0xcd,[0x8fffffbd]:?→0x8b,[0x8fffffbe]:?→0xf8,[0x8fffffbf]:?→0xb1) | x4=0xb1f88bcd088e508d, x3=0x8fffffb8 | - |
| 33 | `li x4, 0x117f534f175841` | x4:0xb1f88bcd088e508d→0x117f534f175841 | x4=0xb1f88bcd088e508d | - |
| 34 | `sd x4, 8(x3)` | mem([0x8fffffc0]:?→0x41,[0x8fffffc1]:?→0x58,[0x8fffffc2]:?→0x17,[0x8fffffc3]:?→0x4f,[0x8fffffc4]:?→0x53,[0x8fffffc5]:?→0x7f,[0x8fffffc6]:?→0x11,[0x8fffffc7]:?→0x00) | x4=0x117f534f175841, x3=0x8fffffb8 | - |
| 35 | `li x4, 0xf6313544d9aed892` | x4:0x117f534f175841→0xf6313544d9aed892 | x4=0x117f534f175841 | - |
| 36 | `sd x4, 16(x3)` | mem([0x8fffffc8]:?→0x92,[0x8fffffc9]:?→0xd8,[0x8fffffca]:?→0xae,[0x8fffffcb]:?→0xd9,[0x8fffffcc]:?→0x44,[0x8fffffcd]:?→0x35,[0x8fffffce]:?→0x31,[0x8fffffcf]:?→0xf6) | x4=0xf6313544d9aed892, x3=0x8fffffb8 | - |
| 37 | `li x4, 0x92f57033d50652f9` | x4:0xf6313544d9aed892→0x92f57033d50652f9 | x4=0xf6313544d9aed892 | - |
| 38 | `sd x4, 24(x3)` | mem([0x8fffffd0]:?→0xf9,[0x8fffffd1]:?→0x52,[0x8fffffd2]:?→0x06,[0x8fffffd3]:?→0xd5,[0x8fffffd4]:?→0x33,[0x8fffffd5]:?→0x70,[0x8fffffd6]:?→0xf5,[0x8fffffd7]:?→0x92) | x4=0x92f57033d50652f9, x3=0x8fffffb8 | - |
| 39 | `li x4, 0x6cc027978836ba0` | x4:0x92f57033d50652f9→0x6cc027978836ba0 | x4=0x92f57033d50652f9 | - |
| 40 | `sd x4, 32(x3)` | mem([0x8fffffd8]:?→0xa0,[0x8fffffd9]:?→0x6b,[0x8fffffda]:?→0x83,[0x8fffffdb]:?→0x78,[0x8fffffdc]:?→0x79,[0x8fffffdd]:?→0x02,[0x8fffffde]:?→0xcc,[0x8fffffdf]:?→0x06) | x4=0x6cc027978836ba0, x3=0x8fffffb8 | - |
| 41 | `li x4, 0xc08009b140baf211` | x4:0x6cc027978836ba0→0xc08009b140baf211 | x4=0x6cc027978836ba0 | - |
| 42 | `sd x4, 40(x3)` | mem([0x8fffffe0]:?→0x11,[0x8fffffe1]:?→0xf2,[0x8fffffe2]:?→0xba,[0x8fffffe3]:?→0x40,[0x8fffffe4]:?→0xb1,[0x8fffffe5]:?→0x09,[0x8fffffe6]:?→0x80,[0x8fffffe7]:?→0xc0) | x4=0xc08009b140baf211, x3=0x8fffffb8 | - |
| 43 | `li x4, 0x9bd665adddc9ee74` | x4:0xc08009b140baf211→0x9bd665adddc9ee74 | x4=0xc08009b140baf211 | - |
| 44 | `sd x4, 48(x3)` | mem([0x8fffffe8]:?→0x74,[0x8fffffe9]:?→0xee,[0x8fffffea]:?→0xc9,[0x8fffffeb]:?→0xdd,[0x8fffffec]:?→0xad,[0x8fffffed]:?→0x65,[0x8fffffee]:?→0xd6,[0x8fffffef]:?→0x9b) | x4=0x9bd665adddc9ee74, x3=0x8fffffb8 | - |
| 45 | `li x4, 0x5e0caea85e2a3845` | x4:0x9bd665adddc9ee74→0x5e0caea85e2a3845 | x4=0x9bd665adddc9ee74 | - |
| 46 | `sd x4, 56(x3)` | mem([0x8ffffff0]:?→0x45,[0x8ffffff1]:?→0x38,[0x8ffffff2]:?→0x2a,[0x8ffffff3]:?→0x5e,[0x8ffffff4]:?→0xa8,[0x8ffffff5]:?→0xae,[0x8ffffff6]:?→0x0c,[0x8ffffff7]:?→0x5e) | x4=0x5e0caea85e2a3845, x3=0x8fffffb8 | - |
| 47 | `li x2, 0` | x2:0xfffa505182bf94a→0x0 | x2=0xfffa505182bf94a | - |
| 48 | `li x3, 0` | x3:0x8fffffb8→0x0 | x3=0x8fffffb8 | - |
| 49 | `li x4, 0` | x4:0x5e0caea85e2a3845→0x0 | x4=0x5e0caea85e2a3845 | - |
| 50 | `li x2, 0x8fffffb8` | x2:0x0→0x8fffffb8 | x2=0x0 | - |
| 51 | `li x3, 0xffffffffffffff8d` | x3:0x0→0xffffffffffffff8d | x3=0x0 | - |
| 52 | `sb x3, 0(x2)` | mem([0x8fffffb8]:0x8d→0x8d) | x3=0xffffffffffffff8d, x2=0x8fffffb8 | - |
| 53 | `li x2, 0x8fffffb9` | x2:0x8fffffb8→0x8fffffb9 | x2=0x8fffffb8 | - |
| 54 | `li x3, 0x50` | x3:0xffffffffffffff8d→0x50 | x3=0xffffffffffffff8d | - |
| 55 | `sb x3, 0(x2)` | mem([0x8fffffb9]:0x50→0x50) | x3=0x50, x2=0x8fffffb9 | - |
| 56 | `li x2, 0x8fffffba` | x2:0x8fffffb9→0x8fffffba | x2=0x8fffffb9 | - |
| 57 | `li x3, 0xffffffffffffff8e` | x3:0x50→0xffffffffffffff8e | x3=0x50 | - |
| 58 | `sb x3, 0(x2)` | mem([0x8fffffba]:0x8e→0x8e) | x3=0xffffffffffffff8e, x2=0x8fffffba | - |
| 59 | `li x2, 0x8fffffbb` | x2:0x8fffffba→0x8fffffbb | x2=0x8fffffba | - |
| 60 | `li x3, 0x8` | x3:0xffffffffffffff8e→0x8 | x3=0xffffffffffffff8e | - |
| 61 | `sb x3, 0(x2)` | mem([0x8fffffbb]:0x08→0x08) | x3=0x8, x2=0x8fffffbb | - |
| 62 | `li x2, 0x8fffffbc` | x2:0x8fffffbb→0x8fffffbc | x2=0x8fffffbb | - |
| 63 | `li x3, 0xffffffffffffffcd` | x3:0x8→0xffffffffffffffcd | x3=0x8 | - |
| 64 | `sb x3, 0(x2)` | mem([0x8fffffbc]:0xcd→0xcd) | x3=0xffffffffffffffcd, x2=0x8fffffbc | - |
| 65 | `li x2, 0x8fffffbd` | x2:0x8fffffbc→0x8fffffbd | x2=0x8fffffbc | - |
| 66 | `li x3, 0xffffffffffffff8b` | x3:0xffffffffffffffcd→0xffffffffffffff8b | x3=0xffffffffffffffcd | - |
| 67 | `sb x3, 0(x2)` | mem([0x8fffffbd]:0x8b→0x8b) | x3=0xffffffffffffff8b, x2=0x8fffffbd | - |
| 68 | `li x2, 0x8fffffbe` | x2:0x8fffffbd→0x8fffffbe | x2=0x8fffffbd | - |
| 69 | `li x3, 0xfffffffffffffff8` | x3:0xffffffffffffff8b→0xfffffffffffffff8 | x3=0xffffffffffffff8b | - |
| 70 | `sb x3, 0(x2)` | mem([0x8fffffbe]:0xf8→0xf8) | x3=0xfffffffffffffff8, x2=0x8fffffbe | - |
| 71 | `li x2, 0x8fffffbf` | x2:0x8fffffbe→0x8fffffbf | x2=0x8fffffbe | - |
| 72 | `li x3, 0xffffffffffffffb1` | x3:0xfffffffffffffff8→0xffffffffffffffb1 | x3=0xfffffffffffffff8 | - |
| 73 | `sb x3, 0(x2)` | mem([0x8fffffbf]:0xb1→0xb1) | x3=0xffffffffffffffb1, x2=0x8fffffbf | - |
| 74 | `li x2, 0x8fffffc0` | x2:0x8fffffbf→0x8fffffc0 | x2=0x8fffffbf | - |
| 75 | `li x3, 0x41` | x3:0xffffffffffffffb1→0x41 | x3=0xffffffffffffffb1 | - |
| 76 | `sb x3, 0(x2)` | mem([0x8fffffc0]:0x41→0x41) | x3=0x41, x2=0x8fffffc0 | - |
| 77 | `li x2, 0x8fffffc1` | x2:0x8fffffc0→0x8fffffc1 | x2=0x8fffffc0 | - |
| 78 | `li x3, 0x58` | x3:0x41→0x58 | x3=0x41 | - |
| 79 | `sb x3, 0(x2)` | mem([0x8fffffc1]:0x58→0x58) | x3=0x58, x2=0x8fffffc1 | - |
| 80 | `li x2, 0x8fffffc2` | x2:0x8fffffc1→0x8fffffc2 | x2=0x8fffffc1 | - |
| 81 | `li x3, 0x0` | x3:0x58→0x0 | x3=0x58 | - |
| 82 | `sb x3, 0(x2)` | mem([0x8fffffc2]:0x17→0x00) | x3=0x0, x2=0x8fffffc2 | - |
| 83 | `li x2, 0x8fffffc3` | x2:0x8fffffc2→0x8fffffc3 | x2=0x8fffffc2 | - |
| 84 | `li x3, 0x0` | x3:0x0→0x0 | x3=0x0 | - |
| 85 | `sb x3, 0(x2)` | mem([0x8fffffc3]:0x4f→0x00) | x3=0x0, x2=0x8fffffc3 | - |
| 86 | `li x2, 0x8fffffc4` | x2:0x8fffffc3→0x8fffffc4 | x2=0x8fffffc3 | - |
| 87 | `li x3, 0x53` | x3:0x0→0x53 | x3=0x0 | - |
| 88 | `sb x3, 0(x2)` | mem([0x8fffffc4]:0x53→0x53) | x3=0x53, x2=0x8fffffc4 | - |
| 89 | `li x2, 0x8fffffc5` | x2:0x8fffffc4→0x8fffffc5 | x2=0x8fffffc4 | - |
| 90 | `li x3, 0x7f` | x3:0x53→0x7f | x3=0x53 | - |
| 91 | `sb x3, 0(x2)` | mem([0x8fffffc5]:0x7f→0x7f) | x3=0x7f, x2=0x8fffffc5 | - |
| 92 | `li x2, 0x8fffffc6` | x2:0x8fffffc5→0x8fffffc6 | x2=0x8fffffc5 | - |
| 93 | `li x3, 0x11` | x3:0x7f→0x11 | x3=0x7f | - |
| 94 | `sb x3, 0(x2)` | mem([0x8fffffc6]:0x11→0x11) | x3=0x11, x2=0x8fffffc6 | - |
| 95 | `li x2, 0x8fffffc7` | x2:0x8fffffc6→0x8fffffc7 | x2=0x8fffffc6 | - |
| 96 | `li x3, 0x0` | x3:0x11→0x0 | x3=0x11 | - |
| 97 | `sb x3, 0(x2)` | mem([0x8fffffc7]:0x00→0x00) | x3=0x0, x2=0x8fffffc7 | - |
| 98 | `li x2, 0x8fffffc8` | x2:0x8fffffc7→0x8fffffc8 | x2=0x8fffffc7 | - |
| 99 | `li x3, 0xffffffffffffff92` | x3:0x0→0xffffffffffffff92 | x3=0x0 | - |
| 100 | `sb x3, 0(x2)` | mem([0x8fffffc8]:0x92→0x92) | x3=0xffffffffffffff92, x2=0x8fffffc8 | - |
| 101 | `li x2, 0x8fffffc9` | x2:0x8fffffc8→0x8fffffc9 | x2=0x8fffffc8 | - |
| 102 | `li x3, 0xffffffffffffffd8` | x3:0xffffffffffffff92→0xffffffffffffffd8 | x3=0xffffffffffffff92 | - |
| 103 | `sb x3, 0(x2)` | mem([0x8fffffc9]:0xd8→0xd8) | x3=0xffffffffffffffd8, x2=0x8fffffc9 | - |
| 104 | `li x2, 0x8fffffca` | x2:0x8fffffc9→0x8fffffca | x2=0x8fffffc9 | - |
| 105 | `li x3, 0xffffffffffffffae` | x3:0xffffffffffffffd8→0xffffffffffffffae | x3=0xffffffffffffffd8 | - |
| 106 | `sb x3, 0(x2)` | mem([0x8fffffca]:0xae→0xae) | x3=0xffffffffffffffae, x2=0x8fffffca | - |
| 107 | `li x2, 0x8fffffcb` | x2:0x8fffffca→0x8fffffcb | x2=0x8fffffca | - |
| 108 | `li x3, 0xffffffffffffffd9` | x3:0xffffffffffffffae→0xffffffffffffffd9 | x3=0xffffffffffffffae | - |
| 109 | `sb x3, 0(x2)` | mem([0x8fffffcb]:0xd9→0xd9) | x3=0xffffffffffffffd9, x2=0x8fffffcb | - |
| 110 | `li x2, 0x8fffffcc` | x2:0x8fffffcb→0x8fffffcc | x2=0x8fffffcb | - |
| 111 | `li x3, 0x44` | x3:0xffffffffffffffd9→0x44 | x3=0xffffffffffffffd9 | - |
| 112 | `sb x3, 0(x2)` | mem([0x8fffffcc]:0x44→0x44) | x3=0x44, x2=0x8fffffcc | - |
| 113 | `li x2, 0x8fffffcd` | x2:0x8fffffcc→0x8fffffcd | x2=0x8fffffcc | - |
| 114 | `li x3, 0x35` | x3:0x44→0x35 | x3=0x44 | - |
| 115 | `sb x3, 0(x2)` | mem([0x8fffffcd]:0x35→0x35) | x3=0x35, x2=0x8fffffcd | - |
| 116 | `li x2, 0x8fffffce` | x2:0x8fffffcd→0x8fffffce | x2=0x8fffffcd | - |
| 117 | `li x3, 0x31` | x3:0x35→0x31 | x3=0x35 | - |
| 118 | `sb x3, 0(x2)` | mem([0x8fffffce]:0x31→0x31) | x3=0x31, x2=0x8fffffce | - |
| 119 | `li x2, 0x8fffffcf` | x2:0x8fffffce→0x8fffffcf | x2=0x8fffffce | - |
| 120 | `li x3, 0x0` | x3:0x31→0x0 | x3=0x31 | - |
| 121 | `sb x3, 0(x2)` | mem([0x8fffffcf]:0xf6→0x00) | x3=0x0, x2=0x8fffffcf | - |
| 122 | `li x2, 0x8fffffd0` | x2:0x8fffffcf→0x8fffffd0 | x2=0x8fffffcf | - |
| 123 | `li x3, 0xfffffffffffffff9` | x3:0x0→0xfffffffffffffff9 | x3=0x0 | - |
| 124 | `sb x3, 0(x2)` | mem([0x8fffffd0]:0xf9→0xf9) | x3=0xfffffffffffffff9, x2=0x8fffffd0 | - |
| 125 | `li x2, 0x8fffffd1` | x2:0x8fffffd0→0x8fffffd1 | x2=0x8fffffd0 | - |
| 126 | `li x3, 0x52` | x3:0xfffffffffffffff9→0x52 | x3=0xfffffffffffffff9 | - |
| 127 | `sb x3, 0(x2)` | mem([0x8fffffd1]:0x52→0x52) | x3=0x52, x2=0x8fffffd1 | - |
| 128 | `li x2, 0x8fffffd2` | x2:0x8fffffd1→0x8fffffd2 | x2=0x8fffffd1 | - |
| 129 | `li x3, 0x6` | x3:0x52→0x6 | x3=0x52 | - |
| 130 | `sb x3, 0(x2)` | mem([0x8fffffd2]:0x06→0x06) | x3=0x6, x2=0x8fffffd2 | - |
| 131 | `li x2, 0x8fffffd3` | x2:0x8fffffd2→0x8fffffd3 | x2=0x8fffffd2 | - |
| 132 | `li x3, 0xffffffffffffffd5` | x3:0x6→0xffffffffffffffd5 | x3=0x6 | - |
| 133 | `sb x3, 0(x2)` | mem([0x8fffffd3]:0xd5→0xd5) | x3=0xffffffffffffffd5, x2=0x8fffffd3 | - |
| 134 | `li x2, 0x8fffffd4` | x2:0x8fffffd3→0x8fffffd4 | x2=0x8fffffd3 | - |
| 135 | `li x3, 0x33` | x3:0xffffffffffffffd5→0x33 | x3=0xffffffffffffffd5 | - |
| 136 | `sb x3, 0(x2)` | mem([0x8fffffd4]:0x33→0x33) | x3=0x33, x2=0x8fffffd4 | - |
| 137 | `li x2, 0x8fffffd5` | x2:0x8fffffd4→0x8fffffd5 | x2=0x8fffffd4 | - |
| 138 | `li x3, 0x70` | x3:0x33→0x70 | x3=0x33 | - |
| 139 | `sb x3, 0(x2)` | mem([0x8fffffd5]:0x70→0x70) | x3=0x70, x2=0x8fffffd5 | - |
| 140 | `li x2, 0x8fffffd6` | x2:0x8fffffd5→0x8fffffd6 | x2=0x8fffffd5 | - |
| 141 | `li x3, 0xfffffffffffffff5` | x3:0x70→0xfffffffffffffff5 | x3=0x70 | - |
| 142 | `sb x3, 0(x2)` | mem([0x8fffffd6]:0xf5→0xf5) | x3=0xfffffffffffffff5, x2=0x8fffffd6 | - |
| 143 | `li x2, 0x8fffffd7` | x2:0x8fffffd6→0x8fffffd7 | x2=0x8fffffd6 | - |
| 144 | `li x3, 0xffffffffffffff92` | x3:0xfffffffffffffff5→0xffffffffffffff92 | x3=0xfffffffffffffff5 | - |
| 145 | `sb x3, 0(x2)` | mem([0x8fffffd7]:0x92→0x92) | x3=0xffffffffffffff92, x2=0x8fffffd7 | - |
| 146 | `li x2, 0x8fffffd8` | x2:0x8fffffd7→0x8fffffd8 | x2=0x8fffffd7 | - |
| 147 | `li x3, 0xffffffffffffffa0` | x3:0xffffffffffffff92→0xffffffffffffffa0 | x3=0xffffffffffffff92 | - |
| 148 | `sb x3, 0(x2)` | mem([0x8fffffd8]:0xa0→0xa0) | x3=0xffffffffffffffa0, x2=0x8fffffd8 | - |
| 149 | `li x2, 0x8fffffd9` | x2:0x8fffffd8→0x8fffffd9 | x2=0x8fffffd8 | - |
| 150 | `li x3, 0x6b` | x3:0xffffffffffffffa0→0x6b | x3=0xffffffffffffffa0 | - |
| 151 | `sb x3, 0(x2)` | mem([0x8fffffd9]:0x6b→0x6b) | x3=0x6b, x2=0x8fffffd9 | - |
| 152 | `li x2, 0x8fffffda` | x2:0x8fffffd9→0x8fffffda | x2=0x8fffffd9 | - |
| 153 | `li x3, 0xffffffffffffff83` | x3:0x6b→0xffffffffffffff83 | x3=0x6b | - |
| 154 | `sb x3, 0(x2)` | mem([0x8fffffda]:0x83→0x83) | x3=0xffffffffffffff83, x2=0x8fffffda | - |
| 155 | `li x2, 0x8fffffdb` | x2:0x8fffffda→0x8fffffdb | x2=0x8fffffda | - |
| 156 | `li x3, 0x78` | x3:0xffffffffffffff83→0x78 | x3=0xffffffffffffff83 | - |
| 157 | `sb x3, 0(x2)` | mem([0x8fffffdb]:0x78→0x78) | x3=0x78, x2=0x8fffffdb | - |
| 158 | `li x2, 0x8fffffdc` | x2:0x8fffffdb→0x8fffffdc | x2=0x8fffffdb | - |
| 159 | `li x3, 0xffffffffffffffff` | x3:0x78→0xffffffffffffffff | x3=0x78 | - |
| 160 | `sb x3, 0(x2)` | mem([0x8fffffdc]:0x79→0xff) | x3=0xffffffffffffffff, x2=0x8fffffdc | - |
| 161 | `li x2, 0x8fffffdd` | x2:0x8fffffdc→0x8fffffdd | x2=0x8fffffdc | - |
| 162 | `li x3, 0xffffffffffffffff` | x3:0xffffffffffffffff→0xffffffffffffffff | x3=0xffffffffffffffff | - |
| 163 | `sb x3, 0(x2)` | mem([0x8fffffdd]:0x02→0xff) | x3=0xffffffffffffffff, x2=0x8fffffdd | - |
| 164 | `li x2, 0x8fffffde` | x2:0x8fffffdd→0x8fffffde | x2=0x8fffffdd | - |
| 165 | `li x3, 0xffffffffffffffcc` | x3:0xffffffffffffffff→0xffffffffffffffcc | x3=0xffffffffffffffff | - |
| 166 | `sb x3, 0(x2)` | mem([0x8fffffde]:0xcc→0xcc) | x3=0xffffffffffffffcc, x2=0x8fffffde | - |
| 167 | `li x2, 0x8fffffdf` | x2:0x8fffffde→0x8fffffdf | x2=0x8fffffde | - |
| 168 | `li x3, 0x6` | x3:0xffffffffffffffcc→0x6 | x3=0xffffffffffffffcc | - |
| 169 | `sb x3, 0(x2)` | mem([0x8fffffdf]:0x06→0x06) | x3=0x6, x2=0x8fffffdf | - |
| 170 | `li x2, 0x8fffffe0` | x2:0x8fffffdf→0x8fffffe0 | x2=0x8fffffdf | - |
| 171 | `li x3, 0x11` | x3:0x6→0x11 | x3=0x6 | - |
| 172 | `sb x3, 0(x2)` | mem([0x8fffffe0]:0x11→0x11) | x3=0x11, x2=0x8fffffe0 | - |
| 173 | `li x2, 0x8fffffe1` | x2:0x8fffffe0→0x8fffffe1 | x2=0x8fffffe0 | - |
| 174 | `li x3, 0xfffffffffffffff2` | x3:0x11→0xfffffffffffffff2 | x3=0x11 | - |
| 175 | `sb x3, 0(x2)` | mem([0x8fffffe1]:0xf2→0xf2) | x3=0xfffffffffffffff2, x2=0x8fffffe1 | - |
| 176 | `li x2, 0x8fffffe2` | x2:0x8fffffe1→0x8fffffe2 | x2=0x8fffffe1 | - |
| 177 | `li x3, 0xffffffffffffffba` | x3:0xfffffffffffffff2→0xffffffffffffffba | x3=0xfffffffffffffff2 | - |
| 178 | `sb x3, 0(x2)` | mem([0x8fffffe2]:0xba→0xba) | x3=0xffffffffffffffba, x2=0x8fffffe2 | - |
| 179 | `li x2, 0x8fffffe3` | x2:0x8fffffe2→0x8fffffe3 | x2=0x8fffffe2 | - |
| 180 | `li x3, 0x40` | x3:0xffffffffffffffba→0x40 | x3=0xffffffffffffffba | - |
| 181 | `sb x3, 0(x2)` | mem([0x8fffffe3]:0x40→0x40) | x3=0x40, x2=0x8fffffe3 | - |
| 182 | `li x2, 0x8fffffe4` | x2:0x8fffffe3→0x8fffffe4 | x2=0x8fffffe3 | - |
| 183 | `li x3, 0xffffffffffffffb1` | x3:0x40→0xffffffffffffffb1 | x3=0x40 | - |
| 184 | `sb x3, 0(x2)` | mem([0x8fffffe4]:0xb1→0xb1) | x3=0xffffffffffffffb1, x2=0x8fffffe4 | - |
| 185 | `li x2, 0x8fffffe5` | x2:0x8fffffe4→0x8fffffe5 | x2=0x8fffffe4 | - |
| 186 | `li x3, 0x9` | x3:0xffffffffffffffb1→0x9 | x3=0xffffffffffffffb1 | - |
| 187 | `sb x3, 0(x2)` | mem([0x8fffffe5]:0x09→0x09) | x3=0x9, x2=0x8fffffe5 | - |
| 188 | `li x2, 0x8fffffe6` | x2:0x8fffffe5→0x8fffffe6 | x2=0x8fffffe5 | - |
| 189 | `li x3, 0xffffffffffffff80` | x3:0x9→0xffffffffffffff80 | x3=0x9 | - |
| 190 | `sb x3, 0(x2)` | mem([0x8fffffe6]:0x80→0x80) | x3=0xffffffffffffff80, x2=0x8fffffe6 | - |
| 191 | `li x2, 0x8fffffe7` | x2:0x8fffffe6→0x8fffffe7 | x2=0x8fffffe6 | - |
| 192 | `li x3, 0xffffffffffffffc0` | x3:0xffffffffffffff80→0xffffffffffffffc0 | x3=0xffffffffffffff80 | - |
| 193 | `sb x3, 0(x2)` | mem([0x8fffffe7]:0xc0→0xc0) | x3=0xffffffffffffffc0, x2=0x8fffffe7 | - |
| 194 | `li x2, 0x8fffffe8` | x2:0x8fffffe7→0x8fffffe8 | x2=0x8fffffe7 | - |
| 195 | `li x3, 0x74` | x3:0xffffffffffffffc0→0x74 | x3=0xffffffffffffffc0 | - |
| 196 | `sb x3, 0(x2)` | mem([0x8fffffe8]:0x74→0x74) | x3=0x74, x2=0x8fffffe8 | - |
| 197 | `li x2, 0x8fffffe9` | x2:0x8fffffe8→0x8fffffe9 | x2=0x8fffffe8 | - |
| 198 | `li x3, 0x0` | x3:0x74→0x0 | x3=0x74 | - |
| 199 | `sb x3, 0(x2)` | mem([0x8fffffe9]:0xee→0x00) | x3=0x0, x2=0x8fffffe9 | - |
| 200 | `li x2, 0x8fffffea` | x2:0x8fffffe9→0x8fffffea | x2=0x8fffffe9 | - |
| 201 | `li x3, 0xffffffffffffffc9` | x3:0x0→0xffffffffffffffc9 | x3=0x0 | - |
| 202 | `sb x3, 0(x2)` | mem([0x8fffffea]:0xc9→0xc9) | x3=0xffffffffffffffc9, x2=0x8fffffea | - |
| 203 | `li x2, 0x8fffffeb` | x2:0x8fffffea→0x8fffffeb | x2=0x8fffffea | - |
| 204 | `li x3, 0xffffffffffffffdd` | x3:0xffffffffffffffc9→0xffffffffffffffdd | x3=0xffffffffffffffc9 | - |
| 205 | `sb x3, 0(x2)` | mem([0x8fffffeb]:0xdd→0xdd) | x3=0xffffffffffffffdd, x2=0x8fffffeb | - |
| 206 | `li x2, 0x8fffffec` | x2:0x8fffffeb→0x8fffffec | x2=0x8fffffeb | - |
| 207 | `li x3, 0xffffffffffffffad` | x3:0xffffffffffffffdd→0xffffffffffffffad | x3=0xffffffffffffffdd | - |
| 208 | `sb x3, 0(x2)` | mem([0x8fffffec]:0xad→0xad) | x3=0xffffffffffffffad, x2=0x8fffffec | - |
| 209 | `li x2, 0x8fffffed` | x2:0x8fffffec→0x8fffffed | x2=0x8fffffec | - |
| 210 | `li x3, 0x65` | x3:0xffffffffffffffad→0x65 | x3=0xffffffffffffffad | - |
| 211 | `sb x3, 0(x2)` | mem([0x8fffffed]:0x65→0x65) | x3=0x65, x2=0x8fffffed | - |
| 212 | `li x2, 0x8fffffee` | x2:0x8fffffed→0x8fffffee | x2=0x8fffffed | - |
| 213 | `li x3, 0xffffffffffffffd6` | x3:0x65→0xffffffffffffffd6 | x3=0x65 | - |
| 214 | `sb x3, 0(x2)` | mem([0x8fffffee]:0xd6→0xd6) | x3=0xffffffffffffffd6, x2=0x8fffffee | - |
| 215 | `li x2, 0x8fffffef` | x2:0x8fffffee→0x8fffffef | x2=0x8fffffee | - |
| 216 | `li x3, 0x0` | x3:0xffffffffffffffd6→0x0 | x3=0xffffffffffffffd6 | - |
| 217 | `sb x3, 0(x2)` | mem([0x8fffffef]:0x9b→0x00) | x3=0x0, x2=0x8fffffef | - |
| 218 | `li x2, 0x8ffffff0` | x2:0x8fffffef→0x8ffffff0 | x2=0x8fffffef | - |
| 219 | `li x3, 0x45` | x3:0x0→0x45 | x3=0x0 | - |
| 220 | `sb x3, 0(x2)` | mem([0x8ffffff0]:0x45→0x45) | x3=0x45, x2=0x8ffffff0 | - |
| 221 | `li x2, 0x8ffffff1` | x2:0x8ffffff0→0x8ffffff1 | x2=0x8ffffff0 | - |
| 222 | `li x3, 0x38` | x3:0x45→0x38 | x3=0x45 | - |
| 223 | `sb x3, 0(x2)` | mem([0x8ffffff1]:0x38→0x38) | x3=0x38, x2=0x8ffffff1 | - |
| 224 | `li x2, 0x8ffffff2` | x2:0x8ffffff1→0x8ffffff2 | x2=0x8ffffff1 | - |
| 225 | `li x3, 0x2a` | x3:0x38→0x2a | x3=0x38 | - |
| 226 | `sb x3, 0(x2)` | mem([0x8ffffff2]:0x2a→0x2a) | x3=0x2a, x2=0x8ffffff2 | - |
| 227 | `li x2, 0x8ffffff3` | x2:0x8ffffff2→0x8ffffff3 | x2=0x8ffffff2 | - |
| 228 | `li x3, 0x5e` | x3:0x2a→0x5e | x3=0x2a | - |
| 229 | `sb x3, 0(x2)` | mem([0x8ffffff3]:0x5e→0x5e) | x3=0x5e, x2=0x8ffffff3 | - |
| 230 | `li x2, 0x8ffffff4` | x2:0x8ffffff3→0x8ffffff4 | x2=0x8ffffff3 | - |
| 231 | `li x3, 0xffffffffffffffa8` | x3:0x5e→0xffffffffffffffa8 | x3=0x5e | - |
| 232 | `sb x3, 0(x2)` | mem([0x8ffffff4]:0xa8→0xa8) | x3=0xffffffffffffffa8, x2=0x8ffffff4 | - |
| 233 | `li x2, 0x8ffffff5` | x2:0x8ffffff4→0x8ffffff5 | x2=0x8ffffff4 | - |
| 234 | `li x3, 0xffffffffffffffae` | x3:0xffffffffffffffa8→0xffffffffffffffae | x3=0xffffffffffffffa8 | - |
| 235 | `sb x3, 0(x2)` | mem([0x8ffffff5]:0xae→0xae) | x3=0xffffffffffffffae, x2=0x8ffffff5 | - |
| 236 | `li x2, 0x8ffffff6` | x2:0x8ffffff5→0x8ffffff6 | x2=0x8ffffff5 | - |
| 237 | `li x3, 0xc` | x3:0xffffffffffffffae→0xc | x3=0xffffffffffffffae | - |
| 238 | `sb x3, 0(x2)` | mem([0x8ffffff6]:0x0c→0x0c) | x3=0xc, x2=0x8ffffff6 | - |
| 239 | `li x2, 0x8ffffff7` | x2:0x8ffffff6→0x8ffffff7 | x2=0x8ffffff6 | - |
| 240 | `li x3, 0x5e` | x3:0xc→0x5e | x3=0xc | - |
| 241 | `sb x3, 0(x2)` | mem([0x8ffffff7]:0x5e→0x5e) | x3=0x5e, x2=0x8ffffff7 | - |
| 242 | `li x2, 0xffffffff7fc00000` | x2:0x8ffffff7→0xffffffff7fc00000 | x2=0x8ffffff7 | - |
| 243 | `fmv.d.x f16, x2` | f16:0x4685f6523ff42e7f→0xffffffff7fc00000 | f16=0x4685f6523ff42e7f, x2=0xffffffff7fc00000 | - |
| 244 | `li x2, 0x7ff8000000000000` | x2:0xffffffff7fc00000→0x7ff8000000000000 | x2=0xffffffff7fc00000 | - |
| 245 | `fmv.d.x f17, x2` | f17:0xe560c63c1dcbbbff→0x7ff8000000000000 | f17=0xe560c63c1dcbbbff, x2=0x7ff8000000000000 | - |
| 246 | `li x2, 0xffffffffffff7e00` | x2:0x7ff8000000000000→0xffffffffffff7e00 | x2=0x7ff8000000000000 | - |
| 247 | `fmv.d.x f18, x2` | f18:0x7d68b7989cec1400→0xffffffffffff7e00 | f18=0x7d68b7989cec1400, x2=0xffffffffffff7e00 | - |
| 248 | `li x2, 0xffffffffffff4600` | x2:0xffffffffffff7e00→0xffffffffffff4600 | x2=0xffffffffffff7e00 | - |
| 249 | `fmv.d.x f19, x2` | f19:0xbda9dfa5a2da9e93→0xffffffffffff4600 | f19=0xbda9dfa5a2da9e93, x2=0xffffffffffff4600 | - |
| 250 | `li x2, 0xffffffffffff0000` | x2:0xffffffffffff4600→0xffffffffffff0000 | x2=0xffffffffffff4600 | - |
| 251 | `fmv.d.x f20, x2` | f20:0xfd5628e0aebee33e→0xffffffffffff0000 | f20=0xfd5628e0aebee33e, x2=0xffffffffffff0000 | - |
| 252 | `li x2, 0xffffffffffc00000` | x2:0xffffffffffff0000→0xffffffffffc00000 | x2=0xffffffffffff0000 | - |
| 253 | `fmv.d.x f21, x2` | f21:0x406a941c8ba9b90f→0xffffffffffc00000 | f21=0x406a941c8ba9b90f, x2=0xffffffffffc00000 | - |
| 254 | `li x2, 0xffffffff00000000` | x2:0xffffffffffc00000→0xffffffff00000000 | x2=0xffffffffffc00000 | - |
| 255 | `fmv.d.x f22, x2` | f22:0x3841698c159619c4→0xffffffff00000000 | f22=0x3841698c159619c4, x2=0xffffffff00000000 | - |
| 256 | `li x2, 0xffffffff50800000` | x2:0xffffffff00000000→0xffffffff50800000 | x2=0xffffffff00000000 | - |
| 257 | `fmv.d.x f23, x2` | f23:0xd45c117863eba64e→0xffffffff50800000 | f23=0xd45c117863eba64e, x2=0xffffffff50800000 | - |
| 258 | `li x2, 0xffffffff40c00000` | x2:0xffffffff50800000→0xffffffff40c00000 | x2=0xffffffff50800000 | - |
| 259 | `fmv.d.x f24, x2` | f24:0x2a4cda9ec5380ad4→0xffffffff40c00000 | f24=0x2a4cda9ec5380ad4, x2=0xffffffff40c00000 | - |
| 260 | `li x2, 0x7fffffffffff7e00` | x2:0xffffffff40c00000→0x7fffffffffff7e00 | x2=0xffffffff40c00000 | - |
| 261 | `fmv.d.x f25, x2` | f25:0xfffa505182bf94a→0x7fffffffffff7e00 | f25=0xfffa505182bf94a, x2=0x7fffffffffff7e00 | - |
| 262 | `li x2, 0x8fffffe3` | x2:0x7fffffffffff7e00→0x8fffffe3 | x2=0x7fffffffffff7e00 | - |
| 263 | `li x3, 0x8fffffc8` | x3:0x5e→0x8fffffc8 | x3=0x5e | - |
| 264 | `li x4, 0x8fffffcd` | x4:0x0→0x8fffffcd | x4=0x0 | - |
| 265 | `li x16, 0xffffff80` | x16:0x251f04bec09fb0d2→0xffffff80 | x16=0x251f04bec09fb0d2 | - |
| 266 | `li x17, 0x0` | x17:0x318f1075164148aa→0x0 | x17=0x318f1075164148aa | - |
| 267 | `li x18, 0x0` | x18:0x27cf19ef1fa87722→0x0 | x18=0x27cf19ef1fa87722 | - |
| 268 | `li x19, 0x0` | x19:0x26034feb2d14db3→0x0 | x19=0x26034feb2d14db3 | - |
| 269 | `li x20, 0x0` | x20:0x8a2b59e5a5d4c372→0x0 | x20=0x8a2b59e5a5d4c372 | - |
| 270 | `li x21, 0x1fffffe00` | x21:0xb9407981c6e08521→0x1fffffe00 | x21=0xb9407981c6e08521 | - |
| 271 | `li x22, 0x400` | x22:0x3a8a507935f8c96→0x400 | x22=0x3a8a507935f8c96 | - |
| 272 | `li x23, 0x1fffffe01` | x23:0xd3451a2330f25cdd→0x1fffffe01 | x23=0xd3451a2330f25cdd | - |
| 273 | `li x24, 0x0` | x24:0x40b540d5b9779fbb→0x0 | x24=0x40b540d5b9779fbb | - |
| 274 | `li x25, 0x0` | x25:0xf6b11121d6b47a0f→0x0 | x25=0xf6b11121d6b47a0f | - |
| 275 | `sw x17, 0(x3)` | mem([0x8fffffc8]:0x92→0x00,[0x8fffffc9]:0xd8→0x00,[0x8fffffca]:0xae→0x00,[0x8fffffcb]:0xd9→0x00) | x17=0x0, x3=0x8fffffc8 | - |
| 276 | `amomaxu.w.rl x16, x23, (x3)` | x16:0xffffff80→0x0; mem([0x8fffffc8]:0x00→0x01,[0x8fffffc9]:0x00→0xfe,[0x8fffffca]:0x00→0xff,[0x8fffffcb]:0x00→0xff) | x16=0xffffff80, x23=0x1fffffe01, x3=0x8fffffc8 | - |
| 277 | `lw x17, 0(x3)` | x17:0x0→0xfffffffffffffe01 | x17=0x0, x3=0x8fffffc8 | - |

## 📈 统计摘要

| 统计项 | 值 |
|--------|-----|
| 有写入操作的指令数 | 278 (100.00%) |
| 产生异常的指令数 | 0 (0.00%) |
| 正常执行的指令数 | 278 (100.00%) |
