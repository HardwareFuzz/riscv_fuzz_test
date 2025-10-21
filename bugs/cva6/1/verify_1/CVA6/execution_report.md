# CVA6 执行输出详细报告

## 📋 基本信息

| 项目 | 值 |
|------|-----|
| RISC-V 实现 | CVA6 |
| ISA 基础 | Rv64 |
| 指令总数 | 277 |
| 异常总数 | 0 |
| 用户内存范围 | 0x0000000080002000 - 0x000000008fffffff |

## 📊 执行轨迹汇总

> 内存上文中的地址以 0 基偏移显示，相对于用户内存起始地址。

| 指令索引 | 指令 | 造成的变化 | 寄存器上文 | 内存上文 | 异常 |
|---------|------|-----------|------------|------------|------|
| 0 | `li x16, 0xaad12a195e10ba64` | x16:?→0xaad12a195e10ba64 | - | - |
| 1 | `li x17, 0xfa201687be328eba` | x17:?→0xfa201687be328eba | - | - |
| 2 | `li x18, 0x7193b6d8bc37b1a` | x18:?→0x7193b6d8bc37b1a | - | - |
| 3 | `li x19, 0xa5de16e00d7066f9` | x19:?→0xa5de16e00d7066f9 | - | - |
| 4 | `li x20, 0x7e4685285857a0fb` | x20:?→0x7e4685285857a0fb | - | - |
| 5 | `li x21, 0xdb867fbdee0134e9` | x21:?→0xdb867fbdee0134e9 | - | - |
| 6 | `li x22, 0xc5cc88ec6415223a` | x22:?→0xc5cc88ec6415223a | - | - |
| 7 | `li x23, 0xed29470c1ec4152c` | x23:?→0xed29470c1ec4152c | - | - |
| 8 | `li x24, 0xcf9f63fbc34a56dd` | x24:?→0xcf9f63fbc34a56dd | - | - |
| 9 | `li x25, 0xf53067b10c4714df` | x25:?→0xf53067b10c4714df | - | - |
| 10 | `li x2, 0x2b4600c8e6b6692f` | x2:?→0x2b4600c8e6b6692f | - | - |
| 11 | `fmv.d.x f16, x2` | f16:?→0x2b4600c8e6b6692f | x2=0x2b4600c8e6b6692f | - |
| 12 | `li x2, 0xfa02b1beba3e8674` | x2:0x2b4600c8e6b6692f→0xfa02b1beba3e8674 | x2=0x2b4600c8e6b6692f | - |
| 13 | `fmv.d.x f17, x2` | f17:?→0xfa02b1beba3e8674 | x2=0xfa02b1beba3e8674 | - |
| 14 | `li x2, 0x1dfc2438f9203479` | x2:0xfa02b1beba3e8674→0x1dfc2438f9203479 | x2=0xfa02b1beba3e8674 | - |
| 15 | `fmv.d.x f18, x2` | f18:?→0x1dfc2438f9203479 | x2=0x1dfc2438f9203479 | - |
| 16 | `li x2, 0xa10954ad81d93399` | x2:0x1dfc2438f9203479→0xa10954ad81d93399 | x2=0x1dfc2438f9203479 | - |
| 17 | `fmv.d.x f19, x2` | f19:?→0xa10954ad81d93399 | x2=0xa10954ad81d93399 | - |
| 18 | `li x2, 0xd8c7542e84877169` | x2:0xa10954ad81d93399→0xd8c7542e84877169 | x2=0xa10954ad81d93399 | - |
| 19 | `fmv.d.x f20, x2` | f20:?→0xd8c7542e84877169 | x2=0xd8c7542e84877169 | - |
| 20 | `li x2, 0xfcf14d2175ec8fdb` | x2:0xd8c7542e84877169→0xfcf14d2175ec8fdb | x2=0xd8c7542e84877169 | - |
| 21 | `fmv.d.x f21, x2` | f21:?→0xfcf14d2175ec8fdb | x2=0xfcf14d2175ec8fdb | - |
| 22 | `li x2, 0xeef0102372fafe44` | x2:0xfcf14d2175ec8fdb→0xeef0102372fafe44 | x2=0xfcf14d2175ec8fdb | - |
| 23 | `fmv.d.x f22, x2` | f22:?→0xeef0102372fafe44 | x2=0xeef0102372fafe44 | - |
| 24 | `li x2, 0x5a0e5d3772288b0a` | x2:0xeef0102372fafe44→0x5a0e5d3772288b0a | x2=0xeef0102372fafe44 | - |
| 25 | `fmv.d.x f23, x2` | f23:?→0x5a0e5d3772288b0a | x2=0x5a0e5d3772288b0a | - |
| 26 | `li x2, 0xdf980face8328d61` | x2:0x5a0e5d3772288b0a→0xdf980face8328d61 | x2=0x5a0e5d3772288b0a | - |
| 27 | `fmv.d.x f24, x2` | f24:?→0xdf980face8328d61 | x2=0xdf980face8328d61 | - |
| 28 | `li x2, 0x138f8808c50c3c59` | x2:0xdf980face8328d61→0x138f8808c50c3c59 | x2=0xdf980face8328d61 | - |
| 29 | `fmv.d.x f25, x2` | f25:?→0x138f8808c50c3c59 | x2=0x138f8808c50c3c59 | - |
| 30 | `li x3, 0x8fffffb8` | x3:?→0x8fffffb8 | - | - |
| 31 | `li x4, 0xdb8824f069e46ac6` | x4:?→0xdb8824f069e46ac6 | - | - |
| 32 | `sd x4, 0(x3)` | mem([0x8fffffb8]:?→0xc6,[0x8fffffb9]:?→0x6a,[0x8fffffba]:?→0xe4,[0x8fffffbb]:?→0x69,[0x8fffffbc]:?→0xf0,[0x8fffffbd]:?→0x24,[0x8fffffbe]:?→0x88,[0x8fffffbf]:?→0xdb) | x4=0xdb8824f069e46ac6, x3=0x8fffffb8 | - |
| 33 | `li x4, 0xf9d3b967dd729ea7` | x4:0xdb8824f069e46ac6→0xf9d3b967dd729ea7 | x4=0xdb8824f069e46ac6 | - |
| 34 | `sd x4, 8(x3)` | mem([0x8fffffc0]:?→0xa7,[0x8fffffc1]:?→0x9e,[0x8fffffc2]:?→0x72,[0x8fffffc3]:?→0xdd,[0x8fffffc4]:?→0x67,[0x8fffffc5]:?→0xb9,[0x8fffffc6]:?→0xd3,[0x8fffffc7]:?→0xf9) | x4=0xf9d3b967dd729ea7, x3=0x8fffffb8 | - |
| 35 | `li x4, 0x4fd757d093ecc5f4` | x4:0xf9d3b967dd729ea7→0x4fd757d093ecc5f4 | x4=0xf9d3b967dd729ea7 | - |
| 36 | `sd x4, 16(x3)` | mem([0x8fffffc8]:?→0xf4,[0x8fffffc9]:?→0xc5,[0x8fffffca]:?→0xec,[0x8fffffcb]:?→0x93,[0x8fffffcc]:?→0xd0,[0x8fffffcd]:?→0x57,[0x8fffffce]:?→0xd7,[0x8fffffcf]:?→0x4f) | x4=0x4fd757d093ecc5f4, x3=0x8fffffb8 | - |
| 37 | `li x4, 0x58613d2b80dd8cc9` | x4:0x4fd757d093ecc5f4→0x58613d2b80dd8cc9 | x4=0x4fd757d093ecc5f4 | - |
| 38 | `sd x4, 24(x3)` | mem([0x8fffffd0]:?→0xc9,[0x8fffffd1]:?→0x8c,[0x8fffffd2]:?→0xdd,[0x8fffffd3]:?→0x80,[0x8fffffd4]:?→0x2b,[0x8fffffd5]:?→0x3d,[0x8fffffd6]:?→0x61,[0x8fffffd7]:?→0x58) | x4=0x58613d2b80dd8cc9, x3=0x8fffffb8 | - |
| 39 | `li x4, 0xef70319ca494e537` | x4:0x58613d2b80dd8cc9→0xef70319ca494e537 | x4=0x58613d2b80dd8cc9 | - |
| 40 | `sd x4, 32(x3)` | mem([0x8fffffd8]:?→0x37,[0x8fffffd9]:?→0xe5,[0x8fffffda]:?→0x94,[0x8fffffdb]:?→0xa4,[0x8fffffdc]:?→0x9c,[0x8fffffdd]:?→0x31,[0x8fffffde]:?→0x70,[0x8fffffdf]:?→0xef) | x4=0xef70319ca494e537, x3=0x8fffffb8 | - |
| 41 | `li x4, 0x1f9dca6c35cc8ae3` | x4:0xef70319ca494e537→0x1f9dca6c35cc8ae3 | x4=0xef70319ca494e537 | - |
| 42 | `sd x4, 40(x3)` | mem([0x8fffffe0]:?→0xe3,[0x8fffffe1]:?→0x8a,[0x8fffffe2]:?→0xcc,[0x8fffffe3]:?→0x35,[0x8fffffe4]:?→0x6c,[0x8fffffe5]:?→0xca,[0x8fffffe6]:?→0x9d,[0x8fffffe7]:?→0x1f) | x4=0x1f9dca6c35cc8ae3, x3=0x8fffffb8 | - |
| 43 | `li x4, 0x6b52184ce758bd46` | x4:0x1f9dca6c35cc8ae3→0x6b52184ce758bd46 | x4=0x1f9dca6c35cc8ae3 | - |
| 44 | `sd x4, 48(x3)` | mem([0x8fffffe8]:?→0x46,[0x8fffffe9]:?→0xbd,[0x8fffffea]:?→0x58,[0x8fffffeb]:?→0xe7,[0x8fffffec]:?→0x4c,[0x8fffffed]:?→0x18,[0x8fffffee]:?→0x52,[0x8fffffef]:?→0x6b) | x4=0x6b52184ce758bd46, x3=0x8fffffb8 | - |
| 45 | `li x4, 0x1b6d226baaf0bfb7` | x4:0x6b52184ce758bd46→0x1b6d226baaf0bfb7 | x4=0x6b52184ce758bd46 | - |
| 46 | `sd x4, 56(x3)` | mem([0x8ffffff0]:?→0xb7,[0x8ffffff1]:?→0xbf,[0x8ffffff2]:?→0xf0,[0x8ffffff3]:?→0xaa,[0x8ffffff4]:?→0x6b,[0x8ffffff5]:?→0x22,[0x8ffffff6]:?→0x6d,[0x8ffffff7]:?→0x1b) | x4=0x1b6d226baaf0bfb7, x3=0x8fffffb8 | - |
| 47 | `li x2, 0` | x2:0x138f8808c50c3c59→0x0 | x2=0x138f8808c50c3c59 | - |
| 48 | `li x3, 0` | x3:0x8fffffb8→0x0 | x3=0x8fffffb8 | - |
| 49 | `li x4, 0` | x4:0x1b6d226baaf0bfb7→0x0 | x4=0x1b6d226baaf0bfb7 | - |
| 50 | `li x2, 0x8fffffb8` | x2:0x0→0x8fffffb8 | x2=0x0 | - |
| 51 | `li x3, 0xffffffffffffffc6` | x3:0x0→0xffffffffffffffc6 | x3=0x0 | - |
| 52 | `sb x3, 0(x2)` | mem([0x8fffffb8]:0xc6→0xc6) | x3=0xffffffffffffffc6, x2=0x8fffffb8 | - |
| 53 | `li x2, 0x8fffffb9` | x2:0x8fffffb8→0x8fffffb9 | x2=0x8fffffb8 | - |
| 54 | `li x3, 0x6a` | x3:0xffffffffffffffc6→0x6a | x3=0xffffffffffffffc6 | - |
| 55 | `sb x3, 0(x2)` | mem([0x8fffffb9]:0x6a→0x6a) | x3=0x6a, x2=0x8fffffb9 | - |
| 56 | `li x2, 0x8fffffba` | x2:0x8fffffb9→0x8fffffba | x2=0x8fffffb9 | - |
| 57 | `li x3, 0xffffffffffffffe4` | x3:0x6a→0xffffffffffffffe4 | x3=0x6a | - |
| 58 | `sb x3, 0(x2)` | mem([0x8fffffba]:0xe4→0xe4) | x3=0xffffffffffffffe4, x2=0x8fffffba | - |
| 59 | `li x2, 0x8fffffbb` | x2:0x8fffffba→0x8fffffbb | x2=0x8fffffba | - |
| 60 | `li x3, 0x69` | x3:0xffffffffffffffe4→0x69 | x3=0xffffffffffffffe4 | - |
| 61 | `sb x3, 0(x2)` | mem([0x8fffffbb]:0x69→0x69) | x3=0x69, x2=0x8fffffbb | - |
| 62 | `li x2, 0x8fffffbc` | x2:0x8fffffbb→0x8fffffbc | x2=0x8fffffbb | - |
| 63 | `li x3, 0xfffffffffffffff0` | x3:0x69→0xfffffffffffffff0 | x3=0x69 | - |
| 64 | `sb x3, 0(x2)` | mem([0x8fffffbc]:0xf0→0xf0) | x3=0xfffffffffffffff0, x2=0x8fffffbc | - |
| 65 | `li x2, 0x8fffffbd` | x2:0x8fffffbc→0x8fffffbd | x2=0x8fffffbc | - |
| 66 | `li x3, 0x24` | x3:0xfffffffffffffff0→0x24 | x3=0xfffffffffffffff0 | - |
| 67 | `sb x3, 0(x2)` | mem([0x8fffffbd]:0x24→0x24) | x3=0x24, x2=0x8fffffbd | - |
| 68 | `li x2, 0x8fffffbe` | x2:0x8fffffbd→0x8fffffbe | x2=0x8fffffbd | - |
| 69 | `li x3, 0xffffffffffffff88` | x3:0x24→0xffffffffffffff88 | x3=0x24 | - |
| 70 | `sb x3, 0(x2)` | mem([0x8fffffbe]:0x88→0x88) | x3=0xffffffffffffff88, x2=0x8fffffbe | - |
| 71 | `li x2, 0x8fffffbf` | x2:0x8fffffbe→0x8fffffbf | x2=0x8fffffbe | - |
| 72 | `li x3, 0xffffffffffffffdb` | x3:0xffffffffffffff88→0xffffffffffffffdb | x3=0xffffffffffffff88 | - |
| 73 | `sb x3, 0(x2)` | mem([0x8fffffbf]:0xdb→0xdb) | x3=0xffffffffffffffdb, x2=0x8fffffbf | - |
| 74 | `li x2, 0x8fffffc0` | x2:0x8fffffbf→0x8fffffc0 | x2=0x8fffffbf | - |
| 75 | `li x3, 0xffffffffffffffa7` | x3:0xffffffffffffffdb→0xffffffffffffffa7 | x3=0xffffffffffffffdb | - |
| 76 | `sb x3, 0(x2)` | mem([0x8fffffc0]:0xa7→0xa7) | x3=0xffffffffffffffa7, x2=0x8fffffc0 | - |
| 77 | `li x2, 0x8fffffc1` | x2:0x8fffffc0→0x8fffffc1 | x2=0x8fffffc0 | - |
| 78 | `li x3, 0xffffffffffffff9e` | x3:0xffffffffffffffa7→0xffffffffffffff9e | x3=0xffffffffffffffa7 | - |
| 79 | `sb x3, 0(x2)` | mem([0x8fffffc1]:0x9e→0x9e) | x3=0xffffffffffffff9e, x2=0x8fffffc1 | - |
| 80 | `li x2, 0x8fffffc2` | x2:0x8fffffc1→0x8fffffc2 | x2=0x8fffffc1 | - |
| 81 | `li x3, 0x72` | x3:0xffffffffffffff9e→0x72 | x3=0xffffffffffffff9e | - |
| 82 | `sb x3, 0(x2)` | mem([0x8fffffc2]:0x72→0x72) | x3=0x72, x2=0x8fffffc2 | - |
| 83 | `li x2, 0x8fffffc3` | x2:0x8fffffc2→0x8fffffc3 | x2=0x8fffffc2 | - |
| 84 | `li x3, 0xffffffffffffffdd` | x3:0x72→0xffffffffffffffdd | x3=0x72 | - |
| 85 | `sb x3, 0(x2)` | mem([0x8fffffc3]:0xdd→0xdd) | x3=0xffffffffffffffdd, x2=0x8fffffc3 | - |
| 86 | `li x2, 0x8fffffc4` | x2:0x8fffffc3→0x8fffffc4 | x2=0x8fffffc3 | - |
| 87 | `li x3, 0x67` | x3:0xffffffffffffffdd→0x67 | x3=0xffffffffffffffdd | - |
| 88 | `sb x3, 0(x2)` | mem([0x8fffffc4]:0x67→0x67) | x3=0x67, x2=0x8fffffc4 | - |
| 89 | `li x2, 0x8fffffc5` | x2:0x8fffffc4→0x8fffffc5 | x2=0x8fffffc4 | - |
| 90 | `li x3, 0xffffffffffffffb9` | x3:0x67→0xffffffffffffffb9 | x3=0x67 | - |
| 91 | `sb x3, 0(x2)` | mem([0x8fffffc5]:0xb9→0xb9) | x3=0xffffffffffffffb9, x2=0x8fffffc5 | - |
| 92 | `li x2, 0x8fffffc6` | x2:0x8fffffc5→0x8fffffc6 | x2=0x8fffffc5 | - |
| 93 | `li x3, 0xffffffffffffffd3` | x3:0xffffffffffffffb9→0xffffffffffffffd3 | x3=0xffffffffffffffb9 | - |
| 94 | `sb x3, 0(x2)` | mem([0x8fffffc6]:0xd3→0xd3) | x3=0xffffffffffffffd3, x2=0x8fffffc6 | - |
| 95 | `li x2, 0x8fffffc7` | x2:0x8fffffc6→0x8fffffc7 | x2=0x8fffffc6 | - |
| 96 | `li x3, 0xfffffffffffffff9` | x3:0xffffffffffffffd3→0xfffffffffffffff9 | x3=0xffffffffffffffd3 | - |
| 97 | `sb x3, 0(x2)` | mem([0x8fffffc7]:0xf9→0xf9) | x3=0xfffffffffffffff9, x2=0x8fffffc7 | - |
| 98 | `li x2, 0x8fffffc8` | x2:0x8fffffc7→0x8fffffc8 | x2=0x8fffffc7 | - |
| 99 | `li x3, 0xfffffffffffffff4` | x3:0xfffffffffffffff9→0xfffffffffffffff4 | x3=0xfffffffffffffff9 | - |
| 100 | `sb x3, 0(x2)` | mem([0x8fffffc8]:0xf4→0xf4) | x3=0xfffffffffffffff4, x2=0x8fffffc8 | - |
| 101 | `li x2, 0x8fffffc9` | x2:0x8fffffc8→0x8fffffc9 | x2=0x8fffffc8 | - |
| 102 | `li x3, 0xffffffffffffffc5` | x3:0xfffffffffffffff4→0xffffffffffffffc5 | x3=0xfffffffffffffff4 | - |
| 103 | `sb x3, 0(x2)` | mem([0x8fffffc9]:0xc5→0xc5) | x3=0xffffffffffffffc5, x2=0x8fffffc9 | - |
| 104 | `li x2, 0x8fffffca` | x2:0x8fffffc9→0x8fffffca | x2=0x8fffffc9 | - |
| 105 | `li x3, 0xffffffffffffffec` | x3:0xffffffffffffffc5→0xffffffffffffffec | x3=0xffffffffffffffc5 | - |
| 106 | `sb x3, 0(x2)` | mem([0x8fffffca]:0xec→0xec) | x3=0xffffffffffffffec, x2=0x8fffffca | - |
| 107 | `li x2, 0x8fffffcb` | x2:0x8fffffca→0x8fffffcb | x2=0x8fffffca | - |
| 108 | `li x3, 0xffffffffffffff93` | x3:0xffffffffffffffec→0xffffffffffffff93 | x3=0xffffffffffffffec | - |
| 109 | `sb x3, 0(x2)` | mem([0x8fffffcb]:0x93→0x93) | x3=0xffffffffffffff93, x2=0x8fffffcb | - |
| 110 | `li x2, 0x8fffffcc` | x2:0x8fffffcb→0x8fffffcc | x2=0x8fffffcb | - |
| 111 | `li x3, 0xffffffffffffffd0` | x3:0xffffffffffffff93→0xffffffffffffffd0 | x3=0xffffffffffffff93 | - |
| 112 | `sb x3, 0(x2)` | mem([0x8fffffcc]:0xd0→0xd0) | x3=0xffffffffffffffd0, x2=0x8fffffcc | - |
| 113 | `li x2, 0x8fffffcd` | x2:0x8fffffcc→0x8fffffcd | x2=0x8fffffcc | - |
| 114 | `li x3, 0x57` | x3:0xffffffffffffffd0→0x57 | x3=0xffffffffffffffd0 | - |
| 115 | `sb x3, 0(x2)` | mem([0x8fffffcd]:0x57→0x57) | x3=0x57, x2=0x8fffffcd | - |
| 116 | `li x2, 0x8fffffce` | x2:0x8fffffcd→0x8fffffce | x2=0x8fffffcd | - |
| 117 | `li x3, 0xffffffffffffffd7` | x3:0x57→0xffffffffffffffd7 | x3=0x57 | - |
| 118 | `sb x3, 0(x2)` | mem([0x8fffffce]:0xd7→0xd7) | x3=0xffffffffffffffd7, x2=0x8fffffce | - |
| 119 | `li x2, 0x8fffffcf` | x2:0x8fffffce→0x8fffffcf | x2=0x8fffffce | - |
| 120 | `li x3, 0x4f` | x3:0xffffffffffffffd7→0x4f | x3=0xffffffffffffffd7 | - |
| 121 | `sb x3, 0(x2)` | mem([0x8fffffcf]:0x4f→0x4f) | x3=0x4f, x2=0x8fffffcf | - |
| 122 | `li x2, 0x8fffffd0` | x2:0x8fffffcf→0x8fffffd0 | x2=0x8fffffcf | - |
| 123 | `li x3, 0xffffffffffffffc9` | x3:0x4f→0xffffffffffffffc9 | x3=0x4f | - |
| 124 | `sb x3, 0(x2)` | mem([0x8fffffd0]:0xc9→0xc9) | x3=0xffffffffffffffc9, x2=0x8fffffd0 | - |
| 125 | `li x2, 0x8fffffd1` | x2:0x8fffffd0→0x8fffffd1 | x2=0x8fffffd0 | - |
| 126 | `li x3, 0xffffffffffffff8c` | x3:0xffffffffffffffc9→0xffffffffffffff8c | x3=0xffffffffffffffc9 | - |
| 127 | `sb x3, 0(x2)` | mem([0x8fffffd1]:0x8c→0x8c) | x3=0xffffffffffffff8c, x2=0x8fffffd1 | - |
| 128 | `li x2, 0x8fffffd2` | x2:0x8fffffd1→0x8fffffd2 | x2=0x8fffffd1 | - |
| 129 | `li x3, 0xffffffffffffffdd` | x3:0xffffffffffffff8c→0xffffffffffffffdd | x3=0xffffffffffffff8c | - |
| 130 | `sb x3, 0(x2)` | mem([0x8fffffd2]:0xdd→0xdd) | x3=0xffffffffffffffdd, x2=0x8fffffd2 | - |
| 131 | `li x2, 0x8fffffd3` | x2:0x8fffffd2→0x8fffffd3 | x2=0x8fffffd2 | - |
| 132 | `li x3, 0xffffffffffffff80` | x3:0xffffffffffffffdd→0xffffffffffffff80 | x3=0xffffffffffffffdd | - |
| 133 | `sb x3, 0(x2)` | mem([0x8fffffd3]:0x80→0x80) | x3=0xffffffffffffff80, x2=0x8fffffd3 | - |
| 134 | `li x2, 0x8fffffd4` | x2:0x8fffffd3→0x8fffffd4 | x2=0x8fffffd3 | - |
| 135 | `li x3, 0x2b` | x3:0xffffffffffffff80→0x2b | x3=0xffffffffffffff80 | - |
| 136 | `sb x3, 0(x2)` | mem([0x8fffffd4]:0x2b→0x2b) | x3=0x2b, x2=0x8fffffd4 | - |
| 137 | `li x2, 0x8fffffd5` | x2:0x8fffffd4→0x8fffffd5 | x2=0x8fffffd4 | - |
| 138 | `li x3, 0x3d` | x3:0x2b→0x3d | x3=0x2b | - |
| 139 | `sb x3, 0(x2)` | mem([0x8fffffd5]:0x3d→0x3d) | x3=0x3d, x2=0x8fffffd5 | - |
| 140 | `li x2, 0x8fffffd6` | x2:0x8fffffd5→0x8fffffd6 | x2=0x8fffffd5 | - |
| 141 | `li x3, 0x61` | x3:0x3d→0x61 | x3=0x3d | - |
| 142 | `sb x3, 0(x2)` | mem([0x8fffffd6]:0x61→0x61) | x3=0x61, x2=0x8fffffd6 | - |
| 143 | `li x2, 0x8fffffd7` | x2:0x8fffffd6→0x8fffffd7 | x2=0x8fffffd6 | - |
| 144 | `li x3, 0x58` | x3:0x61→0x58 | x3=0x61 | - |
| 145 | `sb x3, 0(x2)` | mem([0x8fffffd7]:0x58→0x58) | x3=0x58, x2=0x8fffffd7 | - |
| 146 | `li x2, 0x8fffffd8` | x2:0x8fffffd7→0x8fffffd8 | x2=0x8fffffd7 | - |
| 147 | `li x3, 0x37` | x3:0x58→0x37 | x3=0x58 | - |
| 148 | `sb x3, 0(x2)` | mem([0x8fffffd8]:0x37→0x37) | x3=0x37, x2=0x8fffffd8 | - |
| 149 | `li x2, 0x8fffffd9` | x2:0x8fffffd8→0x8fffffd9 | x2=0x8fffffd8 | - |
| 150 | `li x3, 0xffffffffffffffe5` | x3:0x37→0xffffffffffffffe5 | x3=0x37 | - |
| 151 | `sb x3, 0(x2)` | mem([0x8fffffd9]:0xe5→0xe5) | x3=0xffffffffffffffe5, x2=0x8fffffd9 | - |
| 152 | `li x2, 0x8fffffda` | x2:0x8fffffd9→0x8fffffda | x2=0x8fffffd9 | - |
| 153 | `li x3, 0xffffffffffffff94` | x3:0xffffffffffffffe5→0xffffffffffffff94 | x3=0xffffffffffffffe5 | - |
| 154 | `sb x3, 0(x2)` | mem([0x8fffffda]:0x94→0x94) | x3=0xffffffffffffff94, x2=0x8fffffda | - |
| 155 | `li x2, 0x8fffffdb` | x2:0x8fffffda→0x8fffffdb | x2=0x8fffffda | - |
| 156 | `li x3, 0xffffffffffffffa4` | x3:0xffffffffffffff94→0xffffffffffffffa4 | x3=0xffffffffffffff94 | - |
| 157 | `sb x3, 0(x2)` | mem([0x8fffffdb]:0xa4→0xa4) | x3=0xffffffffffffffa4, x2=0x8fffffdb | - |
| 158 | `li x2, 0x8fffffdc` | x2:0x8fffffdb→0x8fffffdc | x2=0x8fffffdb | - |
| 159 | `li x3, 0xffffffffffffff9c` | x3:0xffffffffffffffa4→0xffffffffffffff9c | x3=0xffffffffffffffa4 | - |
| 160 | `sb x3, 0(x2)` | mem([0x8fffffdc]:0x9c→0x9c) | x3=0xffffffffffffff9c, x2=0x8fffffdc | - |
| 161 | `li x2, 0x8fffffdd` | x2:0x8fffffdc→0x8fffffdd | x2=0x8fffffdc | - |
| 162 | `li x3, 0x31` | x3:0xffffffffffffff9c→0x31 | x3=0xffffffffffffff9c | - |
| 163 | `sb x3, 0(x2)` | mem([0x8fffffdd]:0x31→0x31) | x3=0x31, x2=0x8fffffdd | - |
| 164 | `li x2, 0x8fffffde` | x2:0x8fffffdd→0x8fffffde | x2=0x8fffffdd | - |
| 165 | `li x3, 0x70` | x3:0x31→0x70 | x3=0x31 | - |
| 166 | `sb x3, 0(x2)` | mem([0x8fffffde]:0x70→0x70) | x3=0x70, x2=0x8fffffde | - |
| 167 | `li x2, 0x8fffffdf` | x2:0x8fffffde→0x8fffffdf | x2=0x8fffffde | - |
| 168 | `li x3, 0xffffffffffffffef` | x3:0x70→0xffffffffffffffef | x3=0x70 | - |
| 169 | `sb x3, 0(x2)` | mem([0x8fffffdf]:0xef→0xef) | x3=0xffffffffffffffef, x2=0x8fffffdf | - |
| 170 | `li x2, 0x8fffffe0` | x2:0x8fffffdf→0x8fffffe0 | x2=0x8fffffdf | - |
| 171 | `li x3, 0xffffffffffffffe3` | x3:0xffffffffffffffef→0xffffffffffffffe3 | x3=0xffffffffffffffef | - |
| 172 | `sb x3, 0(x2)` | mem([0x8fffffe0]:0xe3→0xe3) | x3=0xffffffffffffffe3, x2=0x8fffffe0 | - |
| 173 | `li x2, 0x8fffffe1` | x2:0x8fffffe0→0x8fffffe1 | x2=0x8fffffe0 | - |
| 174 | `li x3, 0xffffffffffffff8a` | x3:0xffffffffffffffe3→0xffffffffffffff8a | x3=0xffffffffffffffe3 | - |
| 175 | `sb x3, 0(x2)` | mem([0x8fffffe1]:0x8a→0x8a) | x3=0xffffffffffffff8a, x2=0x8fffffe1 | - |
| 176 | `li x2, 0x8fffffe2` | x2:0x8fffffe1→0x8fffffe2 | x2=0x8fffffe1 | - |
| 177 | `li x3, 0xffffffffffffffcc` | x3:0xffffffffffffff8a→0xffffffffffffffcc | x3=0xffffffffffffff8a | - |
| 178 | `sb x3, 0(x2)` | mem([0x8fffffe2]:0xcc→0xcc) | x3=0xffffffffffffffcc, x2=0x8fffffe2 | - |
| 179 | `li x2, 0x8fffffe3` | x2:0x8fffffe2→0x8fffffe3 | x2=0x8fffffe2 | - |
| 180 | `li x3, 0x35` | x3:0xffffffffffffffcc→0x35 | x3=0xffffffffffffffcc | - |
| 181 | `sb x3, 0(x2)` | mem([0x8fffffe3]:0x35→0x35) | x3=0x35, x2=0x8fffffe3 | - |
| 182 | `li x2, 0x8fffffe4` | x2:0x8fffffe3→0x8fffffe4 | x2=0x8fffffe3 | - |
| 183 | `li x3, 0x6c` | x3:0x35→0x6c | x3=0x35 | - |
| 184 | `sb x3, 0(x2)` | mem([0x8fffffe4]:0x6c→0x6c) | x3=0x6c, x2=0x8fffffe4 | - |
| 185 | `li x2, 0x8fffffe5` | x2:0x8fffffe4→0x8fffffe5 | x2=0x8fffffe4 | - |
| 186 | `li x3, 0xffffffffffffffca` | x3:0x6c→0xffffffffffffffca | x3=0x6c | - |
| 187 | `sb x3, 0(x2)` | mem([0x8fffffe5]:0xca→0xca) | x3=0xffffffffffffffca, x2=0x8fffffe5 | - |
| 188 | `li x2, 0x8fffffe6` | x2:0x8fffffe5→0x8fffffe6 | x2=0x8fffffe5 | - |
| 189 | `li x3, 0xffffffffffffff9d` | x3:0xffffffffffffffca→0xffffffffffffff9d | x3=0xffffffffffffffca | - |
| 190 | `sb x3, 0(x2)` | mem([0x8fffffe6]:0x9d→0x9d) | x3=0xffffffffffffff9d, x2=0x8fffffe6 | - |
| 191 | `li x2, 0x8fffffe7` | x2:0x8fffffe6→0x8fffffe7 | x2=0x8fffffe6 | - |
| 192 | `li x3, 0x1f` | x3:0xffffffffffffff9d→0x1f | x3=0xffffffffffffff9d | - |
| 193 | `sb x3, 0(x2)` | mem([0x8fffffe7]:0x1f→0x1f) | x3=0x1f, x2=0x8fffffe7 | - |
| 194 | `li x2, 0x8fffffe8` | x2:0x8fffffe7→0x8fffffe8 | x2=0x8fffffe7 | - |
| 195 | `li x3, 0x46` | x3:0x1f→0x46 | x3=0x1f | - |
| 196 | `sb x3, 0(x2)` | mem([0x8fffffe8]:0x46→0x46) | x3=0x46, x2=0x8fffffe8 | - |
| 197 | `li x2, 0x8fffffe9` | x2:0x8fffffe8→0x8fffffe9 | x2=0x8fffffe8 | - |
| 198 | `li x3, 0xffffffffffffffbd` | x3:0x46→0xffffffffffffffbd | x3=0x46 | - |
| 199 | `sb x3, 0(x2)` | mem([0x8fffffe9]:0xbd→0xbd) | x3=0xffffffffffffffbd, x2=0x8fffffe9 | - |
| 200 | `li x2, 0x8fffffea` | x2:0x8fffffe9→0x8fffffea | x2=0x8fffffe9 | - |
| 201 | `li x3, 0x58` | x3:0xffffffffffffffbd→0x58 | x3=0xffffffffffffffbd | - |
| 202 | `sb x3, 0(x2)` | mem([0x8fffffea]:0x58→0x58) | x3=0x58, x2=0x8fffffea | - |
| 203 | `li x2, 0x8fffffeb` | x2:0x8fffffea→0x8fffffeb | x2=0x8fffffea | - |
| 204 | `li x3, 0xffffffffffffffe7` | x3:0x58→0xffffffffffffffe7 | x3=0x58 | - |
| 205 | `sb x3, 0(x2)` | mem([0x8fffffeb]:0xe7→0xe7) | x3=0xffffffffffffffe7, x2=0x8fffffeb | - |
| 206 | `li x2, 0x8fffffec` | x2:0x8fffffeb→0x8fffffec | x2=0x8fffffeb | - |
| 207 | `li x3, 0x4c` | x3:0xffffffffffffffe7→0x4c | x3=0xffffffffffffffe7 | - |
| 208 | `sb x3, 0(x2)` | mem([0x8fffffec]:0x4c→0x4c) | x3=0x4c, x2=0x8fffffec | - |
| 209 | `li x2, 0x8fffffed` | x2:0x8fffffec→0x8fffffed | x2=0x8fffffec | - |
| 210 | `li x3, 0x18` | x3:0x4c→0x18 | x3=0x4c | - |
| 211 | `sb x3, 0(x2)` | mem([0x8fffffed]:0x18→0x18) | x3=0x18, x2=0x8fffffed | - |
| 212 | `li x2, 0x8fffffee` | x2:0x8fffffed→0x8fffffee | x2=0x8fffffed | - |
| 213 | `li x3, 0x52` | x3:0x18→0x52 | x3=0x18 | - |
| 214 | `sb x3, 0(x2)` | mem([0x8fffffee]:0x52→0x52) | x3=0x52, x2=0x8fffffee | - |
| 215 | `li x2, 0x8fffffef` | x2:0x8fffffee→0x8fffffef | x2=0x8fffffee | - |
| 216 | `li x3, 0x6b` | x3:0x52→0x6b | x3=0x52 | - |
| 217 | `sb x3, 0(x2)` | mem([0x8fffffef]:0x6b→0x6b) | x3=0x6b, x2=0x8fffffef | - |
| 218 | `li x2, 0x8ffffff0` | x2:0x8fffffef→0x8ffffff0 | x2=0x8fffffef | - |
| 219 | `li x3, 0xffffffffffffffb7` | x3:0x6b→0xffffffffffffffb7 | x3=0x6b | - |
| 220 | `sb x3, 0(x2)` | mem([0x8ffffff0]:0xb7→0xb7) | x3=0xffffffffffffffb7, x2=0x8ffffff0 | - |
| 221 | `li x2, 0x8ffffff1` | x2:0x8ffffff0→0x8ffffff1 | x2=0x8ffffff0 | - |
| 222 | `li x3, 0xffffffffffffffbf` | x3:0xffffffffffffffb7→0xffffffffffffffbf | x3=0xffffffffffffffb7 | - |
| 223 | `sb x3, 0(x2)` | mem([0x8ffffff1]:0xbf→0xbf) | x3=0xffffffffffffffbf, x2=0x8ffffff1 | - |
| 224 | `li x2, 0x8ffffff2` | x2:0x8ffffff1→0x8ffffff2 | x2=0x8ffffff1 | - |
| 225 | `li x3, 0xfffffffffffffff0` | x3:0xffffffffffffffbf→0xfffffffffffffff0 | x3=0xffffffffffffffbf | - |
| 226 | `sb x3, 0(x2)` | mem([0x8ffffff2]:0xf0→0xf0) | x3=0xfffffffffffffff0, x2=0x8ffffff2 | - |
| 227 | `li x2, 0x8ffffff3` | x2:0x8ffffff2→0x8ffffff3 | x2=0x8ffffff2 | - |
| 228 | `li x3, 0xffffffffffffffaa` | x3:0xfffffffffffffff0→0xffffffffffffffaa | x3=0xfffffffffffffff0 | - |
| 229 | `sb x3, 0(x2)` | mem([0x8ffffff3]:0xaa→0xaa) | x3=0xffffffffffffffaa, x2=0x8ffffff3 | - |
| 230 | `li x2, 0x8ffffff4` | x2:0x8ffffff3→0x8ffffff4 | x2=0x8ffffff3 | - |
| 231 | `li x3, 0x6b` | x3:0xffffffffffffffaa→0x6b | x3=0xffffffffffffffaa | - |
| 232 | `sb x3, 0(x2)` | mem([0x8ffffff4]:0x6b→0x6b) | x3=0x6b, x2=0x8ffffff4 | - |
| 233 | `li x2, 0x8ffffff5` | x2:0x8ffffff4→0x8ffffff5 | x2=0x8ffffff4 | - |
| 234 | `li x3, 0x22` | x3:0x6b→0x22 | x3=0x6b | - |
| 235 | `sb x3, 0(x2)` | mem([0x8ffffff5]:0x22→0x22) | x3=0x22, x2=0x8ffffff5 | - |
| 236 | `li x2, 0x8ffffff6` | x2:0x8ffffff5→0x8ffffff6 | x2=0x8ffffff5 | - |
| 237 | `li x3, 0x6d` | x3:0x22→0x6d | x3=0x22 | - |
| 238 | `sb x3, 0(x2)` | mem([0x8ffffff6]:0x6d→0x6d) | x3=0x6d, x2=0x8ffffff6 | - |
| 239 | `li x2, 0x8ffffff7` | x2:0x8ffffff6→0x8ffffff7 | x2=0x8ffffff6 | - |
| 240 | `li x3, 0x1b` | x3:0x6d→0x1b | x3=0x6d | - |
| 241 | `sb x3, 0(x2)` | mem([0x8ffffff7]:0x1b→0x1b) | x3=0x1b, x2=0x8ffffff7 | - |
| 242 | `li x2, 0x2b4600c8e6b6692f` | x2:0x8ffffff7→0x2b4600c8e6b6692f | x2=0x8ffffff7 | - |
| 243 | `fmv.d.x f16, x2` | f16:0x2b4600c8e6b6692f→0x2b4600c8e6b6692f | f16=0x2b4600c8e6b6692f, x2=0x2b4600c8e6b6692f | - |
| 244 | `li x2, 0xfff0000000000000` | x2:0x2b4600c8e6b6692f→0xfff0000000000000 | x2=0x2b4600c8e6b6692f | - |
| 245 | `fmv.d.x f17, x2` | f17:0xfa02b1beba3e8674→0xfff0000000000000 | f17=0xfa02b1beba3e8674, x2=0xfff0000000000000 | - |
| 246 | `li x2, 0x43df91a14a1615e8` | x2:0xfff0000000000000→0x43df91a14a1615e8 | x2=0xfff0000000000000 | - |
| 247 | `fmv.d.x f18, x2` | f18:0x1dfc2438f9203479→0x43df91a14a1615e8 | f18=0x1dfc2438f9203479, x2=0x43df91a14a1615e8 | - |
| 248 | `li x2, 0xffffffffffff7e00` | x2:0x43df91a14a1615e8→0xffffffffffff7e00 | x2=0x43df91a14a1615e8 | - |
| 249 | `fmv.d.x f19, x2` | f19:0xa10954ad81d93399→0xffffffffffff7e00 | f19=0xa10954ad81d93399, x2=0xffffffffffff7e00 | - |
| 250 | `li x2, 0xffffffff7fc00000` | x2:0xffffffffffff7e00→0xffffffff7fc00000 | x2=0xffffffffffff7e00 | - |
| 251 | `fmv.d.x f20, x2` | f20:0xd8c7542e84877169→0xffffffff7fc00000 | f20=0xd8c7542e84877169, x2=0xffffffff7fc00000 | - |
| 252 | `li x2, 0xfcf14d2175ec8fdb` | x2:0xffffffff7fc00000→0xfcf14d2175ec8fdb | x2=0xffffffff7fc00000 | - |
| 253 | `fmv.d.x f21, x2` | f21:0xfcf14d2175ec8fdb→0xfcf14d2175ec8fdb | f21=0xfcf14d2175ec8fdb, x2=0xfcf14d2175ec8fdb | - |
| 254 | `li x2, 0xeef0102372fafe44` | x2:0xfcf14d2175ec8fdb→0xeef0102372fafe44 | x2=0xfcf14d2175ec8fdb | - |
| 255 | `fmv.d.x f22, x2` | f22:0xeef0102372fafe44→0xeef0102372fafe44 | f22=0xeef0102372fafe44, x2=0xeef0102372fafe44 | - |
| 256 | `li x2, 0xbff0000000000000` | x2:0xeef0102372fafe44→0xbff0000000000000 | x2=0xeef0102372fafe44 | - |
| 257 | `fmv.d.x f23, x2` | f23:0x5a0e5d3772288b0a→0xbff0000000000000 | f23=0x5a0e5d3772288b0a, x2=0xbff0000000000000 | - |
| 258 | `li x2, 0xdf980face8328d61` | x2:0xbff0000000000000→0xdf980face8328d61 | x2=0xbff0000000000000 | - |
| 259 | `fmv.d.x f24, x2` | f24:0xdf980face8328d61→0xdf980face8328d61 | f24=0xdf980face8328d61, x2=0xdf980face8328d61 | - |
| 260 | `li x2, 0x138f8808c50c3c59` | x2:0xdf980face8328d61→0x138f8808c50c3c59 | x2=0xdf980face8328d61 | - |
| 261 | `fmv.d.x f25, x2` | f25:0x138f8808c50c3c59→0x138f8808c50c3c59 | f25=0x138f8808c50c3c59, x2=0x138f8808c50c3c59 | - |
| 262 | `li x2, 0x8ffffff0` | x2:0x138f8808c50c3c59→0x8ffffff0 | x2=0x138f8808c50c3c59 | - |
| 263 | `li x3, 0x0` | x3:0x1b→0x0 | x3=0x1b | - |
| 264 | `li x4, 0x8fffffc0` | x4:0x0→0x8fffffc0 | x4=0x0 | - |
| 265 | `li x16, 0xe259af3d2b0b2a0b` | x16:0xaad12a195e10ba64→0xe259af3d2b0b2a0b | x16=0xaad12a195e10ba64 | - |
| 266 | `li x17, 0xfffffdffffffdfff` | x17:0xfa201687be328eba→0xfffffdffffffdfff | x17=0xfa201687be328eba | - |
| 267 | `li x18, 0x0` | x18:0x7193b6d8bc37b1a→0x0 | x18=0x7193b6d8bc37b1a | - |
| 268 | `li x19, 0x0` | x19:0xa5de16e00d7066f9→0x0 | x19=0xa5de16e00d7066f9 | - |
| 269 | `li x20, 0x0` | x20:0x7e4685285857a0fb→0x0 | x20=0x7e4685285857a0fb | - |
| 270 | `li x21, 0x0` | x21:0xdb867fbdee0134e9→0x0 | x21=0xdb867fbdee0134e9 | - |
| 271 | `li x22, 0x8000000000000000` | x22:0xc5cc88ec6415223a→0x8000000000000000 | x22=0xc5cc88ec6415223a | - |
| 272 | `li x23, 0xfffffffe` | x23:0xed29470c1ec4152c→0xfffffffe | x23=0xed29470c1ec4152c | - |
| 273 | `li x24, 0xfffffffe` | x24:0xcf9f63fbc34a56dd→0xfffffffe | x24=0xcf9f63fbc34a56dd | - |
| 274 | `li x25, 0xf53067b10c4714df` | x25:0xf53067b10c4714df→0xf53067b10c4714df | x25=0xf53067b10c4714df | - |
| 275 | `flt.h x23, f17, f19` | f23:0xbff0000000000000→0x0 | x23=0xfffffffe, f17=0xfff0000000000000, f19=0xffffffffffff7e00 | - |
| 276 | `addi x19, x23, 0` | x19:0x0→0x0 | x19=0x0, x23=0xfffffffe | - |

## 📈 统计摘要

| 统计项 | 值 |
|--------|-----|
| 有写入操作的指令数 | 277 (100.00%) |
| 产生异常的指令数 | 0 (0.00%) |
| 正常执行的指令数 | 277 (100.00%) |
