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
| 0 | `li x16, 0xe642214d85330a30` | x16:?→0xe642214d85330a30 | - | - |
| 1 | `li x17, 0xa83f10c0efbbb067` | x17:?→0xa83f10c0efbbb067 | - | - |
| 2 | `li x18, 0xaffe4438116e0091` | x18:?→0xaffe4438116e0091 | - | - |
| 3 | `li x19, 0xdf9dad12b2fd63f0` | x19:?→0xdf9dad12b2fd63f0 | - | - |
| 4 | `li x20, 0x75555d3fc32c14f9` | x20:?→0x75555d3fc32c14f9 | - | - |
| 5 | `li x21, 0x45dd64285319dd2d` | x21:?→0x45dd64285319dd2d | - | - |
| 6 | `li x22, 0x813be3009eb338f` | x22:?→0x813be3009eb338f | - | - |
| 7 | `li x23, 0xdb8731f7cf17e2eb` | x23:?→0xdb8731f7cf17e2eb | - | - |
| 8 | `li x24, 0xe9bc2ef2d8a2f525` | x24:?→0xe9bc2ef2d8a2f525 | - | - |
| 9 | `li x25, 0xf09ed16216d01f19` | x25:?→0xf09ed16216d01f19 | - | - |
| 10 | `li x2, 0xda2adea20640a7bf` | x2:?→0xda2adea20640a7bf | - | - |
| 11 | `fmv.d.x f16, x2` | f16:?→0xda2adea20640a7bf | x2=0xda2adea20640a7bf | - |
| 12 | `li x2, 0xe78bf0d82dd7aa72` | x2:0xda2adea20640a7bf→0xe78bf0d82dd7aa72 | x2=0xda2adea20640a7bf | - |
| 13 | `fmv.d.x f17, x2` | f17:?→0xe78bf0d82dd7aa72 | x2=0xe78bf0d82dd7aa72 | - |
| 14 | `li x2, 0xadf4a72d3abbcacf` | x2:0xe78bf0d82dd7aa72→0xadf4a72d3abbcacf | x2=0xe78bf0d82dd7aa72 | - |
| 15 | `fmv.d.x f18, x2` | f18:?→0xadf4a72d3abbcacf | x2=0xadf4a72d3abbcacf | - |
| 16 | `li x2, 0x2694461fe6f9a0da` | x2:0xadf4a72d3abbcacf→0x2694461fe6f9a0da | x2=0xadf4a72d3abbcacf | - |
| 17 | `fmv.d.x f19, x2` | f19:?→0x2694461fe6f9a0da | x2=0x2694461fe6f9a0da | - |
| 18 | `li x2, 0x346cd9a6a9c41c6a` | x2:0x2694461fe6f9a0da→0x346cd9a6a9c41c6a | x2=0x2694461fe6f9a0da | - |
| 19 | `fmv.d.x f20, x2` | f20:?→0x346cd9a6a9c41c6a | x2=0x346cd9a6a9c41c6a | - |
| 20 | `li x2, 0xf9ba27b3efbdabb1` | x2:0x346cd9a6a9c41c6a→0xf9ba27b3efbdabb1 | x2=0x346cd9a6a9c41c6a | - |
| 21 | `fmv.d.x f21, x2` | f21:?→0xf9ba27b3efbdabb1 | x2=0xf9ba27b3efbdabb1 | - |
| 22 | `li x2, 0x8c62049acefada5e` | x2:0xf9ba27b3efbdabb1→0x8c62049acefada5e | x2=0xf9ba27b3efbdabb1 | - |
| 23 | `fmv.d.x f22, x2` | f22:?→0x8c62049acefada5e | x2=0x8c62049acefada5e | - |
| 24 | `li x2, 0xa2414a840ee3c041` | x2:0x8c62049acefada5e→0xa2414a840ee3c041 | x2=0x8c62049acefada5e | - |
| 25 | `fmv.d.x f23, x2` | f23:?→0xa2414a840ee3c041 | x2=0xa2414a840ee3c041 | - |
| 26 | `li x2, 0x664a703f0c3c3eed` | x2:0xa2414a840ee3c041→0x664a703f0c3c3eed | x2=0xa2414a840ee3c041 | - |
| 27 | `fmv.d.x f24, x2` | f24:?→0x664a703f0c3c3eed | x2=0x664a703f0c3c3eed | - |
| 28 | `li x2, 0x79a0491b4db35065` | x2:0x664a703f0c3c3eed→0x79a0491b4db35065 | x2=0x664a703f0c3c3eed | - |
| 29 | `fmv.d.x f25, x2` | f25:?→0x79a0491b4db35065 | x2=0x79a0491b4db35065 | - |
| 30 | `li x3, 0x8fffffb8` | x3:?→0x8fffffb8 | - | - |
| 31 | `li x4, 0xdfec05392f46f140` | x4:?→0xdfec05392f46f140 | - | - |
| 32 | `sd x4, 0(x3)` | mem([0x8fffffb8]:?→0x40,[0x8fffffb9]:?→0xf1,[0x8fffffba]:?→0x46,[0x8fffffbb]:?→0x2f,[0x8fffffbc]:?→0x39,[0x8fffffbd]:?→0x05,[0x8fffffbe]:?→0xec,[0x8fffffbf]:?→0xdf) | x4=0xdfec05392f46f140, x3=0x8fffffb8 | - |
| 33 | `li x4, 0xb149fba7b1d6ded5` | x4:0xdfec05392f46f140→0xb149fba7b1d6ded5 | x4=0xdfec05392f46f140 | - |
| 34 | `sd x4, 8(x3)` | mem([0x8fffffc0]:?→0xd5,[0x8fffffc1]:?→0xde,[0x8fffffc2]:?→0xd6,[0x8fffffc3]:?→0xb1,[0x8fffffc4]:?→0xa7,[0x8fffffc5]:?→0xfb,[0x8fffffc6]:?→0x49,[0x8fffffc7]:?→0xb1) | x4=0xb149fba7b1d6ded5, x3=0x8fffffb8 | - |
| 35 | `li x4, 0xd2c32a2d0c31c565` | x4:0xb149fba7b1d6ded5→0xd2c32a2d0c31c565 | x4=0xb149fba7b1d6ded5 | - |
| 36 | `sd x4, 16(x3)` | mem([0x8fffffc8]:?→0x65,[0x8fffffc9]:?→0xc5,[0x8fffffca]:?→0x31,[0x8fffffcb]:?→0x0c,[0x8fffffcc]:?→0x2d,[0x8fffffcd]:?→0x2a,[0x8fffffce]:?→0xc3,[0x8fffffcf]:?→0xd2) | x4=0xd2c32a2d0c31c565, x3=0x8fffffb8 | - |
| 37 | `li x4, 0xd11d0727cc743eb6` | x4:0xd2c32a2d0c31c565→0xd11d0727cc743eb6 | x4=0xd2c32a2d0c31c565 | - |
| 38 | `sd x4, 24(x3)` | mem([0x8fffffd0]:?→0xb6,[0x8fffffd1]:?→0x3e,[0x8fffffd2]:?→0x74,[0x8fffffd3]:?→0xcc,[0x8fffffd4]:?→0x27,[0x8fffffd5]:?→0x07,[0x8fffffd6]:?→0x1d,[0x8fffffd7]:?→0xd1) | x4=0xd11d0727cc743eb6, x3=0x8fffffb8 | - |
| 39 | `li x4, 0x9ca06dc46219d744` | x4:0xd11d0727cc743eb6→0x9ca06dc46219d744 | x4=0xd11d0727cc743eb6 | - |
| 40 | `sd x4, 32(x3)` | mem([0x8fffffd8]:?→0x44,[0x8fffffd9]:?→0xd7,[0x8fffffda]:?→0x19,[0x8fffffdb]:?→0x62,[0x8fffffdc]:?→0xc4,[0x8fffffdd]:?→0x6d,[0x8fffffde]:?→0xa0,[0x8fffffdf]:?→0x9c) | x4=0x9ca06dc46219d744, x3=0x8fffffb8 | - |
| 41 | `li x4, 0x4cfe39ee1f287251` | x4:0x9ca06dc46219d744→0x4cfe39ee1f287251 | x4=0x9ca06dc46219d744 | - |
| 42 | `sd x4, 40(x3)` | mem([0x8fffffe0]:?→0x51,[0x8fffffe1]:?→0x72,[0x8fffffe2]:?→0x28,[0x8fffffe3]:?→0x1f,[0x8fffffe4]:?→0xee,[0x8fffffe5]:?→0x39,[0x8fffffe6]:?→0xfe,[0x8fffffe7]:?→0x4c) | x4=0x4cfe39ee1f287251, x3=0x8fffffb8 | - |
| 43 | `li x4, 0x530e07d3d99259d6` | x4:0x4cfe39ee1f287251→0x530e07d3d99259d6 | x4=0x4cfe39ee1f287251 | - |
| 44 | `sd x4, 48(x3)` | mem([0x8fffffe8]:?→0xd6,[0x8fffffe9]:?→0x59,[0x8fffffea]:?→0x92,[0x8fffffeb]:?→0xd9,[0x8fffffec]:?→0xd3,[0x8fffffed]:?→0x07,[0x8fffffee]:?→0x0e,[0x8fffffef]:?→0x53) | x4=0x530e07d3d99259d6, x3=0x8fffffb8 | - |
| 45 | `li x4, 0x8be08706ebc8f160` | x4:0x530e07d3d99259d6→0x8be08706ebc8f160 | x4=0x530e07d3d99259d6 | - |
| 46 | `sd x4, 56(x3)` | mem([0x8ffffff0]:?→0x60,[0x8ffffff1]:?→0xf1,[0x8ffffff2]:?→0xc8,[0x8ffffff3]:?→0xeb,[0x8ffffff4]:?→0x06,[0x8ffffff5]:?→0x87,[0x8ffffff6]:?→0xe0,[0x8ffffff7]:?→0x8b) | x4=0x8be08706ebc8f160, x3=0x8fffffb8 | - |
| 47 | `li x2, 0` | x2:0x79a0491b4db35065→0x0 | x2=0x79a0491b4db35065 | - |
| 48 | `li x3, 0` | x3:0x8fffffb8→0x0 | x3=0x8fffffb8 | - |
| 49 | `li x4, 0` | x4:0x8be08706ebc8f160→0x0 | x4=0x8be08706ebc8f160 | - |
| 50 | `li x2, 0x8fffffb8` | x2:0x0→0x8fffffb8 | x2=0x0 | - |
| 51 | `li x3, 0x40` | x3:0x0→0x40 | x3=0x0 | - |
| 52 | `sb x3, 0(x2)` | mem([0x8fffffb8]:0x40→0x40) | x3=0x40, x2=0x8fffffb8 | - |
| 53 | `li x2, 0x8fffffb9` | x2:0x8fffffb8→0x8fffffb9 | x2=0x8fffffb8 | - |
| 54 | `li x3, 0xfffffffffffffff1` | x3:0x40→0xfffffffffffffff1 | x3=0x40 | - |
| 55 | `sb x3, 0(x2)` | mem([0x8fffffb9]:0xf1→0xf1) | x3=0xfffffffffffffff1, x2=0x8fffffb9 | - |
| 56 | `li x2, 0x8fffffba` | x2:0x8fffffb9→0x8fffffba | x2=0x8fffffb9 | - |
| 57 | `li x3, 0x46` | x3:0xfffffffffffffff1→0x46 | x3=0xfffffffffffffff1 | - |
| 58 | `sb x3, 0(x2)` | mem([0x8fffffba]:0x46→0x46) | x3=0x46, x2=0x8fffffba | - |
| 59 | `li x2, 0x8fffffbb` | x2:0x8fffffba→0x8fffffbb | x2=0x8fffffba | - |
| 60 | `li x3, 0x2f` | x3:0x46→0x2f | x3=0x46 | - |
| 61 | `sb x3, 0(x2)` | mem([0x8fffffbb]:0x2f→0x2f) | x3=0x2f, x2=0x8fffffbb | - |
| 62 | `li x2, 0x8fffffbc` | x2:0x8fffffbb→0x8fffffbc | x2=0x8fffffbb | - |
| 63 | `li x3, 0x39` | x3:0x2f→0x39 | x3=0x2f | - |
| 64 | `sb x3, 0(x2)` | mem([0x8fffffbc]:0x39→0x39) | x3=0x39, x2=0x8fffffbc | - |
| 65 | `li x2, 0x8fffffbd` | x2:0x8fffffbc→0x8fffffbd | x2=0x8fffffbc | - |
| 66 | `li x3, 0x5` | x3:0x39→0x5 | x3=0x39 | - |
| 67 | `sb x3, 0(x2)` | mem([0x8fffffbd]:0x05→0x05) | x3=0x5, x2=0x8fffffbd | - |
| 68 | `li x2, 0x8fffffbe` | x2:0x8fffffbd→0x8fffffbe | x2=0x8fffffbd | - |
| 69 | `li x3, 0xffffffffffffffec` | x3:0x5→0xffffffffffffffec | x3=0x5 | - |
| 70 | `sb x3, 0(x2)` | mem([0x8fffffbe]:0xec→0xec) | x3=0xffffffffffffffec, x2=0x8fffffbe | - |
| 71 | `li x2, 0x8fffffbf` | x2:0x8fffffbe→0x8fffffbf | x2=0x8fffffbe | - |
| 72 | `li x3, 0xffffffffffffffdf` | x3:0xffffffffffffffec→0xffffffffffffffdf | x3=0xffffffffffffffec | - |
| 73 | `sb x3, 0(x2)` | mem([0x8fffffbf]:0xdf→0xdf) | x3=0xffffffffffffffdf, x2=0x8fffffbf | - |
| 74 | `li x2, 0x8fffffc0` | x2:0x8fffffbf→0x8fffffc0 | x2=0x8fffffbf | - |
| 75 | `li x3, 0xffffffffffffffd5` | x3:0xffffffffffffffdf→0xffffffffffffffd5 | x3=0xffffffffffffffdf | - |
| 76 | `sb x3, 0(x2)` | mem([0x8fffffc0]:0xd5→0xd5) | x3=0xffffffffffffffd5, x2=0x8fffffc0 | - |
| 77 | `li x2, 0x8fffffc1` | x2:0x8fffffc0→0x8fffffc1 | x2=0x8fffffc0 | - |
| 78 | `li x3, 0xffffffffffffffde` | x3:0xffffffffffffffd5→0xffffffffffffffde | x3=0xffffffffffffffd5 | - |
| 79 | `sb x3, 0(x2)` | mem([0x8fffffc1]:0xde→0xde) | x3=0xffffffffffffffde, x2=0x8fffffc1 | - |
| 80 | `li x2, 0x8fffffc2` | x2:0x8fffffc1→0x8fffffc2 | x2=0x8fffffc1 | - |
| 81 | `li x3, 0xffffffffffffffd6` | x3:0xffffffffffffffde→0xffffffffffffffd6 | x3=0xffffffffffffffde | - |
| 82 | `sb x3, 0(x2)` | mem([0x8fffffc2]:0xd6→0xd6) | x3=0xffffffffffffffd6, x2=0x8fffffc2 | - |
| 83 | `li x2, 0x8fffffc3` | x2:0x8fffffc2→0x8fffffc3 | x2=0x8fffffc2 | - |
| 84 | `li x3, 0xffffffffffffffb1` | x3:0xffffffffffffffd6→0xffffffffffffffb1 | x3=0xffffffffffffffd6 | - |
| 85 | `sb x3, 0(x2)` | mem([0x8fffffc3]:0xb1→0xb1) | x3=0xffffffffffffffb1, x2=0x8fffffc3 | - |
| 86 | `li x2, 0x8fffffc4` | x2:0x8fffffc3→0x8fffffc4 | x2=0x8fffffc3 | - |
| 87 | `li x3, 0xffffffffffffffa7` | x3:0xffffffffffffffb1→0xffffffffffffffa7 | x3=0xffffffffffffffb1 | - |
| 88 | `sb x3, 0(x2)` | mem([0x8fffffc4]:0xa7→0xa7) | x3=0xffffffffffffffa7, x2=0x8fffffc4 | - |
| 89 | `li x2, 0x8fffffc5` | x2:0x8fffffc4→0x8fffffc5 | x2=0x8fffffc4 | - |
| 90 | `li x3, 0xfffffffffffffffb` | x3:0xffffffffffffffa7→0xfffffffffffffffb | x3=0xffffffffffffffa7 | - |
| 91 | `sb x3, 0(x2)` | mem([0x8fffffc5]:0xfb→0xfb) | x3=0xfffffffffffffffb, x2=0x8fffffc5 | - |
| 92 | `li x2, 0x8fffffc6` | x2:0x8fffffc5→0x8fffffc6 | x2=0x8fffffc5 | - |
| 93 | `li x3, 0x49` | x3:0xfffffffffffffffb→0x49 | x3=0xfffffffffffffffb | - |
| 94 | `sb x3, 0(x2)` | mem([0x8fffffc6]:0x49→0x49) | x3=0x49, x2=0x8fffffc6 | - |
| 95 | `li x2, 0x8fffffc7` | x2:0x8fffffc6→0x8fffffc7 | x2=0x8fffffc6 | - |
| 96 | `li x3, 0xffffffffffffffb1` | x3:0x49→0xffffffffffffffb1 | x3=0x49 | - |
| 97 | `sb x3, 0(x2)` | mem([0x8fffffc7]:0xb1→0xb1) | x3=0xffffffffffffffb1, x2=0x8fffffc7 | - |
| 98 | `li x2, 0x8fffffc8` | x2:0x8fffffc7→0x8fffffc8 | x2=0x8fffffc7 | - |
| 99 | `li x3, 0x65` | x3:0xffffffffffffffb1→0x65 | x3=0xffffffffffffffb1 | - |
| 100 | `sb x3, 0(x2)` | mem([0x8fffffc8]:0x65→0x65) | x3=0x65, x2=0x8fffffc8 | - |
| 101 | `li x2, 0x8fffffc9` | x2:0x8fffffc8→0x8fffffc9 | x2=0x8fffffc8 | - |
| 102 | `li x3, 0xffffffffffffffc5` | x3:0x65→0xffffffffffffffc5 | x3=0x65 | - |
| 103 | `sb x3, 0(x2)` | mem([0x8fffffc9]:0xc5→0xc5) | x3=0xffffffffffffffc5, x2=0x8fffffc9 | - |
| 104 | `li x2, 0x8fffffca` | x2:0x8fffffc9→0x8fffffca | x2=0x8fffffc9 | - |
| 105 | `li x3, 0x31` | x3:0xffffffffffffffc5→0x31 | x3=0xffffffffffffffc5 | - |
| 106 | `sb x3, 0(x2)` | mem([0x8fffffca]:0x31→0x31) | x3=0x31, x2=0x8fffffca | - |
| 107 | `li x2, 0x8fffffcb` | x2:0x8fffffca→0x8fffffcb | x2=0x8fffffca | - |
| 108 | `li x3, 0xc` | x3:0x31→0xc | x3=0x31 | - |
| 109 | `sb x3, 0(x2)` | mem([0x8fffffcb]:0x0c→0x0c) | x3=0xc, x2=0x8fffffcb | - |
| 110 | `li x2, 0x8fffffcc` | x2:0x8fffffcb→0x8fffffcc | x2=0x8fffffcb | - |
| 111 | `li x3, 0x2d` | x3:0xc→0x2d | x3=0xc | - |
| 112 | `sb x3, 0(x2)` | mem([0x8fffffcc]:0x2d→0x2d) | x3=0x2d, x2=0x8fffffcc | - |
| 113 | `li x2, 0x8fffffcd` | x2:0x8fffffcc→0x8fffffcd | x2=0x8fffffcc | - |
| 114 | `li x3, 0x2a` | x3:0x2d→0x2a | x3=0x2d | - |
| 115 | `sb x3, 0(x2)` | mem([0x8fffffcd]:0x2a→0x2a) | x3=0x2a, x2=0x8fffffcd | - |
| 116 | `li x2, 0x8fffffce` | x2:0x8fffffcd→0x8fffffce | x2=0x8fffffcd | - |
| 117 | `li x3, 0xffffffffffffffc3` | x3:0x2a→0xffffffffffffffc3 | x3=0x2a | - |
| 118 | `sb x3, 0(x2)` | mem([0x8fffffce]:0xc3→0xc3) | x3=0xffffffffffffffc3, x2=0x8fffffce | - |
| 119 | `li x2, 0x8fffffcf` | x2:0x8fffffce→0x8fffffcf | x2=0x8fffffce | - |
| 120 | `li x3, 0xffffffffffffffd2` | x3:0xffffffffffffffc3→0xffffffffffffffd2 | x3=0xffffffffffffffc3 | - |
| 121 | `sb x3, 0(x2)` | mem([0x8fffffcf]:0xd2→0xd2) | x3=0xffffffffffffffd2, x2=0x8fffffcf | - |
| 122 | `li x2, 0x8fffffd0` | x2:0x8fffffcf→0x8fffffd0 | x2=0x8fffffcf | - |
| 123 | `li x3, 0xffffffffffffffb6` | x3:0xffffffffffffffd2→0xffffffffffffffb6 | x3=0xffffffffffffffd2 | - |
| 124 | `sb x3, 0(x2)` | mem([0x8fffffd0]:0xb6→0xb6) | x3=0xffffffffffffffb6, x2=0x8fffffd0 | - |
| 125 | `li x2, 0x8fffffd1` | x2:0x8fffffd0→0x8fffffd1 | x2=0x8fffffd0 | - |
| 126 | `li x3, 0x3e` | x3:0xffffffffffffffb6→0x3e | x3=0xffffffffffffffb6 | - |
| 127 | `sb x3, 0(x2)` | mem([0x8fffffd1]:0x3e→0x3e) | x3=0x3e, x2=0x8fffffd1 | - |
| 128 | `li x2, 0x8fffffd2` | x2:0x8fffffd1→0x8fffffd2 | x2=0x8fffffd1 | - |
| 129 | `li x3, 0x74` | x3:0x3e→0x74 | x3=0x3e | - |
| 130 | `sb x3, 0(x2)` | mem([0x8fffffd2]:0x74→0x74) | x3=0x74, x2=0x8fffffd2 | - |
| 131 | `li x2, 0x8fffffd3` | x2:0x8fffffd2→0x8fffffd3 | x2=0x8fffffd2 | - |
| 132 | `li x3, 0xffffffffffffffcc` | x3:0x74→0xffffffffffffffcc | x3=0x74 | - |
| 133 | `sb x3, 0(x2)` | mem([0x8fffffd3]:0xcc→0xcc) | x3=0xffffffffffffffcc, x2=0x8fffffd3 | - |
| 134 | `li x2, 0x8fffffd4` | x2:0x8fffffd3→0x8fffffd4 | x2=0x8fffffd3 | - |
| 135 | `li x3, 0x27` | x3:0xffffffffffffffcc→0x27 | x3=0xffffffffffffffcc | - |
| 136 | `sb x3, 0(x2)` | mem([0x8fffffd4]:0x27→0x27) | x3=0x27, x2=0x8fffffd4 | - |
| 137 | `li x2, 0x8fffffd5` | x2:0x8fffffd4→0x8fffffd5 | x2=0x8fffffd4 | - |
| 138 | `li x3, 0x7` | x3:0x27→0x7 | x3=0x27 | - |
| 139 | `sb x3, 0(x2)` | mem([0x8fffffd5]:0x07→0x07) | x3=0x7, x2=0x8fffffd5 | - |
| 140 | `li x2, 0x8fffffd6` | x2:0x8fffffd5→0x8fffffd6 | x2=0x8fffffd5 | - |
| 141 | `li x3, 0x1d` | x3:0x7→0x1d | x3=0x7 | - |
| 142 | `sb x3, 0(x2)` | mem([0x8fffffd6]:0x1d→0x1d) | x3=0x1d, x2=0x8fffffd6 | - |
| 143 | `li x2, 0x8fffffd7` | x2:0x8fffffd6→0x8fffffd7 | x2=0x8fffffd6 | - |
| 144 | `li x3, 0xffffffffffffffd1` | x3:0x1d→0xffffffffffffffd1 | x3=0x1d | - |
| 145 | `sb x3, 0(x2)` | mem([0x8fffffd7]:0xd1→0xd1) | x3=0xffffffffffffffd1, x2=0x8fffffd7 | - |
| 146 | `li x2, 0x8fffffd8` | x2:0x8fffffd7→0x8fffffd8 | x2=0x8fffffd7 | - |
| 147 | `li x3, 0x44` | x3:0xffffffffffffffd1→0x44 | x3=0xffffffffffffffd1 | - |
| 148 | `sb x3, 0(x2)` | mem([0x8fffffd8]:0x44→0x44) | x3=0x44, x2=0x8fffffd8 | - |
| 149 | `li x2, 0x8fffffd9` | x2:0x8fffffd8→0x8fffffd9 | x2=0x8fffffd8 | - |
| 150 | `li x3, 0xffffffffffffffd7` | x3:0x44→0xffffffffffffffd7 | x3=0x44 | - |
| 151 | `sb x3, 0(x2)` | mem([0x8fffffd9]:0xd7→0xd7) | x3=0xffffffffffffffd7, x2=0x8fffffd9 | - |
| 152 | `li x2, 0x8fffffda` | x2:0x8fffffd9→0x8fffffda | x2=0x8fffffd9 | - |
| 153 | `li x3, 0x19` | x3:0xffffffffffffffd7→0x19 | x3=0xffffffffffffffd7 | - |
| 154 | `sb x3, 0(x2)` | mem([0x8fffffda]:0x19→0x19) | x3=0x19, x2=0x8fffffda | - |
| 155 | `li x2, 0x8fffffdb` | x2:0x8fffffda→0x8fffffdb | x2=0x8fffffda | - |
| 156 | `li x3, 0x62` | x3:0x19→0x62 | x3=0x19 | - |
| 157 | `sb x3, 0(x2)` | mem([0x8fffffdb]:0x62→0x62) | x3=0x62, x2=0x8fffffdb | - |
| 158 | `li x2, 0x8fffffdc` | x2:0x8fffffdb→0x8fffffdc | x2=0x8fffffdb | - |
| 159 | `li x3, 0xffffffffffffffc4` | x3:0x62→0xffffffffffffffc4 | x3=0x62 | - |
| 160 | `sb x3, 0(x2)` | mem([0x8fffffdc]:0xc4→0xc4) | x3=0xffffffffffffffc4, x2=0x8fffffdc | - |
| 161 | `li x2, 0x8fffffdd` | x2:0x8fffffdc→0x8fffffdd | x2=0x8fffffdc | - |
| 162 | `li x3, 0x6d` | x3:0xffffffffffffffc4→0x6d | x3=0xffffffffffffffc4 | - |
| 163 | `sb x3, 0(x2)` | mem([0x8fffffdd]:0x6d→0x6d) | x3=0x6d, x2=0x8fffffdd | - |
| 164 | `li x2, 0x8fffffde` | x2:0x8fffffdd→0x8fffffde | x2=0x8fffffdd | - |
| 165 | `li x3, 0xffffffffffffffa0` | x3:0x6d→0xffffffffffffffa0 | x3=0x6d | - |
| 166 | `sb x3, 0(x2)` | mem([0x8fffffde]:0xa0→0xa0) | x3=0xffffffffffffffa0, x2=0x8fffffde | - |
| 167 | `li x2, 0x8fffffdf` | x2:0x8fffffde→0x8fffffdf | x2=0x8fffffde | - |
| 168 | `li x3, 0xffffffffffffff9c` | x3:0xffffffffffffffa0→0xffffffffffffff9c | x3=0xffffffffffffffa0 | - |
| 169 | `sb x3, 0(x2)` | mem([0x8fffffdf]:0x9c→0x9c) | x3=0xffffffffffffff9c, x2=0x8fffffdf | - |
| 170 | `li x2, 0x8fffffe0` | x2:0x8fffffdf→0x8fffffe0 | x2=0x8fffffdf | - |
| 171 | `li x3, 0x51` | x3:0xffffffffffffff9c→0x51 | x3=0xffffffffffffff9c | - |
| 172 | `sb x3, 0(x2)` | mem([0x8fffffe0]:0x51→0x51) | x3=0x51, x2=0x8fffffe0 | - |
| 173 | `li x2, 0x8fffffe1` | x2:0x8fffffe0→0x8fffffe1 | x2=0x8fffffe0 | - |
| 174 | `li x3, 0x72` | x3:0x51→0x72 | x3=0x51 | - |
| 175 | `sb x3, 0(x2)` | mem([0x8fffffe1]:0x72→0x72) | x3=0x72, x2=0x8fffffe1 | - |
| 176 | `li x2, 0x8fffffe2` | x2:0x8fffffe1→0x8fffffe2 | x2=0x8fffffe1 | - |
| 177 | `li x3, 0x28` | x3:0x72→0x28 | x3=0x72 | - |
| 178 | `sb x3, 0(x2)` | mem([0x8fffffe2]:0x28→0x28) | x3=0x28, x2=0x8fffffe2 | - |
| 179 | `li x2, 0x8fffffe3` | x2:0x8fffffe2→0x8fffffe3 | x2=0x8fffffe2 | - |
| 180 | `li x3, 0x1f` | x3:0x28→0x1f | x3=0x28 | - |
| 181 | `sb x3, 0(x2)` | mem([0x8fffffe3]:0x1f→0x1f) | x3=0x1f, x2=0x8fffffe3 | - |
| 182 | `li x2, 0x8fffffe4` | x2:0x8fffffe3→0x8fffffe4 | x2=0x8fffffe3 | - |
| 183 | `li x3, 0xffffffffffffffee` | x3:0x1f→0xffffffffffffffee | x3=0x1f | - |
| 184 | `sb x3, 0(x2)` | mem([0x8fffffe4]:0xee→0xee) | x3=0xffffffffffffffee, x2=0x8fffffe4 | - |
| 185 | `li x2, 0x8fffffe5` | x2:0x8fffffe4→0x8fffffe5 | x2=0x8fffffe4 | - |
| 186 | `li x3, 0x39` | x3:0xffffffffffffffee→0x39 | x3=0xffffffffffffffee | - |
| 187 | `sb x3, 0(x2)` | mem([0x8fffffe5]:0x39→0x39) | x3=0x39, x2=0x8fffffe5 | - |
| 188 | `li x2, 0x8fffffe6` | x2:0x8fffffe5→0x8fffffe6 | x2=0x8fffffe5 | - |
| 189 | `li x3, 0xfffffffffffffffe` | x3:0x39→0xfffffffffffffffe | x3=0x39 | - |
| 190 | `sb x3, 0(x2)` | mem([0x8fffffe6]:0xfe→0xfe) | x3=0xfffffffffffffffe, x2=0x8fffffe6 | - |
| 191 | `li x2, 0x8fffffe7` | x2:0x8fffffe6→0x8fffffe7 | x2=0x8fffffe6 | - |
| 192 | `li x3, 0x4c` | x3:0xfffffffffffffffe→0x4c | x3=0xfffffffffffffffe | - |
| 193 | `sb x3, 0(x2)` | mem([0x8fffffe7]:0x4c→0x4c) | x3=0x4c, x2=0x8fffffe7 | - |
| 194 | `li x2, 0x8fffffe8` | x2:0x8fffffe7→0x8fffffe8 | x2=0x8fffffe7 | - |
| 195 | `li x3, 0xffffffffffffffd6` | x3:0x4c→0xffffffffffffffd6 | x3=0x4c | - |
| 196 | `sb x3, 0(x2)` | mem([0x8fffffe8]:0xd6→0xd6) | x3=0xffffffffffffffd6, x2=0x8fffffe8 | - |
| 197 | `li x2, 0x8fffffe9` | x2:0x8fffffe8→0x8fffffe9 | x2=0x8fffffe8 | - |
| 198 | `li x3, 0x59` | x3:0xffffffffffffffd6→0x59 | x3=0xffffffffffffffd6 | - |
| 199 | `sb x3, 0(x2)` | mem([0x8fffffe9]:0x59→0x59) | x3=0x59, x2=0x8fffffe9 | - |
| 200 | `li x2, 0x8fffffea` | x2:0x8fffffe9→0x8fffffea | x2=0x8fffffe9 | - |
| 201 | `li x3, 0xffffffffffffff92` | x3:0x59→0xffffffffffffff92 | x3=0x59 | - |
| 202 | `sb x3, 0(x2)` | mem([0x8fffffea]:0x92→0x92) | x3=0xffffffffffffff92, x2=0x8fffffea | - |
| 203 | `li x2, 0x8fffffeb` | x2:0x8fffffea→0x8fffffeb | x2=0x8fffffea | - |
| 204 | `li x3, 0xffffffffffffffd9` | x3:0xffffffffffffff92→0xffffffffffffffd9 | x3=0xffffffffffffff92 | - |
| 205 | `sb x3, 0(x2)` | mem([0x8fffffeb]:0xd9→0xd9) | x3=0xffffffffffffffd9, x2=0x8fffffeb | - |
| 206 | `li x2, 0x8fffffec` | x2:0x8fffffeb→0x8fffffec | x2=0x8fffffeb | - |
| 207 | `li x3, 0xffffffffffffffd3` | x3:0xffffffffffffffd9→0xffffffffffffffd3 | x3=0xffffffffffffffd9 | - |
| 208 | `sb x3, 0(x2)` | mem([0x8fffffec]:0xd3→0xd3) | x3=0xffffffffffffffd3, x2=0x8fffffec | - |
| 209 | `li x2, 0x8fffffed` | x2:0x8fffffec→0x8fffffed | x2=0x8fffffec | - |
| 210 | `li x3, 0x7` | x3:0xffffffffffffffd3→0x7 | x3=0xffffffffffffffd3 | - |
| 211 | `sb x3, 0(x2)` | mem([0x8fffffed]:0x07→0x07) | x3=0x7, x2=0x8fffffed | - |
| 212 | `li x2, 0x8fffffee` | x2:0x8fffffed→0x8fffffee | x2=0x8fffffed | - |
| 213 | `li x3, 0xe` | x3:0x7→0xe | x3=0x7 | - |
| 214 | `sb x3, 0(x2)` | mem([0x8fffffee]:0x0e→0x0e) | x3=0xe, x2=0x8fffffee | - |
| 215 | `li x2, 0x8fffffef` | x2:0x8fffffee→0x8fffffef | x2=0x8fffffee | - |
| 216 | `li x3, 0x53` | x3:0xe→0x53 | x3=0xe | - |
| 217 | `sb x3, 0(x2)` | mem([0x8fffffef]:0x53→0x53) | x3=0x53, x2=0x8fffffef | - |
| 218 | `li x2, 0x8ffffff0` | x2:0x8fffffef→0x8ffffff0 | x2=0x8fffffef | - |
| 219 | `li x3, 0x60` | x3:0x53→0x60 | x3=0x53 | - |
| 220 | `sb x3, 0(x2)` | mem([0x8ffffff0]:0x60→0x60) | x3=0x60, x2=0x8ffffff0 | - |
| 221 | `li x2, 0x8ffffff1` | x2:0x8ffffff0→0x8ffffff1 | x2=0x8ffffff0 | - |
| 222 | `li x3, 0xfffffffffffffff1` | x3:0x60→0xfffffffffffffff1 | x3=0x60 | - |
| 223 | `sb x3, 0(x2)` | mem([0x8ffffff1]:0xf1→0xf1) | x3=0xfffffffffffffff1, x2=0x8ffffff1 | - |
| 224 | `li x2, 0x8ffffff2` | x2:0x8ffffff1→0x8ffffff2 | x2=0x8ffffff1 | - |
| 225 | `li x3, 0xffffffffffffffc8` | x3:0xfffffffffffffff1→0xffffffffffffffc8 | x3=0xfffffffffffffff1 | - |
| 226 | `sb x3, 0(x2)` | mem([0x8ffffff2]:0xc8→0xc8) | x3=0xffffffffffffffc8, x2=0x8ffffff2 | - |
| 227 | `li x2, 0x8ffffff3` | x2:0x8ffffff2→0x8ffffff3 | x2=0x8ffffff2 | - |
| 228 | `li x3, 0xffffffffffffffeb` | x3:0xffffffffffffffc8→0xffffffffffffffeb | x3=0xffffffffffffffc8 | - |
| 229 | `sb x3, 0(x2)` | mem([0x8ffffff3]:0xeb→0xeb) | x3=0xffffffffffffffeb, x2=0x8ffffff3 | - |
| 230 | `li x2, 0x8ffffff4` | x2:0x8ffffff3→0x8ffffff4 | x2=0x8ffffff3 | - |
| 231 | `li x3, 0x6` | x3:0xffffffffffffffeb→0x6 | x3=0xffffffffffffffeb | - |
| 232 | `sb x3, 0(x2)` | mem([0x8ffffff4]:0x06→0x06) | x3=0x6, x2=0x8ffffff4 | - |
| 233 | `li x2, 0x8ffffff5` | x2:0x8ffffff4→0x8ffffff5 | x2=0x8ffffff4 | - |
| 234 | `li x3, 0xffffffffffffff87` | x3:0x6→0xffffffffffffff87 | x3=0x6 | - |
| 235 | `sb x3, 0(x2)` | mem([0x8ffffff5]:0x87→0x87) | x3=0xffffffffffffff87, x2=0x8ffffff5 | - |
| 236 | `li x2, 0x8ffffff6` | x2:0x8ffffff5→0x8ffffff6 | x2=0x8ffffff5 | - |
| 237 | `li x3, 0xffffffffffffffe0` | x3:0xffffffffffffff87→0xffffffffffffffe0 | x3=0xffffffffffffff87 | - |
| 238 | `sb x3, 0(x2)` | mem([0x8ffffff6]:0xe0→0xe0) | x3=0xffffffffffffffe0, x2=0x8ffffff6 | - |
| 239 | `li x2, 0x8ffffff7` | x2:0x8ffffff6→0x8ffffff7 | x2=0x8ffffff6 | - |
| 240 | `li x3, 0xffffffffffffff8b` | x3:0xffffffffffffffe0→0xffffffffffffff8b | x3=0xffffffffffffffe0 | - |
| 241 | `sb x3, 0(x2)` | mem([0x8ffffff7]:0x8b→0x8b) | x3=0xffffffffffffff8b, x2=0x8ffffff7 | - |
| 242 | `li x2, 0x7ff8000000000000` | x2:0x8ffffff7→0x7ff8000000000000 | x2=0x8ffffff7 | - |
| 243 | `fmv.d.x f16, x2` | f16:0xda2adea20640a7bf→0x7ff8000000000000 | f16=0xda2adea20640a7bf, x2=0x7ff8000000000000 | - |
| 244 | `li x2, 0xffffffffffff7e00` | x2:0x7ff8000000000000→0xffffffffffff7e00 | x2=0x7ff8000000000000 | - |
| 245 | `fmv.d.x f17, x2` | f17:0xe78bf0d82dd7aa72→0xffffffffffff7e00 | f17=0xe78bf0d82dd7aa72, x2=0xffffffffffff7e00 | - |
| 246 | `li x2, 0xadf4a72d3abbcacf` | x2:0xffffffffffff7e00→0xadf4a72d3abbcacf | x2=0xffffffffffff7e00 | - |
| 247 | `fmv.d.x f18, x2` | f18:0xadf4a72d3abbcacf→0xadf4a72d3abbcacf | f18=0xadf4a72d3abbcacf, x2=0xadf4a72d3abbcacf | - |
| 248 | `li x2, 0x7ff8000000000000` | x2:0xadf4a72d3abbcacf→0x7ff8000000000000 | x2=0xadf4a72d3abbcacf | - |
| 249 | `fmv.d.x f19, x2` | f19:0x2694461fe6f9a0da→0x7ff8000000000000 | f19=0x2694461fe6f9a0da, x2=0x7ff8000000000000 | - |
| 250 | `li x2, 0x346cd9a6a9c41c6a` | x2:0x7ff8000000000000→0x346cd9a6a9c41c6a | x2=0x7ff8000000000000 | - |
| 251 | `fmv.d.x f20, x2` | f20:0x346cd9a6a9c41c6a→0x346cd9a6a9c41c6a | f20=0x346cd9a6a9c41c6a, x2=0x346cd9a6a9c41c6a | - |
| 252 | `li x2, 0xffffffff7fc00000` | x2:0x346cd9a6a9c41c6a→0xffffffff7fc00000 | x2=0x346cd9a6a9c41c6a | - |
| 253 | `fmv.d.x f21, x2` | f21:0xf9ba27b3efbdabb1→0xffffffff7fc00000 | f21=0xf9ba27b3efbdabb1, x2=0xffffffff7fc00000 | - |
| 254 | `li x2, 0x8c62049acefada5e` | x2:0xffffffff7fc00000→0x8c62049acefada5e | x2=0xffffffff7fc00000 | - |
| 255 | `fmv.d.x f22, x2` | f22:0x8c62049acefada5e→0x8c62049acefada5e | f22=0x8c62049acefada5e, x2=0x8c62049acefada5e | - |
| 256 | `li x2, 0x664a703f0c3c3eed` | x2:0x8c62049acefada5e→0x664a703f0c3c3eed | x2=0x8c62049acefada5e | - |
| 257 | `fmv.d.x f23, x2` | f23:0xa2414a840ee3c041→0x664a703f0c3c3eed | f23=0xa2414a840ee3c041, x2=0x664a703f0c3c3eed | - |
| 258 | `li x2, 0xf9a0491b4db35064` | x2:0x664a703f0c3c3eed→0xf9a0491b4db35064 | x2=0x664a703f0c3c3eed | - |
| 259 | `fmv.d.x f24, x2` | f24:0x664a703f0c3c3eed→0xf9a0491b4db35064 | f24=0x664a703f0c3c3eed, x2=0xf9a0491b4db35064 | - |
| 260 | `li x2, 0xffffffffffff7e00` | x2:0xf9a0491b4db35064→0xffffffffffff7e00 | x2=0xf9a0491b4db35064 | - |
| 261 | `fmv.d.x f25, x2` | f25:0x79a0491b4db35065→0xffffffffffff7e00 | f25=0x79a0491b4db35065, x2=0xffffffffffff7e00 | - |
| 262 | `li x2, 0x8fffffdc` | x2:0xffffffffffff7e00→0x8fffffdc | x2=0xffffffffffff7e00 | - |
| 263 | `li x3, 0x8fffffc5` | x3:0xffffffffffffff8b→0x8fffffc5 | x3=0xffffffffffffff8b | - |
| 264 | `li x4, 0x8fffffc4` | x4:0x0→0x8fffffc4 | x4=0x0 | - |
| 265 | `li x16, 0x0` | x16:0xe642214d85330a30→0x0 | x16=0xe642214d85330a30 | - |
| 266 | `li x17, 0x0` | x17:0xa83f10c0efbbb067→0x0 | x17=0xa83f10c0efbbb067 | - |
| 267 | `li x18, 0x72a` | x18:0xaffe4438116e0091→0x72a | x18=0xaffe4438116e0091 | - |
| 268 | `li x19, 0xdf9dad12b2fd63f0` | x19:0xdf9dad12b2fd63f0→0xdf9dad12b2fd63f0 | x19=0xdf9dad12b2fd63f0 | - |
| 269 | `li x20, 0x1b` | x20:0x75555d3fc32c14f9→0x1b | x20=0x75555d3fc32c14f9 | - |
| 270 | `li x21, 0xfffffffffffff8ca` | x21:0x45dd64285319dd2d→0xfffffffffffff8ca | x21=0x45dd64285319dd2d | - |
| 271 | `li x22, 0x0` | x22:0x813be3009eb338f→0x0 | x22=0x813be3009eb338f | - |
| 272 | `li x23, 0xdf9dad12b2fd63f0` | x23:0xdb8731f7cf17e2eb→0xdf9dad12b2fd63f0 | x23=0xdb8731f7cf17e2eb | - |
| 273 | `li x24, 0x72a` | x24:0xe9bc2ef2d8a2f525→0x72a | x24=0xe9bc2ef2d8a2f525 | - |
| 274 | `li x25, 0x1` | x25:0xf09ed16216d01f19→0x1 | x25=0xf09ed16216d01f19 | - |
| 275 | `fcvt.wu.h x21, f18, dyn` | f21:0xffffffff7fc00000→0xffffffffffffffff | x21=0xfffffffffffff8ca, f18=0xadf4a72d3abbcacf | - |
| 276 | `addi x19, x21, 0` | x19:0xdf9dad12b2fd63f0→0xffffffffffffffff | x19=0xdf9dad12b2fd63f0, x21=0xfffffffffffff8ca | - |

## 📈 统计摘要

| 统计项 | 值 |
|--------|-----|
| 有写入操作的指令数 | 277 (100.00%) |
| 产生异常的指令数 | 0 (0.00%) |
| 正常执行的指令数 | 277 (100.00%) |
