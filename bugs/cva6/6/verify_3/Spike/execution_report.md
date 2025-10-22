# Spike 执行输出详细报告

## 📋 基本信息

| 项目 | 值 |
|------|-----|
| RISC-V 实现 | Spike |
| ISA 基础 | Rv64 |
| 指令总数 | 15 |
| 异常总数 | 0 |
| 用户内存范围 | 0x0000000080002000 - 0x000000008fffffff |

## 📊 执行轨迹汇总

> 内存上文中的地址以 0 基偏移显示，相对于用户内存起始地址。

| 指令索引 | 指令 | 造成的变化 | 寄存器上文 | 内存上文 | 异常 |
|---------|------|-----------|------------|------------|------|
| 0 | `csrr x19, mseccfg` | x19:?→0x0 | - | - |
| 1 | `csrr x19, pmpcfg0` | x19:0x0→0x1f | x19=0x0 | - |
| 2 | `csrr x19, pmpcfg2` | x19:0x1f→0x0 | x19=0x1f | - |
| 3 | `csrr x19, pmpaddr0` | x19:0x0→0x3fffffffffffffff | x19=0x0 | - |
| 4 | `csrr x19, pmpaddr1` | x19:0x3fffffffffffffff→0x0 | x19=0x3fffffffffffffff | - |
| 5 | `csrr x19, pmpaddr2` | x19:0x0→0x0 | x19=0x0 | - |
| 6 | `csrr x19, pmpaddr3` | x19:0x0→0x0 | x19=0x0 | - |
| 7 | `csrr x19, pmpaddr4` | x19:0x0→0x0 | x19=0x0 | - |
| 8 | `csrr x19, pmpaddr5` | x19:0x0→0x0 | x19=0x0 | - |
| 9 | `csrr x19, pmpaddr6` | x19:0x0→0x0 | x19=0x0 | - |
| 10 | `csrr x19, pmpaddr7` | x19:0x0→0x0 | x19=0x0 | - |
| 11 | `li x2, 0x8fffffdc` | x2:?→0x8fffffdc | - | - |
| 12 | `li x3, 0x0` | x3:?→0x0 | - | - |
| 13 | `sb x3, 0(x2)` | mem([0x8fffffdc]:?→0x00) | x3=0x0, x2=0x8fffffdc | - |
| 14 | `hlvx.hu x20, 0(x2)` | x20:?→0x0 | x2=0x8fffffdc | - |

## 📈 统计摘要

| 统计项 | 值 |
|--------|-----|
| 有写入操作的指令数 | 15 (100.00%) |
| 产生异常的指令数 | 0 (0.00%) |
| 正常执行的指令数 | 15 (100.00%) |
