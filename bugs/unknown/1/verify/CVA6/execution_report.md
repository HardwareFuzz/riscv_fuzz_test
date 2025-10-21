# CVA6 执行输出详细报告

## 📋 基本信息

| 项目 | 值 |
|------|-----|
| RISC-V 实现 | CVA6 |
| ISA 基础 | Rv64 |
| 指令总数 | 15 |
| 异常总数 | 3 |
| 用户内存范围 | 0x0000000080002000 - 0x000000008fffffff |

## ⚠️ 异常汇总

执行过程中共发生 3 个异常：

| 指令索引 | 指令 | 异常类型 | 寄存器上文 | 内存上文 |
|---------|------|---------|------------|------------|
| 0 | `csrr x19, mseccfg` | ILLEGAL_INSTR | - | - |
| 13 | `sb x3, 0(x2)` | LD_ACCESS_FAULT | x3=0x0, x2=0x8fffffdc | - |
| 14 | `hlvx.hu x20, 0(x2)` | LD_ACCESS_FAULT | x2=0x8fffffdc | - |

### 异常类型统计

| 异常类型 | 数量 | 百分比 |
|---------|------|--------|
| LD_ACCESS_FAULT | 2 | 66.67% |
| ILLEGAL_INSTR | 1 | 33.33% |

## 📊 执行轨迹汇总

> 内存上文中的地址以 0 基偏移显示，相对于用户内存起始地址。

| 指令索引 | 指令 | 造成的变化 | 寄存器上文 | 内存上文 | 异常 |
|---------|------|-----------|------------|------------|------|
| 0 | `csrr x19, mseccfg` | Exception | - | - | ILLEGAL_INSTR |
| 1 | `csrr x19, pmpcfg0` | x19:?→0x0 | - | - |
| 2 | `csrr x19, pmpcfg2` | x19:0x0→0x0 | x19=0x0 | - |
| 3 | `csrr x19, pmpaddr0` | x19:0x0→0x0 | x19=0x0 | - |
| 4 | `csrr x19, pmpaddr1` | x19:0x0→0x0 | x19=0x0 | - |
| 5 | `csrr x19, pmpaddr2` | x19:0x0→0x0 | x19=0x0 | - |
| 6 | `csrr x19, pmpaddr3` | x19:0x0→0x0 | x19=0x0 | - |
| 7 | `csrr x19, pmpaddr4` | x19:0x0→0x0 | x19=0x0 | - |
| 8 | `csrr x19, pmpaddr5` | x19:0x0→0x0 | x19=0x0 | - |
| 9 | `csrr x19, pmpaddr6` | x19:0x0→0x0 | x19=0x0 | - |
| 10 | `csrr x19, pmpaddr7` | x19:0x0→0x0 | x19=0x0 | - |
| 11 | `li x2, 0x8fffffdc` | x2:?→0x8fffffdc | - | - |
| 12 | `li x3, 0x0` | x3:?→0x0 | - | - |
| 13 | `sb x3, 0(x2)` | Exception | x3=0x0, x2=0x8fffffdc | - | LD_ACCESS_FAULT |
| 14 | `hlvx.hu x20, 0(x2)` | Exception | x2=0x8fffffdc | - | LD_ACCESS_FAULT |

## 📈 统计摘要

| 统计项 | 值 |
|--------|-----|
| 有写入操作的指令数 | 12 (80.00%) |
| 产生异常的指令数 | 3 (20.00%) |
| 正常执行的指令数 | 12 (80.00%) |
