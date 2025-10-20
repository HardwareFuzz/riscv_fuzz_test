use crate::{error::ConfigError, extension_map::ExtensionMap, isa_base::ISABase};
use riscv_instruction::separated_instructions::{RV32Extensions, RV64Extensions};

pub(crate) fn supported_isa_bases() -> Vec<ISABase> {
    vec![ISABase::Rv32, ISABase::Rv64]
}

pub(crate) fn extensions() -> ExtensionMap {
    ExtensionMap {
        rv32: vec![
            // 基础 ISA
            RV32Extensions::I, // 基础整数指令集
            RV32Extensions::M, // 乘法除法扩展
            RV32Extensions::F, // 单精度浮点扩展
            RV32Extensions::C, // 压缩指令扩展
            // 原子操作（A 扩展已拆分为这两个）
            RV32Extensions::Zaamo,  // 原子内存操作扩展 (CVA6ConfigAExtEn=1)
            RV32Extensions::Zalrsc, // Load-Reserved/Store-Conditional (CVA6ConfigAExtEn=1)
            // 位操作（B 扩展）
            RV32Extensions::B,   // 位操作扩展总括 (CVA6ConfigBExtEn=1)
            RV32Extensions::Zba, // 地址生成位操作
            RV32Extensions::Zbb, // 基本位操作
            RV32Extensions::Zbc, // 进位位操作
            RV32Extensions::Zbs, // 单位位操作
            // 压缩指令相关
            RV32Extensions::Zcb, // 压缩基本扩展 (CVA6ConfigZcbExtEn=1)
            RV32Extensions::Zcf, // 压缩单精度浮点 (C + F)
            // RV32Extensions::Zcmp, // 压缩指针操作 push/pop (CVA6ConfigZcmpExtEn=1)
            // 加密扩展 (ZKN=1)
            RV32Extensions::Zbkb, // 位操作加密扩展(基本)
            RV32Extensions::Zbkx, // 位操作加密扩展(交叉)
            RV32Extensions::Zknd, // NIST AES 解密
            RV32Extensions::Zkne, // NIST AES 加密
            RV32Extensions::Zknh, // NIST SHA 哈希
            // 标准扩展
            RV32Extensions::Zicond,   // 条件操作扩展 (CVA6ConfigRVZiCond=1)
            RV32Extensions::Zicsr,    // 控制状态寄存器扩展
            RV32Extensions::Zifencei, // 指令同步扩展
        ],
        rv64: vec![
            // 基础 ISA
            RV64Extensions::I, // 基础整数指令集
            RV64Extensions::M, // 乘法除法扩展
            RV64Extensions::F, // 单精度浮点扩展 (CVA6ConfigRVF=1)
            RV64Extensions::D, // 双精度浮点扩展 (CVA6ConfigRVD=1) - RV64 支持
            RV64Extensions::C, // 压缩指令扩展
            RV64Extensions::H, // 虚拟化扩展 (CVA6ConfigHExtEn=1) - RV64 支持
            // 原子操作（A 扩展已拆分）
            RV64Extensions::Zaamo,  // 原子内存操作扩展 (CVA6ConfigAExtEn=1)
            RV64Extensions::Zalrsc, // Load-Reserved/Store-Conditional (CVA6ConfigAExtEn=1)
            // 位操作（B 扩展）
            RV64Extensions::B,   // 位操作扩展总括 (CVA6ConfigBExtEn=1)
            RV64Extensions::Zba, // 地址生成位操作
            RV64Extensions::Zbb, // 基本位操作
            RV64Extensions::Zbc, // 进位位操作
            RV64Extensions::Zbs, // 单位位操作
            // 压缩指令相关
            RV64Extensions::Zcb, // 压缩基本扩展 (CVA6ConfigZcbExtEn=1)
            RV64Extensions::Zcd, // 压缩双精度浮点 (C + D) - RV64 支持
            // RV64Extensions::Zcmp, // 压缩指针操作 push/pop (CVA6ConfigZcmpExtEn=1)
            // 半精度浮点
            RV64Extensions::Zfh, // 半精度浮点扩展 (CVA6ConfigF16En=1)
            // 加密扩展 (ZKN=1)
            RV64Extensions::Zkn,  // 加密 NIST 算法扩展 (总括)
            RV64Extensions::Zbkb, // 位操作加密扩展(基本)
            RV64Extensions::Zbkx, // 位操作加密扩展(交叉)
            RV64Extensions::Zknd, // NIST AES 解密
            RV64Extensions::Zkne, // NIST AES 加密
            RV64Extensions::Zknh, // NIST SHA 哈希
            // 标准扩展
            RV64Extensions::Zicond,   // 条件操作扩展 (CVA6ConfigRVZiCond=1)
            RV64Extensions::Zicsr,    // 控制状态寄存器扩展
            RV64Extensions::Zifencei, // 指令同步扩展
        ],
    }
}

pub(crate) fn linker_script_content() -> &'static str {
    r#"OUTPUT_ARCH("riscv")
ENTRY(_start)

SECTIONS {
  . = 0x80000000;
  .text : { *(.text*) }

  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }

  . = ALIGN(0x1000);
  .data : { *(.data*) }
  .bss  : { *(.bss*) *(COMMON) }
}"#
}

pub(crate) fn user_mem_range() -> (u64, u64) {
    // Start at 0x80002000 to avoid .text and .tohost sections
    // .tohost is at 0x80001000, so we skip to next 4KB aligned boundary
    // This ensures user memory only contains data, not code or peripherals
    (0x80002000, 0x8FFFFFFF)
}

pub(crate) fn build_asm_content(
    user_insts: &[String],
    isa_base: ISABase,
) -> Result<String, ConfigError> {
    let user_insts_string = user_insts.join("\n");
    let (store_instr, tohost_line) = match isa_base {
        ISABase::Rv32 => ("sw", ".word   0"),
        ISABase::Rv64 => ("sd", ".dword  0"),
    };

    Ok(format!(
        "    .section .text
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
{user_insts_string}

exit:
    li       t0, 1                  # always report success (exit code 0)
    la       t1, tohost
    {store_instr}       t0, 0(t1)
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

    .section .tohost,\"aw\",@progbits
    .align   6
    .globl   tohost
    .globl   fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
",
        store_instr = store_instr,
        tohost_line = tohost_line,
        user_insts_string = user_insts_string,
    ))
}
