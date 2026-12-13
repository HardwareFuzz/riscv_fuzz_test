use riscv_fuzz_plugin_api::{ConfigError, ISABase};

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
  MEM1(RWX) : ORIGIN = 0x00000000, LENGTH = 0x00040000
  MEM2(RWX) : ORIGIN = 0x00040000, LENGTH = 0x000c0000
}

__kernel_stack = 0x000ee000;

SECTIONS
{
  .text : {
    KEEP(*(.text.init))
    *(.text)
    *(.text.*)
  } > MEM1

  .rodata : {
    *(.rodata*)
    *(.srodata*)
  } > MEM1

  .data : {
    . = ALIGN(0x1000);
    KEEP(*(.tohost))
    . = ALIGN(0x1000);
    *(.data)
    *(.data.*)
    *(.sdata*)
  } > MEM2

  .bss (NOLOAD) : ALIGN(16) {
    *(.bss)
    *(.bss.*)
    *(COMMON)
  } > MEM2

  PROVIDE(_end = .);
  PROVIDE(__stack = __kernel_stack);
}"#
}

pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    if isa_base != ISABase::Rv64 {
        return Err(ConfigError::UnsupportedIsaBase {
            core_id: "openc906".to_string(),
            isa_base: isa_base.to_string(),
        });
    }

    let hart0_insts: Vec<String> = per_hart
        .iter()
        .find(|(id, _)| *id == 0)
        .map(|(_, lines)| lines.to_vec())
        .unwrap_or_default();

    let instructions_string = if hart0_insts.is_empty() {
        "nop".to_string()
    } else {
        hart0_insts.join("\n")
    };

    Ok(format!(
        r#"    .section .text.init
    .globl  _start

_start:
    li      x3, 0x400000
    csrs    0x7c0, x3
    li      x3, 0x6000
    csrs    mstatus, x3
    li      x3, 0x8000
    csrs    0x7c0, x3

    li      x1, 0
    la      x2, __kernel_stack
    li      x3, 0
    li      x4, 0
    li      x5, 0
    li      x6, 0
    li      x7, 0
    li      x8, 0
    li      x9, 0
    li      x10, 0
    li      x11, 0
    li      x12, 0
    li      x13, 0
    li      x14, 0
    li      x15, 0
    li      x16, 0
    li      x17, 0
    li      x18, 0
    li      x19, 0
    li      x21, 0
    li      x22, 0
    li      x23, 0
    li      x24, 0
    li      x25, 0
    li      x26, 0
    li      x27, 0
    li      x28, 0
    li      x29, 0
    li      x30, 0
    li      x31, 0

    la      t0, trap_handler
    csrw    mtvec, t0
    j       testcase_code

testcase_code:
{instructions}

exit:
    li      t0, 1
    la      t1, tohost
    sd      t0, 0(t1)
    fence   rw, rw
    li      x3, 0x444333222
    add     x4, x0, x3
1:
    j       1b

    .align  2
trap_handler:
    csrr    t0, mepc
    csrr    t1, mcause
    csrr    t4, mtval
    slli    t5, t1, 1
    srli    t1, t5, 1
    li      t2, 2
    li      t3, 2
    beq     t1, t3, use_mtval
    li      t3, 1
    beq     t1, t3, update_mepc
    li      t3, 12
    beq     t1, t3, update_mepc
    lhu     t4, 0(t0)
    j       decode_length

use_mtval:
    j       decode_length

decode_length:
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, compressed_len
    li      t2, 4
    j       update_mepc

compressed_len:
    li      t2, 2

update_mepc:
    add     t0, t0, t2
    csrw    mepc, t0
    csrw    mcause, x0
    csrw    mtval, x0
    mret

    .globl  trap_handler_end
trap_handler_end:
    .4byte  0x00000013
    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    .dword  0
fromhost:
    .dword  0
"#,
        instructions = indent_testcase_code(&instructions_string),
    ))
}

fn indent_testcase_code(code: &str) -> String {
    code.lines()
        .map(|line| {
            if line.trim().is_empty() {
                "    ".to_string()
            } else {
                format!("    {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

