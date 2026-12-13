use riscv_fuzz_plugin_api::{ConfigError, ISABase};

pub fn linker_script() -> &'static str {
    // Kronos verilator top uses unified SRAM from 0x0000_0000; keep small footprint
    // The runner uses the `tohost` symbol address from the ELF at runtime (no hard-coded address).
    r#"/* Minimal linker script for unified IMEM/DMEM in Verilator top
   Memory size matches kronos_compliance_top generic_spram default (8KB) */
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY {
  ram (rwx) : ORIGIN = 0x00000000, LENGTH = 0x00002000
}

SECTIONS
{
  .text ORIGIN(ram) : ALIGN(4)
  {
    *(.text.init)
    *(.init)
    *(.text*)
    *(.rodata*)
  } > ram

  .data.riscv_fuzz_sync : ALIGN(4)
  {
    KEEP(*(.data.riscv_fuzz_sync))
  } > ram

  .data : ALIGN(4)
  {
    PROVIDE(_sdata = .);
    *(.data*)
    . = ALIGN(4);
    PROVIDE(_edata = .);
  } > ram

  .tohost : ALIGN(64)
  {
    *(.tohost)
  } > ram

  .bss (NOLOAD) : ALIGN(4)
  {
    PROVIDE(_sbss = .);
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    PROVIDE(_ebss = .);
  } > ram

  /* Stack Pointer at end of RAM */
  PROVIDE(_stack_pointer = ORIGIN(ram) + LENGTH(ram));
}"#
}

pub fn build_asm(per_hart: &[(u32, &[String])], _isa_base: ISABase) -> Result<String, ConfigError> {
    let hart0_insts: Vec<String> = per_hart
        .iter()
        .find(|(id, _)| *id == 0)
        .map(|(_, lines)| lines.to_vec())
        .unwrap_or_default();
    let hart1_insts: Vec<String> = per_hart
        .iter()
        .find(|(id, _)| *id == 1)
        .map(|(_, lines)| lines.to_vec())
        .unwrap_or_default();
    let harts = per_hart.len() as u32;
    let merged_lines = {
        let mut merged = hart0_insts.clone();
        merged.extend(hart1_insts.clone());
        merged
    };
    let instructions_string = if merged_lines.is_empty() {
        "nop".to_string()
    } else {
        merged_lines.join("\n")
    };
    let hart0_insts_string = if hart0_insts.is_empty() {
        "nop".to_string()
    } else {
        hart0_insts.join("\n")
    };
    let hart1_insts_string = if hart1_insts.is_empty() {
        "nop".to_string()
    } else {
        hart1_insts.join("\n")
    };

    let trap_install = "    la      t0, trap_handler\n    csrw    mtvec, t0\n";

    let perf_start_h0 = "";
    let perf_end_h0 = "";
    let perf_start_h1 = "";
    let perf_end_h1 = "";
    let perf_data = "";
    if harts == 1 {
        return Ok(format!(
            r#"    .section .text
    .globl  _start

/* Kronos skip-on-trap skeleton (single-hart). */
_start:
    la      sp, _stack_pointer
{trap_install}
    j       testcase_code

testcase_code:
{perf_start_h0}
{instructions_string}
{perf_end_h0}

exit:
    li      t0, 1
    la      t1, tohost
    sw      t0, 0(t1)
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

    .section .data
    .align 4
amo_loc:
    .word 0x12345678

    .section .bss
    .align 4
mem_buf:
    .space 16

    .section .tohost,"aw",@progbits
    .align  2
    .globl  tohost
    .globl  fromhost
tohost:
    .word 0
fromhost:
    .word 0
{perf_data}
"#,
            trap_install = trap_install,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            instructions_string = indent_testcase_code(&instructions_string),
            perf_data = perf_data,
        ));
    }

    let park_insn = "j park";

    Ok(format!(
        r#"    .section .text
    .globl  _start

/* Kronos dual-hart template:
 * - per-hart stack (256B each)
 * - ready -> release -> release_ack handshake is entirely outside the ROI
 * - both harts execute an equal fixed padding window after acknowledgement
 * - hart0 runs payload, waits for hart1 done flag, then writes tohost
 * - hart1 runs payload, marks done, then parks
 */
_start:
    la      sp, _stack_pointer
    csrr    t0, mhartid
    slli    t1, t0, 8
    sub     sp, sp, t1
{trap_install}

    csrr    a0, mhartid
    bnez    a0, hart1

hart0:
    li      t1, 1
    la      t0, ready0
    sw      t1, 0(t0)
    fence   rw, rw

    li      t6, 200000
wait_hart1_ready:
    la      t0, ready1
    lw      t2, 0(t0)
    bnez    t2, publish_release
    addi    t6, t6, -1
    bnez    t6, wait_hart1_ready
    j       timeout_fail

publish_release:
    la      t0, release_flag
    sw      t1, 0(t0)
    fence   rw, rw

    li      t6, 200000
wait_hart1_release_ack:
    la      t0, release_ack
    lw      t2, 0(t0)
    bnez    t2, release_testcase_code
    addi    t6, t6, -1
    bnez    t6, wait_hart1_release_ack
    j       timeout_fail

release_testcase_code:
    .rept 32
    nop
    .endr

.globl hart0_testcase_code
hart0_testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
.globl hart0_testcase_code_end
hart0_testcase_code_end:

    li      t6, 200000
wait_done1:
    la      t0, done1
    lw      t2, 0(t0)
    bnez    t2, exit
    addi    t6, t6, -1
    bnez    t6, wait_done1
    j       timeout_fail

exit:
    li      t0, 1
    la      t1, tohost
    sw      t0, 0(t1)
1:
    j       1b

timeout_fail:
    li      t0, 2
    la      t1, tohost
    sw      t0, 0(t1)
2:
    j       2b

hart1:
    li      t1, 1
    la      t0, ready1
    sw      t1, 0(t0)
    fence   rw, rw

    li      t6, 200000
wait_release:
    la      t0, release_flag
    lw      t2, 0(t0)
    bnez    t2, acknowledge_release
    addi    t6, t6, -1
    bnez    t6, wait_release
    j       park

acknowledge_release:
    la      t0, release_ack
    sw      t1, 0(t0)
    fence   rw, rw

    .rept 32
    nop
    .endr

.globl hart1_testcase_code
hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
.globl hart1_testcase_code_end
hart1_testcase_code_end:
    j       mark_done
 
 mark_done:
    li      t1, 1
    la      t0, done1
    sw      t1, 0(t0)
    fence   rw, rw

park:
    {park_insn}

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

    .section .data
    .align 4
amo_loc:
    .word 0x12345678

    .section .bss
    .align 4
ready0:
    .word 0
ready1:
    .word 0
release_flag:
    .word 0
release_ack:
    .word 0
done1:
    .word 0
mem_buf:
    .space 16

    .section .tohost,"aw",@progbits
    .align  2
    .globl  tohost
    .globl  fromhost
tohost:
    .word 0
fromhost:
    .word 0
{perf_data}
"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
        park_insn = park_insn,
        perf_data = perf_data,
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

