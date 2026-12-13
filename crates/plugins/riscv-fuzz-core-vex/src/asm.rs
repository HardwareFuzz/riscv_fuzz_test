use riscv_fuzz_plugin_api::{ConfigError, ISABase};

pub fn linker_script() -> &'static str {
    // VexRiscv 仿真内存布局（与项目 VexRiscv 仿真一致）：
    // - .text at 0x8000_0000
    // - .tohost at 0xF00F_FF20（写 0 视为 PASS）
    r#"
OUTPUT_ARCH("riscv")
ENTRY(_start)

MEMORY
{
  onChipRam (W!RX) : ORIGIN = 0x80000000, LENGTH = 128K
}

SECTIONS
{
  .text : {
    . = ALIGN(4);
    KEEP(*(.text.start))
    *(.text*)
    *(.rodata*)
  } > onChipRam

  .data.riscv_fuzz_sync : ALIGN(4) {
    KEEP(*(.data.riscv_fuzz_sync))
  } > onChipRam

  .data : {
    . = ALIGN(4);
    *(.data*)
  } > onChipRam

  .bss (NOLOAD) : {
    . = ALIGN(4);
    __bss_start = .;
    *(.bss*)
    *(COMMON)
    __bss_end = .;
  } > onChipRam

  /* Place the tohost region at VexRiscv harness MMIO pass/fail addresses */
  . = 0xF00FFF20;
  .tohost 0xF00FFF20 : {
    KEEP(*(.tohost))
  }
}
"#
}

/// Build the assembly file for a Vex run.
///
/// `per_hart` is an explicit per-hart slice of asm lines: each tuple is
/// `(hart_id, lines_for_that_hart)`. The list determines the hart layout —
/// if it contains a single entry the single-hart template is emitted,
/// otherwise the dual-hart dispatch template is emitted. No marker parsing
/// is performed.
pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    if isa_base != ISABase::Rv32 {
        return Err(ConfigError::UnsupportedIsaBase {
            core_id: "Vex".to_string(),
            isa_base: isa_base.to_string(),
        });
    }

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

/* VexRiscv skip-on-trap skeleton (single-hart). */
.section .text.start
_start:
{trap_install}
    csrr    t0, mstatus
    li      t1, 0x00003000
    or      t0, t0, t1
    csrw    mstatus, t0
    csrw    fcsr, x0
    j       testcase_code

 testcase_code:
  {perf_start_h0}
  {instructions_string}
  {perf_end_h0}

exit:
    li      t0, 0
    la      t1, tohost
    sw      t0, 0(t1)
1:
    j       1b

.section .text.trap,"ax",@progbits
.option push
.option norvc
/* mtvec[1:0] encodes the trap mode.  Give the handler its own four-byte-aligned
 * input section so link relaxation of the compressed payload cannot move the
 * final label to an address ending in 0b10.  Vex interprets that value as a
 * reserved mtvec mode and otherwise traps to the preceding instruction. */
.balign 4
trap_handler:
    csrr    t0, mepc
    csrr    t1, mcause
    csrr    t4, mtval

    slli    t5, t1, 1
    srli    t1, t5, 1

    li      t2, 2
    li      t3, 2
    beq     t1, t3, decode_length
    li      t3, 1
    beq     t1, t3, update_mepc
    li      t3, 12
    beq     t1, t3, update_mepc
    lhu     t4, 0(t0)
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
    mret
.option pop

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

    let (barrier_data, hart0_done, hart1_done, barrier_wait) = (
        "    .section .data\n    .align  4\nstart_flag:\n    .word 0\nready1:\n    .word 0\ndone1:\n    .word 0\n"
            .to_string(),
        String::new(),
        "    li      t1, 1\n    la      t0, done1\n    sw      t1, 0(t0)\n    fence   rw, rw\n"
            .to_string(),
        "    li      t6, 200000\nwait_done1:\n    la      t0, done1\n    lw      t2, 0(t0)\n    bnez    t2, done_ok\n    addi    t6, t6, -1\n    bnez    t6, wait_done1\n    j       timeout_fail\ndone_ok:\n"
            .to_string(),
    );

    Ok(format!(
        r#"    .section .text
    .globl  _start

.section .text.start
_start:
{trap_install}
    csrr    t0, mstatus
    li      t1, 0x00003000
    or      t0, t0, t1
    csrw    mstatus, t0
    csrw    fcsr, x0

    csrr    a0, mhartid
    bnez    a0, hart1

hart0:
    /* start_flag / ready1 / done1 are ELF-initialized to zero.
     * Do not clear them here: hart1 can reach its ready store before hart0,
     * and a late reset would erase that signal and deadlock the release barrier.
     */
    li      t6, 200000
wait_ready1:
    la      t0, ready1
    fence   rw, rw
    lw      t2, 0(t0)
    fence   rw, rw
    bnez    t2, ready1_ok
    addi    t6, t6, -1
    bnez    t6, wait_ready1
    j       timeout_fail
ready1_ok:
    li      t1, 1
    la      t0, start_flag
    sw      t1, 0(t0)
    fence   rw, rw
    li      t6, 200000
wait_release_ack:
    la      t0, ready1
    fence   rw, rw
    lw      t2, 0(t0)
    fence   rw, rw
    beqz    t2, start_ack_ok
    addi    t6, t6, -1
    bnez    t6, wait_release_ack
    j       timeout_fail
start_ack_ok:

release_testcase_code:
    /* Start barrier complete: hart1 has acknowledged the shared start flag. */

.globl hart0_testcase_code
hart0_testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
.globl hart0_testcase_code_end
hart0_testcase_code_end:

{hart0_done}
{barrier_wait}

exit:
    li      t0, 0
    la      t1, tohost
    sw      t0, 0(t1)
1:
    j       1b

timeout_fail:
    li      t0, 1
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
wait_start:
    la      t0, start_flag
    fence   rw, rw
    lw      t2, 0(t0)
    fence   rw, rw
    bnez    t2, hart1_go
    addi    t6, t6, -1
    bnez    t6, wait_start
    j       park
 hart1_go:
    la      t0, ready1
    sw      x0, 0(t0)
    fence   rw, rw
 hart1_release_pad:
    /* Vex SMP release is observably asymmetric: hart1 reaches the payload
     * earlier than hart0 after the shared start flag handshake completes.
     * Keep the compensation outside hart1_testcase_code so traced testcase timings
     * still reflect only the testcase payload.
     */
    .rept 24
    nop
    .endr
 .globl hart1_testcase_code
 hart1_testcase_code:
  {perf_start_h1}
  {hart1_insts_string}
  {perf_end_h1}
 .globl hart1_testcase_code_end
 hart1_testcase_code_end:

 {hart1_done}
     j       park

park:
    {park_insn}

.section .text.trap,"ax",@progbits
.option push
.option norvc
/* A separate aligned input section preserves direct-mode mtvec alignment
 * across linker relaxation of the preceding compressed payload. */
.balign 4
trap_handler:
    csrr    t0, mepc
    csrr    t1, mcause
    csrr    t4, mtval

    slli    t5, t1, 1
    srli    t1, t5, 1

    li      t2, 2
    li      t3, 2
    beq     t1, t3, decode_length
    li      t3, 1
    beq     t1, t3, update_mepc
    li      t3, 12
    beq     t1, t3, update_mepc
    lhu     t4, 0(t0)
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
    mret
.option pop

{barrier_data}
{perf_data}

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
"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
        hart0_done = hart0_done,
        hart1_done = hart1_done,
        barrier_wait = barrier_wait,
        barrier_data = barrier_data,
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

