use riscv_fuzz_plugin_api::{ConfigError, ISABase};

const HART1_RESET_ADDR: u32 = 0x0000_0800;
const HART1_IRQ_ADDR: u32 = HART1_RESET_ADDR + 0x10;

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH("riscv")
ENTRY(_start)

/* PicoRV32 reset/IRQ PCs are hardcoded in the emulator (testbench.v): hart0
 * resets to 0x0 (IRQ 0x10) and hart1 resets to 0x800 (IRQ 0x810). The generated
 * dual-hart workload text can exceed 8 KiB per hart, so each hart keeps a small
 * fixed vector region (reset jump + IRQ handler) at its hardcoded PC and its
 * bulk program in a large text region above. The emulator loads ELF segments at
 * their LMA and caps RAM at 128 KiB (MEM_SIZE), so everything must fit in
 * [0x0, 0x20000). */
MEMORY
{
    hart0_vec  (rx) : ORIGIN = 0x00000000, LENGTH = 0x00000200
    hart1_vec  (rx) : ORIGIN = 0x00000800, LENGTH = 0x00000200
    hart0_text (rx) : ORIGIN = 0x00001000, LENGTH = 0x00007000
    hart1_text (rx) : ORIGIN = 0x00008000, LENGTH = 0x00007000
    low_data  (w!rx) : ORIGIN = 0x0000F000, LENGTH = 0x00011000
}

SECTIONS
{
    .text.hart0vec ORIGIN(hart0_vec) : {
        KEEP(*(.text.hart0vec))
        KEEP(*(.text.hart0vec.*))
    } > hart0_vec

    .text.hart1vec ORIGIN(hart1_vec) : {
        KEEP(*(.text.hart1vec))
        KEEP(*(.text.hart1vec.*))
    } > hart1_vec

    .text.hart0 ORIGIN(hart0_text) : {
        KEEP(*(.text.hart0))
        KEEP(*(.text.hart0.*))
    } > hart0_text

    .text.hart1 ORIGIN(hart1_text) : {
        KEEP(*(.text.hart1))
        KEEP(*(.text.hart1.*))
    } > hart1_text

    .data.riscv_fuzz_sync : ALIGN(4) {
        KEEP(*(.data.riscv_fuzz_sync))
    } > low_data

    .data : {
        . = ALIGN(4);
        *(.data)
        *(.data.*)
    } > low_data

    .bss (NOLOAD) : {
        . = ALIGN(4);
        *(.bss)
        *(.bss.*)
        *(COMMON)
    } > low_data
}"#
}

pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    match isa_base {
        ISABase::Rv32 => {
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
            let hart0_body = render_user_block(&hart0_insts);
            if harts == 1 {
                Ok(format!(
                    "{}{}{}",
                    asm_prelude(),
                    emit_hart_program(HartProgramSpec {
                        vec_section: ".text.hart0vec",
                        main_section: ".text.hart0",
                        reset_label: "_start",
                        irq_label: "irq_vec_h0",
                        start_label: "start_h0",
                        hart_id: 0,
                        testcase_label: "testcase_code_h0",
                        exit_label: "exit_h0:",
                        park_label: "park_h0",
                        pre_testcase_body: "",
                        testcase_body: &hart0_body,
                    }),
                    asm_data_sections(),
                ))
            } else {
                let hart1_body = render_user_block(&hart1_insts);
                Ok(format!(
                    "{}{}{}{}{}",
                    dual_hart_banner(),
                    asm_prelude(),
                    emit_hart_program(HartProgramSpec {
                        vec_section: ".text.hart0vec",
                        main_section: ".text.hart0",
                        reset_label: "_start",
                        irq_label: "irq_vec_h0",
                        start_label: "start_h0",
                        hart_id: 0,
                        testcase_label: "testcase_code_h0",
                        exit_label: "",
                        park_label: "park_h0",
                        pre_testcase_body: dual_hart_start_barrier(0),
                        testcase_body: &hart0_body,
                    }),
                    emit_hart_program(HartProgramSpec {
                        vec_section: ".text.hart1vec",
                        main_section: ".text.hart1",
                        reset_label: "_start_hart1",
                        irq_label: "irq_vec_h1",
                        start_label: "start_h1",
                        hart_id: 1,
                        testcase_label: "testcase_code_h1",
                        exit_label: "",
                        park_label: "park_h1",
                        pre_testcase_body: dual_hart_start_barrier(1),
                        testcase_body: &hart1_body,
                    }),
                    asm_data_sections(),
                ))
            }
        }
        ISABase::Rv64 => Err(ConfigError::UnsupportedIsaBase {
            core_id: "PicoRV32".to_string(),
            isa_base: isa_base.to_string(),
        }),
    }
}

fn dual_hart_banner() -> String {
    format!(
        "// PicoRV32 dual-hart program.\n// Hart0 reset/IRQ vectors: 0x00000000 / 0x00000010\n// Hart1 reset/IRQ vectors: 0x{HART1_RESET_ADDR:08x} / 0x{HART1_IRQ_ADDR:08x}\n\n"
    )
}

fn asm_prelude() -> &'static str {
    r#"// PicoRV32 skip-on-trap skeleton.
// No external dependencies - all macros defined inline.

#define regnum_q0   0
#define regnum_q2   2
#define regnum_q3   3

#define regnum_zero 0
#define regnum_t0   5
#define regnum_t1   6
#define regnum_t2   7

#define r_type_insn(_f7, _rs2, _rs1, _f3, _rd, _opc) \
.word (((_f7) << 25) | ((_rs2) << 20) | ((_rs1) << 15) | ((_f3) << 12) | ((_rd) << 7) | ((_opc) << 0))

#define picorv32_getq_insn(_rd, _qs) \
r_type_insn(0b0000000, 0, regnum_ ## _qs, 0b100, regnum_ ## _rd, 0b0001011)

#define picorv32_setq_insn(_qd, _rs) \
r_type_insn(0b0000001, 0, regnum_ ## _rs, 0b010, regnum_ ## _qd, 0b0001011)

#define picorv32_retirq_insn() \
r_type_insn(0b0000010, 0, 0, 0b000, 0, 0b0001011)

#define picorv32_maskirq_insn(_rd, _rs) \
r_type_insn(0b0000011, 0, regnum_ ## _rs, 0b110, regnum_ ## _rd, 0b0001011)

"#
}

struct HartProgramSpec<'a> {
    vec_section: &'a str,
    main_section: &'a str,
    reset_label: &'a str,
    irq_label: &'a str,
    start_label: &'a str,
    hart_id: u32,
    testcase_label: &'a str,
    exit_label: &'a str,
    park_label: &'a str,
    pre_testcase_body: &'a str,
    testcase_body: &'a str,
}

fn dual_hart_start_barrier(hart_id: u32) -> &'static str {
    match hart_id {
        0 => {
            r#"    li t1, 1
    la t0, cx_picorv32_ready_h0
    sw t1, 0(t0)
    fence rw, rw

    li t3, 4096
.Lpicorv32_wait_ready_h1:
    la t0, cx_picorv32_ready_h1
    lw t2, 0(t0)
    bnez t2, .Lpicorv32_ready_h1
    addi t3, t3, -1
    bnez t3, .Lpicorv32_wait_ready_h1
    j .Lpicorv32_barrier_timeout_h0
.Lpicorv32_ready_h1:

    la t0, cx_picorv32_release
    sw t1, 0(t0)
    fence rw, rw

    li t3, 4096
.Lpicorv32_wait_release_ack_h1:
    la t0, cx_picorv32_release_ack_h1
    lw t2, 0(t0)
    bnez t2, .Lpicorv32_barrier_complete_h0
    addi t3, t3, -1
    bnez t3, .Lpicorv32_wait_release_ack_h1
    j .Lpicorv32_barrier_timeout_h0

.Lpicorv32_barrier_complete_h0:
    .rept 32
    nop
    .endr
    j .Lpicorv32_barrier_continue_h0

.Lpicorv32_barrier_timeout_h0:
    li t0, 0
    li t1, 0x20000000
    sw t0, 0(t1)
    ebreak
    j park_h0
.Lpicorv32_barrier_continue_h0:
"#
        }
        1 => {
            r#"    li t1, 1
    la t0, cx_picorv32_ready_h1
    sw t1, 0(t0)
    fence rw, rw

    li t3, 4096
.Lpicorv32_wait_release_h1:
    la t0, cx_picorv32_release
    lw t2, 0(t0)
    bnez t2, .Lpicorv32_release_h1
    addi t3, t3, -1
    bnez t3, .Lpicorv32_wait_release_h1
    j .Lpicorv32_barrier_timeout_h1
.Lpicorv32_release_h1:

    la t0, cx_picorv32_release_ack_h1
    sw t1, 0(t0)
    fence rw, rw

    .rept 32
    nop
    .endr
    j .Lpicorv32_barrier_continue_h1

.Lpicorv32_barrier_timeout_h1:
    li t0, 0
    li t1, 0x20000000
    sw t0, 0(t1)
    ebreak
    j park_h1
.Lpicorv32_barrier_continue_h1:
"#
        }
        _ => unreachable!("PicoRV32 supports only hart 0 and hart 1"),
    }
}

fn emit_hart_program(spec: HartProgramSpec<'_>) -> String {
    let HartProgramSpec {
        vec_section,
        main_section,
        reset_label,
        irq_label,
        start_label,
        hart_id,
        testcase_label,
        exit_label,
        park_label,
        pre_testcase_body,
        testcase_body,
    } = spec;
    // The reset/IRQ vectors live in a small dedicated section placed at the
    // emulator's hardcoded reset PC (0x0 for hart0, 0x800 for hart1), while the
    // bulk program lives in a large text section that the linker script places
    // high in memory. This lets each hart's generated workload grow well beyond
    // the 2 KiB that would otherwise fit between the two fixed reset addresses.
    format!(
        r#".section {vec_section},"ax"
.globl {reset_label}
{reset_label}:
    j {start_label}
    .balign 16

{irq_label}:
    picorv32_setq_insn(q2, t0)
    picorv32_setq_insn(q3, t1)
    picorv32_getq_insn(t0, q0)

    andi t1, t0, 1
    bnez t1, 1f
    addi t0, t0, -4
    j 2f
1:  addi t0, t0, -3
2:
    lhu t1, 0(t0)
    andi t1, t1, 0x3
    li t2, 0x3
    bne t1, t2, 3f
    addi t0, t0, 4
    j 4f
3:  addi t0, t0, 2
4:
    lhu t1, 0(t0)
    andi t1, t1, 0x3
    li t2, 0x3
    bne t1, t2, 5f
    ori t0, t0, 0
    j 6f
5:  ori t0, t0, 1
6:
    picorv32_setq_insn(q0, t0)
    picorv32_getq_insn(t0, q2)
    picorv32_getq_insn(t1, q3)
    picorv32_retirq_insn()

.section {main_section},"ax"
{start_label}:
    picorv32_maskirq_insn(zero, zero)
{pre_testcase_body}
    j {testcase_label}

.globl hart{hart_id}_testcase_code
hart{hart_id}_testcase_code:
{testcase_label}:
{testcase_body}
.globl hart{hart_id}_testcase_code_end
hart{hart_id}_testcase_code_end:

{exit_label}
    li t0, 123456789
    li t1, 0x20000000
    sw t0, 0(t1)
    li t0, -1
    picorv32_maskirq_insn(t0, t0)
    ebreak

{park_label}:
    j {park_label}

"#
    )
}

fn asm_data_sections() -> &'static str {
    r#".section .data
.align 4
amo_loc:
    .word 0x12345678

.section .bss
.align 4
mem_buf:
    .space 16

/* The dual-hart start handshake is deliberately outside the CX Trace V2 ROI.
 * Each word has a single writer, so RV32I loads/stores are sufficient. */
.align 4
cx_picorv32_ready_h0:
    .word 0
cx_picorv32_ready_h1:
    .word 0
cx_picorv32_release:
    .word 0
cx_picorv32_release_ack_h1:
    .word 0
"#
}

fn render_user_block(lines: &[String]) -> String {
    if lines.is_empty() {
        "    nop\n".to_string()
    } else {
        indent_testcase_code(&lines.join("\n"))
    }
}

fn indent_testcase_code(src: &str) -> String {
    let mut out = String::new();
    for line in src.lines() {
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

