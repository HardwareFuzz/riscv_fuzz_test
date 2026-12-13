use riscv_fuzz_plugin_api::{ConfigError, ISABase};

const EXECUTION_PROGRESS_BOUND_MARKER: &str = "# RISCV_FUZZ_EXECUTION_PROGRESS_BOUND";
const LEGACY_FINAL_WAIT_ITERATIONS: u64 = 4_096;

#[derive(Debug, Clone, PartialEq, Eq)]
struct LrScProgressBudget {
    pair: u32,
    request: u64,
    acknowledge: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExecutionProgressBoundDirective {
    hart_id: u32,
    xlen: u32,
    bound: u64,
    hard_limit: u64,
    lr_sc_budgets: Vec<LrScProgressBudget>,
}

fn invalid_progress_bound(detail: impl Into<String>) -> ConfigError {
    ConfigError::InvalidConfiguration {
        message: format!(
            "OPENC910_EXECUTION_PROGRESS_BOUND_INVALID: {}",
            detail.into()
        ),
    }
}

fn parse_strict_decimal(field: &str, raw: &str) -> Result<u64, ConfigError> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid_progress_bound(format!(
            "{field} must be a non-empty unsigned decimal, found `{raw}`"
        )));
    }
    raw.parse::<u64>()
        .map_err(|_| invalid_progress_bound(format!("{field} overflows u64: `{raw}`")))
}

fn parse_lr_sc_progress_budgets(raw: &str) -> Result<Vec<LrScProgressBudget>, ConfigError> {
    if raw == "-" {
        return Ok(Vec::new());
    }

    let mut budgets = Vec::new();
    let mut previous_pair = None;
    for entry in raw.split(',') {
        let fields = entry.split(':').collect::<Vec<_>>();
        if fields.len() != 3 {
            return Err(invalid_progress_bound(format!(
                "lrsc_budgets entry must be <pair>:<request>:<ack>, found `{entry}`"
            )));
        }
        let pair_raw = parse_strict_decimal("lrsc pair", fields[0])?;
        let pair = u32::try_from(pair_raw).map_err(|_| {
            invalid_progress_bound(format!("lrsc pair overflows u32: `{}`", fields[0]))
        })?;
        let request = parse_strict_decimal("lrsc request budget", fields[1])?;
        let acknowledge = parse_strict_decimal("lrsc acknowledge budget", fields[2])?;
        if request == 0 || acknowledge == 0 {
            return Err(invalid_progress_bound(format!(
                "lrsc pair {pair} request/ack budgets must both be non-zero"
            )));
        }
        if previous_pair.is_some_and(|previous| pair <= previous) {
            return Err(invalid_progress_bound(format!(
                "lrsc pair ids must be strictly increasing and unique, found {pair} after {previous_pair:?}"
            )));
        }
        previous_pair = Some(pair);
        budgets.push(LrScProgressBudget {
            pair,
            request,
            acknowledge,
        });
    }
    Ok(budgets)
}

fn parse_execution_progress_bound_directive(
    line: &str,
) -> Result<Option<ExecutionProgressBoundDirective>, ConfigError> {
    let trimmed = line.trim();
    if !trimmed.contains("RISCV_FUZZ_EXECUTION_PROGRESS_BOUND") {
        return Ok(None);
    }
    let Some(payload) = trimmed.strip_prefix(EXECUTION_PROGRESS_BOUND_MARKER) else {
        return Err(invalid_progress_bound(format!(
            "directive marker must start a comment line exactly: `{trimmed}`"
        )));
    };
    let payload = payload.strip_prefix(' ').ok_or_else(|| {
        invalid_progress_bound(format!(
            "directive marker must be followed by one space: `{trimmed}`"
        ))
    })?;
    let tokens = payload.split_whitespace().collect::<Vec<_>>();
    let expected_fields = ["hart", "xlen", "bound", "hard_limit", "lrsc_budgets"];
    if tokens.len() != expected_fields.len() {
        return Err(invalid_progress_bound(format!(
            "directive must contain exactly {} fields in canonical order, found {}",
            expected_fields.len(),
            tokens.len()
        )));
    }

    let mut values = ["", "", "", "", ""];
    for (index, (token, expected_name)) in tokens.into_iter().zip(expected_fields).enumerate() {
        let (name, value) = token.split_once('=').ok_or_else(|| {
            invalid_progress_bound(format!("directive token lacks `=`: `{token}`"))
        })?;
        if name != expected_name {
            return Err(invalid_progress_bound(format!(
                "directive field `{name}` is out of order; expected `{expected_name}`"
            )));
        }
        values[index] = value;
    }

    let hart_raw = parse_strict_decimal("hart", values[0])?;
    let hart_id = u32::try_from(hart_raw)
        .map_err(|_| invalid_progress_bound(format!("hart overflows u32: `{hart_raw}`")))?;
    let xlen_raw = parse_strict_decimal("xlen", values[1])?;
    let xlen = u32::try_from(xlen_raw)
        .map_err(|_| invalid_progress_bound(format!("xlen overflows u32: `{xlen_raw}`")))?;
    let bound = parse_strict_decimal("bound", values[2])?;
    let hard_limit = parse_strict_decimal("hard_limit", values[3])?;
    let lr_sc_budgets = parse_lr_sc_progress_budgets(values[4])?;
    if bound == 0 || hard_limit == 0 {
        return Err(invalid_progress_bound(
            "bound and hard_limit must both be non-zero",
        ));
    }
    if bound > hard_limit {
        return Err(invalid_progress_bound(format!(
            "bound {bound} exceeds hard_limit {hard_limit}"
        )));
    }
    // The immediate is materialized by `li t6, ...` in an RV64 assembly
    // template.  Reject values that the assembler cannot represent instead
    // of silently truncating a generated timeout contract.
    if bound > i64::MAX as u64 {
        return Err(invalid_progress_bound(format!(
            "bound {bound} cannot be materialized by RV64 `li`"
        )));
    }

    Ok(Some(ExecutionProgressBoundDirective {
        hart_id,
        xlen,
        bound,
        hard_limit,
        lr_sc_budgets,
    }))
}

/// Resolve the generator's finite progress contract for OpenC910's dual-hart
/// completion wait.  The old template used a fixed 4096-iteration wait.  A
/// long random prefix can legitimately leave the peer hart polling for much
/// longer than that; parking hart 0 early then trips the OpenC910 wrapper's
/// no-retirement watchdog even though the testcase is still making progress.
///
/// Fresh generated streams carry one identical directive per hart.  Legacy
/// testcases without a directive retain the old bound for compatibility.
fn openc910_final_wait_iterations(per_hart: &[(u32, &[String])]) -> Result<u64, ConfigError> {
    let mut directives = Vec::new();
    for &(input_hart_id, lines) in per_hart {
        for line in lines.iter().flat_map(|line| line.lines()) {
            let Some(directive) = parse_execution_progress_bound_directive(line)? else {
                continue;
            };
            if directive.hart_id != input_hart_id {
                return Err(invalid_progress_bound(format!(
                    "directive hart={} appears in hart {input_hart_id} input",
                    directive.hart_id
                )));
            }
            if directive.xlen != 64 {
                return Err(invalid_progress_bound(format!(
                    "hart {input_hart_id} directive xlen={} does not match 64",
                    directive.xlen
                )));
            }
            if directives
                .iter()
                .any(|(hart_id, _): &(u32, ExecutionProgressBoundDirective)| {
                    *hart_id == input_hart_id
                })
            {
                return Err(invalid_progress_bound(format!(
                    "hart {input_hart_id} has more than one directive"
                )));
            }
            directives.push((input_hart_id, directive));
        }
    }

    if directives.is_empty() {
        return Ok(LEGACY_FINAL_WAIT_ITERATIONS);
    }
    let mut input_harts = per_hart
        .iter()
        .map(|(hart_id, _)| *hart_id)
        .collect::<Vec<_>>();
    input_harts.sort_unstable();
    if input_harts != [0, 1] {
        return Err(invalid_progress_bound(format!(
            "dual-hart progress contract requires hart ids [0, 1], found {input_harts:?}"
        )));
    }
    if directives.len() != 2 {
        return Err(invalid_progress_bound(format!(
            "dual-hart progress contract requires one directive per hart, found {}",
            directives.len()
        )));
    }

    let first = &directives[0].1;
    for (_, directive) in directives.iter().skip(1) {
        if directive.bound != first.bound || directive.hard_limit != first.hard_limit {
            return Err(invalid_progress_bound(format!(
                "hart directives disagree: bound/hard_limit={}/{} versus {}/{}",
                first.bound, first.hard_limit, directive.bound, directive.hard_limit
            )));
        }
        if directive.lr_sc_budgets != first.lr_sc_budgets {
            return Err(invalid_progress_bound(
                "hart directives disagree on lrsc_budgets",
            ));
        }
    }

    // Keep the historical minimum for hand-written/very short tests, while
    // honoring the generated proof bound for long tests.
    Ok(first.bound.max(LEGACY_FINAL_WAIT_ITERATIONS))
}

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
  MEM1(RWX) : ORIGIN = 0x00000000, LENGTH = 0x00040000
  MEM2(RWX) : ORIGIN = 0x00040000, LENGTH = 0x000c0000
}

__kernel_stack       = 0x000ee000;
__kernel_stack_hart1 = 0x000ea000;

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
    *(.sdata*)
  } > MEM2

  /* Keep the synchronization words in their own ELF output section. */
  .data.riscv_fuzz_sync : ALIGN(4) {
    KEEP(*(.data.riscv_fuzz_sync))
  } > MEM2

  .data.extra : {
    *(.data.*)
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
            core_id: "openc910".to_string(),
            isa_base: isa_base.to_string(),
        });
    }

    let harts = per_hart.len() as u32;
    let hart0_insts: Vec<String> = per_hart
        .iter()
        .find(|(id, _)| *id == 0)
        .map(|(_, lines)| lines.to_vec())
        .unwrap_or_default();
    if harts == 1 {
        return Ok(build_asm_single_hart(&hart0_insts));
    }
    if harts != 2 {
        return Err(ConfigError::InvalidConfiguration {
            message: format!("openc910 supports 1 or 2 harts, got {harts}"),
        });
    }
    let mut hart_ids = per_hart.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    hart_ids.sort_unstable();
    if hart_ids != [0, 1] {
        return Err(ConfigError::InvalidConfiguration {
            message: format!(
                "openc910 dual-hart assembly requires hart ids [0, 1], got {hart_ids:?}"
            ),
        });
    }

    let hart1_insts: Vec<String> = per_hart
        .iter()
        .find(|(id, _)| *id == 1)
        .map(|(_, lines)| lines.to_vec())
        .unwrap_or_default();
    let final_wait_iterations = openc910_final_wait_iterations(per_hart)?;
    Ok(build_asm_dual_hart(
        &hart0_insts,
        &hart1_insts,
        final_wait_iterations,
    ))
}

fn build_asm_single_hart(instructions: &[String]) -> String {
    let instructions_string = if instructions.is_empty() {
        "nop".to_string()
    } else {
        instructions.join("\n")
    };

    format!(
        r#"    .section .text.init
    .globl  _start

_start:
    li      x3, 0x400000
    csrs    0x7c0, x3
    li      x3, 0x802000
    csrs    mstatus, x3

{ZERO_GPRS}

    la      t0, trap_handler
    csrw    mtvec, t0
    csrr    t0, mhartid
    bnez    t0, secondary_park
    la      x2, __kernel_stack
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

secondary_park:
    wfi
    j       secondary_park

{TRAP_HANDLER}

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    .dword  0
fromhost:
    .dword  0
"#,
        ZERO_GPRS = ZERO_GPRS,
        TRAP_HANDLER = TRAP_HANDLER,
        instructions = indent_testcase_code(&instructions_string),
    )
}

fn build_asm_dual_hart(
    hart0_insts: &[String],
    hart1_insts: &[String],
    final_wait_iterations: u64,
) -> String {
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

    // Both harts come out of reset at PC=0 with distinct mhartid values.  Keep
    // the harness rendezvous on single-writer flags: the OpenC910 2-hart
    // wrapper can lose simultaneous AMO updates to one cache line even though
    // ordinary cross-hart publication works.  Atomic instructions remain in
    // the generated payload, but harness completion must not depend on that
    // wrapper limitation.  Every wait is bounded and a timeout parks both
    // harts without touching the pass MMIO address, allowing the wrapper's
    // no-retirement watchdog to report TEST FAIL instead of a false pass.
    format!(
        r#"    .section .text.init
    .globl  _start

_start:
    li      x3, 0x400000
    csrs    0x7c0, x3
    li      x3, 0x802000
    csrs    mstatus, x3

{ZERO_GPRS}

    la      t0, trap_handler
    csrw    mtvec, t0

    csrr    t0, mhartid
    bnez    t0, hart1_setup

hart0_setup:
    la      x2, __kernel_stack
    li      t0, 1
    la      t1, ready0
    sd      t0, 0(t1)
    fence   rw, rw
    li      t6, 4096
hart0_wait_ready:
    la      t1, ready1
    ld      t2, 0(t1)
    bnez    t2, hart0_publish_release
    addi    t6, t6, -1
    bnez    t6, hart0_wait_ready
    j       exit_fail
hart0_publish_release:
    fence   rw, rw
    la      t1, release_flag
    sd      t0, 0(t1)
    fence   rw, rw
    li      t6, 4096
hart0_wait_ack:
    la      t1, release_ack1
    ld      t2, 0(t1)
    bnez    t2, hart0_released
    addi    t6, t6, -1
    bnez    t6, hart0_wait_ack
    j       exit_fail
hart0_released:
    .rept 32
    nop
    .endr
    j       hart0_testcase_code

    .globl  hart0_testcase_code
hart0_testcase_code:
{hart0_user}
    .globl  hart0_testcase_code_end
hart0_testcase_code_end:

    li      t0, 1
    la      t1, done0
    sd      t0, 0(t1)
    fence   rw, rw

    li      t6, {final_wait_iterations}
hart0_wait_done1:
    la      t1, done1
    ld      t2, 0(t1)
    bnez    t2, hart0_check_failure
    addi    t6, t6, -1
    bnez    t6, hart0_wait_done1
    j       exit_fail
hart0_check_failure:
    la      t1, failure_flags
    ld      t2, 0(t1)
    bnez    t2, exit_fail
    ld      t2, 8(t1)
    bnez    t2, exit_fail
    j       exit_pass

hart1_setup:
    la      x2, __kernel_stack_hart1
    li      t0, 1
    la      t1, ready1
    sd      t0, 0(t1)
    fence   rw, rw
    li      t6, 4096
hart1_wait_ready0:
    la      t1, ready0
    ld      t2, 0(t1)
    bnez    t2, hart1_wait_release_begin
    addi    t6, t6, -1
    bnez    t6, hart1_wait_ready0
    j       exit_fail
hart1_wait_release_begin:
    li      t6, 4096
hart1_wait_release:
    la      t1, release_flag
    ld      t2, 0(t1)
    bnez    t2, hart1_acknowledge_release
    addi    t6, t6, -1
    bnez    t6, hart1_wait_release
    j       exit_fail
hart1_acknowledge_release:
    fence   rw, rw
    la      t1, release_ack1
    sd      t0, 0(t1)
    fence   rw, rw
    .rept 32
    nop
    .endr
    j       hart1_testcase_code

    .globl  hart1_testcase_code
hart1_testcase_code:
{hart1_user}
    .globl  hart1_testcase_code_end
hart1_testcase_code_end:

    li      t0, 1
    la      t1, done1
    sd      t0, 0(t1)
    fence   rw, rw
hart1_park:
    wfi
    j       hart1_park

exit_pass:
    li      t0, 1
    la      t1, tohost
    sd      t0, 0(t1)
    fence   rw, rw
    li      x3, 0x444333222
    add     x4, x0, x3
1:
    j       1b

exit_fail:
    li      t0, 1
    csrr    t2, mhartid
    slli    t2, t2, 3
    la      t1, failure_flags
    add     t1, t1, t2
    sd      t0, 0(t1)
    fence   rw, rw
exit_fail_park:
    wfi
    j       exit_fail_park

{TRAP_HANDLER}

    .section .data
    .align  3
ready0:
    .dword  0
ready1:
    .dword  0
release_flag:
    .dword  0
release_ack1:
    .dword  0
done0:
    .dword  0
done1:
    .dword  0
failure_flags:
    .dword  0
    .dword  0

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    .dword  0
fromhost:
    .dword  0
"#,
        ZERO_GPRS = ZERO_GPRS,
        TRAP_HANDLER = TRAP_HANDLER,
        final_wait_iterations = final_wait_iterations,
        hart0_user = indent_testcase_code(&hart0_insts_string),
        hart1_user = indent_testcase_code(&hart1_insts_string),
    )
}

const ZERO_GPRS: &str = r#"    li      x1, 0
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
    li      x31, 0"#;

const TRAP_HANDLER: &str = r#"    .align  2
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
    mret"#;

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

