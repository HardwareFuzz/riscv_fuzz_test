use riscv_fuzz_plugin_api::{ConfigError, ISABase};
use riscv_instruction_types::MultihartLifecyclePlan;

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH(riscv)
ENTRY(_start)
PROVIDE(__riscv_fuzz_image_base = 0x80000000);

SECTIONS
{
  . = __riscv_fuzz_image_base;

  /*
   * Zcmt table jumps fetch their XLEN-wide JVT entries as instructions.  The
   * cross-hart table-jump protocol also lets a peer store the replacement
   * entry, so this object must remain in a writable executable output
   * section.  Keep it separate from the ordinary text output: ld otherwise
   * folds .text.riscv_fuzz_jvt into .text and drops the input section's W bit.
   */
  .text.riscv_fuzz_jvt ALIGN(64) : {
    KEEP(*(.text.riscv_fuzz_jvt))
  }

  .text.init : {
    KEEP(*(.text.init))
    *(.text)
    *(.text.*)
  }

  . = ALIGN(0x1000);
  .tohost : {
    KEEP(*(.tohost))
  }

  /* Preserve the linked address of exact multi-hart shared state for PMA checks. */
  .data.riscv_fuzz_sync (__riscv_fuzz_image_base + 0x8000) : {
    KEEP(*(.data.riscv_fuzz_sync))
  }

  .data : {
    *(.data)
    *(.data.*)
  }

  .bss (NOLOAD) : ALIGN(16) {
    *(.bss)
    *(.bss.*)
    *(COMMON)
  }

  PROVIDE(_end = .);
  PROVIDE(__stack = stack_top);

  /* Keep testcase PCs independent of the variable-sized dual-hart wrapper.
   * These executable sections follow ordinary low memory so they do not move
   * tohost, synchronization state, or generated data. */
  ASSERT(. <= __riscv_fuzz_image_base + 0x10000,
         "low Spike image overlaps fixed hart testcase code")
  .riscv_fuzz_hart0 (__riscv_fuzz_image_base + 0x10000) : {
    KEEP(*(.riscv_fuzz_hart0))
  }
  ASSERT(SIZEOF(.riscv_fuzz_hart0) <= 0x10000,
         "hart0 testcase exceeds its fixed code slot")
  .riscv_fuzz_hart1 (__riscv_fuzz_image_base + 0x20000) : {
    KEEP(*(.riscv_fuzz_hart1))
  }
  ASSERT(SIZEOF(.riscv_fuzz_hart1) <= 0xD0000,
         "hart1 testcase exceeds the wrapper jump range")
}"#
}

/// Relocate the complete wrapper and its fixed-offset hart slots together.
/// The caller reserves this image window before linking and verifies every
/// final PT_LOAD segment against the physical testcase RAM afterwards.
pub(crate) fn linker_script_at_base(image_base: u64) -> String {
    format!(
        "__riscv_fuzz_image_base = 0x{image_base:x};\n{}",
        linker_script()
    )
}

/// Build the assembly file for a Spike run.
///
/// `per_hart` is an explicit per-hart slice of asm lines: each tuple is
/// `(hart_id, lines_for_that_hart)`. The list determines the hart layout —
/// if it contains a single entry the single-hart template is emitted,
/// otherwise an N-hart dispatch template is emitted. Hart IDs must be the
/// exact contiguous range `0..per_hart.len()`. No marker parsing
/// is performed.
pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    build_asm_with_rnmi_and_owner(per_hart, isa_base, false, 0, 200_000)
}

/// Build the Spike harness with an explicit finite multi-hart lifecycle.
///
/// The plugin ABI keeps `build_asm` intentionally small.  Generators that
/// already have a [`MultihartLifecyclePlan`] can use this opt-in entry point
/// to validate the contract and choose its countdown budget.  The target
/// stream, trap handler, marker ownership and sole `tohost=1` exit path are
/// rendered from the typed lifecycle; the completion owner may be any
/// participating hart.
pub fn build_asm_with_lifecycle(
    per_hart: &[(u32, &[String])],
    isa_base: ISABase,
    lifecycle: &MultihartLifecyclePlan,
) -> Result<String, ConfigError> {
    let hart_count = validate_hart_layout(per_hart)?;
    lifecycle
        .validate()
        .map_err(|error| ConfigError::InvalidConfiguration {
            message: format!("invalid multi-hart lifecycle: {error}"),
        })?;
    if lifecycle.hart_count != hart_count {
        return Err(ConfigError::InvalidConfiguration {
            message: format!(
                "lifecycle hart_count {} does not match assembly hart_count {hart_count}",
                lifecycle.hart_count
            ),
        });
    }
    build_asm_with_rnmi_and_owner(
        per_hart,
        isa_base,
        false,
        lifecycle.completion_owner_hart,
        u64::from(lifecycle.poll_budget),
    )
}

fn trap_handler_asm(store_instr: &str, load_instr: &str, xlen_bytes: usize) -> String {
    let t0_offset = 0;
    let t1_offset = xlen_bytes;
    let t2_offset = xlen_bytes * 2;
    let t3_offset = xlen_bytes * 3;
    let t4_offset = xlen_bytes * 4;
    let t5_offset = xlen_bytes * 5;

    format!(
        r#"    .align  2
trap_handler:
    # mscratch contains this hart's private save-area address.  Swapping t6
    # into mscratch gives the handler a base register without losing any of
    # the interrupted testcase's integer state.
    csrrw   t6, mscratch, t6
    {store_instr}      t0, {t0_offset}(t6)
    {store_instr}      t1, {t1_offset}(t6)
    {store_instr}      t2, {t2_offset}(t6)
    {store_instr}      t3, {t3_offset}(t6)
    {store_instr}      t4, {t4_offset}(t6)
    {store_instr}      t5, {t5_offset}(t6)

    csrr    t0, mepc             # faulting or interrupted PC
    csrr    t1, mcause           # interrupts have the sign bit set
    bltz    t1, .Lriscv_trap_restore_and_return
    csrr    t4, mtval

    li      t2, 2                # minimum architectural instruction length
    li      t3, 2                # mtval may hold illegal-instruction bits
    beq     t1, t3, .Lriscv_trap_use_mtval
    li      t3, 1                # instruction access fault has no generic next PC
    beq     t1, t3, .Lriscv_trap_unrecoverable_instruction_fetch
    li      t3, 12               # instruction page fault has no generic next PC
    beq     t1, t3, .Lriscv_trap_unrecoverable_instruction_fetch

    # For breakpoint, ecall, address, and data-access exceptions, mepc still
    # names the readable instruction in this harness's text image.
    lhu     t4, 0(t0)
    j       .Lriscv_trap_decode_length

.Lriscv_trap_use_mtval:
    # The architecture permits mtval to be zero for an illegal-instruction
    # exception.  In that case, read the first parcel at mepc instead of
    # misclassifying every 32-bit illegal instruction as compressed.
    beqz    t4, .Lriscv_trap_fetch_faulting_halfword
    j       .Lriscv_trap_decode_length

.Lriscv_trap_fetch_faulting_halfword:
    lhu     t4, 0(t0)

.Lriscv_trap_decode_length:
    # Decode the variable-length parcel prefix from the low 16 bits.  The
    # checked-in instruction set currently uses 16- and 32-bit encodings, but
    # handling the architectural 48/64/80+ prefixes avoids a second implicit
    # and incorrect "low bits 11 means four bytes" assumption.
    andi    t3, t4, 3
    li      t5, 3
    bne     t3, t5, .Lriscv_trap_compressed_len
    andi    t3, t4, 31
    li      t5, 31
    bne     t3, t5, .Lriscv_trap_standard_len
    andi    t3, t4, 63
    li      t5, 31
    beq     t3, t5, .Lriscv_trap_length_48
    andi    t3, t4, 127
    li      t5, 63
    beq     t3, t5, .Lriscv_trap_length_64

    # A 0b1111111 prefix is at least 80 bits.  The 14-through-12 field encodes
    # additional 16-bit parcels for lengths through 176 bits.  Field value 7
    # is reserved for lengths of at least 192 bits and cannot be recovered from
    # the first parcel alone.
    srli    t3, t4, 12
    andi    t3, t3, 7
    li      t5, 7
    beq     t3, t5, .Lriscv_trap_unrecoverable_instruction_length
    addi    t3, t3, 5
    slli    t2, t3, 1
    j       .Lriscv_trap_update_mepc

.Lriscv_trap_compressed_len:
    li      t2, 2
    j       .Lriscv_trap_update_mepc

.Lriscv_trap_standard_len:
    li      t2, 4
    j       .Lriscv_trap_update_mepc

.Lriscv_trap_length_48:
    li      t2, 6
    j       .Lriscv_trap_update_mepc

.Lriscv_trap_length_64:
    li      t2, 8

.Lriscv_trap_update_mepc:
    add     t0, t0, t2           # resume at the exact following instruction
    csrw    mepc, t0

.Lriscv_trap_restore_and_return:
    {load_instr}      t5, {t5_offset}(t6)
    {load_instr}      t4, {t4_offset}(t6)
    {load_instr}      t3, {t3_offset}(t6)
    {load_instr}      t2, {t2_offset}(t6)
    {load_instr}      t1, {t1_offset}(t6)
    {load_instr}      t0, {t0_offset}(t6)
    csrrw   t6, mscratch, t6
    mret

.Lriscv_trap_unrecoverable_instruction_fetch:
    # mepc is the inaccessible fetch address, not necessarily the PC of the
    # branch or jump that selected it.  Advancing it by a guessed two bytes
    # cannot rejoin the logical testcase.  Report a deterministic HTIF failure
    # until the generating instruction supplies an explicit resume capsule.
    j       .Lriscv_trap_report_unrecoverable

.Lriscv_trap_unrecoverable_instruction_length:
    # The reserved 192-bit-and-longer prefix does not encode an exact skip
    # length in the first parcel, so guessing would have the same failure mode.

.Lriscv_trap_report_unrecoverable:
    li      t0, 3
    la      t1, tohost
    {store_instr}      t0, 0(t1)
.Lriscv_unrecoverable_trap_loop:
    j       .Lriscv_unrecoverable_trap_loop"#
    )
}

fn trap_scratch_storage(harts: u32, xlen_bytes: usize) -> String {
    let scratch_bytes = xlen_bytes * 6;
    let slots = (0..harts)
        .map(|hart_id| format!("trap_scratch_h{hart_id}:\n    .zero   {scratch_bytes}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        r#"    .section .bss
    .balign 8
{slots}"#
    )
}

fn validate_hart_layout(per_hart: &[(u32, &[String])]) -> Result<u32, ConfigError> {
    let hart_count = per_hart.len() as u32;
    if hart_count == 0 {
        return Err(ConfigError::InvalidConfiguration {
            message: "Spike assembly requires at least one hart input".to_string(),
        });
    }
    if hart_count == 1 {
        if per_hart[0].0 != 0 {
            return Err(ConfigError::InvalidConfiguration {
                message: format!(
                    "Spike hart inputs must use contiguous IDs beginning at zero; got hart {}",
                    per_hart[0].0
                ),
            });
        }
        return Ok(hart_count);
    }
    if hart_count > 64 {
        return Err(ConfigError::InvalidConfiguration {
            message: format!("Spike supports at most 64 generated harts, got {hart_count}"),
        });
    }

    let mut seen = vec![false; hart_count as usize];
    for &(hart_id, _) in per_hart {
        let Some(slot) = seen.get_mut(hart_id as usize) else {
            return Err(ConfigError::InvalidConfiguration {
                message: format!(
                    "Spike hart inputs must use contiguous IDs 0..{}; got hart {hart_id}",
                    hart_count - 1
                ),
            });
        };
        if *slot {
            return Err(ConfigError::InvalidConfiguration {
                message: format!("Spike hart inputs contain duplicate hart ID {hart_id}"),
            });
        }
        *slot = true;
    }
    if let Some(missing) = seen.iter().position(|present| !present) {
        return Err(ConfigError::InvalidConfiguration {
            message: format!(
                "Spike hart inputs must use contiguous IDs 0..{}; hart {missing} is missing",
                hart_count - 1
            ),
        });
    }
    Ok(hart_count)
}

fn instructions_require_float_runtime(instructions: &[String]) -> bool {
    instructions.iter().any(|line| {
        let trimmed = line.split('#').next().unwrap_or_default().trim();
        if trimmed.is_empty() || trimmed.ends_with(':') {
            return false;
        }

        let normalized = trimmed.replace([',', '(', ')'], " ");
        let mut tokens = normalized.split_whitespace();
        let mnemonic = tokens.next().unwrap_or_default();
        let mnemonic_uses_float = (mnemonic.starts_with('f') && !mnemonic.starts_with("fence"))
            || mnemonic.starts_with("c.f")
            || mnemonic.starts_with("vf");
        mnemonic_uses_float
            || tokens.any(|token| match token {
                "fflags" | "frm" | "fcsr" => true,
                _ => token.strip_prefix('f').is_some_and(|rest| {
                    !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())
                }),
            })
    })
}

pub(crate) fn build_asm_with_rnmi(
    per_hart: &[(u32, &[String])],
    isa_base: ISABase,
    initialize_rnmi: bool,
) -> Result<String, ConfigError> {
    build_asm_with_rnmi_and_owner(per_hart, isa_base, initialize_rnmi, 0, 200_000)
}

fn build_asm_with_rnmi_and_owner(
    per_hart: &[(u32, &[String])],
    isa_base: ISABase,
    initialize_rnmi: bool,
    completion_owner_hart: u32,
    poll_budget: u64,
) -> Result<String, ConfigError> {
    let harts = validate_hart_layout(per_hart)?;
    if completion_owner_hart >= harts {
        return Err(ConfigError::InvalidConfiguration {
            message: format!(
                "completion owner hart {} is outside 0..{}",
                completion_owner_hart, harts
            ),
        });
    }
    let mut hart_instructions = vec![Vec::new(); harts as usize];
    for &(hart_id, lines) in per_hart {
        hart_instructions[hart_id as usize] = lines.to_vec();
    }
    let merged_lines = hart_instructions
        .iter()
        .flatten()
        .cloned()
        .collect::<Vec<_>>();
    let needs_float_runtime = instructions_require_float_runtime(&merged_lines);
    let instructions_string = if merged_lines.is_empty() {
        "nop".to_string()
    } else {
        merged_lines.join("\n")
    };

    let (store_instr, load_instr, tohost_line, xlen_bytes) = match isa_base {
        ISABase::Rv32 => ("sw", "lw", ".word   0", 4),
        ISABase::Rv64 => ("sd", "ld", ".dword  0", 8),
    };
    let trap_handler = trap_handler_asm(store_instr, load_instr, xlen_bytes);
    let trap_scratch_storage = trap_scratch_storage(harts, xlen_bytes);
    let fcsr_init = if needs_float_runtime {
        "    csrw    fcsr, x0             # clear floating-point status\n"
    } else {
        ""
    };

    let perf_start_h0 = "";
    let perf_end_h0 = "";
    let perf_data = "";
    let rnmi_setup = if initialize_rnmi {
        // Smrnmi resets NMIE to zero so boot code can establish an RNMI handler before
        // enabling resumable NMIs. Spike does not model an external RNMI vector and sends
        // any trap taken while NMIE=0 to address zero. Finish the harness boot phase before
        // potentially trapping generic setup/test instructions by setting the sticky bit.
        "    csrsi   mnstatus, 8\n"
    } else {
        ""
    };

    if harts <= 1 {
        return Ok(format!(
            r#"    .section .text
    .globl  _start

_start:
    la      t0, trap_scratch_h0
    csrw    mscratch, t0
    la      t0, trap_handler
    csrw    mtvec, t0
{rnmi_setup}

    csrci   mstatus, 8            # keep MIE disabled for generated CSR capsules
    csrw    mie, x0               # disable all machine interrupt sources
    csrr    t0, mstatus
    li      t1, 0x00006600       # set FS and VS fields to Dirty (0b11)
    or      t0, t0, t1
    csrw    mstatus, t0
{fcsr_init}

    j       testcase_code

testcase_code:
{perf_start_h0}
{instructions_string}
{perf_end_h0}
testcase_code_end:

exit:
    li      t0, 1                # report success
    la      t1, tohost
    {store_instr}      t0, 0(t1)
1:
    j       1b

{trap_handler}

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
{perf_data}

{trap_scratch_storage}"#,
            store_instr = store_instr,
            tohost_line = tohost_line,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            perf_data = perf_data,
            rnmi_setup = rnmi_setup,
            instructions_string =
                indent_testcase_code_with_hart_jvt_markers(&instructions_string, 0,),
            trap_handler = trap_handler,
            trap_scratch_storage = trap_scratch_storage,
            fcsr_init = fcsr_init,
        ));
    }

    let scratch_dispatch = (0..harts)
        .map(|hart_id| {
            format!("    li      t1, {hart_id}\n    beq     t0, t1, .Lriscv_boot_h{hart_id}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let scratch_targets = (0..harts)
        .map(|hart_id| {
            format!(
                ".Lriscv_boot_h{hart_id}:\n    la      t1, trap_scratch_h{hart_id}\n    j       .Lriscv_trap_scratch_ready"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let testcase_dispatch = (0..harts)
        .map(|hart_id| {
            format!(
                "    li      t1, {hart_id}\n    bne     a0, t1, .Lriscv_dispatch_next_h{hart_id}\n    la      t2, hart{hart_id}\n    jr      t2\n.Lriscv_dispatch_next_h{hart_id}:"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let owner_hart = completion_owner_hart as usize;
    let owner_code = indent_testcase_code_with_hart_jvt_markers(
        &hart_instructions[owner_hart]
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n"),
        owner_hart as u32,
    );
    let owner_code = if owner_code.trim().is_empty() {
        "    nop".to_string()
    } else {
        owner_code
    };
    let fixed_dualhart_layout = harts == 2;
    let owner_body = if fixed_dualhart_layout {
        format!(
            "    j       hart{owner_hart}_testcase_code\n    .section .riscv_fuzz_hart{owner_hart},\"ax\",@progbits\nhart{owner_hart}_testcase_code:\n{owner_code}\nhart{owner_hart}_testcase_code_end:\n    j       .Lriscv_after_hart{owner_hart}_testcase\n    .section .text\n.Lriscv_after_hart{owner_hart}_testcase:\n"
        )
    } else {
        format!(
            "hart{owner_hart}_testcase_code:\n{owner_code}\nhart{owner_hart}_testcase_code_end:\n"
        )
    };
    let secondary_blocks = (0..harts)
        .filter(|hart_id| *hart_id != completion_owner_hart)
        .map(|hart_id| {
            let byte_offset = hart_id as usize * xlen_bytes;
            let code = indent_testcase_code_with_hart_jvt_markers(
                &hart_instructions[hart_id as usize].join("\n"),
                hart_id,
            );
            let code = if code.trim().is_empty() {
                "    nop".to_string()
            } else {
                code
            };
            let (ready_label, body_entry) = if fixed_dualhart_layout {
                (
                    format!(".Lriscv_enter_h{hart_id}"),
                    format!(
                        ".Lriscv_enter_h{hart_id}:\n    j       hart{hart_id}_testcase_code\n    .section .riscv_fuzz_hart{hart_id},\"ax\",@progbits\nhart{hart_id}_testcase_code:\n{code}\nhart{hart_id}_testcase_code_end:\n    j       .Lriscv_after_hart{hart_id}_testcase\n    .section .text\n.Lriscv_after_hart{hart_id}_testcase:\n"
                    ),
                )
            } else {
                (
                    format!("hart{hart_id}_testcase_code"),
                    format!(
                        "hart{hart_id}_testcase_code:\n{code}\nhart{hart_id}_testcase_code_end:\n"
                    ),
                )
            };
            format!(
                r#"hart{hart_id}:
    # The startup gate is bounded.  A missing or delayed coordinator records
    # a harness failure, but this hart still runs its typed stream and publishes
    # done so it can never strand the completion owner in a circular wait.
    li      t6, {poll_budget}
.Lriscv_wait_start_h{hart_id}:
    la      t0, start_flag
    {load_instr}      t2, 0(t0)
    bnez    t2, {ready_label}
    addi    t6, t6, -1
    bnez    t6, .Lriscv_wait_start_h{hart_id}
    li      t1, 1
    la      t0, timeout_flags
    {store_instr}      t1, {byte_offset}(t0)
    fence   rw, rw

{body_entry}
    li      t1, 1
    la      t0, done_flags
    {store_instr}      t1, {byte_offset}(t0)
    fence   rw, rw
    la      t0, park_h{hart_id}
    jr      t0"#,
                poll_budget = poll_budget,
                load_instr = load_instr,
                store_instr = store_instr,
                byte_offset = byte_offset,
                ready_label = ready_label,
                body_entry = body_entry,
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let done_checks = (0..harts)
        .filter(|hart_id| *hart_id != completion_owner_hart)
        .map(|hart_id| {
            let byte_offset = hart_id as usize * xlen_bytes;
            format!(
                "    {load_instr}      t2, {byte_offset}(t0)\n    beqz    t2, .Lriscv_not_all_done"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let timeout_checks = (0..harts)
        .filter(|hart_id| *hart_id != completion_owner_hart)
        .map(|hart_id| {
            let byte_offset = hart_id as usize * xlen_bytes;
            format!(
                "    {load_instr}      t2, {byte_offset}(t0)\n    beqz    t2, .Lriscv_timeout_clear_h{hart_id}\n    la      t3, timeout_fail\n    jr      t3\n.Lriscv_timeout_clear_h{hart_id}:"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let owner_block = format!(
        r#"hart{owner_hart}:
    # The completion owner publishes the only start transition; every other
    # hart has a bounded start wait and an independent escape path.
    fence   rw, rw
    li      t1, 1
    la      t0, start_flag
    {store_instr}      t1, 0(t0)
    fence   rw, rw

{owner_body}
    li      t1, 1
    la      t0, done_flags
    {store_instr}      t1, {owner_offset}(t0)
    fence   rw, rw

    li      t6, {poll_budget}
.Lriscv_wait_all_done:
    la      t0, done_flags
{done_checks}
    j       .Lriscv_all_done
.Lriscv_not_all_done:
    addi    t6, t6, -1
    bnez    t6, .Lriscv_wait_all_done
    la      t3, timeout_fail
    jr      t3

.Lriscv_all_done:
    # A secondary startup timeout is reported only after every typed stream
    # has had a chance to finish, preserving a complete replay artifact.
    la      t0, timeout_flags
{timeout_checks}
    la      t3, exit
    jr      t3"#,
        owner_hart = owner_hart,
        owner_body = owner_body,
        owner_offset = owner_hart * xlen_bytes,
        store_instr = store_instr,
        poll_budget = poll_budget,
        done_checks = done_checks,
        timeout_checks = timeout_checks,
    );
    let park_blocks = (0..harts)
        .filter(|hart_id| *hart_id != completion_owner_hart)
        .map(|hart_id| {
            format!(
                "park_h{hart_id}:\n.Lriscv_park_h{hart_id}:\n    wfi\n    j       .Lriscv_park_h{hart_id}"
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let flag_bytes = harts as usize * xlen_bytes;

    Ok(format!(
        r#"    .section .text
    .globl  _start

_start:
    csrr    t0, mhartid
{scratch_dispatch}
    la      t2, unexpected_hart
    jr      t2
{scratch_targets}
.Lriscv_trap_scratch_ready:
    csrw    mscratch, t1
    la      t0, trap_handler
    csrw    mtvec, t0
{rnmi_setup}

    csrci   mstatus, 8            # keep MIE disabled for generated CSR capsules
    csrw    mie, x0               # disable all machine interrupt sources
    csrr    t0, mstatus
    li      t1, 0x00006600       # set FS and VS fields to Dirty (0b11)
    or      t0, t0, t1
    csrw    mstatus, t0
{fcsr_init}

    csrr    a0, mhartid
{testcase_dispatch}
    la      t2, unexpected_hart
    jr      t2

{owner_block}

{secondary_blocks}

unexpected_hart:
    # Spike -pN creates exactly 0..N-1.  Reaching this path means the harness
    # contract was violated, so fail deterministically instead of dispatching
    # the unexpected hart into somebody else's stream.
    j       timeout_fail

timeout_fail:
    li      t0, 3
    la      t1, tohost
    {store_instr}      t0, 0(t1)
3:
    j       3b

exit:
    li      t0, 1                # report success
    la      t1, tohost
    {store_instr}      t0, 0(t1)
1:
    j       1b

{park_blocks}

{trap_handler}

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
{perf_data}

    .section .data
    .balign 8
start_flag:
    .zero   {xlen_bytes}
done_flags:
    .zero   {flag_bytes}
timeout_flags:
    .zero   {flag_bytes}

{trap_scratch_storage}"#,
        store_instr = store_instr,
        tohost_line = tohost_line,
        perf_data = perf_data,
        rnmi_setup = rnmi_setup,
        owner_block = owner_block,
        trap_handler = trap_handler,
        trap_scratch_storage = trap_scratch_storage,
        fcsr_init = fcsr_init,
        scratch_dispatch = scratch_dispatch,
        scratch_targets = scratch_targets,
        testcase_dispatch = testcase_dispatch,
        secondary_blocks = secondary_blocks,
        park_blocks = park_blocks,
        flag_bytes = flag_bytes,
        xlen_bytes = xlen_bytes,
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

/// Add stable labels around the per-hart instruction-fetch/table-jump object.
///
/// Those objects are emitted into the dedicated `.text.riscv_fuzz_jvt` output
/// section, outside the ordinary hart ROI.  The labels let the Spike tracer
/// include the object in the same hart mapping without treating another
/// hart's private text as input.  Keep the markers inside the section itself;
/// labels placed around `.pushsection`/`.popsection` would remain in the
/// ordinary text section and would not delimit the object in objdump output.
fn indent_testcase_code_with_hart_jvt_markers(code: &str, hart_id: u32) -> String {
    let lines = code.lines().collect::<Vec<_>>();
    let push_indices = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            line.trim()
                .starts_with(".pushsection .text.riscv_fuzz_jvt")
                .then_some(index)
        })
        .collect::<Vec<_>>();
    if push_indices.is_empty() {
        return indent_testcase_code(code);
    }

    let first_push = push_indices[0];
    let last_pop = push_indices
        .iter()
        .filter_map(|push| {
            lines
                .iter()
                .enumerate()
                .skip(*push + 1)
                .find(|(_, line)| line.trim() == ".popsection")
                .map(|(index, _)| index)
        })
        .next_back()
        .expect("every JVT section push must have a matching popsection");

    let begin = format!("cx_jvt_begin_h{hart_id}:");
    let end = format!("cx_jvt_end_h{hart_id}:");

    // The linker places the dedicated JVT output section before the ordinary
    // text output.  The source stream, however, contains the JVT target at
    // the point where the generator emits the `.pushsection`, followed by a
    // short continuation in ordinary text (for example `jr x20`).  The
    // tracer appends the JVT range after the ordinary ROI range, so leaving
    // that continuation in the ROI makes the physical order differ from the
    // source order:
    //
    //     ROI ... jr x20 | JVT addi
    //
    // Move the first traceable line after the final JVT `.popsection` into
    // the JVT range.  In the normal generated shape this is exactly the
    // continuation instruction, yielding:
    //
    //     ROI ... | JVT addi, jr x20
    //
    // Keep assembler directives (especially the outer `.option pop`) in
    // their original location.  They do not contribute a traceable
    // instruction and must restore the option stack after the section is
    // closed.  If a JVT block is the end of the stream, there is no line to
    // move and the old layout remains valid.
    let moved_traceable_index = ((last_pop + 1)..lines.len()).find(|&index| {
        let trimmed = lines[index].trim();
        !trimmed.is_empty()
            && !trimmed.starts_with('.')
            && !trimmed.starts_with('#')
            && !trimmed.ends_with(':')
    });

    lines
        .iter()
        .enumerate()
        .flat_map(|(index, line)| {
            let mut rendered = Vec::with_capacity(3);
            if index == first_push + 1 {
                rendered.push(format!("    {begin}"));
            }
            if index == last_pop {
                if let Some(moved_index) = moved_traceable_index {
                    rendered.push(if lines[moved_index].trim().is_empty() {
                        "    ".to_string()
                    } else {
                        format!("    {}", lines[moved_index])
                    });
                }
                rendered.push(format!("    {end}"));
                // Keep the end label visible in `objdump -S`: a label at the
                // end of an input section with no following encoding is
                // otherwise omitted from the source interleave.  The
                // sentinel is outside the generated input stream and is
                // ignored by the tracer's traceable-source filter.
                rendered.push("    .4byte 0x00000013 /* JVT mapping sentinel */".to_string());
            }
            if Some(index) == moved_traceable_index {
                // The instruction was emitted immediately before the JVT
                // end marker above.  Do not leave a second copy in the
                // ordinary text stream.
                return rendered;
            }
            rendered.push(if line.trim().is_empty() {
                "    ".to_string()
            } else {
                format!("    {line}")
            });
            rendered
        })
        .collect::<Vec<_>>()
        .join("\n")
}
