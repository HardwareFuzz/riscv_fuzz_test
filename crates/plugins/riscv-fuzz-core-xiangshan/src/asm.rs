use std::collections::BTreeMap;

use riscv_fuzz_plugin_api::{ConfigError, ISABase};

const EXECUTION_PROGRESS_BOUND_MARKER: &str = "# RISCV_FUZZ_EXECUTION_PROGRESS_BOUND";
const XIANGSHAN_LEGACY_FINAL_WAIT_ITERATIONS: u64 = 4_096;
pub(crate) const XIANGSHAN_LEGACY_MAX_CYCLES: u64 = 2_000_000;
pub(crate) const XIANGSHAN_FRESH_MAX_CYCLES: u64 = 100_000_000;
pub(crate) const XIANGSHAN_TEMPLATE_MAX_RETIRED_PER_WAIT_ITERATION: u64 = 8;
pub(crate) const XIANGSHAN_BADTRAP_EPILOGUE_INSTRUCTION_MARGIN: u64 = 1_024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XiangShanProgressBoundMode {
    Legacy,
    Contract,
}

impl XiangShanProgressBoundMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Contract => "contract",
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XiangShanExecutionProgressBound {
    pub(crate) mode: XiangShanProgressBoundMode,
    pub(crate) final_wait_iterations: u64,
    pub(crate) hard_limit: u64,
}

impl XiangShanExecutionProgressBound {
    fn legacy() -> Self {
        Self {
            mode: XiangShanProgressBoundMode::Legacy,
            final_wait_iterations: XIANGSHAN_LEGACY_FINAL_WAIT_ITERATIONS,
            hard_limit: XIANGSHAN_LEGACY_FINAL_WAIT_ITERATIONS,
        }
    }

    pub(crate) fn runtime_instruction_margin(&self) -> Result<u64, ConfigError> {
        if self.mode == XiangShanProgressBoundMode::Legacy {
            return Ok(0);
        }
        self.final_wait_iterations
            .checked_mul(XIANGSHAN_TEMPLATE_MAX_RETIRED_PER_WAIT_ITERATION)
            .and_then(|wait| wait.checked_add(XIANGSHAN_BADTRAP_EPILOGUE_INSTRUCTION_MARGIN))
            .ok_or_else(|| invalid_progress_bound("runtime instruction margin overflow"))
    }

    pub(crate) fn default_max_cycles(&self) -> u64 {
        match self.mode {
            XiangShanProgressBoundMode::Legacy => XIANGSHAN_LEGACY_MAX_CYCLES,
            XiangShanProgressBoundMode::Contract => XIANGSHAN_FRESH_MAX_CYCLES,
        }
    }
}

fn invalid_progress_bound(detail: impl Into<String>) -> ConfigError {
    ConfigError::InvalidConfiguration {
        message: format!(
            "XIANGSHAN_EXECUTION_PROGRESS_BOUND_INVALID: {}",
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
                "lrsc pair ids must be strictly increasing and unique, found {pair} after {:?}",
                previous_pair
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
    let mut fields = BTreeMap::<&str, &str>::new();
    for (token, expected_name) in tokens.into_iter().zip(expected_fields) {
        let (name, value) = token.split_once('=').ok_or_else(|| {
            invalid_progress_bound(format!("directive token lacks `=`: `{token}`"))
        })?;
        if !matches!(
            name,
            "hart" | "xlen" | "bound" | "hard_limit" | "lrsc_budgets"
        ) {
            return Err(invalid_progress_bound(format!(
                "unknown directive field `{name}`"
            )));
        }
        if name != expected_name {
            return Err(invalid_progress_bound(format!(
                "directive field `{name}` is out of order; expected `{expected_name}`"
            )));
        }
        if fields.insert(name, value).is_some() {
            return Err(invalid_progress_bound(format!(
                "duplicate directive field `{name}`"
            )));
        }
    }
    let required = |name: &'static str| {
        fields
            .get(name)
            .copied()
            .ok_or_else(|| invalid_progress_bound(format!("missing directive field `{name}`")))
    };
    let hart_raw = parse_strict_decimal("hart", required("hart")?)?;
    let hart_id = u32::try_from(hart_raw)
        .map_err(|_| invalid_progress_bound(format!("hart overflows u32: `{hart_raw}`")))?;
    let xlen_raw = parse_strict_decimal("xlen", required("xlen")?)?;
    let xlen = u32::try_from(xlen_raw)
        .map_err(|_| invalid_progress_bound(format!("xlen overflows u32: `{xlen_raw}`")))?;
    let bound = parse_strict_decimal("bound", required("bound")?)?;
    let hard_limit = parse_strict_decimal("hard_limit", required("hard_limit")?)?;
    let lr_sc_budgets = parse_lr_sc_progress_budgets(required("lrsc_budgets")?)?;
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

pub(crate) fn xiangshan_execution_progress_bound(
    per_hart: &[(u32, &[String])],
    isa_base: ISABase,
) -> Result<XiangShanExecutionProgressBound, ConfigError> {
    let expected_xlen = match isa_base {
        ISABase::Rv32 => 32,
        ISABase::Rv64 => 64,
    };
    let mut directives = BTreeMap::<u32, ExecutionProgressBoundDirective>::new();
    let mut saw_any = false;
    for &(input_hart_id, lines) in per_hart {
        for line in lines.iter().flat_map(|line| line.lines()) {
            let Some(directive) = parse_execution_progress_bound_directive(line)? else {
                continue;
            };
            saw_any = true;
            if directive.hart_id != input_hart_id {
                return Err(invalid_progress_bound(format!(
                    "directive hart={} appears in hart {input_hart_id} input",
                    directive.hart_id
                )));
            }
            if directive.xlen != expected_xlen {
                return Err(invalid_progress_bound(format!(
                    "hart {input_hart_id} directive xlen={} does not match {expected_xlen}",
                    directive.xlen
                )));
            }
            if directives.insert(input_hart_id, directive).is_some() {
                return Err(invalid_progress_bound(format!(
                    "hart {input_hart_id} has more than one directive"
                )));
            }
        }
    }
    if !saw_any {
        return Ok(XiangShanExecutionProgressBound::legacy());
    }
    if per_hart.len() != 2 {
        return Err(invalid_progress_bound(format!(
            "fresh XiangShan progress contract requires exactly two harts, found {}",
            per_hart.len()
        )));
    }
    let mut input_harts = per_hart
        .iter()
        .map(|(hart_id, _)| *hart_id)
        .collect::<Vec<_>>();
    input_harts.sort_unstable();
    if input_harts != [0, 1] {
        return Err(invalid_progress_bound(format!(
            "fresh XiangShan progress contract requires hart ids [0, 1], found {input_harts:?}"
        )));
    }
    for &(hart_id, _) in per_hart {
        if !directives.contains_key(&hart_id) {
            return Err(invalid_progress_bound(format!(
                "hart {hart_id} is missing its progress directive"
            )));
        }
    }
    let first = directives.values().next().expect("saw a directive");
    for directive in directives.values().skip(1) {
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
    let resolved = XiangShanExecutionProgressBound {
        mode: XiangShanProgressBoundMode::Contract,
        final_wait_iterations: first.bound,
        hard_limit: first.hard_limit,
    };
    resolved.runtime_instruction_margin()?;
    Ok(resolved)
}

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH(riscv)
ENTRY(_start)

SECTIONS
{
  . = 0x80000000;

  .text.init : {
    KEEP(*(.text.init))
    *(.text)
    *(.text.*)
  }

  . = ALIGN(0x1000);
  .tohost : {
    KEEP(*(.tohost))
  }

  /* Keep the fuzz data pool at a fixed early-RAM address so the plugin's
   * program_mem_range stays in sync even as .text size grows for larger dual-hart
   * sync tests. */
  /* program_mem_range is a provider ABI, not a best-effort hint. Refuse an
   * oversized text/tohost image instead of silently sliding the data pool to
   * a different address. */
  ASSERT(. <= 0x80010000,
         "XiangShan text/tohost image overlaps fixed provider data at 0x80010000")
  . = 0x80010000;
  .data : {
    *(.data)
  }

  /* Generated cross-hart rendezvous words are mutable data, but keeping them
   * in their own output section prevents them from shifting the provider ABI
   * objects above (especially fuzz_mem_pool). */
  .data.riscv_fuzz_sync : ALIGN(64) {
    KEEP(*(.data.riscv_fuzz_sync))
  }

  .data.extra : {
    *(.data.*)
  }

  .bss (NOLOAD) : ALIGN(16) {
    *(.bss)
    *(.bss.*)
    *(COMMON)
  }

  PROVIDE(_end = .);
  PROVIDE(__stack = stack_top);
}"#
}

/// Build the assembly file for a XiangShan run.
///
/// `per_hart` is an explicit per-hart slice of asm lines: each tuple is
/// `(hart_id, lines_for_that_hart)`. The list determines the hart layout —
/// if it contains a single entry the single-hart template is emitted,
/// otherwise the dual-hart dispatch template is emitted. Fresh dual-hart
/// inputs carry a strict execution-progress comment directive; legacy inputs
/// without one retain the old bounded final-wait fallback.
pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    if isa_base != ISABase::Rv64 {
        return Err(ConfigError::UnsupportedIsaBase {
            core_id: "XiangShan".to_string(),
            isa_base: format!("{isa_base:?}"),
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
    let execution_progress = xiangshan_execution_progress_bound(per_hart, isa_base)?;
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

_start:
{trap_install}
    csrr    t0, mstatus
    li      t1, 0x00003000       # enable FPU (FS = Dirty)
    or      t0, t0, t1
    csrw    mstatus, t0
    csrw    fcsr, x0

    j       testcase_code

testcase_code:
{perf_start_h0}
{instructions_string}
{perf_end_h0}
testcase_code_end:
    nop

exit:
    li      t0, 1
    la      t1, skiptrap_store_buf
    sd      t0, 0(t1)

    # DiffTest STATE_GOODTRAP
    li      t0, 0
    .insn   i 0x6b, 0, x0, t0, 0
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
    beq     t1, t3, fetch_inst
    li      t3, 12
    beq     t1, t3, fetch_inst

fetch_inst:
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
    .align  3
skiptrap_store_buf:
    .dword  0

    .align  6
fuzz_mem_pool:
    .space 4096
fuzz_mem_pool_end:
{perf_data}
"#,
            trap_install = trap_install,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            instructions_string = indent_testcase_code(&instructions_string),
            perf_data = perf_data,
        ));
    }

    // In XiangShan dual-hart mode we prefer WFI for parked harts.
    // Tight spin loops can consume the global instruction budget (`--max-instr`) before the
    // exiting hart reaches GOODTRAP, which breaks strict+perf collection.
    let park_insn = "wfi";

    // XiangShan 2-hart runs must not let whichever hart reaches `exit` first terminate the
    // whole simulation. Doing so can cut off the other hart while it is still retiring the
    // final testcase instruction or trap-return sequence, which leaves the strict trace missing
    // reg/mem/exception/timing data for the tail instruction.
    //
    // Keep the rendezvous explicit: hart0 waits for hart1's done flag, hart1 parks after
    // publishing completion, and a bounded timeout escalates to BADTRAP instead of silently
    // spinning until the emulator-level instruction/cycle caps fire.
    let barrier_data = "    .section .data\n    .align  3\nbarrier_init:\n    .dword 0\nbarrier_ready_count:\n    .dword 0\nbarrier_release:\n    .dword 0\nbarrier_release_ack:\n    .dword 0\nskiptrap_store_buf:\n    .dword 0\nskiptrap_hart0_done:\n    .dword 0\nskiptrap_hart1_done:\n    .dword 0\n\n    .align  6\nfuzz_mem_pool:\n    .space 4096\nfuzz_mem_pool_end:\n"
        .to_string();

    Ok(format!(
        r#"    .section .text
    .globl  _start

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
       la      t0, barrier_init
       sd      x0, 0(t0)
       fence   rw, rw
       la      t0, barrier_ready_count
       sd      x0, 0(t0)
       la      t0, barrier_release
       sd      x0, 0(t0)
       la      t0, barrier_release_ack
       sd      x0, 0(t0)
       fence   rw, rw
       la      t0, skiptrap_hart0_done
       sd      x0, 0(t0)
       fence   rw, rw
       la      t0, skiptrap_hart1_done
       sd      x0, 0(t0)
       fence   rw, rw
       li      t1, 1
       la      t0, barrier_init
       sd      t1, 0(t0)
       fence   rw, rw

       li      t6, 4096
   wait_hart1_ready:
       la      t0, barrier_ready_count
       ld      t2, 0(t0)
       bnez    t2, hart1_is_ready
       addi    t6, t6, -1
       bnez    t6, wait_hart1_ready
       j       timeout_fail
   hart1_is_ready:
       fence   rw, rw
       la      t0, barrier_release
       sd      t1, 0(t0)
       fence   rw, rw

       li      t6, 4096
   wait_hart1_release_ack:
       la      t0, barrier_release_ack
       ld      t2, 0(t0)
       bnez    t2, release_testcase_code
       addi    t6, t6, -1
       bnez    t6, wait_hart1_release_ack
       j       timeout_fail

   release_testcase_code:
       fence   rw, rw
       /* Equal unmeasured post-release padding before either ROI begin marker. */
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
    nop
       li      t0, 1
       la      t1, skiptrap_hart0_done
       sd      t0, 0(t1)
       fence   rw, rw

       # RISCV_FUZZ_XIANGSHAN_FINAL_WAIT mode={final_wait_mode} bound={final_wait_iterations} hard_limit={final_wait_hard_limit}
       li      t6, {final_wait_iterations}
 wait_hart1_done:
       fence   rw, rw
       la      t1, skiptrap_hart1_done
       ld      t2, 0(t1)
       bnez    t2, exit
       addi    t6, t6, -1
       bnez    t6, wait_hart1_done
       j       timeout_fail

   hart1:
       li      t6, 4096
 wait_init:
       la      t0, barrier_init
       fence   rw, rw
       ld      t2, 0(t0)
       fence   rw, rw
       bnez    t2, hart1_ready
       addi    t6, t6, -1
       bnez    t6, wait_init
       j       timeout_fail
 hart1_ready:
       li      t1, 1
       la      t0, barrier_ready_count
       amoadd.d x0, t1, (t0)
       fence   rw, rw
       li      t6, 4096
 wait_release:
       la      t0, barrier_release
       ld      t2, 0(t0)
       bnez    t2, acknowledge_release
       addi    t6, t6, -1
       bnez    t6, wait_release
       j       timeout_fail
 acknowledge_release:
       fence   rw, rw
       la      t0, barrier_release_ack
       amoadd.d x0, t1, (t0)
       fence   rw, rw
       .rept 32
       nop
       .endr
   hart1_testcase_code:
   {perf_start_h1}
   {hart1_insts_string}
   {perf_end_h1}
   hart1_testcase_code_end:
    nop
       li      t0, 1
       la      t1, skiptrap_hart1_done
       sd      t0, 0(t1)
       fence   rw, rw
       j       park

  exit:
     li      t0, 1
     la      t1, skiptrap_store_buf
     sd      t0, 0(t1)

     # Good trap
     li      t0, 0
     .insn   i 0x6b, 0, x0, t0, 0
 1:
     j       1b

 timeout_fail:
     # DiffTest STATE_BADTRAP
     li      t0, 1
     .insn   i 0x6b, 0, x0, t0, 0
 2:
     j       2b

  park:
  1:
      {park_insn}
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
    beq     t1, t3, fetch_inst
    li      t3, 12
    beq     t1, t3, fetch_inst

fetch_inst:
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

 {barrier_data}
 {perf_data}
"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
        barrier_data = barrier_data,
        park_insn = park_insn,
        perf_data = perf_data,
        final_wait_mode = execution_progress.mode.label(),
        final_wait_iterations = execution_progress.final_wait_iterations,
        final_wait_hard_limit = execution_progress.hard_limit,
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

