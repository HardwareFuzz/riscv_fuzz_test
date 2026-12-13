use riscv_fuzz_plugin_api::{ConfigError, ISABase};

// FESVR loads and polls memory through Rocket's debug transport.  The first
// post-load poll can transparently halt the hart and execute Debug ROM shortly
// after `_start`.  Keep that simulator-only activity before the ROI marker.
// The same fixed settling window is used by every participating hart.
const FESVR_DEBUG_SETTLE_NOPS: usize = 4096;

// The prebuilt Rocket wrappers do not impose a finite emulator cycle limit.
// A 20-million-iteration template watchdog therefore turns a missing hart or
// failed rendezvous into a multi-minute run and can hide the actual diff.
// Keep the watchdog above the generated poll budgets, but short enough to
// reach the explicit tohost failure path promptly.
const DUAL_HART_SYNC_TIMEOUT_ITERS: u32 = 100_000;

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

  /* Preserve the linked address of exact multi-hart shared state for PMA checks. */
  .data.riscv_fuzz_sync 0x80008000 : {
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

  /*
   * Keep per-hart randomized bodies at provider-independent PCs.  These input
   * section names intentionally do not start with `.text`, so the wrapper's
   * `*(.text.*)` wildcard above cannot consume them before their fixed VMA.
   */
  ASSERT(. <= 0x80010000, "low Rocket image overlaps fixed hart testcase code")
  PROVIDE(_end = .);
  PROVIDE(__stack = stack_top);

  .riscv_fuzz_hart0 0x80010000 : {
    KEEP(*(.riscv_fuzz_hart0))
  }
  ASSERT(SIZEOF(.riscv_fuzz_hart0) <= 0x10000, "hart0 testcase exceeds its fixed code slot")

  .riscv_fuzz_hart1 0x80020000 : {
    KEEP(*(.riscv_fuzz_hart1))
  }
  ASSERT(SIZEOF(.riscv_fuzz_hart1) <= 0xD0000, "hart1 testcase exceeds the wrapper jump range")
}"#
}

pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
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
    let barrier_is_amo_counter = harts == 2 && isa_base == ISABase::Rv64;
    let merged_lines = {
        let mut merged = hart0_insts.clone();
        merged.extend(hart1_insts.clone());
        merged
    };
    let needs_float_runtime = instructions_require_float_runtime(&merged_lines);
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

    let (store_instr, tohost_line) = match isa_base {
        ISABase::Rv32 => ("sw", ".word   0"),
        ISABase::Rv64 => ("sd", ".dword  0"),
    };
    let (load_instr, word_directive) = match isa_base {
        ISABase::Rv32 => ("lw", ".word"),
        ISABase::Rv64 => ("ld", ".dword"),
    };

    let trap_install = "    la      t0, trap_handler\n    csrw    mtvec, t0\n";
    let float_runtime_init = if needs_float_runtime {
        "    csrr    t0, mstatus\n    li      t1, 0x00003000       # enable FPU (FS = Dirty)\n    or      t0, t0, t1\n    csrw    mstatus, t0\n    csrw    fcsr, x0\n"
    } else {
        ""
    };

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
{float_runtime_init}

    j       testcase_code

 testcase_code:
    /* Keep FESVR's initial Debug ROM excursion before the ROI marker. */
    .rept {fesvr_debug_settle_nops}
    nop
    .endr
 {perf_start_h0}
 {instructions_string}
 {perf_end_h0}

exit:
    li      t0, 1                # report success
    la      t1, tohost
    {store_instr}      t0, 0(t1)
1:
    j       1b

    .align  2
trap_handler:
    csrr    t0, mepc             # faulting PC
    csrr    t1, mcause           # trap cause
    csrr    t4, mtval

    slli    t5, t1, 1            # strip interrupt bit
    srli    t1, t5, 1

    li      t2, 2                # default length assumes compressed
    li      t3, 2                # illegal instruction -> mtval holds encoding
    beq     t1, t3, use_mtval
    li      t3, 1                # instruction access fault
    beq     t1, t3, update_mepc
    li      t3, 12               # instruction page fault
    beq     t1, t3, update_mepc

    lhu     t4, 0(t0)
    j       decode_length

use_mtval:
    bnez    t4, decode_length
    lhu     t4, 0(t0)
    j       decode_length

decode_length:
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, compressed_len
    li      t2, 4                # standard 32-bit instruction
    j       update_mepc

compressed_len:
    li      t2, 2                # compressed instruction

update_mepc:
    add     t0, t0, t2           # skip offending instruction
    csrw    mepc, t0
    csrw    mcause, x0
    csrw    mtval, x0
    mret

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}"#,
            trap_install = trap_install,
            float_runtime_init = float_runtime_init,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            instructions_string = indent_testcase_code(&instructions_string),
            store_instr = store_instr,
            tohost_line = tohost_line,
            fesvr_debug_settle_nops = FESVR_DEBUG_SETTLE_NOPS,
        ));
    }

    let park_insn = "j park";

    // Rocket's prebuilt multicore emulators can trip TileLink monitor assertions when
    // using AMO-based cross-hart barriers (AmoCounter). The current diff and sync
    // pipelines still require a reliable completion rendezvous, so keep the dual-hart
    // templates on the explicit wait-or-timeout path.
    let (barrier_data, hart0_done, hart1_done, barrier_wait) = if barrier_is_amo_counter {
        let amo = match isa_base {
            ISABase::Rv32 => "amoadd.w",
            ISABase::Rv64 => "amoadd.d",
        };
        (
            format!(
                r#"    .section .data
    .align  3
start_flag:
    {word_directive} 0
ready1:
    {word_directive} 0
release_ack:
    {word_directive} 0
done_count:
    {word_directive} 0
"#,
                word_directive = word_directive
            ),
            format!(
                "    li      t1, 1\n    la      t0, done_count\n    {amo}    x0, t1, (t0)\n    fence   rw, rw\n",
                amo = amo
            ),
            format!(
                "    li      t1, 1\n    la      t0, done_count\n    {amo}    x0, t1, (t0)\n    fence   rw, rw\n",
                amo = amo
            ),
            format!(
                "    li      t6, {sync_timeout}\nwait_done:\n    la      t0, done_count\n    {load_instr}      t2, 0(t0)\n    li      t3, 2\n    bge     t2, t3, done_ok\n    addi    t6, t6, -1\n    bnez    t6, wait_done\n    j       timeout_fail\ndone_ok:\n",
                load_instr = load_instr,
                sync_timeout = DUAL_HART_SYNC_TIMEOUT_ITERS
            ),
        )
    } else {
        (
            format!(
                r#"    .section .data
    .align  3
start_flag:
    {word_directive} 0
ready1:
    {word_directive} 0
release_ack:
    {word_directive} 0
done1:
    {word_directive} 0
"#,
                word_directive = word_directive
            ),
            String::new(),
            "    li      t1, 1\n    la      t0, done1\n    sw      t1, 0(t0)\n    fence   rw, rw\n"
                .to_string(),
            format!(
                "    li      t6, {sync_timeout}\nwait_done1:\n    la      t0, done1\n    lw      t2, 0(t0)\n    bnez    t2, done_ok\n    addi    t6, t6, -1\n    bnez    t6, wait_done1\n    j       timeout_fail\ndone_ok:\n",
                sync_timeout = DUAL_HART_SYNC_TIMEOUT_ITERS
            ),
        )
    };

    Ok(format!(
        r#"    .section .text
    .globl  _start

_start:
{trap_install}
{float_runtime_init}

    csrr    a0, mhartid
    bnez    a0, hart1

hart0:
    # These sync words are ELF-initialized to zero before either hart runs.
    # Avoid clearing them here: hart1 can already be in our text by the time
    # hart0 gets past wakeup, and a late reset would clobber its ready signal.
    #
    # Rocket secondary harts can remain in BootROM WFI until MSIP is asserted.
    # Wake hart1, wait until it reaches the ready point, then publish start_flag.
    li      t2, 0x02000000
    sw      x0, 0(t2)
    li      t2, 0x02000004
    sw      x0, 0(t2)
    li      t3, 1
    sw      t3, 0(t2)
    fence   iorw, iorw

    li      t6, {sync_timeout}
wait_ready1:
    la      t0, ready1
    fence   rw, rw
    {load_instr}      t2, 0(t0)
    fence   rw, rw
    bnez    t2, ready1_ok
    addi    t6, t6, -1
    bnez    t6, wait_ready1
    j       timeout_fail
ready1_ok:
    li      t1, 1
    la      t0, start_flag
    {store_instr}      t1, 0(t0)
    fence   rw, rw

    li      t6, {sync_timeout}
wait_release_ack:
    la      t0, release_ack
    fence   rw, rw
    {load_instr}      t2, 0(t0)
    fence   rw, rw
    bnez    t2, release_testcase_code
    addi    t6, t6, -1
    bnez    t6, wait_release_ack
    j       timeout_fail
release_testcase_code:
    /* Identical FESVR debug-settling padding follows release acknowledgement. */
    .rept {fesvr_debug_settle_nops}
    nop
    .endr

    j       hart0_testcase_code
.Lriscv_hart0_testcase_code_return:

{hart0_done}
{barrier_wait}

exit:
    li      t0, 1
    la      t1, tohost
    {store_instr}      t0, 0(t1)
1:
    j       1b

timeout_fail:
    # HTIF/FESVR uses odd payload as pass/fail and even payload as syscall pointer.
    # Use an odd non-1 value to report timeout as failure without entering syscall path.
    li      t0, 3
    la      t1, tohost
    {store_instr}      t0, 0(t1)
2:
    j       2b

 hart1:
     li      t1, 1
     la      t0, ready1
     {store_instr}      t1, 0(t0)
     fence   rw, rw
     li      t6, {sync_timeout}
 wait_start:
     la      t0, start_flag
     fence   rw, rw
     {load_instr}      t2, 0(t0)
     fence   rw, rw
     bnez    t2, hart1_go
     addi    t6, t6, -1
     bnez    t6, wait_start
     j       park
 hart1_go:
     la      t0, ready1
     {store_instr}      x0, 0(t0)
     fence   rw, rw
     li      t1, 1
     la      t0, release_ack
     {store_instr}      t1, 0(t0)
     fence   rw, rw
 acknowledge_release:
     .rept {fesvr_debug_settle_nops}
     nop
     .endr
     j       hart1_testcase_code
 .Lriscv_hart1_testcase_code_return:

 {hart1_done}
     j       park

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
    bnez    t4, decode_length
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
    csrw    mcause, x0
    csrw    mtval, x0
    mret

{barrier_data}
{perf_data}

    .section .tohost,"aw",@progbits
    .align  6
    .globl  tohost
    .globl  fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}

    .section .riscv_fuzz_hart0,"ax",@progbits
    .balign 4
.globl hart0_testcase_code
hart0_testcase_code:
testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
hart0_testcase_code_end:
    j       .Lriscv_hart0_testcase_code_return

    .section .riscv_fuzz_hart1,"ax",@progbits
    .balign 4
hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
hart1_testcase_code_end:
    j       .Lriscv_hart1_testcase_code_return"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
        perf_data = perf_data,
        float_runtime_init = float_runtime_init,
        store_instr = store_instr,
        load_instr = load_instr,
        hart0_done = hart0_done,
        hart1_done = hart1_done,
        barrier_wait = barrier_wait,
        barrier_data = barrier_data,
        park_insn = park_insn,
        sync_timeout = DUAL_HART_SYNC_TIMEOUT_ITERS,
        tohost_line = tohost_line,
        fesvr_debug_settle_nops = FESVR_DEBUG_SETTLE_NOPS,
    ))
}

fn instructions_require_float_runtime(instructions: &[String]) -> bool {
    instructions.iter().any(|line| {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.ends_with(':') {
            return false;
        }

        let normalized = trimmed
            .split('#')
            .next()
            .unwrap_or(trimmed)
            .replace([',', '(', ')'], " ");

        normalized.split_whitespace().any(|token| match token {
            "fflags" | "frm" | "fcsr" => true,
            _ => token
                .strip_prefix('f')
                .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit())),
        })
    })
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
