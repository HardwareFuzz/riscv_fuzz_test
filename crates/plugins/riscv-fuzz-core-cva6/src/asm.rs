use riscv_fuzz_plugin_api::{ConfigError, ISABase};

pub fn linker_script() -> &'static str {
    r#"OUTPUT_ARCH("riscv")
ENTRY(_start)

SECTIONS {
  . = 0x80000000;
  .text : { *(.text*) }

  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }

  . = ALIGN(0x1000);
  .data.riscv_fuzz_sync 0x80008000 : ALIGN(4) {
    KEEP(*(.data.riscv_fuzz_sync))
  }
  .data : { *(.data*) }
  .bss  : { *(.bss*) *(COMMON) }

  /*
   * Give the two generated testcase bodies stable PCs across wrappers.  The
   * fixed sections come after low text/data so they do not move the existing
   * protocol objects; the gap also keeps them clear of the default data area.
   */
  ASSERT(. <= 0x80010000, "low CVA6 image overlaps fixed hart testcase code")
  .riscv_fuzz_hart0 0x80010000 : { KEEP(*(.riscv_fuzz_hart0)) }
  ASSERT(SIZEOF(.riscv_fuzz_hart0) <= 0x10000,
         "hart0 testcase exceeds its fixed code slot")
  .riscv_fuzz_hart1 0x80020000 : { KEEP(*(.riscv_fuzz_hart1)) }
  ASSERT(SIZEOF(.riscv_fuzz_hart1) <= 0xD0000,
         "hart1 testcase exceeds the wrapper jump range")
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
    let barrier_is_amo_counter = harts == 2;
    let barrier_is_mem_flag = false;
    let barrier_is_clint_msip = false;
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

    let (store_instr, tohost_line) = match isa_base {
        ISABase::Rv32 => ("sw", ".word   0"),
        ISABase::Rv64 => ("sd", ".dword  0"),
    };

    // The two-hart CVA6 wrapper shares RAM but its private WT D-caches have
    // no remote invalidation. Exact-shared tests and generated fragment
    // programs need a coherent view of those bytes. CVA6's CSR_DCACHE
    // (core/include/riscv_pkg.sv, 0x7c1)
    // controls the D-cache enable bit; disable it before either hart performs
    // any testcase memory access. This tests uncached shared RAM, not cache
    // coherence that this wrapper does not implement.
    let exact_shared = harts > 1
        && merged_lines
            .iter()
            .any(|line| {
                matches!(
                    line.trim(),
                    ".Lriscv_exact_shared_data:" | ".Lriscv_fragment_data:"
                )
            });
    let trap_install = if exact_shared {
        "    la       t0, trap_handler\n    csrw     mtvec, t0\n    fence    rw, rw\n    csrw     0x7c1, x0\n    fence    rw, rw\n"
    } else {
        "    la       t0, trap_handler\n    csrw     mtvec, t0\n"
    };

    let perf_start_h0 = "";
    let perf_end_h0 = "";
    let perf_start_h1 = "";
    let perf_end_h1 = "";
    let perf_data = "";

    // CVA6's execution wrapper needs Zicsr for trap setup/handling and, in
    // dual-hart mode, Zaamo for its private barrier. The testcase ISA can be
    // narrower (for example, the all-provider RV32 intersection is just I),
    // so scope these assembler options to wrapper code and restore the exact
    // `-march` state around each generated hart body. `.option arch` is local
    // to assembly and does not change the object's advertised architecture.
    if harts == 1 {
        return Ok(format!(
            ".option push\n    .option arch, +zicsr\n    .section .text\n    .globl   _start\n\n _start:\n{trap_install}\n    csrr     t0, mstatus\n    li       t1, 0x00003000         # enable FPU (FS = 0b11)\n    or       t0, t0, t1\n    csrw     mstatus, t0\n    csrw     fcsr, x0               # clear floating-point status\n\n    j        testcase_code\n\n    .option pop\n testcase_code:\n{perf_start_h0}\n{instructions_string}\n{perf_end_h0}\n\n    .option push\n    .option arch, +zicsr\n exit:\n    li       t0, 1                  # encoded exit code 0 for CVA6 testbench\n    la       t1, tohost\n    {store_instr}       t0, 0(t1)\n 1:\n    j        1b\n\n    .align   2\n trap_handler:\n    csrr     t0, mepc               # offending PC\n    csrr     t1, mcause             # trap cause\n    slli     t5, t1, 1              # clear interrupt bit -> synchronous cause only\n    srli     t1, t5, 1\n\n    li       t2, 2                  # default length (compressed)\n    li       t3, 2                  # illegal instruction -> mtval holds encoding\n    beq      t1, t3, use_mtval\n    li       t3, 1                  # instruction access fault\n    beq      t1, t3, update_mepc\n    li       t3, 12                 # instruction page fault\n    beq      t1, t3, update_mepc\n\n    lhu      t4, 0(t0)              # fetch lower half-word of instruction\n    j        decode_length\n\n use_mtval:\n    csrr     t4, mtval              # mtval contains the faulting instruction\n\n decode_length:\n    andi     t4, t4, 3\n    li       t3, 3\n    bne      t4, t3, compressed_len\n    li       t2, 4                  # standard 32-bit instruction\n    j        update_mepc\n\n compressed_len:\n    li       t2, 2                  # compressed instruction\n\n update_mepc:\n    add      t0, t0, t2             # skip offending instruction\n    csrw     mepc, t0\n    csrw     mcause, x0\n    csrw     mtval, x0\n    csrw     mip, x0\n    mret\n\n    .section .tohost,\"aw\",@progbits\n    .align   6\n    .globl   tohost\n    .globl   fromhost\n tohost:\n    {tohost_line}\n fromhost:\n    {tohost_line}\n {perf_data}\n    .option pop\n ",
            trap_install = trap_install,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            instructions_string = indent_testcase_code(&instructions_string),
            store_instr = store_instr,
            tohost_line = tohost_line,
            perf_data = perf_data,
        ));
    }

    let park_insn = "j park";

    if barrier_is_amo_counter {
        let amo_instr = match isa_base {
            ISABase::Rv32 => "amoadd.w",
            ISABase::Rv64 => "amoadd.d",
        };
        let poll_instr = match isa_base {
            ISABase::Rv32 => "amoadd.w.aq",
            ISABase::Rv64 => "amoadd.d.aq",
        };
        return Ok(format!(
            r#"    .option push
    .option arch, +zicsr
    .option arch, +zaamo
    .section .text
    .globl   _start

 _start:
{trap_install}
    csrr     t0, mstatus
    li       t1, 0x00003000         # enable FPU (FS = 0b11)
    or       t0, t0, t1
    csrw     mstatus, t0
    csrw     fcsr, x0

    csrr     a0, mhartid
    bnez     a0, hart1

hart0:
    li       t6, 200000
wait_hart1_ready:
    la       t0, ready_count
    {poll_instr}    t2, x0, (t0)
    bnez     t2, publish_release
    addi     t6, t6, -1
    bnez     t6, wait_hart1_ready
    j        timeout_fail

publish_release:
    li       t1, 1
    la       t0, release_flag
    {amo_instr}    x0, t1, (t0)
    fence    rw, rw

    li       t6, 200000
wait_hart1_release_ack:
    la       t0, release_ack
    {poll_instr}    t2, x0, (t0)
    bnez     t2, release_testcase_code
    addi     t6, t6, -1
    bnez     t6, wait_hart1_release_ack
    j        timeout_fail

release_testcase_code:
    .rept 32
    nop
    .endr
    .option pop
    j        hart0_testcase_code
    .section .riscv_fuzz_hart0,"ax",@progbits
hart0_testcase_code:
testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
hart0_testcase_code_end:
    j        .Lriscv_after_hart0_testcase
    .section .text
.Lriscv_after_hart0_testcase:

    .option push
    .option arch, +zicsr
    .option arch, +zaamo
    li       t1, 1
    la       t0, done_count
    {amo_instr}    x0, t1, (t0)
    fence    rw, rw

    li       t6, 200000
wait_done_count:
    la       t0, done_count
    {poll_instr}    t2, x0, (t0)
    li       t3, 2
    bge      t2, t3, exit
    addi     t6, t6, -1
    bnez     t6, wait_done_count
    j        timeout_fail

exit:
    li       t0, 1
    la       t1, tohost
    {store_instr}       t0, 0(t1)
1:
    j        1b

timeout_fail:
    li       t0, 3
    la       t1, tohost
    {store_instr}       t0, 0(t1)
2:
    j        2b

hart1:
    li       t1, 1
    la       t0, ready_count
    {amo_instr}    x0, t1, (t0)
    fence    rw, rw

    li       t6, 200000
wait_release:
    la       t0, release_flag
    {poll_instr}    t2, x0, (t0)
    bnez     t2, acknowledge_release
    addi     t6, t6, -1
    bnez     t6, wait_release
    j        park

acknowledge_release:
    li       t1, 1
    la       t0, release_ack
    {amo_instr}    x0, t1, (t0)
    fence    rw, rw

    .rept 32
    nop
    .endr

    .option pop
    j        hart1_testcase_code
    .section .riscv_fuzz_hart1,"ax",@progbits
hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
hart1_testcase_code_end:
    j        .Lriscv_after_hart1_testcase
    .section .text
.Lriscv_after_hart1_testcase:

    .option push
    .option arch, +zicsr
    .option arch, +zaamo
    li       t1, 1
    la       t0, done_count
    {amo_instr}    x0, t1, (t0)
    fence    rw, rw
    j        park

park:
    {park_insn}

    .align   2
trap_handler:
    csrr     t0, mepc
    csrr     t1, mcause
    slli     t5, t1, 1
    srli     t1, t5, 1

    li       t2, 2
    li       t3, 2
    beq      t1, t3, use_mtval
    li       t3, 1
    beq      t1, t3, update_mepc
    li       t3, 12
    beq      t1, t3, update_mepc
    lhu      t4, 0(t0)
    j        decode_length

use_mtval:
    csrr     t4, mtval

decode_length:
    andi     t4, t4, 3
    li       t3, 3
    bne      t4, t3, compressed_len
    li       t2, 4
    j        update_mepc

compressed_len:
    li       t2, 2

update_mepc:
    add      t0, t0, t2
    csrw     mepc, t0
    csrw     mcause, x0
    csrw     mtval, x0
    csrw     mip, x0
    mret

    .section .data
    .align   3
ready_count:
    {tohost_line}
release_flag:
    {tohost_line}
release_ack:
    {tohost_line}
done_count:
    {tohost_line}

    .section .tohost,"aw",@progbits
    .align   6
    .globl   tohost
    .globl   fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
{perf_data}
    .option pop"#,
            trap_install = trap_install,
            hart0_insts_string = indent_testcase_code(&hart0_insts_string),
            hart1_insts_string = indent_testcase_code(&hart1_insts_string),
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            perf_start_h1 = perf_start_h1,
            perf_end_h1 = perf_end_h1,
            amo_instr = amo_instr,
            poll_instr = poll_instr,
            store_instr = store_instr,
            tohost_line = tohost_line,
            park_insn = park_insn,
            perf_data = perf_data,
        ));
    }

    if barrier_is_mem_flag {
        return Ok(format!(
            r#"    .section .text
    .globl   _start

 _start:
{trap_install}
    csrr     t0, mstatus
    li       t1, 0x00003000         # enable FPU (FS = 0b11)
    or       t0, t0, t1
    csrw     mstatus, t0
    csrw     fcsr, x0

    csrr     a0, mhartid
    bnez     a0, hart1

hart0:
    la       t0, start_flag
    {store_instr}       x0, 0(t0)
    fence    rw, rw
    la       t0, done1
    {store_instr}       x0, 0(t0)
    fence    rw, rw

    li       t1, 1
    la       t0, start_flag
    {store_instr}       t1, 0(t0)
    fence    rw, rw

hart0_testcase_code:
testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
hart0_testcase_code_end:

    # Wait for hart1 done-flag in RAM.
    li       t6, 200000
wait_done1:
    la       t0, done1
    {load_instr}       t2, 0(t0)
    bnez     t2, exit
    addi     t6, t6, -1
    bnez     t6, wait_done1
    j        timeout_fail

exit:
    li       t0, 1
    la       t1, tohost
    {store_instr}       t0, 0(t1)
1:
    j        1b

timeout_fail:
    li       t0, 3
    la       t1, tohost
    {store_instr}       t0, 0(t1)
2:
    j        2b

hart1:
    li       t6, 200000
wait_start:
    la       t0, start_flag
    {load_instr}       t2, 0(t0)
    bnez     t2, hart1_testcase_code
    addi     t6, t6, -1
    bnez     t6, wait_start
    j        park

hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
hart1_testcase_code_end:

    li       t1, 1
    la       t0, done1
    {store_instr}       t1, 0(t0)
    fence    rw, rw
    j        park

park:
    {park_insn}

    .align   2
trap_handler:
    csrr     t0, mepc
    csrr     t1, mcause
    slli     t5, t1, 1
    srli     t1, t5, 1

    li       t2, 2
    li       t3, 2
    beq      t1, t3, use_mtval
    li       t3, 1
    beq      t1, t3, update_mepc
    li       t3, 12
    beq      t1, t3, update_mepc
    lhu      t4, 0(t0)
    j        decode_length

use_mtval:
    csrr     t4, mtval

decode_length:
    andi     t4, t4, 3
    li       t3, 3
    bne      t4, t3, compressed_len
    li       t2, 4
    j        update_mepc

compressed_len:
    li       t2, 2

update_mepc:
    add      t0, t0, t2
    csrw     mepc, t0
    csrw     mcause, x0
    csrw     mtval, x0
    csrw     mip, x0
    mret

    .section .data
    .align   3
start_flag:
    {tohost_line}
done1:
    {tohost_line}

    .section .tohost,"aw",@progbits
    .align   6
    .globl   tohost
    .globl   fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
{perf_data}"#,
            trap_install = trap_install,
            hart0_insts_string = indent_testcase_code(&hart0_insts_string),
            hart1_insts_string = indent_testcase_code(&hart1_insts_string),
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            perf_start_h1 = perf_start_h1,
            perf_end_h1 = perf_end_h1,
            store_instr = store_instr,
            load_instr = match isa_base {
                ISABase::Rv32 => "lw",
                ISABase::Rv64 => "ld",
            },
            tohost_line = tohost_line,
            park_insn = park_insn,
            perf_data = perf_data,
        ));
    }

    if !barrier_is_clint_msip {
        return Err(ConfigError::InvalidConfiguration {
            message: "CVA6 multicore template supports only AmoCounter/MemFlag/ClintMsip barriers"
                .to_string(),
        });
    }

    Ok(format!(
        r#"    .section .text
    .globl   _start

    .equ CLINT_BASE, 0x02000000
    .equ MSIP0, (CLINT_BASE + 0x0)
    .equ MSIP1, (CLINT_BASE + 0x4)

 _start:
{trap_install}
    csrr     t0, mstatus
    li       t1, 0x00003000         # enable FPU (FS = 0b11)
    or       t0, t0, t1
    csrw     mstatus, t0
    csrw     fcsr, x0

    csrr     a0, mhartid
    bnez     a0, hart1

hart0:
    # Reset MSIP state and publish ready (via MSIP1).
    li       t0, MSIP0
    sw       x0, 0(t0)
    li       t0, MSIP1
    sw       x0, 0(t0)
    fence    iorw, iorw
    li       t1, 1
    li       t0, MSIP1
    sw       t1, 0(t0)
    fence    iorw, iorw

hart0_testcase_code:
testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
hart0_testcase_code_end:

    # Wait for hart1 signal on MSIP0.
    li       t6, 200000
wait_msip0:
    li       t0, MSIP0
    lw       t2, 0(t0)
    bnez     t2, exit
    addi     t6, t6, -1
    bnez     t6, wait_msip0
    j        timeout_fail

exit:
    li       t0, 1
    la       t1, tohost
    {store_instr}       t0, 0(t1)
1:
    j        1b

timeout_fail:
    li       t0, 3
    la       t1, tohost
    {store_instr}       t0, 0(t1)
2:
    j        2b

hart1:
    # Wait until hart0 publishes ready (MSIP1).
    li       t6, 200000
wait_msip1:
    li       t0, MSIP1
    lw       t2, 0(t0)
    bnez     t2, hart1_testcase_code
    addi     t6, t6, -1
    bnez     t6, wait_msip1
    j        park

hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
hart1_testcase_code_end:
    j        signal

signal:
    li       t0, MSIP0
    li       t1, 1
    sw       t1, 0(t0)
    fence    iorw, iorw

park:
    {park_insn}

    .align   2
trap_handler:
    csrr     t0, mepc
    csrr     t1, mcause
    slli     t5, t1, 1
    srli     t1, t5, 1

    li       t2, 2
    li       t3, 2
    beq      t1, t3, use_mtval
    li       t3, 1
    beq      t1, t3, update_mepc
    li       t3, 12
    beq      t1, t3, update_mepc
    lhu      t4, 0(t0)
    j        decode_length

use_mtval:
    csrr     t4, mtval

decode_length:
    andi     t4, t4, 3
    li       t3, 3
    bne      t4, t3, compressed_len
    li       t2, 4
    j        update_mepc

compressed_len:
    li       t2, 2

update_mepc:
    add      t0, t0, t2
    csrw     mepc, t0
    csrw     mcause, x0
    csrw     mtval, x0
    csrw     mip, x0
    mret

    .section .tohost,"aw",@progbits
    .align   6
    .globl   tohost
    .globl   fromhost
tohost:
    {tohost_line}
fromhost:
    {tohost_line}
{perf_data}"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
        store_instr = store_instr,
        tohost_line = tohost_line,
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

