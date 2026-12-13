use riscv_fuzz_plugin_api::{ConfigError, ISABase};

pub fn linker_script() -> &'static str {
    // Ibex Simple System 内存布局（与 examples/sw/simple_system 对齐的最小化脚本）
    // - 复位 PC：0x0010_0080
    // - 异常向量基址：0x0010_0000（.vectors）
    // - tohost：0x0002_0008（写 1 结束仿真）
    r#"/* Copyright lowRISC contributors.
   Licensed under the Apache License, Version 2.0, see LICENSE for details.
   SPDX-License-Identifier: Apache-2.0 */

OUTPUT_ARCH(riscv)

MEMORY
{
/* Change this if you'd like different sizes. Arty A7-100(35) has a maximum of 607.5KB(225KB)
   BRAM space. Configuration below is for maximum BRAM capacity with Arty A7-35 while letting
   CoreMark run (.vmem of 152.8KB).
*/
    ram         : ORIGIN = 0x00100000, LENGTH = 0x30000 /* 192 kB */
    stack       : ORIGIN = 0x00130000, LENGTH = 0x8000  /* 32 kB */
}

/* Stack information variables */
_min_stack      = 0x2000;   /* 8K - minimum stack space to reserve */
_stack_len     = LENGTH(stack);
_stack_start   = ORIGIN(stack) + LENGTH(stack);

_entry_point = _vectors_start + 0x80;
ENTRY(_entry_point)

/* The tohost address is used by Spike for a magic "stop me now" message. This
   is set to equal SIM_CTRL_CTRL (see simple_system_regs.h), which has that
   effect in simple_system simulations. Note that it must be 8-byte aligned.

   We don't read data back from Spike, so fromhost is set to some dummy value:
   we place it just above the top of the stack.
 */
tohost   = 0x20008;
fromhost = _stack_start + 0x10;

SECTIONS
{
    .vectors :
    {
        . = ALIGN(4);
		_vectors_start = .;
        KEEP(*(.vectors))
		_vectors_end = .;
    } > ram

    .text : {
        . = ALIGN(4);
        *(.text)
        *(.text.*)
    }  > ram

    .rodata : {
        . = ALIGN(4);
        /* Small RO data before large RO data */
        *(.srodata)
        *(.srodata.*)
        *(.rodata);
        *(.rodata.*)
    } > ram

    .data.riscv_fuzz_sync : ALIGN(4) {
        KEEP(*(.data.riscv_fuzz_sync))
    } > ram

    .data : {
        . = ALIGN(4);
        /* Small data before large data */
        *(.sdata)
        *(.sdata.*)
        *(.data);
        *(.data.*)
    } > ram

    .bss :
    {
        . = ALIGN(4);
        _bss_start = .;
        /* Small BSS before large BSS */
        *(.sbss)
        *(.sbss.*)
        *(.bss)
        *(.bss.*)
        *(COMMON)
        _bss_end = .;
    } > ram

    /* ensure there is enough room for stack */
    .stack (NOLOAD): {
        . = ALIGN(4);
        . = . + _min_stack ;
        . = ALIGN(4);
        stack = . ;
        _stack = . ;
    } > stack
}
"#
}

pub fn build_asm(per_hart: &[(u32, &[String])], isa_base: ISABase) -> Result<String, ConfigError> {
    if isa_base != ISABase::Rv32 {
        return Err(ConfigError::UnsupportedIsaBase {
            core_id: "Ibex".to_string(),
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
            r#"    .section .vectors,"ax",@progbits
    .align  4
    /* Simple System resets mtvec to the start of .vectors (0x0010_0000).
     * Place a trampoline here that jumps to the real trap handler in .text.
     * Pad to 0x80 bytes so .text starts at 0x0010_0080 as expected.
     */
    j       trap_handler
    .balign 128, 0

    .section .text
    .globl  _start

/* Minimal skip-on-trap test for RV32IMC (Ibex).
 * - Installs an mtvec trap handler that advances mepc by 2 or 4 bytes
 *   depending on the trapped instruction length (compressed or not).
 * - Executes a compressed breakpoint and a 32-bit illegal instruction
 *   to exercise both paths, then reports pass via tohost (0x20008) and spins.
 */
_start:
    /* mtvec already points to .vectors (0x0010_0000) in Simple System. */
{trap_install}
    j       testcase_code

 testcase_code:
 {perf_start_h0}
 {instructions_string}
 {perf_end_h0}

exit:
    /* Report success (1) via HTIF tohost then spin */
    li      t0, 1
    la      t1, tohost
    sw      t0, 0(t1)
1:
    j       1b

    .align  2
trap_handler:
    csrr    t0, mepc             /* faulting PC */
    csrr    t1, mcause           /* trap cause */
    csrr    t4, mtval

    /* If it's an interrupt (mcause[31]=1), guard against returning into the
     * second half of a 32-bit instruction (would cause endless re-trap).
     * If so, advance mepc by 2 to realign to the next instruction boundary.
     */
    bltz    t1, intr_path

    /* strip interrupt bit */
    slli    t5, t1, 1
    srli    t1, t5, 1

    /* default length assumes compressed (2 bytes) */
    li      t2, 2

    /* For these causes, mtval may hold the instruction encoding */
    li      t3, 2                /* illegal instruction */
    beq     t1, t3, use_mtval
    li      t3, 1                /* instruction access fault */
    beq     t1, t3, update_mepc
    li      t3, 12               /* instruction page fault */
    beq     t1, t3, update_mepc

    /* Otherwise, peek halfword at mepc to determine length */
    lhu     t4, 0(t0)
    j       decode_length

use_mtval:
    /* t4 already holds mtval */
    j       decode_length

decode_length:
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, compressed_len
    li      t2, 4                /* standard 32-bit instruction */
    j       update_mepc

compressed_len:
    li      t2, 2                /* compressed instruction */

update_mepc:
    add     t0, t0, t2           /* skip offending instruction */
    csrw    mepc, t0
    csrw    mcause, x0
    csrw    mtval, x0
    mret

/* Interrupt path: normally do not skip. But if mepc points at the second
 * halfword of a 32-bit instruction, bump by 2 to avoid livelock.
 */
intr_path:
    lhu     t4, 0(t0)            /* halfword at mepc */
    andi    t4, t4, 3
    li      t3, 3
    beq     t4, t3, intr_return  /* already at start of 32b insn */
    addi    t5, t0, -2
    lhu     t4, 0(t5)            /* check previous halfword */
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, intr_return  /* not in middle of a 32b insn */
    addi    t0, t0, 2            /* was middle of 32b insn -> step to end */
    csrw    mepc, t0
intr_return:
    csrw    mcause, x0
    csrw    mtval, x0
    mret
    /* No explicit tohost/fromhost symbols here; provided by linker script. */

    .section .data
    .align 4
amo_loc:
    .word 0x12345678

    .section .bss
    .align 4
mem_buf:
    .space 16
{perf_data}
"#,
            trap_install = trap_install,
            perf_start_h0 = perf_start_h0,
            perf_end_h0 = perf_end_h0,
            instructions_string = indent_testcase_code(&instructions_string),
            perf_data = perf_data,
        ));
    }

    Ok(format!(
        r#"    .section .vectors,"ax",@progbits
    .align  4
    /* Simple System resets mtvec to the start of .vectors (0x0010_0000).
     * Place a trampoline here that jumps to the real trap handler in .text.
     * Pad to 0x80 bytes so .text starts at 0x0010_0080 as expected.
     */
    j       trap_handler
    .balign 128, 0

    .section .text
    .globl  _start

/* Ibex dual-hart template:
 * - ready -> release -> release_ack handshake is entirely outside the ROI
 * - polling uses an ALU-only backoff so hart0 cannot starve hart1's startup memory request
 * - both harts execute an equal fixed padding window after acknowledgement
 * - hart0 runs fuzz payload then parks via WFI (avoid starving hart1)
 * - hart1 waits for hart0 done flag then writes tohost (exit)
 * - trap handler skips faulting instruction (2/4 bytes)
 */
_start:
{trap_install}
    csrr    a0, mhartid
    beqz    a0, hart0
    j       hart1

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
    .rept 16
    nop
    .endr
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
    .rept 16
    nop
    .endr
    addi    t6, t6, -1
    bnez    t6, wait_hart1_release_ack
    j       timeout_fail

release_testcase_code:
    .rept 32
    nop
    .endr

hart0_testcase_code:
testcase_code:
{perf_start_h0}
{hart0_insts_string}
{perf_end_h0}
hart0_testcase_code_end:

    li      t1, 1
    la      t0, done0
    sw      t1, 0(t0)
    fence   rw, rw

park0:
    wfi
    j       park0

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
    .rept 16
    nop
    .endr
    addi    t6, t6, -1
    bnez    t6, wait_release
    j       park1

acknowledge_release:
    la      t0, release_ack
    sw      t1, 0(t0)
    fence   rw, rw

    .rept 32
    nop
    .endr

hart1_testcase_code:
{perf_start_h1}
{hart1_insts_string}
{perf_end_h1}
hart1_testcase_code_end:
    j       wait_done0

wait_done0:
    li      t6, 200000
wait_done0_loop:
    la      t0, done0
    lw      t2, 0(t0)
    bnez    t2, exit
    addi    t6, t6, -1
    bnez    t6, wait_done0_loop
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

park1:
    j       park1

    .align  2
trap_handler:
    csrr    t0, mepc             /* faulting PC */
    csrr    t1, mcause           /* trap cause */
    csrr    t4, mtval

    /* If it's an interrupt (mcause[31]=1), guard against returning into the
     * second half of a 32-bit instruction (would cause endless re-trap).
     * If so, advance mepc by 2 to realign to the next instruction boundary.
     */
    bltz    t1, intr_path

    /* strip interrupt bit */
    slli    t5, t1, 1
    srli    t1, t5, 1

    /* default length assumes compressed (2 bytes) */
    li      t2, 2

    /* For these causes, mtval may hold the instruction encoding */
    li      t3, 2                /* illegal instruction */
    beq     t1, t3, use_mtval
    li      t3, 1                /* instruction access fault */
    beq     t1, t3, update_mepc
    li      t3, 12               /* instruction page fault */
    beq     t1, t3, update_mepc

    /* Otherwise, peek halfword at mepc to determine length */
    lhu     t4, 0(t0)
    j       decode_length

use_mtval:
    /* t4 already holds mtval */
    j       decode_length

decode_length:
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, compressed_len
    li      t2, 4                /* standard 32-bit instruction */
    j       update_mepc

compressed_len:
    li      t2, 2                /* compressed instruction */

update_mepc:
    add     t0, t0, t2           /* skip offending instruction */
    csrw    mepc, t0
    csrw    mcause, x0
    csrw    mtval, x0
    mret

/* Interrupt path: normally do not skip. But if mepc points at the second
 * halfword of a 32-bit instruction, bump by 2 to avoid livelock.
 */
intr_path:
    lhu     t4, 0(t0)            /* halfword at mepc */
    andi    t4, t4, 3
    li      t3, 3
    beq     t4, t3, intr_return  /* already at start of 32b insn */
    addi    t5, t0, -2
    lhu     t4, 0(t5)            /* check previous halfword */
    andi    t4, t4, 3
    li      t3, 3
    bne     t4, t3, intr_return  /* not in middle of a 32b insn */
    addi    t0, t0, 2            /* was middle of 32b insn -> step to end */
    csrw    mepc, t0
intr_return:
    csrw    mcause, x0
    csrw    mtval, x0
    mret

    .section .data
    .align 4
amo_loc:
    .word 0x12345678

ready0:
    .word 0
ready1:
    .word 0
release_flag:
    .word 0
release_ack:
    .word 0
done0:
    .word 0

    .section .bss
    .align 4
mem_buf:
    .space 16
{perf_data}
"#,
        trap_install = trap_install,
        hart0_insts_string = indent_testcase_code(&hart0_insts_string),
        hart1_insts_string = indent_testcase_code(&hart1_insts_string),
        perf_start_h0 = perf_start_h0,
        perf_end_h0 = perf_end_h0,
        perf_start_h1 = perf_start_h1,
        perf_end_h1 = perf_end_h1,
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

