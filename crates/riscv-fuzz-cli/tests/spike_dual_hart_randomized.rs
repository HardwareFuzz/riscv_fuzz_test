//! Execute reproducible randomized RV32/RV64 two-hart instruction streams on Spike.
//!
//! Each run generates the RV32/RV64 base integer targets and one seeded target
//! from every Spike-advertised instruction extension for which the configured
//! generator can build a terminating, non-trapping sequence. Extension targets
//! are packed into separate programs that stay below the normal per-hart ASM
//! size limit. Both harts use the same logical shared-memory word for generated
//! scalar load/store targets. The Spike harness owns the two-hart start/done
//! protocol; the test checks that each hart retired every supplied source
//! instruction and returned through the normal `tohost = 1` path.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

use rand::{SeedableRng, rngs::StdRng};
use riscv_fuzz_plugin_api::{CoverageMode, FloatExtension, ISABase};
use riscv_fuzz_plugin_manager::PluginManager;
use riscv_fuzz_testcase_engine::{
    execution_artifacts::{ExecutionArtifactOptions, execute_testcase_with_artifacts},
    impls::mem_range,
    testcase::{GeneratedTestCase, HartConfig, HartProgram, MulticoreSyncConfig, TestCaseConfig},
};
use riscv_instruction::{
    GenerationOrder, GenerationPlan, RV32Extensions, RV64Extensions, RiscvInstruction,
    generate_sequences_with_rng_filtered,
};
use riscv_instruction_types::{
    InstructionSequence, IsaProfile, PseudoInstruction, RandomConfig, XLen,
};

const PLUGIN_DIRS_ENV: &str = "RISCV_FUZZ_PLUGIN_DIRS";
const PLUGIN_FILES_ENV: &str = "RISCV_FUZZ_PLUGIN_FILES";
const SPIKE_ENV: &str = "CX_RISCV_CORES_SPIKE";
const EXEC_TIMEOUT_ENV: &str = "RISCV_FUZZ_EXEC_TIMEOUT_SECS";
const SPIKE_INSTRUCTION_LIMIT_ENV: &str = "RISCV_FUZZ_SPIKE_INSTRUCTION_LIMIT";
static SPIKE_PLUGIN_BUNDLE: OnceLock<Result<(), String>> = OnceLock::new();
const TEST_MEMORY_SIZE: u64 = 4096;
const SHARED_WORD_ADDRESS: u64 = 2048;
const EXTENSION_BATCH_ESTIMATED_INSTRUCTION_LIMIT: usize = 340;
const MAX_EXTENSION_PROGRAM_ESTIMATED_INSTRUCTIONS: usize = 380;
const MAX_EXTENSION_TARGET_ATTEMPTS: usize = 8;

const RV32_I_TARGETS: &[&str] = &[
    "lui", "auipc", "addi", "slti", "sltiu", "xori", "ori", "andi", "slli", "srli", "srai", "add",
    "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and", "lb", "lh", "lw", "lbu", "lhu",
    "sb", "sh", "sw", "fence",
];
const RV32_M_TARGETS: &[&str] = &["div", "divu", "rem", "remu"];
const RV32_ZMMUL_TARGETS: &[&str] = &["mul", "mulh", "mulhsu", "mulhu"];
const RV64_I_TARGETS: &[&str] = &[
    "lui", "auipc", "addi", "slti", "sltiu", "xori", "ori", "andi", "slli", "srli", "srai", "add",
    "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and", "addiw", "slliw", "srliw",
    "sraiw", "addw", "subw", "sllw", "srlw", "sraw", "lb", "lh", "lw", "ld", "lbu", "lhu", "lwu",
    "sb", "sh", "sw", "sd", "fence",
];
const RV64_M_TARGETS: &[&str] = &[
    "div", "divu", "rem", "remu", "divw", "divuw", "remw", "remuw",
];
const RV64_ZMMUL_TARGETS: &[&str] = &["mul", "mulh", "mulhsu", "mulhu", "mulw"];
struct EnvGuard {
    name: &'static str,
    previous: Option<std::ffi::OsString>,
}

type GeneratedSequence = InstructionSequence<RiscvInstruction>;

struct ExtensionProgram {
    name: String,
    hart_sequences: [Vec<GeneratedSequence>; 2],
    estimated_machine_instructions: usize,
}

impl EnvGuard {
    fn set(name: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let previous = env::var_os(name);
        // The integration test owns this isolated child-process configuration.
        unsafe { env::set_var(name, value) };
        Self { name, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        match &self.previous {
            Some(value) => unsafe { env::set_var(self.name, value) },
            None => unsafe { env::remove_var(self.name) },
        }
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn setup_spike() -> Vec<EnvGuard> {
    let root = workspace_root();
    SPIKE_PLUGIN_BUNDLE
        .get_or_init(|| {
            let output = Command::new("bash")
                .arg(root.join("scripts/build_plugin_bundle.sh"))
                .arg("riscv-fuzz-core-spike")
                .current_dir(&root)
                .output()
                .map_err(|error| format!("failed to build Spike plugin bundle: {error}"))?;
            if output.status.success() {
                Ok(())
            } else {
                Err(format!(
                    "Spike plugin bundle build failed:\n{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                ))
            }
        })
        .as_ref()
        .unwrap_or_else(|error| panic!("{error}"));

    let isolated_plugins = root.join("target/spike-dual-hart-empty-plugins");
    fs::create_dir_all(&isolated_plugins).expect("create isolated plugin directory");
    let spike_plugin = root.join("riscv_fuzz_plugins/libriscv_fuzz_core_spike.so");
    assert!(
        spike_plugin.is_file(),
        "missing Spike plugin: {}",
        spike_plugin.display()
    );
    let spike = env::var_os(SPIKE_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/riscv/bin/spike"));
    assert!(
        spike.is_file(),
        "missing Spike executable: {}",
        spike.display()
    );

    vec![
        EnvGuard::set(
            PLUGIN_DIRS_ENV,
            env::join_paths([isolated_plugins]).expect("plugin search path"),
        ),
        EnvGuard::set(
            PLUGIN_FILES_ENV,
            env::join_paths([spike_plugin]).expect("Spike plugin path"),
        ),
        EnvGuard::set(SPIKE_ENV, spike.into_os_string()),
        EnvGuard::set(EXEC_TIMEOUT_ENV, "30"),
        EnvGuard::set(SPIKE_INSTRUCTION_LIMIT_ENV, "100000"),
    ]
}

fn random_config(isa_base: ISABase) -> RandomConfig {
    let xlen = match isa_base {
        ISABase::Rv32 => XLen::X32,
        ISABase::Rv64 => XLen::X64,
    };
    // Reuse the testcase engine's well-formed FP, vector, crypto, and scalar
    // operand domains, then bind memory accesses to one shared logical word.
    let mut config = TestCaseConfig::default().random_config;
    config.isa_profile = IsaProfile::new(xlen, Some(riscv_instruction_types::FLen::F128));
    config.memory_access_config.memory_base_address_range =
        (SHARED_WORD_ADDRESS, SHARED_WORD_ADDRESS + 63);
    config.memory_access_config.memory_offset_immediate_range = (0, 0);
    config
        .memory_access_config
        .memory_base_register_number_ranges =
        riscv_instruction_types::RegisterSegments::single(8, 15);
    config.memory_access_config.address_patterns =
        vec![riscv_instruction_types::MemoryAddressPattern::AlignedLowest];
    config.memory_access_config.cache_block_size_bytes = Some(64);
    config.floating_point_execution_config.fflags_initial_values = vec![0, 1, 31];
    config
        .floating_point_execution_config
        .source_scratch_memory_address_range = Some((0, 1023));
    config.csr_execution_config.floating_state_enabled = true;
    config.csr_execution_config.vector_state_enabled = true;
    config.vector_execution_config.state_enabled = true;
    config.vector_execution_config.vlen_bits = 128;
    config.vector_execution_config.elen_bits = 64;
    config.vector_execution_config.sew_bits = vec![8, 16, 32, 64];
    config.vector_execution_config.floating_sew_bits = vec![16, 32, 64];
    config
        .vector_execution_config
        .operand_scratch_memory_address_range = Some((1024, 2047));
    config
}

fn completion_safe_target(mnemonic: &str) -> bool {
    let mnemonic = mnemonic.to_ascii_lowercase();
    let control_or_trap = matches!(
        mnemonic.as_str(),
        "ecall"
            | "ebreak"
            | "c.ebreak"
            | "mret"
            | "sret"
            | "mnret"
            | "dret"
            | "wfi"
            | "wrs.nto"
            | "wrs.sto"
            | "beq"
            | "bne"
            | "blt"
            | "bge"
            | "bltu"
            | "bgeu"
            | "beqz"
            | "bnez"
            | "jal"
            | "jalr"
            | "j"
            | "jr"
            | "call"
            | "ret"
            | "c.j"
            | "c.jal"
            | "c.jr"
            | "c.jalr"
            | "c.beqz"
            | "c.bnez"
            | "c.sspopchk"
            | "cm.jt"
            | "cm.jalt"
    );
    !control_or_trap
        && !mnemonic.starts_with("csr")
        && !mnemonic.starts_with("lr.")
        && !mnemonic.starts_with("sc.")
        && !mnemonic.starts_with("c.ssp")
        // Shadow-stack operations need a separately initialized protected
        // stack mapping; this smoke test only installs ordinary RAM.
        && !mnemonic.starts_with("ss")
        && !mnemonic.starts_with("hlv")
        && !mnemonic.starts_with("hsv")
        && !mnemonic.starts_with("hfence")
        && !mnemonic.starts_with("wrs")
        // The current ELF trace decoder cannot associate typed Zalasr
        // load-acquire/store-release encodings with a disassembled PC.
        && !((mnemonic.starts_with('l') || mnemonic.starts_with('s'))
            && (mnemonic.contains(".aq") || mnemonic.contains(".rl")))
        && !(mnemonic.starts_with("amo")
            && (mnemonic.ends_with(".b") || mnemonic.ends_with(".h") || mnemonic.ends_with(".q")))
}

fn generate_base_hart_sequences(
    isa_base: ISABase,
    extensions: &riscv_fuzz_plugin_api::IsaExtensions,
    random_config: &RandomConfig,
    seed: u64,
) -> Vec<GeneratedSequence> {
    let mut rng = StdRng::seed_from_u64(seed);
    match isa_base {
        ISABase::Rv32 => {
            assert!(
                extensions.contains_rv32(RV32Extensions::I),
                "Spike profile lacks RV32I"
            );
            // The required list gives complete base integer coverage. Keep
            // only a small amount of extra random traffic here: every
            // advertised extension is exercised in its own size-bounded batch
            // below.
            let mut requests = vec![(RV32Extensions::I, 1)];
            let mut required = RV32_I_TARGETS
                .iter()
                .map(|mnemonic| (RV32Extensions::I, (*mnemonic).to_string()))
                .collect::<Vec<_>>();
            if extensions.contains_rv32(RV32Extensions::M) {
                requests.push((RV32Extensions::M, 1));
                required.extend(
                    RV32_M_TARGETS
                        .iter()
                        .map(|mnemonic| (RV32Extensions::M, (*mnemonic).to_string())),
                );
            }
            if extensions.contains_rv32(RV32Extensions::Zmmul) {
                requests.push((RV32Extensions::Zmmul, 1));
                required.extend(
                    RV32_ZMMUL_TARGETS
                        .iter()
                        .map(|mnemonic| (RV32Extensions::Zmmul, (*mnemonic).to_string())),
                );
            }
            let mut enabled = vec![RV32Extensions::I];
            if extensions.contains_rv32(RV32Extensions::M) {
                enabled.push(RV32Extensions::M);
            }
            if extensions.contains_rv32(RV32Extensions::Zmmul) {
                enabled.push(RV32Extensions::Zmmul);
            }
            let plan = GenerationPlan::new(requests)
                .with_order(GenerationOrder::Sequential)
                .with_enabled_extensions(enabled)
                .with_required_instructions(required);
            generate_sequences_with_rng_filtered(
                &mut rng,
                &plan,
                random_config,
                &completion_safe_target,
            )
            .unwrap_or_else(|error| panic!("RV32 base instruction generation failed: {error}"))
        }
        ISABase::Rv64 => {
            assert!(
                extensions.contains_rv64(RV64Extensions::I),
                "Spike profile lacks RV64I"
            );
            let mut requests = vec![(RV64Extensions::I, 1)];
            let mut required = RV64_I_TARGETS
                .iter()
                .map(|mnemonic| (RV64Extensions::I, (*mnemonic).to_string()))
                .collect::<Vec<_>>();
            if extensions.contains_rv64(RV64Extensions::M) {
                requests.push((RV64Extensions::M, 1));
                required.extend(
                    RV64_M_TARGETS
                        .iter()
                        .map(|mnemonic| (RV64Extensions::M, (*mnemonic).to_string())),
                );
            }
            if extensions.contains_rv64(RV64Extensions::Zmmul) {
                requests.push((RV64Extensions::Zmmul, 1));
                required.extend(
                    RV64_ZMMUL_TARGETS
                        .iter()
                        .map(|mnemonic| (RV64Extensions::Zmmul, (*mnemonic).to_string())),
                );
            }
            let mut enabled = vec![RV64Extensions::I];
            if extensions.contains_rv64(RV64Extensions::M) {
                enabled.push(RV64Extensions::M);
            }
            if extensions.contains_rv64(RV64Extensions::Zmmul) {
                enabled.push(RV64Extensions::Zmmul);
            }
            let plan = GenerationPlan::new(requests)
                .with_order(GenerationOrder::Sequential)
                .with_enabled_extensions(enabled)
                .with_required_instructions(required);
            generate_sequences_with_rng_filtered(
                &mut rng,
                &plan,
                random_config,
                &completion_safe_target,
            )
            .unwrap_or_else(|error| panic!("RV64 base instruction generation failed: {error}"))
        }
    }
}

fn generate_extension_programs(
    isa_base: ISABase,
    extensions: &riscv_fuzz_plugin_api::IsaExtensions,
    random_config: &RandomConfig,
    seeds: [u64; 2],
) -> (Vec<ExtensionProgram>, Vec<String>) {
    match isa_base {
        ISABase::Rv32 => generate_extension_programs_rv32(
            extensions.as_rv32().expect("RV32 profile extensions"),
            random_config,
            seeds,
        ),
        ISABase::Rv64 => {
            let supported = extensions
                .as_rv64()
                .expect("RV64 profile extensions")
                .to_vec();
            generate_extension_programs_rv64(&supported, random_config, seeds)
        }
    }
}

fn generate_extension_programs_rv32(
    supported: &[RV32Extensions],
    random_config: &RandomConfig,
    seeds: [u64; 2],
) -> (Vec<ExtensionProgram>, Vec<String>) {
    let mut rngs = seeds.map(StdRng::seed_from_u64);
    let mut programs = Vec::new();
    let mut rejected = Vec::new();
    for extension in supported.iter().copied().filter(|extension| {
        extension.instruction_count() > 0
            && !matches!(
                *extension,
                RV32Extensions::I | RV32Extensions::M | RV32Extensions::Zmmul
            )
    }) {
        let name = extension.to_string();
        let plan = GenerationPlan::new([(extension, 1)])
            .with_enabled_extensions(supported.iter().copied())
            .with_order(GenerationOrder::Sequential);
        let generated = [0, 1].map(|hart| {
            generate_bounded_extension_target(&mut rngs[hart], XLen::X32, |rng| {
                generate_sequences_with_rng_filtered(
                    rng,
                    &plan,
                    random_config,
                    &completion_safe_target,
                )
                .map_err(|error| error.to_string())
            })
        });
        match generated {
            [Ok(hart0), Ok(hart1)] => {
                let hart_sequences = [hart0, hart1];
                let estimated_machine_instructions = hart_sequences
                    .iter()
                    .map(|sequences| estimated_sequence_size(sequences, XLen::X32))
                    .max()
                    .unwrap_or(0);
                programs.push(ExtensionProgram {
                    name,
                    hart_sequences,
                    estimated_machine_instructions,
                });
            }
            [_hart0, _hart1] => rejected.push(name),
        }
    }
    (programs, rejected)
}

fn generate_extension_programs_rv64(
    supported: &[RV64Extensions],
    random_config: &RandomConfig,
    seeds: [u64; 2],
) -> (Vec<ExtensionProgram>, Vec<String>) {
    let mut rngs = seeds.map(StdRng::seed_from_u64);
    let mut programs = Vec::new();
    let mut rejected = Vec::new();
    for extension in supported.iter().copied().filter(|extension| {
        extension.instruction_count() > 0
            && !matches!(
                *extension,
                RV64Extensions::I | RV64Extensions::M | RV64Extensions::Zmmul
            )
    }) {
        let name = extension.to_string();
        let plan = GenerationPlan::new([(extension, 1)])
            .with_enabled_extensions(supported.iter().copied())
            .with_order(GenerationOrder::Sequential);
        let generated = [0, 1].map(|hart| {
            generate_bounded_extension_target(&mut rngs[hart], XLen::X64, |rng| {
                generate_sequences_with_rng_filtered(
                    rng,
                    &plan,
                    random_config,
                    &completion_safe_target,
                )
                .map_err(|error| error.to_string())
            })
        });
        match generated {
            [Ok(hart0), Ok(hart1)] => {
                let hart_sequences = [hart0, hart1];
                let estimated_machine_instructions = hart_sequences
                    .iter()
                    .map(|sequences| estimated_sequence_size(sequences, XLen::X64))
                    .max()
                    .unwrap_or(0);
                programs.push(ExtensionProgram {
                    name,
                    hart_sequences,
                    estimated_machine_instructions,
                });
            }
            [_hart0, _hart1] => rejected.push(name),
        }
    }
    (programs, rejected)
}

fn generate_bounded_extension_target(
    rng: &mut StdRng,
    xlen: XLen,
    mut generate: impl FnMut(&mut StdRng) -> Result<Vec<GeneratedSequence>, String>,
) -> Result<Vec<GeneratedSequence>, String> {
    let mut largest_estimate = 0usize;
    for _ in 0..MAX_EXTENSION_TARGET_ATTEMPTS {
        let sequences = generate(rng)?;
        let estimate = estimated_sequence_size(&sequences, xlen);
        if estimate <= MAX_EXTENSION_PROGRAM_ESTIMATED_INSTRUCTIONS {
            return Ok(sequences);
        }
        largest_estimate = largest_estimate.max(estimate);
    }
    Err(format!(
        "no candidate fit the per-hart size budget after {MAX_EXTENSION_TARGET_ATTEMPTS} attempts (largest estimated size {largest_estimate})"
    ))
}

fn estimated_sequence_size(sequences: &[GeneratedSequence], xlen: XLen) -> usize {
    sequences
        .iter()
        .map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
                .map(|instruction| estimated_instruction_size(instruction, xlen))
                .sum::<usize>()
        })
        .sum()
}

fn estimated_instruction_size(instruction: &RiscvInstruction, xlen: XLen) -> usize {
    match instruction {
        RiscvInstruction::Pseudo(PseudoInstruction::LoadImmediate { immediate, .. }) => {
            load_immediate_size(i128::from(immediate.as_i64()), xlen)
        }
        _ => 1,
    }
}

fn load_immediate_size(immediate: i128, xlen: XLen) -> usize {
    match xlen {
        XLen::X32 => {
            let value = sign_extend(immediate, 32);
            if (-2048..=2047).contains(&value) {
                1
            } else {
                let low = sign_extend(value & 0xfff, 12);
                1 + usize::from(low != 0)
            }
        }
        XLen::X64 => load_immediate_size_rv64(sign_extend(immediate, 64)),
    }
}

fn load_immediate_size_rv64(value: i128) -> usize {
    if (-2048..=2047).contains(&value) {
        return 1;
    }
    if (i32::MIN as i128..=i32::MAX as i128).contains(&value) {
        let low = sign_extend(value & 0xfff, 12);
        return 1 + usize::from(low != 0);
    }
    let low = sign_extend(value & 0xfff, 12);
    let high = (value - low) >> 12;
    load_immediate_size_rv64(high) + 1 + usize::from(low != 0)
}

fn sign_extend(value: i128, bits: u32) -> i128 {
    let mask = (1i128 << bits) - 1;
    let value = value & mask;
    let sign = 1i128 << (bits - 1);
    (value ^ sign) - sign
}

fn pack_extension_programs(programs: Vec<ExtensionProgram>) -> Vec<Vec<ExtensionProgram>> {
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_size = 0usize;
    for program in programs {
        if !current.is_empty()
            && current_size + program.estimated_machine_instructions
                > EXTENSION_BATCH_ESTIMATED_INSTRUCTION_LIMIT
        {
            batches.push(std::mem::take(&mut current));
            current_size = 0;
        }
        current_size += program.estimated_machine_instructions;
        current.push(program);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

fn source_instruction_count(hart: &HartProgram) -> usize {
    hart.init
        .iter()
        .chain(&hart.test)
        .flat_map(|sequence| {
            sequence
                .pre_instructions
                .iter()
                .chain(std::iter::once(&sequence.instruction))
                .chain(sequence.post_instructions.iter())
        })
        .filter(|instruction| {
            riscv_fuzz_toolchain::trace_instruction::is_traceable_input_instruction(
                &instruction.to_string(),
            )
        })
        .count()
}

fn spike_test_memory_range(
    impls: &[String],
    isa_base: ISABase,
    memory_size: u64,
) -> BTreeMap<String, (u64, u64)> {
    let mut ranges = mem_range(impls, isa_base, memory_size)
        .unwrap_or_else(|error| panic!("Spike memory range failed: {error}"));
    let manager = PluginManager::global();
    for impl_ref in impls {
        let (start, end) = ranges
            .get(impl_ref)
            .copied()
            .unwrap_or_else(|| panic!("Spike memory range missing {impl_ref}"));
        let (available_start, available_end) = manager.program_mem_range(impl_ref);
        let aligned_start = start & !0xf;
        let aligned_end = aligned_start
            .checked_add(memory_size - 1)
            .expect("aligned Spike memory end does not overflow");
        assert!(
            aligned_start >= available_start && aligned_end <= available_end,
            "16-byte-aligned Spike memory window {aligned_start:#x}..={aligned_end:#x} is outside {impl_ref} program memory {available_start:#x}..={available_end:#x} (original {start:#x}..={end:#x})"
        );
        ranges.insert(impl_ref.clone(), (aligned_start, aligned_end));
    }
    ranges
}

fn build_testcase(
    isa_base: ISABase,
    extensions: &riscv_fuzz_plugin_api::IsaExtensions,
    seed: u64,
    impls: &[String],
    hart_sequences: [Vec<GeneratedSequence>; 2],
) -> GeneratedTestCase {
    let mut config = TestCaseConfig {
        isa_base,
        mem_size: TEST_MEMORY_SIZE,
        float_extension: FloatExtension::FDQ,
        seed: Some(seed),
        hart_config: HartConfig::Multi {
            hart_count: 2,
            sync: MulticoreSyncConfig::default(),
        },
        ..TestCaseConfig::default()
    };
    config.random_config = random_config(isa_base);
    let init = Vec::new();
    let harts = hart_sequences
        .into_iter()
        .enumerate()
        .map(|(hart_id, test)| HartProgram {
            hart_id: hart_id as u32,
            init: init.clone(),
            test,
            shared_init_sequence_indices: BTreeSet::new(),
            shared_test_sequence_indices: BTreeSet::new(),
        })
        .collect::<Vec<_>>();
    let memory_size = config
        .effective_memory_size_bytes()
        .expect("two-hart memory size is valid");
    let testcase = GeneratedTestCase {
        config,
        harts,
        mem_range: spike_test_memory_range(impls, isa_base, memory_size),
        extensions: extensions.clone(),
        multihart_sequence_plan: None,
    };
    testcase
        .validate_hart_layout()
        .expect("generated two-hart layout is canonical");
    testcase
}

async fn execute_and_verify_testcase(
    testcase: &GeneratedTestCase,
    impls: &[String],
    run_dir: &Path,
    label: &str,
) -> usize {
    let result = execute_testcase_with_artifacts(
        testcase,
        impls,
        run_dir,
        CoverageMode::Off,
        ExecutionArtifactOptions {
            testcase_filename: "testcase.json",
            emit_execution_output_json: true,
            emit_execution_report_md: false,
            emit_execution_timeline_svg: false,
        },
    )
    .await
    .unwrap_or_else(|error| panic!("{label} Spike execution failed or timed out: {error}"));
    let output = result
        .outputs
        .get("spike")
        .unwrap_or_else(|| panic!("{label} Spike output is missing"));
    assert_eq!(
        output.per_hart.keys().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1]),
        "{label} did not return both hart traces"
    );

    let mut total_retired = 0usize;
    for hart in &testcase.harts {
        let trace = output
            .per_hart
            .get(&hart.hart_id)
            .expect("both hart traces were checked above");
        let expected = source_instruction_count(hart);
        assert!(
            expected > 0,
            "{label} hart {} has no supplied instructions",
            hart.hart_id
        );
        let retired = trace
            .instructions
            .iter()
            .filter_map(|instruction| instruction.trace_inst_id)
            .filter(|trace_id| trace_id.hart_id == hart.hart_id)
            .map(|trace_id| trace_id.local_index)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            retired,
            (0..expected).collect::<BTreeSet<_>>(),
            "{label} hart {} did not retire its complete supplied program (expected {expected} source instructions, observed {})",
            hart.hart_id,
            retired.len()
        );
        assert!(
            trace
                .instructions
                .iter()
                .all(|instruction| instruction.exceptions.is_empty()),
            "{label} hart {} trapped while running the generated instruction stream",
            hart.hart_id
        );
        total_retired += expected;
    }
    total_retired
}

#[tokio::test(flavor = "multi_thread")]
async fn spike_runs_randomized_rv32_and_rv64_two_hart_programs_to_normal_completion() {
    let _guards = setup_spike();
    let impls = vec!["spike".to_string()];
    let manager = PluginManager::global();
    let root = workspace_root();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let artifact_root = root
        .join("target/spike-dual-hart-random")
        .join(format!("run-{}-{timestamp}", std::process::id()));
    fs::create_dir_all(&artifact_root).expect("create Spike run artifacts");

    let mut total_retired = 0usize;
    let mut execution_count = 0usize;
    for isa_base in [ISABase::Rv32, ISABase::Rv64] {
        let extensions = manager.extensions_for_impls(&impls, isa_base);
        for round in 0..3u64 {
            let seed = 0x5350_494b_4500_0000u64
                ^ match isa_base {
                    ISABase::Rv32 => 0x32,
                    ISABase::Rv64 => 0x64,
                }
                ^ round;
            let hart_seeds = [
                seed ^ 0x9e37_79b9_7f4a_7c15,
                seed ^ (1u64 << 32) ^ 0x9e37_79b9_7f4a_7c15,
            ];
            let base_programs = hart_seeds.map(|hart_seed| {
                generate_base_hart_sequences(
                    isa_base,
                    &extensions,
                    &random_config(isa_base),
                    hart_seed,
                )
            });
            let base_testcase = build_testcase(isa_base, &extensions, seed, &impls, base_programs);
            assert!(
                base_testcase.harts.iter().all(|hart| hart.test.len() >= 40),
                "{isa_base:?} base program lost required integer target coverage"
            );
            let base_label = format!("{isa_base:?} round {round} base");
            let base_run_dir = artifact_root.join(format!(
                "{}-round-{round}-base",
                format!("{isa_base:?}").to_lowercase()
            ));
            total_retired +=
                execute_and_verify_testcase(&base_testcase, &impls, &base_run_dir, &base_label)
                    .await;
            execution_count += 1;

            let (extension_programs, rejected_extensions) = match isa_base {
                ISABase::Rv32 | ISABase::Rv64 => generate_extension_programs(
                    isa_base,
                    &extensions,
                    &base_testcase.config.random_config,
                    [
                        hart_seeds[0] ^ 0xa076_1d64_78bd_642f,
                        hart_seeds[1] ^ 0xe703_7ed1_a0b4_28db,
                    ],
                ),
            };
            eprintln!(
                "{isa_base:?} round {round}: {} extension targets emitted, {} unsupported by the normal-completion generator{}",
                extension_programs.len(),
                rejected_extensions.len(),
                if rejected_extensions.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", rejected_extensions.join("; "))
                },
            );
            let batches = pack_extension_programs(extension_programs);
            for (batch_index, batch) in batches.into_iter().enumerate() {
                let batch_names = batch
                    .iter()
                    .map(|program| program.name.as_str())
                    .collect::<Vec<_>>()
                    .join(",");
                let mut hart_programs: [Vec<GeneratedSequence>; 2] = [Vec::new(), Vec::new()];
                for program in batch {
                    for (hart_id, sequences) in program.hart_sequences.into_iter().enumerate() {
                        hart_programs[hart_id].extend(sequences);
                    }
                }
                let testcase = build_testcase(
                    isa_base,
                    &extensions,
                    seed ^ (batch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    &impls,
                    hart_programs,
                );
                let label = format!(
                    "{isa_base:?} round {round} extension batch {batch_index} [{batch_names}]"
                );
                let run_dir = artifact_root.join(format!(
                    "{}-round-{round}-extensions-{batch_index:02}",
                    format!("{isa_base:?}").to_lowercase()
                ));
                total_retired +=
                    execute_and_verify_testcase(&testcase, &impls, &run_dir, &label).await;
                execution_count += 1;
            }
        }
    }
    assert!(
        total_retired >= 6 * 2 * 40,
        "too few randomized instructions retired across {execution_count} two-hart Spike executions: {total_retired}"
    );
    eprintln!(
        "Spike dual-hart randomized execution completed: {execution_count} two-hart programs, RV32 and RV64, 3 seeds each, {total_retired} supplied source instructions retired"
    );
}
