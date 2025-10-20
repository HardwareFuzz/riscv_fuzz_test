use std::{
    collections::{BTreeSet, HashMap},
    convert::TryFrom,
    fs,
    path::Path,
    time::{Duration, Instant},
};

use log::info;
use riscv_instruction_types::{MemConfig, RandomConfig, RegisterConfig};
use serde::{Deserialize, Serialize};
use strum::IntoEnumIterator;

use crate::{
    error::{GenerationError, MemRangeError},
    execution_output::ExecutionContextOutput,
    extension_map::ExtensionMap,
    instruction::{
        GenerationOrder, generate_initialization_instructions_for_vec, generate_sequences_rv32,
        generate_sequences_rv64, remove_special_instructions,
    },
    isa_base::ISABase,
    riscv_impls::RiscVImpl,
};

#[derive(Debug, PartialEq, Eq, Clone, Serialize, Deserialize, Hash)]
pub struct RiscVImplVec(Vec<RiscVImpl>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCaseConfig {
    pub isa_base: ISABase,
    pub extension_insts_count: usize,
    pub mem_size: u64,
    pub test_register_config: RegisterConfig,
    pub temp_register_range: (u8, u8),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedTestCase {
    pub config: TestCaseConfig,
    pub init_insts: HashMap<RiscVImpl, Vec<String>>,
    pub test_insts: HashMap<RiscVImpl, Vec<String>>,
    pub mem_range: HashMap<RiscVImpl, (u64, u64)>,
}

impl GeneratedTestCase {
    pub fn combined_insts(&self) -> HashMap<RiscVImpl, Vec<String>> {
        let mut combined = HashMap::new();
        for (impl_ref, init) in &self.init_insts {
            let mut insts = init.clone();
            if let Some(test_inst) = self.test_insts.get(impl_ref) {
                insts.extend_from_slice(test_inst);
            }
            combined.insert(impl_ref.clone(), insts);
        }
        combined
    }
    pub fn combined_insts_of(&self, impl_ref: &RiscVImpl) -> Option<Vec<String>> {
        let init = self.init_insts.get(impl_ref)?;
        let mut insts = init.clone();
        if let Some(test_inst) = self.test_insts.get(impl_ref) {
            insts.extend_from_slice(test_inst);
        }
        Some(insts)
    }

    pub fn without_test_indices(&self, remove: &BTreeSet<usize>) -> Self {
        if remove.is_empty() {
            return self.clone();
        }

        let mut new_case = self.clone();
        for insts in new_case.test_insts.values_mut() {
            let mut next = Vec::with_capacity(insts.len().saturating_sub(remove.len()));
            for (idx, inst) in insts.iter().enumerate() {
                if !remove.contains(&idx) {
                    next.push(inst.clone());
                }
            }
            *insts = next;
        }
        new_case
    }
}

impl RiscVImplVec {
    pub fn from_impls<I>(impls: I) -> Self
    where
        I: IntoIterator<Item = RiscVImpl>,
    {
        let mut unique: Vec<RiscVImpl> = impls.into_iter().collect();
        unique.sort_unstable();
        unique.dedup();
        RiscVImplVec(unique)
    }

    pub fn iter(&self) -> impl Iterator<Item = &RiscVImpl> {
        self.0.iter()
    }

    pub fn all(isa_base: ISABase) -> Self {
        match isa_base {
            ISABase::Rv32 => RiscVImplVec(
                RiscVImpl::iter()
                    .filter(|r| r.supported_isa_bases().contains(&ISABase::Rv32))
                    .collect(),
            ),
            ISABase::Rv64 => RiscVImplVec(
                RiscVImpl::iter()
                    .filter(|r| r.supported_isa_bases().contains(&ISABase::Rv64))
                    .collect(),
            ),
        }
    }

    pub fn extension_map(&self) -> ExtensionMap {
        if self.0.is_empty() {
            return ExtensionMap {
                rv32: Vec::new(),
                rv64: Vec::new(),
            };
        }

        let first_ext = self.0[0].extension_map();
        let mut rv32_intersection = first_ext.rv32;
        let mut rv64_intersection = first_ext.rv64;

        for impl_ref in &self.0[1..] {
            let ext = impl_ref.extension_map();
            rv32_intersection = rv32_intersection
                .into_iter()
                .filter(|e| ext.rv32.contains(e))
                .collect();
            rv64_intersection = rv64_intersection
                .into_iter()
                .filter(|e| ext.rv64.contains(e))
                .collect();
        }

        ExtensionMap {
            rv32: rv32_intersection,
            rv64: rv64_intersection,
        }
    }

    /// 获取所有实现中最小的用户内存大小
    ///
    /// 返回值是内存大小（字节数），不是地址范围
    pub fn min_user_mem_size(&self) -> Result<u64, MemRangeError> {
        self.0
            .iter()
            .map(|impl_ref| {
                // user_mem_range() 返回闭区间 [start, end]
                let (start, end) = impl_ref.user_mem_range();
                // 计算内存大小：end - start + 1（因为是闭区间）
                // 但这里使用 end - start 是因为实现返回的 end 已经是最后一个字节的下一个位置
                end - start
            })
            .min()
            .ok_or(MemRangeError::NoImplementations)
    }

    /// 为给定的 isa_base 和请求的内存大小，计算每个实现的合理的内存范围
    ///
    /// # 参数要求
    /// 1. 请求的内存大小不超过所有实现中最小的可用内存大小
    /// 2. 请求的内存大小是字对齐的(是word_size的整数倍)
    /// 3. 请求的内存大小大于等于该isa_base最大指令访问宽度
    ///
    /// # 保证
    /// 1. 所有实现都有相同的内存大小
    /// 2. 内存范围对齐且有效
    /// 3. 内存范围足够大，可以执行任何指令
    ///
    /// # 注意
    /// 使用者需要确保指令访问的地址在范围内。例如，如果范围是闭区间 [0x80000000, 0x8000001F]（大小32字节），
    /// 指令 `LW x1, 0(x2)` 中 x2 的值应该在 [0x80000000, 0x8000001C] 范围内，这样访问地址
    /// 0x8000001C + 4 = 0x80000020 才不会越界。这个限制通过 MemConfig 的 register_ranges 来保证。
    ///
    /// # 返回值
    /// HashMap 的值是闭区间 [start, end]，即 start 和 end 都是合法的可访问地址
    pub fn mem_range(
        &self,
        isa_base: ISABase,
        mem_size: u64,
    ) -> Result<HashMap<RiscVImpl, (u64, u64)>, MemRangeError> {
        // 确保请求的内存大小不超过所有实现中最小的可用内存大小
        let min_mem_size = self.min_user_mem_size()?;
        if mem_size > min_mem_size {
            return Err(MemRangeError::MemorySizeExceedsAvailable {
                requested: mem_size,
                available: min_mem_size,
            });
        }

        // 确保要求的内存大小是字对齐的(是word_size的整数倍)
        let word_size = isa_base.word_size() as u64;
        if mem_size % word_size != 0 {
            return Err(MemRangeError::MemoryNotWordAligned {
                size: mem_size,
                word_size,
            });
        }

        // 确保要求的内存大小大于该isa_base最大指令访问宽度
        let max_access_width = isa_base.instruction_max_access_width() as u64;
        if mem_size < max_access_width {
            return Err(MemRangeError::MemorySizeTooSmall {
                size: mem_size,
                width: max_access_width,
            });
        }

        let mut result = HashMap::new();
        for impl_ref in &self.0 {
            let (_start, end) = impl_ref.user_mem_range();
            // 从实现的内存末尾向前分配 mem_size 字节，并对齐到字边界
            let unaligned_offset = end - mem_size;
            let aligned_offset = (unaligned_offset / word_size) * word_size;

            // 计算闭区间的结束地址：start + mem_size - 1
            // 例如：start=0x80000000, mem_size=32 => end=0x8000001F（包含32个字节：0x00到0x1F）
            let mem_end = aligned_offset + mem_size - 1;

            // 存储闭区间 [aligned_offset, mem_end]
            result.insert(*impl_ref, (aligned_offset, mem_end));
        }

        // 确保所有内存范围大小相等（闭区间大小计算：end - start + 1）
        for (start, end) in result.values() {
            let actual_size = end - start + 1;
            if actual_size != mem_size {
                return Err(MemRangeError::MemoryRangeSizeMismatch {
                    actual: actual_size,
                    expected: mem_size,
                });
            }
        }

        Ok(result)
    }

    pub fn generate_random_testcase(
        &self,
        testcase_config: TestCaseConfig,
    ) -> Result<GeneratedTestCase, GenerationError> {
        let extension_map = self.extension_map();
        let mut rng = rand::rng();

        let mem_range = self.mem_range(testcase_config.isa_base, testcase_config.mem_size)?;

        // 配置随机指令生成参数
        let config = RandomConfig {
            mem_config: MemConfig {
                // register_ranges: 闭区间 [0, max]，限制寄存器中地址的范围
                // max = mem_size - instruction_max_access_width，确保即使访问最大宽度也不会越界
                // 例如：mem_size=32, max_width=4 => register_ranges=[0, 28]
                //       当寄存器值=28时，LW(宽度4)访问 [28, 31]，不会超出 [0, 31] 的范围
                register_ranges: (
                    0,
                    testcase_config.mem_size
                        - testcase_config.isa_base.instruction_max_access_width() as u64,
                ),

                // immediate_ranges: 闭区间 [0, 0]，强制立即数偏移为0
                // 这样指令的访问地址完全由寄存器值决定，更容易控制
                immediate_ranges: (0, 0),

                // register_number_range: 闭区间 [5, 7]，使用的寄存器编号范围
                register_number_range: testcase_config.temp_register_range,
            },
            register_config: testcase_config.test_register_config.clone(),
        };

        match testcase_config.isa_base {
            ISABase::Rv32 => {
                info!("Extensions for RV32: {:?}", extension_map.rv32);
                let mut counts = HashMap::new();
                for ext in &extension_map.rv32 {
                    if extension_map.rv32.contains(&ext) {
                        counts.insert(ext.clone(), testcase_config.extension_insts_count);
                    }
                }

                let mut insts = generate_sequences_rv32(
                    &counts,
                    GenerationOrder::RandomShuffle,
                    &mut rng,
                    &config,
                )?;

                insts = remove_special_instructions(insts);

                let init_insts = generate_initialization_instructions_for_vec(
                    &self,
                    testcase_config.isa_base,
                    &mem_range,
                    &testcase_config.test_register_config,
                    testcase_config.temp_register_range,
                )?;

                let mut test_insts_map = HashMap::new();
                for impl_ref in &self.0 {
                    let (start, _end) = mem_range.get(impl_ref).copied().ok_or_else(|| {
                        GenerationError::MemRangeNotFound {
                            impl_name: format!("{:?}", impl_ref),
                        }
                    })?;
                    let mem_offset = i64::try_from(start)
                        .map_err(|_| GenerationError::MemoryAddressOutOfRange { addr: start })?;
                    let impl_test_insts: Vec<String> = insts
                        .iter()
                        .map(|seq| {
                            let mut inst = seq.clone();
                            inst.add_to_load_immediate(mem_offset);
                            inst.to_string()
                                .split("\n")
                                .map(|s| s.to_string())
                                .collect::<Vec<_>>()
                        })
                        .flatten()
                        .collect();

                    test_insts_map.insert(impl_ref.clone(), impl_test_insts);
                }

                Ok(GeneratedTestCase {
                    config: testcase_config,
                    init_insts,
                    test_insts: test_insts_map,
                    mem_range,
                })
            }
            ISABase::Rv64 => {
                info!("Extensions for RV64: {:?}", extension_map.rv64);
                let mut counts = HashMap::new();
                for ext in &extension_map.rv64 {
                    if extension_map.rv64.contains(&ext) {
                        counts.insert(ext.clone(), testcase_config.extension_insts_count);
                    }
                }

                let mut insts = generate_sequences_rv64(
                    &counts,
                    GenerationOrder::RandomShuffle,
                    &mut rng,
                    &config,
                )?;

                insts = remove_special_instructions(insts);

                let init_insts = generate_initialization_instructions_for_vec(
                    &self,
                    testcase_config.isa_base,
                    &mem_range,
                    &testcase_config.test_register_config,
                    testcase_config.temp_register_range,
                )?;

                let mut test_insts_map = HashMap::new();
                for impl_ref in &self.0 {
                    let (start, _end) = mem_range.get(impl_ref).copied().ok_or_else(|| {
                        GenerationError::MemRangeNotFound {
                            impl_name: format!("{:?}", impl_ref),
                        }
                    })?;
                    let mem_offset = i64::try_from(start)
                        .map_err(|_| GenerationError::MemoryAddressOutOfRange { addr: start })?;
                    let impl_test_insts: Vec<String> = insts
                        .iter()
                        .map(|seq| {
                            let mut inst = seq.clone();
                            inst.add_to_load_immediate(mem_offset);
                            inst.to_string()
                                .split("\n")
                                .map(|s| s.to_string())
                                .collect::<Vec<_>>()
                        })
                        .flatten()
                        .collect();

                    test_insts_map.insert(impl_ref.clone(), impl_test_insts);
                }

                Ok(GeneratedTestCase {
                    config: testcase_config,
                    init_insts,
                    test_insts: test_insts_map,
                    mem_range,
                })
            }
        }
    }

    pub fn execute<P: AsRef<Path>>(
        &self,
        testcase: &GeneratedTestCase,
        run_dir: P,
        timeouts: Option<&HashMap<RiscVImpl, Duration>>,
    ) -> Result<HashMap<RiscVImpl, ExecutionContextOutput>, Box<dyn std::error::Error>> {
        let mut result = HashMap::new();
        let combined = testcase.combined_insts();
        let run_root = run_dir.as_ref();
        let mut durations: Vec<(RiscVImpl, Duration)> = Vec::new();
        for (impl_ref, insts) in &combined {
            let dir = run_root.join(impl_ref.to_string());
            let timeout = timeouts.and_then(|map| map.get(impl_ref).copied());
            let start = Instant::now();
            let mut output = impl_ref.execute(dir, testcase.config.isa_base, insts, timeout)?;
            let elapsed = start.elapsed();
            let range = testcase.mem_range.get(impl_ref).copied().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("Memory range not found for implementation: {:?}", impl_ref),
                )
            })?;
            output.normalize(
                range,
                &testcase.config.test_register_config,
                testcase.config.temp_register_range,
            )?;
            let context_output =
                ExecutionContextOutput::from_execution_output(output, range, insts)?;
            result.insert(impl_ref.clone(), context_output);
            durations.push((impl_ref.clone(), elapsed));
        }

        if !durations.is_empty() {
            durations.sort_by_key(|(impl_ref, _)| impl_ref.clone());
            let mut report = String::from(
                "# Execution Timings\n\n| Implementation | Duration (s) |\n| --- | --- |\n",
            );
            for (impl_ref, duration) in durations {
                report.push_str(&format!(
                    "| {} | {:.3} |\n",
                    impl_ref,
                    duration.as_secs_f64()
                ));
            }
            let timing_path = run_root.join("execution_timings.md");
            fs::write(timing_path, report)?;
        }

        Ok(result)
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use crate::execution_output::generate_execution_context_report;
    use std::env::current_dir;

    #[test]
    fn test_all_rv32() {
        let riscv_impl_vec = RiscVImplVec::all(ISABase::Rv32);
        let testcase = riscv_impl_vec
            .generate_random_testcase(TestCaseConfig {
                isa_base: ISABase::Rv32,
                extension_insts_count: 100,
                mem_size: 32,
                test_register_config: RegisterConfig {
                    integer_register_range: (16, 25),
                    floating_point_register_range: (16, 25),
                    vector_register_range: (16, 25),
                },
                temp_register_range: (10, 15),
            })
            .unwrap();

        let run_dir = current_dir().unwrap().join("temp").join("test_all_rv32");
        let execution_output = riscv_impl_vec
            .execute(&testcase, run_dir.clone(), None)
            .unwrap();
        for (r_i, e_o) in execution_output {
            let md_file = run_dir.join(r_i.to_string()).with_extension("md");
            if let Some(insts) = testcase.combined_insts_of(&r_i) {
                generate_execution_context_report(&e_o, md_file, &insts).unwrap();
            }
        }
    }

    #[test]
    fn test_all_rv64() {
        let riscv_impl_vec = RiscVImplVec::all(ISABase::Rv64);
        let testcase = riscv_impl_vec
            .generate_random_testcase(TestCaseConfig {
                isa_base: ISABase::Rv64,
                extension_insts_count: 100,
                mem_size: 64,
                test_register_config: RegisterConfig {
                    integer_register_range: (16, 25),
                    floating_point_register_range: (16, 25),
                    vector_register_range: (16, 25),
                },
                temp_register_range: (10, 15),
            })
            .unwrap();

        let run_dir = current_dir().unwrap().join("temp").join("test_all_rv64");
        let execution_output = riscv_impl_vec
            .execute(&testcase, run_dir.clone(), None)
            .unwrap();
        for (r_i, e_o) in execution_output {
            let md_file = run_dir.join(r_i.to_string()).with_extension("md");
            if let Some(insts) = testcase.combined_insts_of(&r_i) {
                generate_execution_context_report(&e_o, md_file, &insts).unwrap();
            }
        }
    }
}
