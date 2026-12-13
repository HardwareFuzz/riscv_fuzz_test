//! diff-analysis 的公共类型与错误分类。
//! Public types and error taxonomy for diff-analysis.
//!
//! 这些定义会被 CLI、多核编排逻辑以及归约器内部共同使用，
//! These definitions are shared by CLI, multicore orchestration, and the reducer internals,
//! 因此这里的注释更强调行为契约，而不是内部细节。
//! so the comments here focus on behavior contracts rather than internal detail.

use std::{collections::HashMap, ops::Deref, path::PathBuf};
use thiserror::Error;

use riscv_fuzz_plugin_api::{CoverageMode, ExecutionOutput, IsaExtensions};
use riscv_fuzz_testcase_engine::{
    DifferentialComparisonOracle, DifferentialGenerationPolicy, DifferentialRunMode,
    GenerationError,
    testcase::{GeneratedTestCase, TestCaseConfig},
};

/// An archived replay artifact whose exact byte identity was bound by the
/// generation bundle and rechecked before provider execution.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReplayArtifactIdentity {
    pub archived_path: PathBuf,
    pub size_bytes: u64,
    pub fingerprint_algorithm: String,
    pub fingerprint: String,
}

/// Provider/profile/manifest inputs loaded from an archived generation bundle.
/// This is passed alongside the serialized testcase so the runner can pin the
/// exact providers and reject any drift between the archived evidence and the
/// testcase it is about to execute.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReplayExecutionBinding {
    pub required_provider_ids: Vec<String>,
    pub generation_profile: serde_json::Value,
    pub generation_bundle: serde_json::Value,
    pub fragment_plan: serde_json::Value,
    pub final_manifest: serde_json::Value,
    pub testcase_identity: ReplayArtifactIdentity,
    pub generation_bundle_identity: ReplayArtifactIdentity,
    pub fragment_plan_identity: ReplayArtifactIdentity,
    pub final_manifest_identity: ReplayArtifactIdentity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiffCategory {
    /// 在任何核心开始执行之前，随机 testcase 生成就失败了。
    /// Random testcase generation failed before any core was executed.
    TestcaseGenerationFailure,
    /// 某个核心的 wrapper 或执行步骤失败了。
    /// A core wrapper or execution step failed.
    ExecutionFailure,
    /// Provider execution completed, but the comparison contract did not have
    /// enough typed evidence to prove a routed observation legal.
    /// This is deliberately separate from a provider crash/timeout so a
    /// missing race witness cannot be reported as `EXECUTION_FAILURE`.
    ComparisonEvidenceFailure,
    /// The generated workload asks for a result relation that this runner has
    /// not implemented safely.  It must be reported separately from a
    /// provider execution failure or a CPU architectural mismatch.
    ComparisonOracleUnsupported,
    /// 某个核心或流式执行在超时路径上失败了。
    /// A core wrapper or the streaming executor failed via a timeout path.
    TimeoutFailure,
    /// 生成工件时发生了文件系统或其他 I/O 失败。
    /// Filesystem or other I/O failed while producing artifacts.
    IoFailure,
    /// testcase 或输出的 JSON 序列化/反序列化失败。
    /// JSON serialization/deserialization failed for testcase or outputs.
    SerializationFailure,
    /// Markdown 或其他派生报告生成失败。
    /// Markdown or derived report emission failed.
    ReportGenerationFailure,
    /// 缺少某个核心必需的指令或执行输出数据。
    /// Required per-core instruction/output data was missing.
    MissingInstructions,
    /// 不同核心对逻辑指令数或上下文数量存在分歧。
    /// Cores disagreed on the number of logical instructions/contexts.
    InstructionCountMismatch,
    /// 历史依赖差异定位无法保留一个有效的目标差异。
    /// History-dependent-diff localization could not preserve a valid target difference.
    HistoryDependentDiffLocalizationFailure,
    /// 测试指令尚未开始前，初始化写入就已经分叉。
    /// Initialization writes diverged before test instructions even started.
    InitializationMismatch,
    /// 归约在配置的轮次预算内没有收敛。
    /// Reduction did not converge within the configured round budget.
    ReductionLimitReached,
    /// 归约 pass 循环的总墙钟预算被耗尽。
    /// The reduction pass loop exhausted its overall wall-clock budget.
    ReductionWallClockExceeded,
}

impl std::fmt::Display for DiffCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DiffCategory::TestcaseGenerationFailure => "TESTCASE_GENERATION_FAILURE",
            DiffCategory::ExecutionFailure => "EXECUTION_FAILURE",
            DiffCategory::ComparisonEvidenceFailure => "COMPARISON_EVIDENCE_FAILURE",
            DiffCategory::ComparisonOracleUnsupported => "COMPARISON_ORACLE_UNSUPPORTED",
            DiffCategory::TimeoutFailure => "TIMEOUT_FAILURE",
            DiffCategory::IoFailure => "IO_FAILURE",
            DiffCategory::SerializationFailure => "SERIALIZATION_FAILURE",
            DiffCategory::ReportGenerationFailure => "REPORT_GENERATION_FAILURE",
            DiffCategory::MissingInstructions => "MISSING_INSTRUCTIONS",
            DiffCategory::InstructionCountMismatch => "INSTRUCTION_COUNT_MISMATCH",
            DiffCategory::HistoryDependentDiffLocalizationFailure => {
                "HISTORY_DEPENDENT_DIFF_LOCALIZATION_FAILURE"
            }
            DiffCategory::InitializationMismatch => "INITIALIZATION_MISMATCH",
            DiffCategory::ReductionLimitReached => "REDUCTION_LIMIT_REACHED",
            DiffCategory::ReductionWallClockExceeded => "REDUCTION_WALL_CLOCK_EXCEEDED",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiffTimeoutKind {
    /// A core/provider subprocess hit its own wall-clock timeout.
    ProviderProcessTimeout,
    /// The outer streaming executor exceeded its overall wall-clock budget.
    StreamingOverallTimeout,
    /// The outer streaming executor observed no events for too long.
    StreamingEventGapTimeout,
}

impl std::fmt::Display for DiffTimeoutKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DiffTimeoutKind::ProviderProcessTimeout => "PROVIDER_PROCESS_TIMEOUT",
            DiffTimeoutKind::StreamingOverallTimeout => "STREAMING_OVERALL_TIMEOUT",
            DiffTimeoutKind::StreamingEventGapTimeout => "STREAMING_EVENT_GAP_TIMEOUT",
        })
    }
}

#[derive(Debug, Clone)]
pub struct DiffAnalysisConfig {
    /// 共享的 diff 分析设置（不含输出目录）。
    /// Shared diff-analysis settings (no output directory).
    pub settings: DiffAnalysisSettings,
    /// 写入 analysis pass 工件和最终报告的根目录。
    /// Root directory where analysis-pass artifacts and final reports are written.
    pub run_root: PathBuf,
}

impl Deref for DiffAnalysisConfig {
    type Target = DiffAnalysisSettings;
    fn deref(&self) -> &Self::Target {
        &self.settings
    }
}

/// Local persistent de-duplication settings for diff findings.
///
/// A finding still goes through the normal reducer. These settings only control
/// whether the finalized finding signature is written to and matched against a
/// local store so repeated runs can tell "new signal" from "already seen".
#[derive(Debug, Clone)]
pub struct DiffDedupSettings {
    /// Enable automatic finding signatures and local store recording.
    pub enabled: bool,
    /// JSONL database path. When absent, the runner stores records next to the
    /// parent directory that contains per-run workdirs. Set this to share one
    /// persistent store across separate temp/batch runs.
    pub database_path: Option<PathBuf>,
}

impl Default for DiffDedupSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            database_path: None,
        }
    }
}

/// 不包含输出目录的 diff-analysis 配置。
/// Diff-analysis settings that do not include the output directory.
///
/// 这是 diff 流程的规范配置形式：CLI 在多个 run 共享同一套逻辑配置、
/// This is the canonical form for diff configuration: CLI shares one logical settings
/// 但每次 run 需要不同工件目录时会用 [`DiffAnalysisSettings::with_run_root`] 把它和 run 目录组合。
/// across multiple runs and uses [`DiffAnalysisSettings::with_run_root`] to attach a per-run directory.
#[derive(Debug, Clone)]
pub struct DiffAnalysisSettings {
    /// 一次 case 内所有 analysis pass 共享的 testcase 生成/执行参数。
    /// Testcase generation/execution parameters shared by all analysis passes in one case.
    pub testcase_config: TestCaseConfig,
    /// Generation contract selected by the runner. This is kept outside
    /// `TestCaseConfig` so ordinary testcase/replay JSON remains compatible.
    pub generation_policy: DifferentialGenerationPolicy,
    /// Entry route for the comparison.  Multi-hart strict diff requires the
    /// portable/exact pair; legal-variation plans must be explicitly marked
    /// as a litmus audit.
    pub run_mode: DifferentialRunMode,
    /// Explicit result oracle for legal multi-hart variation.  An omitted
    /// oracle is exact-by-default and the generated-plan validator rejects
    /// any realized shared/schedule-dependent effect.
    pub comparison_oracle: Option<DifferentialComparisonOracle>,
    /// 透传给 testcase 执行阶段的 coverage 模式。
    /// Coverage mode passed through to testcase execution.
    pub coverage_mode: CoverageMode,
    /// Per-execution wall-clock timeout in seconds, forwarded to core plugins via
    /// the shared execution-timeout environment contract.
    pub execution_timeout_seconds: u64,
    /// 归约器允许执行的真实归约轮次硬上限。
    /// Hard cap on exception/write reduction rounds performed by the reducer.
    ///
    pub max_reduction_rounds: Option<usize>,
    /// 可选下界；当 testcase 长度不高于它时，跳过历史依赖差异定位。
    /// Optional lower bound below which history-dependent-diff localization is skipped.
    pub history_dependent_diff_test_threshold: Option<usize>,
    /// 是否为每个核心/每个 analysis pass 保留原始执行输出。
    /// Persist raw execution outputs for each core/analysis pass.
    pub emit_execution_output_json: bool,
    /// 是否为每个核心/每个 analysis pass 保留 Markdown 执行报告。
    /// Persist Markdown execution reports for each core/analysis pass.
    pub emit_execution_report_md: bool,
    /// 当某个 analysis pass 干净收敛后，是否删除按核心拆分的 pass 工件。
    /// Remove per-core pass artifacts when an analysis pass converges cleanly.
    pub cleanup_successful_pass_artifacts: bool,
    /// 如果整个 diff case 没发现任何可报告差异，是否删除整次 case 的目录。
    /// Remove the whole case directory if the diff case completes without any reportable difference.
    pub cleanup_successful_diff_run: bool,

    /// Automatic local de-duplication for diff findings.
    pub dedup: DiffDedupSettings,

    /// 可选的 testcase 生成扩展覆盖；设置后会绕过基于核心交集的默认扩展推导。
    /// Optional testcase-generation extension override; when set, this bypasses the default
    /// extension intersection derived from the selected cores.
    pub generation_extensions_override: Option<IsaExtensions>,

    /// 可选的 testcase 执行扩展覆盖；设置后会在生成后替换 testcase.extensions，
    /// 供各核心组装/执行共享模板时使用。
    /// Optional testcase-execution extension override; when set, this replaces
    /// testcase.extensions after generation so core wrappers can still
    /// assemble/execute any framework instructions they require.
    pub execution_extensions_override: Option<IsaExtensions>,

    /// Internal case-window slot used to rotate exact shared families and
    /// parameter buckets.  It is runner bookkeeping and is never serialized
    /// into a testcase or exposed as a CLI option.  Retries retain the slot.
    pub generation_coverage_slot: Option<u64>,
}

impl DiffAnalysisSettings {
    /// 把共享配置与输出根目录合并，生成一次具体 run 的配置。
    /// Materialize a concrete run config by attaching an output root to shared settings.
    pub fn with_run_root(&self, run_root: PathBuf) -> DiffAnalysisConfig {
        DiffAnalysisConfig {
            settings: self.clone(),
            run_root,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiffAnalysisResult {
    /// 发生任何归约之前的初始 testcase。
    /// The testcase before any reduction happened.
    pub initial_testcase: GeneratedTestCase,
    /// 异常/写差异归约收敛之后得到的最终 testcase。
    /// The final testcase after exception/write reduction converged.
    pub final_testcase: GeneratedTestCase,
    /// `final_testcase` 对应的执行输出。
    /// Outputs for `final_testcase`.
    pub final_outputs: HashMap<String, ExecutionOutput>,
    /// 移除了异常触发指令的轮次数。
    /// Number of rounds that removed exception-triggering instructions.
    pub exception_removal_rounds: usize,
    /// 移除了写差异指令或其依赖历史的轮次数。
    /// Number of rounds that removed write-difference instructions/history.
    pub write_removal_rounds: usize,
    /// Whether any reportable difference was observed during this run.
    /// This remains true when reductions are disabled or no instruction is removed.
    pub difference_detected: bool,
    /// 本次 run 所有工件所在的根目录。
    /// Root directory that contains all artifacts for this run.
    pub output_root: PathBuf,
}

#[derive(Debug, Error)]
pub enum DiffAnalysisError {
    #[error("testcase generation failed: {0}")]
    TestcaseGeneration(#[from] GenerationError),
    #[error("execution failed: {0}")]
    Execution(#[source] Box<dyn std::error::Error>),
    #[error("comparison evidence failed: {details}")]
    ComparisonEvidence { details: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization failed: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("report generation failed: {0}")]
    Report(#[source] Box<dyn std::error::Error>),
    #[error("missing instructions for core {core_id}")]
    MissingInstructions { core_id: String },
    #[error("test instruction count mismatch: {details}")]
    TestInstructionCountMismatch { details: String },
    #[error("history-dependent diff localization failed: {reason}")]
    HistoryDependentDiffLocalizationFailure { reason: String },
    #[error("initialization mismatch at instruction {instruction_index}: {details}")]
    InitializationMismatch {
        instruction_index: usize,
        details: String,
    },
    #[error("maximum reduction-round limit {0} reached without convergence")]
    /// 严格模式下的硬错误：归约器耗尽了迭代预算后被迫停止。
    /// Strict-mode hard error: the reducer stopped because it exhausted its reduction-round budget.
    ReductionLimitReached(usize),
    #[error("reduction wall-clock budget {0:?} exceeded without convergence")]
    /// 严格模式下的硬错误：归约 pass 循环耗尽了总墙钟预算后被迫停止。
    /// Strict-mode hard error: the reducer stopped because it exhausted its overall
    /// reduction wall-clock budget.
    ReductionWallClockExceeded(std::time::Duration),
}

impl DiffAnalysisError {
    fn execution_message(&self) -> Option<String> {
        match self {
            DiffAnalysisError::Execution(_) => Some(self.to_string()),
            _ => None,
        }
    }

    /// 如果这是一个超时类 execution failure，返回稳定的 timeout kind。
    /// If this error is an execution-timeout failure, return its stable timeout kind.
    pub fn timeout_kind(&self) -> Option<DiffTimeoutKind> {
        let message = self.execution_message()?;
        if message.contains("streaming overall timeout") {
            return Some(DiffTimeoutKind::StreamingOverallTimeout);
        }
        if message.contains("streaming event gap timeout") {
            return Some(DiffTimeoutKind::StreamingEventGapTimeout);
        }
        if message.contains("timed out after") {
            return Some(DiffTimeoutKind::ProviderProcessTimeout);
        }
        None
    }

    /// 把错误映射到稳定的 diff category，供调用方和报告使用。
    /// Classify an error into a stable diff category string used by callers and reports.
    pub fn diff_category(&self) -> DiffCategory {
        if self.timeout_kind().is_some() {
            return DiffCategory::TimeoutFailure;
        }
        match self {
            DiffAnalysisError::TestcaseGeneration(error) => match error {
                GenerationError::ComparisonOracleUnsupported { .. } => {
                    DiffCategory::ComparisonOracleUnsupported
                }
                _ => DiffCategory::TestcaseGenerationFailure,
            },
            DiffAnalysisError::Execution(error)
                if error.to_string().contains("COMPARISON_EVIDENCE") =>
            {
                DiffCategory::ComparisonEvidenceFailure
            }
            DiffAnalysisError::Execution(_) => DiffCategory::ExecutionFailure,
            DiffAnalysisError::ComparisonEvidence { .. } => DiffCategory::ComparisonEvidenceFailure,
            DiffAnalysisError::Io(_) => DiffCategory::IoFailure,
            DiffAnalysisError::Serialization(_) => DiffCategory::SerializationFailure,
            DiffAnalysisError::Report(_) => DiffCategory::ReportGenerationFailure,
            DiffAnalysisError::MissingInstructions { .. } => DiffCategory::MissingInstructions,
            DiffAnalysisError::TestInstructionCountMismatch { .. } => {
                DiffCategory::InstructionCountMismatch
            }
            DiffAnalysisError::HistoryDependentDiffLocalizationFailure { .. } => {
                DiffCategory::HistoryDependentDiffLocalizationFailure
            }
            DiffAnalysisError::InitializationMismatch { .. } => {
                DiffCategory::InitializationMismatch
            }
            DiffAnalysisError::ReductionLimitReached(_) => DiffCategory::ReductionLimitReached,
            DiffAnalysisError::ReductionWallClockExceeded(_) => {
                DiffCategory::ReductionWallClockExceeded
            }
        }
    }
}

