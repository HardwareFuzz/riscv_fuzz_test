use std::{collections::HashMap, path::PathBuf, time::Duration};

use serde::Deserialize;
use thiserror::Error;

use crate::{
    error::GenerationError,
    execution_output::ExecutionContextOutput,
    riscv_impls::RiscVImpl,
    riscv_impls_vec::{GeneratedTestCase, TestCaseConfig},
};

#[derive(Debug, Clone)]
pub struct DiffAnalysisConfig {
    pub testcase_config: TestCaseConfig,
    pub run_root: PathBuf,
    pub max_iterations: Option<usize>,
    pub history_min_test_threshold: Option<usize>,
    pub impl_timeouts: HashMap<RiscVImpl, Duration>,
    pub emit_execution_output_json: bool,
    pub emit_execution_report_md: bool,
}

/// Diff-analysis settings that do not include the output directory.
#[derive(Debug, Clone, Deserialize)]
pub struct DiffAnalysisSettings {
    pub testcase_config: TestCaseConfig,
    pub max_iterations: Option<usize>,
    #[serde(default)]
    pub history_min_test_threshold: Option<usize>,
    #[serde(default)]
    pub impl_timeout_secs: HashMap<RiscVImpl, u64>,
    #[serde(default)]
    pub emit_execution_output_json: bool,
    #[serde(default)]
    pub emit_execution_report_md: bool,
}

impl DiffAnalysisSettings {
    pub fn with_run_root(&self, run_root: PathBuf) -> DiffAnalysisConfig {
        let impl_timeouts = self
            .impl_timeout_secs
            .iter()
            .map(|(impl_ref, secs)| (*impl_ref, Duration::from_secs(*secs)))
            .collect();
        DiffAnalysisConfig {
            testcase_config: self.testcase_config.clone(),
            run_root,
            max_iterations: self.max_iterations,
            history_min_test_threshold: self.history_min_test_threshold,
            impl_timeouts,
            emit_execution_output_json: self.emit_execution_output_json,
            emit_execution_report_md: self.emit_execution_report_md,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiffAnalysisResult {
    pub initial_testcase: GeneratedTestCase,
    pub final_testcase: GeneratedTestCase,
    pub final_outputs: HashMap<RiscVImpl, ExecutionContextOutput>,
    pub exception_removal_rounds: usize,
    pub write_removal_rounds: usize,
    pub output_root: PathBuf,
}

#[derive(Debug, Error)]
pub enum DiffAnalysisError {
    #[error("testcase generation failed: {0}")]
    TestcaseGeneration(#[from] GenerationError),
    #[error("execution failed: {0}")]
    Execution(#[source] Box<dyn std::error::Error>),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization failed: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("report generation failed: {0}")]
    Report(#[source] Box<dyn std::error::Error>),
    #[error("missing instructions for implementation {impl_name}")]
    MissingInstructions { impl_name: String },
    #[error("test instruction count mismatch: {details}")]
    TestInstructionCountMismatch { details: String },
    #[error("history minimization failed: {reason}")]
    HistoryMinimizationFailure { reason: String },
    #[error("initialization mismatch at instruction {instruction_index}: {details}")]
    InitializationMismatch {
        instruction_index: usize,
        details: String,
    },
    #[error("maximum iteration limit {0} reached without convergence")]
    IterationLimitReached(usize),
}
