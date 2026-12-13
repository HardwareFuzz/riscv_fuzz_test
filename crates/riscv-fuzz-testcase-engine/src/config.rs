use std::{
    fs, io,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use thiserror::Error;
use toml::Value;

use crate::testcase::TestCaseConfig;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("failed to parse TOML {path}: {source}")]
    ParseToml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },

    #[error("testcase config {path} must contain a [testcase_config] table")]
    MissingTestCaseTable { path: PathBuf },

    #[error(
        "testcase config {path} must explicitly set [testcase_config].unaligned_access_required to true or false"
    )]
    MissingUnalignedAccessRequired { path: PathBuf },

    #[error("testcase config {path} must contain [testcase_config].hart_config")]
    MissingHartConfig { path: PathBuf },
}

#[derive(Debug, Clone, Deserialize)]
struct TestCaseConfigFile {
    testcase_config: TestCaseConfig,
}

pub fn load_testcase_config(path: &Path) -> Result<TestCaseConfig, ConfigError> {
    let content = fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    parse_testcase_config_toml(&content, path)
}

pub fn parse_testcase_config_toml(
    content: &str,
    source_path: impl AsRef<Path>,
) -> Result<TestCaseConfig, ConfigError> {
    let source_path = source_path.as_ref().to_path_buf();
    let value: Value = toml::from_str(content).map_err(|source| ConfigError::ParseToml {
        path: source_path.clone(),
        source,
    })?;
    let testcase_table = value
        .get("testcase_config")
        .and_then(Value::as_table)
        .ok_or_else(|| ConfigError::MissingTestCaseTable {
            path: source_path.clone(),
        })?;

    if !testcase_table.contains_key("unaligned_access_required") {
        return Err(ConfigError::MissingUnalignedAccessRequired { path: source_path });
    }

    if !testcase_table.contains_key("hart_config") {
        return Err(ConfigError::MissingHartConfig {
            path: source_path.clone(),
        });
    }

    let parsed: TestCaseConfigFile =
        value
            .try_into()
            .map_err(|source: toml::de::Error| ConfigError::ParseToml {
                path: source_path.clone(),
                source,
            })?;

    Ok(parsed.testcase_config)
}

