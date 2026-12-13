use std::path::Path;

use riscv_fuzz_toolchain::write_string_file;
use serde::Serialize;

use crate::types::DiffAnalysisError;

pub(crate) fn write_string_report(path: &Path, content: String) -> Result<(), DiffAnalysisError> {
    write_string_file(path, content)?;
    Ok(())
}

pub(crate) fn write_json_report<T: Serialize + ?Sized>(
    path: &Path,
    value: &T,
) -> Result<(), DiffAnalysisError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(path)?;
    serde_json::to_writer_pretty(file, value)?;
    Ok(())
}

pub(crate) fn json_sidecar_path(path: &Path) -> std::path::PathBuf {
    path.with_extension("json")
}
