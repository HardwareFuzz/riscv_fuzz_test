use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn main() {
    let mut git_states = BTreeMap::new();
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest_dir.join("../.."));
    let research_root = workspace_root.parent().unwrap_or(&workspace_root);
    let cli_root = workspace_root.join("crates/riscv-fuzz-cli");
    let testcase_engine_root = workspace_root.join("crates/riscv-fuzz-testcase-engine");
    let instruction_root = configured_instruction_path(&workspace_root)
        .unwrap_or_else(|| research_root.join("riscv-instruction-crates/riscv-instruction"));
    let instruction_types_root = instruction_root
        .parent()
        .unwrap_or(&instruction_root)
        .join("riscv-instruction-types");
    let instruction_crates_root = instruction_root.parent().unwrap_or(&instruction_root);
    let instruction_schema_root = instruction_crates_root.join("riscv-instruction-schema");
    let instruction_macros_root = instruction_crates_root.join("riscv-instruction-macros");
    let config_root = workspace_root.join("crates/riscv-fuzz-config");
    let toolchain_root = workspace_root.join("crates/riscv-fuzz-toolchain");

    emit_component(
        "CLI_ADAPTER",
        "riscv-fuzz-cli",
        &cli_root,
        &workspace_root,
        &mut git_states,
    );
    emit_component(
        "TESTCASE_ENGINE",
        "riscv-fuzz-testcase-engine",
        &testcase_engine_root,
        &workspace_root,
        &mut git_states,
    );
    emit_component(
        "INSTRUCTION_GENERATOR",
        "riscv-instruction",
        &instruction_root,
        instruction_crates_root,
        &mut git_states,
    );
    emit_component(
        "INSTRUCTION_TYPES",
        "riscv-instruction-types",
        &instruction_types_root,
        instruction_crates_root,
        &mut git_states,
    );
    emit_component(
        "INSTRUCTION_SCHEMA",
        "riscv-instruction-schema",
        &instruction_schema_root,
        instruction_crates_root,
        &mut git_states,
    );
    emit_component(
        "INSTRUCTION_MACROS",
        "riscv-instruction-macros",
        &instruction_macros_root,
        instruction_crates_root,
        &mut git_states,
    );
    emit_component(
        "CONFIG",
        "riscv-fuzz-config",
        &config_root,
        &workspace_root,
        &mut git_states,
    );
    emit_component(
        "TOOLCHAIN",
        "riscv-fuzz-toolchain",
        &toolchain_root,
        &workspace_root,
        &mut git_states,
    );

    watch_if_exists(&workspace_root.join("Cargo.lock"));
    println!(
        "cargo:rustc-env=RISCV_FUZZ_FRAGMENT_ADAPTER_CONTRACT_VERSION=strict-fragment-adapter-v1"
    );
    println!(
        "cargo:rustc-env=RISCV_FUZZ_FRAGMENT_RNG_VERSION=splitmix64-stream-v1+domain-separated-subseed-v1"
    );
    let lock_fingerprint = workspace_root
        .join("Cargo.lock")
        .canonicalize()
        .ok()
        .and_then(|path| std::fs::read(&path).ok())
        .map(|bytes| format!("fnv1a64:{:016x}", fingerprint_bytes(&bytes)))
        .unwrap_or_else(|| "unavailable".to_owned());
    println!("cargo:rustc-env=RISCV_FUZZ_CARGO_LOCK_FINGERPRINT={lock_fingerprint}");
}

fn configured_instruction_path(workspace_root: &Path) -> Option<PathBuf> {
    let config = workspace_root.join(".cargo/config.toml");
    watch_if_exists(&config);
    let content = std::fs::read_to_string(config).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("riscv-instruction =") {
            continue;
        }
        let (_, value) = trimmed.split_once("path =")?;
        let value = value
            .trim()
            .trim_end_matches('}')
            .trim()
            .trim_matches(',')
            .trim();
        let path = value
            .strip_prefix('"')
            .and_then(|value| value.split_once('"').map(|(path, _)| path))
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|value| value.split_once('\'').map(|(path, _)| path))
            })?;
        let path = PathBuf::from(path);
        let path = if path.is_absolute() {
            path
        } else {
            workspace_root.join(path)
        };
        return Some(path.canonicalize().unwrap_or(path));
    }
    None
}

fn emit_component(
    prefix: &str,
    package: &str,
    package_root: &Path,
    git_root: &Path,
    git_states: &mut BTreeMap<PathBuf, (String, String)>,
) {
    let mut files = source_files(package_root);
    if package == "riscv-instruction" {
        // The public facade delegates generated types to a separately cached
        // crate. Include that implementation and its catalog inputs in evidence.
        let root = package_root.parent().unwrap_or(package_root);
        files.extend(source_files(&root.join("riscv-instruction-model")));
        for name in [
            "riscv_instructions.json",
            "riscv_extensions.json",
            "riscv_csrs.json",
        ] {
            let path = root.join("assets").join(name);
            if path.is_file() {
                files.push(path);
            }
        }
        files.sort();
        files.dedup();
    }
    for file in &files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    let fingerprint_root = if package == "riscv-instruction" {
        package_root.parent().unwrap_or(package_root)
    } else {
        package_root
    };
    let source_fingerprint = fingerprint_files(fingerprint_root, &files)
        .map(|fingerprint| format!("fnv1a64:{fingerprint:016x}"))
        .unwrap_or_else(|| "unavailable".to_owned());
    let (revision, dirty) = git_states.entry(git_root.to_path_buf()).or_insert_with(|| {
        watch_git_state(git_root);
        let revision = git_output(git_root, &["rev-parse", "HEAD"])
            .unwrap_or_else(|| "unavailable".to_owned());
        let dirty = git_output(
            git_root,
            &["status", "--porcelain", "--untracked-files=all"],
        )
        .map(|status| (!status.trim().is_empty()).to_string())
        .unwrap_or_else(|| "unavailable".to_owned());
        (revision, dirty)
    });
    let normalized_prefix = format!("RISCV_FUZZ_SOURCE_{prefix}");

    println!("cargo:rustc-env={normalized_prefix}_PACKAGE={package}");
    println!("cargo:rustc-env={normalized_prefix}_REVISION={revision}");
    println!("cargo:rustc-env={normalized_prefix}_WORKTREE_DIRTY={dirty}");
    println!(
        "cargo:rustc-env={normalized_prefix}_FINGERPRINT_ALGORITHM=fnv1a64_over_sorted_source_paths_and_exact_bytes"
    );
    println!("cargo:rustc-env={normalized_prefix}_SOURCE_FINGERPRINT={source_fingerprint}");
    println!(
        "cargo:rustc-env={normalized_prefix}_SOURCE_FILE_COUNT={}",
        files.len()
    );
}

fn source_files(package_root: &Path) -> Vec<PathBuf> {
    if !package_root.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    for name in ["Cargo.toml", "build.rs"] {
        let path = package_root.join(name);
        if path.is_file() {
            files.push(path);
        }
    }
    watch_if_exists(&package_root.join("src"));
    collect_rust_files(&package_root.join("src"), &mut files);
    files.sort();
    files.dedup();
    files
}

fn collect_rust_files(directory: &Path, output: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries = entries.filter_map(Result::ok).collect::<Vec<_>>();
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_rust_files(&path, output);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            output.push(path);
        }
    }
}

fn fingerprint_files(root: &Path, files: &[PathBuf]) -> Option<u64> {
    if files.is_empty() {
        return None;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for path in files {
        let relative = path.strip_prefix(root).unwrap_or(path);
        let relative = relative.to_string_lossy().replace('\\', "/");
        update_hash(&mut hash, &(relative.len() as u64).to_le_bytes());
        update_hash(&mut hash, relative.as_bytes());
        match std::fs::read(path) {
            Ok(bytes) => {
                update_hash(&mut hash, &(bytes.len() as u64).to_le_bytes());
                update_hash(&mut hash, &bytes);
            }
            Err(_) => return None,
        }
    }
    Some(hash)
}

fn fingerprint_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    update_hash(&mut hash, bytes);
    hash
}

fn update_hash(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

// Cargo considers a nonexistent rerun-if-changed input dirty on EVERY build.
// Optional local configuration and unavailable source trees must not be emitted.
fn watch_if_exists(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn watch_git_state(root: &Path) {
    let Some(paths) = git_output(
        root,
        &[
            "rev-parse",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
        ],
    ) else {
        return;
    };
    let mut paths = paths.lines();
    let Some(git_dir) = paths.next().map(PathBuf::from) else {
        return;
    };
    let common_dir = paths
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| git_dir.clone());
    let head = git_dir.join("HEAD");
    watch_if_exists(&head);
    watch_if_exists(&git_dir.join("index"));
    if let Ok(contents) = std::fs::read_to_string(head) {
        if let Some(reference) = contents.trim().strip_prefix("ref: ") {
            let reference = common_dir.join(reference);
            if reference.exists() {
                watch_if_exists(&reference);
            } else {
                watch_if_exists(&common_dir.join("packed-refs"));
            }
        }
    }
}

fn git_output(root: &Path, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("git")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
}
