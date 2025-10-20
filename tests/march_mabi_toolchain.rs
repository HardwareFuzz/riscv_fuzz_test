use std::path::PathBuf;
use std::process::Command;

use riscv_fuzz_test::isa_base::ISABase;
use riscv_fuzz_test::riscv_impls::RiscVImpl;
use strum::IntoEnumIterator;
use tempfile::Builder as TempFileBuilder;

#[test]
fn march_mabi_are_accepted_by_gnu_toolchain() -> Result<(), Box<dyn std::error::Error>> {
    let minimal_c: PathBuf =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/minimal.c");
    assert!(minimal_c.exists(), "missing test fixture: {:?}", minimal_c);

    let gcc_path = which::which("riscv64-unknown-elf-gcc")
        .expect("required toolchain `riscv64-unknown-elf-gcc` not found in PATH");

    let combos: Vec<(RiscVImpl, ISABase)> = RiscVImpl::iter()
        .flat_map(|riscv_impl| {
            riscv_impl
                .supported_isa_bases()
                .into_iter()
                .map(move |isa_base| (riscv_impl, isa_base))
        })
        .collect();

    let expected_total = combos.len();
    assert!(
        expected_total > 0,
        "no RISC-V implementation / ISA base combinations found"
    );

    let mut attempted_total = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for (riscv_impl, isa_base) in combos {
        let ext = riscv_impl.extension_map();
        let march = ext.build_march(&isa_base).unwrap_or_else(|err| {
            panic!(
                "failed to build march for {:?}/{:?}: {}",
                riscv_impl, isa_base, err
            )
        });
        let mabi = ext.build_mabi(&isa_base).unwrap_or_else(|err| {
            panic!(
                "failed to build mabi for {:?}/{:?}: {}",
                riscv_impl, isa_base, err
            )
        });

        let obj_file = TempFileBuilder::new().suffix(".o").tempfile()?;
        let output = Command::new(&gcc_path)
            .arg("-c")
            .arg(&minimal_c)
            .arg(format!("-march={}", march))
            .arg(format!("-mabi={}", mabi))
            .arg("-o")
            .arg(obj_file.path())
            .output()?;

        attempted_total += 1;

        if output.status.success() {
            continue;
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!(
            "GNU toolchain rejected combination: {:?}/{:?} march={} mabi={}",
            riscv_impl, isa_base, march, mabi
        );
        if !stdout.trim().is_empty() {
            eprintln!("  stdout: {}", stdout.trim());
        }
        if !stderr.trim().is_empty() {
            eprintln!("  stderr: {}", stderr.trim());
        }

        failures.push(format!(
            "{riscv_impl:?}/{isa_base:?}: march={march} mabi={mabi}\nstdout: {}\nstderr: {}",
            stdout.trim(),
            stderr.trim()
        ));
    }

    assert_eq!(
        attempted_total, expected_total,
        "expected to attempt {expected_total} combinations, attempted {attempted_total}"
    );

    if !failures.is_empty() {
        let mut msg = String::from("GNU toolchain rejected the following combinations:\n");
        for failure in &failures {
            msg.push_str(failure);
            msg.push_str("\n---\n");
        }
        panic!("{msg}");
    }

    Ok(())
}

// #[test]
// fn riscv_impl_pair_extension_map_is_intersection() {
//     for r1 in RiscVImpl::iter() {
//         for r2 in RiscVImpl::iter() {
//             let pair = RiscVImplPair { r1, r2 };
//             let ext1 = r1.extension_map();
//             let ext2 = r2.extension_map();

//             let expected_rv32: Vec<_> = {
//                 let rv32_1 = &ext1.rv32;
//                 let rv32_2 = &ext2.rv32;
//                 rv32_1
//                     .iter()
//                     .cloned()
//                     .filter(|ext| rv32_2.contains(ext))
//                     .collect()
//             };
//             let expected_rv64: Vec<_> = {
//                 let rv64_1 = &ext1.rv64;
//                 let rv64_2 = &ext2.rv64;
//                 rv64_1
//                     .iter()
//                     .cloned()
//                     .filter(|ext| rv64_2.contains(ext))
//                     .collect()
//             };

//             let actual = pair.extension_map();

//             assert_eq!(
//                 actual.rv32, expected_rv32,
//                 "rv32 extension mismatch for pair {:?}/{:?}",
//                 r1, r2
//             );
//             assert_eq!(
//                 actual.rv64, expected_rv64,
//                 "rv64 extension mismatch for pair {:?}/{:?}",
//                 r1, r2
//             );
//         }
//     }
// }
