fn main() {
    // Without explicit inputs Cargo scans the entire package, including logs
    // and generated files, and reruns protoc on unrelated source changes.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=proto");
    println!("cargo:rerun-if-env-changed=PROTOC_INCLUDE");
    if let Some(include) = std::env::var_os("PROTOC_INCLUDE") {
        println!(
            "cargo:rerun-if-changed={}",
            std::path::Path::new(&include).display()
        );
    }

    let protoc =
        protoc_bin_vendored::protoc_bin_path().expect("failed to locate vendored protoc binary");

    let mut config = prost_build::Config::new();
    config.protoc_executable(protoc);
    config.include_file("protocol_generated.rs");
    config.protoc_arg("--experimental_allow_proto3_optional");
    config
        .compile_protos(&["proto/plugin.proto"], &["proto"])
        .expect("failed to compile plugin protocol schema");
}
