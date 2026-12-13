pub mod artifact_io;
pub mod amo_encoding;
pub mod build_elf;
pub mod context_extract;
pub mod csr_encoding;
pub mod coverage;
pub mod error;
pub mod execution_context;
pub mod fragment_code;
pub mod mabi;
pub mod march;
pub mod prepared_execution;
pub mod testcase_size;
pub mod trace_instruction;
pub mod tracer;
pub mod zacas_encoding;

pub use artifact_io::{
    ArtifactIoError, ensure_parent_dir, write_binary_file, write_json_pretty, write_string_file,
};
pub use amo_encoding::{
    ExcludedFinalElfAmoSite, FinalElfAmoEncodingReport, FinalElfAmoEncodingSite,
    verify_fragment_amo_catalog_fields,
};
pub use zacas_encoding::{
    ExcludedFinalElfZacasSite, FinalElfZacasEncodingReport, FinalElfZacasEncodingSite,
    verify_fragment_zacas_catalog_fields,
};
pub use context_extract::{ContextExtractionError, RegexError};
pub use csr_encoding::{
    ExcludedFinalElfCsrSite, FinalElfCsrEncodingReport, FinalElfCsrEncodingSite,
    verify_final_elf_csr_catalog_fields,
};
pub use execution_context::{
    ContextBuildError, ExecutionArtifactError, TimelineRenderError, build_execution_context_output,
    build_execution_context_output_with_memory_observation_regions,
    build_execution_context_output_with_memory_observation_regions_and_initial_memory,
    build_partial_execution_context_output,
    build_partial_execution_context_output_with_memory_observation_regions,
    build_partial_execution_context_output_with_memory_observation_regions_and_initial_memory,
    emit_raw_execution_artifacts, generate_execution_report, generate_execution_report_json,
    generate_execution_timeline_svg_from_output, write_raw_execution_output_json,
};
pub use prepared_execution::{
    PREPARED_ELF_PROVIDER_HANDLE, PREPARED_IMAGE_FINGERPRINT_ALGORITHM,
    commit_prepared_elf, exact_file_fingerprint, open_committed_elf, prepared_image_path,
};
pub use fragment_code::{
    FragmentCodeArtifactError, assemble_fragment_code_versions,
    assemble_fragment_code_versions_for_size, assemble_randomized_fragment_code_versions,
    reassemble_fragment_code_versions_from_sources,
};
pub use tracer::{
    DynamicInstructionRecord, DynamicTraceBuildError, ExcludedFinalElfBaseBranchSite,
    ExcludedFinalElfCatalogPatternSite,
    ExcludedFinalElfCboSite,
    ExcludedFinalElfIntegerRTypeSite, ExcludedFinalElfJalSite,
    ExcludedFinalElfPrivilegedReturnSite,
    ExcludedFinalElfFixedSystemSite,
    ExcludedFinalElfScalarIntegerMemorySite,
    ExcludedFinalElfSfenceVmaSite,
    ExcludedFinalElfUTypeSite, ExcludedFinalElfVectorConfigurationSite,
    FragmentElfRawBaseBranchSite, FragmentElfRawCatalogPatternSite,
    FragmentElfRawCatalogOperand, FragmentElfRawCsrSite,
    FragmentElfRawIntegerRTypeSite, FragmentElfRawJalSite,
    FragmentElfRawFenceSite, FragmentElfRawScalarFpMemorySite,
    FragmentElfRawCboSite,
    FragmentElfRawSfenceVmaSite,
    FragmentElfRawPrivilegedReturnSite,
    FragmentElfRawFixedSystemSite,
    FragmentElfRawScalarFpRegisterSite, FragmentElfRawScalarIntegerMemorySite,
    FragmentElfRawUTypeSite, FragmentElfRawVectorConfigurationSite,
    FragmentElfVerificationReport, Tracer,
    build_dynamic_hart_execution_output,
    disassembly_symbol_address, filter_hart_output_for_streaming_by_tracer,
    filter_per_hart_output_for_streaming_by_tracer, symbol_address_from_disassembly,
    try_build_dynamic_hart_execution_output, verify_fragment_manifest_against_elf,
    verify_fragment_manifest_against_elf_with_prefix,
    verify_fragment_manifest_against_elf_with_prefix_in_testcase_region,
};
