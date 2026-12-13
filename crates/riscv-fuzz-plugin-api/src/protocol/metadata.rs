use serde::{Deserialize, Serialize};

use crate::{
    CorePluginMetadata, IsaExecutionProfile, IsaExecutionProfileMap, LrScReservationSetStrategy,
    PluginDoctorReport, SyncAtomicPmaDeclaration, UnalignedAccessSupport,
    metadata::CoverageModeSupport,
};

use super::common::{
    decode_extensions, decode_message, encode_extensions, encode_message, pb, required,
};
use super::{plugin_doctor_report_from_proto, plugin_doctor_report_to_proto};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginMetadataRecord {
    pub core_metadata: CorePluginMetadata,
    pub linker_script: String,
    pub doctor_report: PluginDoctorReport,
}

pub(crate) fn encode_plugin_metadata_record(
    record: &PluginMetadataRecord,
) -> Result<Vec<u8>, String> {
    let message = plugin_metadata_to_proto(record)?;
    Ok(encode_message(&message))
}

pub(crate) fn decode_plugin_metadata_record(bytes: &[u8]) -> Result<PluginMetadataRecord, String> {
    let message: pb::PluginMetadataRecord = decode_message(bytes, "plugin metadata")?;
    plugin_metadata_from_proto(message)
}

fn plugin_metadata_to_proto(
    record: &PluginMetadataRecord,
) -> Result<pb::PluginMetadataRecord, String> {
    Ok(pb::PluginMetadataRecord {
        core_metadata: Some(core_metadata_to_proto(&record.core_metadata)?),
        linker_script: record.linker_script.clone(),
        doctor_report: Some(plugin_doctor_report_to_proto(&record.doctor_report)),
    })
}

fn plugin_metadata_from_proto(
    message: pb::PluginMetadataRecord,
) -> Result<PluginMetadataRecord, String> {
    let core_metadata = core_metadata_from_proto(required(
        message.core_metadata,
        "plugin metadata.core_metadata",
    )?)?;
    let doctor_report = message
        .doctor_report
        .map(plugin_doctor_report_from_proto)
        .transpose()?
        .unwrap_or_else(|| PluginDoctorReport::empty(core_metadata.core_id.clone()));

    Ok(PluginMetadataRecord {
        core_metadata,
        linker_script: message.linker_script,
        doctor_report,
    })
}

fn core_metadata_to_proto(metadata: &CorePluginMetadata) -> Result<pb::CorePluginMetadata, String> {
    Ok(pb::CorePluginMetadata {
        core_id: metadata.core_id.clone(),
        isa_profiles: Some(isa_profile_map_to_proto(&metadata.isa_profiles)?),
        program_mem_range: Some(pb::ProgramMemoryRange {
            start: metadata.program_mem_range.0,
            end: metadata.program_mem_range.1,
        }),
        strict_multihart_facts: metadata
            .strict_multihart_facts
            .as_ref()
            .map(strict_multihart_facts_to_proto),
    })
}

fn core_metadata_from_proto(message: pb::CorePluginMetadata) -> Result<CorePluginMetadata, String> {
    let program_mem_range = required(message.program_mem_range, "core metadata.program_mem_range")?;
    Ok(CorePluginMetadata {
        core_id: message.core_id,
        isa_profiles: isa_profile_map_from_proto(required(
            message.isa_profiles,
            "core metadata.isa_profiles",
        )?)?,
        program_mem_range: (program_mem_range.start, program_mem_range.end),
        strict_multihart_facts: message
            .strict_multihart_facts
            .map(strict_multihart_facts_from_proto)
            .transpose()?,
    })
}

fn strict_multihart_facts_to_proto(
    facts: &crate::metadata::StrictMultihartExecutionFacts,
) -> pb::StrictMultihartExecutionFacts {
    pb::StrictMultihartExecutionFacts {
        ordinary_ram_ranges: facts
            .ordinary_ram_ranges
            .iter()
            .map(|(start, end)| pb::ProgramMemoryRange {
                start: *start,
                end: *end,
            })
            .collect(),
        machine_mode_at_target_entry: facts.machine_mode_at_target_entry,
        machine_interrupts_disabled_at_target_entry: facts
            .machine_interrupts_disabled_at_target_entry,
        shared_main_memory_coherent: facts.shared_main_memory_coherent,
        extended_state: facts.extended_state.as_ref().map(|facts| {
            pb::ExtendedStateObservationFacts {
                complete_fp_register_writes: facts.complete_fp_register_writes,
                complete_fp_csr_writes: facts.complete_fp_csr_writes,
                fp_width_from_isa: facts.fp_width_from_isa,
                fp_state_enabled_at_target_entry: facts.fp_state_enabled_at_target_entry,
                fp_status_dirty_at_target_entry: facts.fp_status_dirty_at_target_entry,
                complete_vector_register_writes: facts.complete_vector_register_writes,
                complete_vector_csr_writes: facts.complete_vector_csr_writes,
                vector_width_bits: facts.vector_width_bits,
                vector_element_width_bits: facts.vector_element_width_bits.map(u32::from),
                vector_state_enabled_at_target_entry: facts.vector_state_enabled_at_target_entry,
                vector_status_dirty_at_target_entry: facts.vector_status_dirty_at_target_entry,
            }
        }),
        system_environment: facts.system_environment.as_ref().map(|facts| {
            pb::FragmentSystemEnvironmentFacts {
                profile_json: facts.profile_json.clone(),
                complete_architectural_effects: facts.complete_architectural_effects,
                dynamic_code_retirement: facts.dynamic_code_retirement,
                expected_trap_trace: facts.expected_trap_trace,
                handler_effects_visible: facts.handler_effects_visible,
                environment_restore: facts.environment_restore,
                architectural_memory_address_domain: facts.architectural_memory_address_domain.map(
                    |domain| match domain {
                        crate::ArchitecturalMemoryAddressDomain::Virtual => "virtual".to_string(),
                        crate::ArchitecturalMemoryAddressDomain::Physical => "physical".to_string(),
                    },
                ),
                supervisor_mode_at_target_entry: facts.supervisor_mode_at_target_entry,
                fixed_satp_at_target_entry: facts.fixed_satp_at_target_entry,
                supervisor_interrupts_disabled_at_target_entry: facts
                    .supervisor_interrupts_disabled_at_target_entry,
            }
        }),
        complete_trap_csr_write_events: facts.complete_trap_csr_write_events,
        trap_handler_establishes_recovery_baseline: facts
            .trap_handler_establishes_recovery_baseline,
        complete_trap_csr_readback_events: facts.complete_trap_csr_readback_events,
    }
}

fn strict_multihart_facts_from_proto(
    message: pb::StrictMultihartExecutionFacts,
) -> Result<crate::metadata::StrictMultihartExecutionFacts, String> {
    let facts = crate::metadata::StrictMultihartExecutionFacts {
        ordinary_ram_ranges: message
            .ordinary_ram_ranges
            .into_iter()
            .map(|range| (range.start, range.end))
            .collect(),
        machine_mode_at_target_entry: message.machine_mode_at_target_entry,
        machine_interrupts_disabled_at_target_entry: message
            .machine_interrupts_disabled_at_target_entry,
        shared_main_memory_coherent: message.shared_main_memory_coherent,
        extended_state: message
            .extended_state
            .map(|facts| {
                Ok::<_, String>(crate::ExtendedStateObservationFacts {
                    complete_fp_register_writes: facts.complete_fp_register_writes,
                    complete_fp_csr_writes: facts.complete_fp_csr_writes,
                    fp_width_from_isa: facts.fp_width_from_isa,
                    fp_state_enabled_at_target_entry: facts.fp_state_enabled_at_target_entry,
                    fp_status_dirty_at_target_entry: facts.fp_status_dirty_at_target_entry,
                    complete_vector_register_writes: facts.complete_vector_register_writes,
                    complete_vector_csr_writes: facts.complete_vector_csr_writes,
                    vector_width_bits: facts.vector_width_bits,
                    vector_element_width_bits: facts
                        .vector_element_width_bits
                        .map(|bits| {
                            u16::try_from(bits).map_err(|_| "provider ELEN exceeds u16".to_string())
                        })
                        .transpose()?,
                    vector_state_enabled_at_target_entry: facts
                        .vector_state_enabled_at_target_entry,
                    vector_status_dirty_at_target_entry: facts
                        .vector_status_dirty_at_target_entry,
                })
            })
            .transpose()?,
        system_environment: message
            .system_environment
            .map(|facts| {
                Ok::<_, String>(crate::FragmentSystemEnvironmentFacts {
                    profile_json: facts.profile_json,
                    complete_architectural_effects: facts.complete_architectural_effects,
                    dynamic_code_retirement: facts.dynamic_code_retirement,
                    expected_trap_trace: facts.expected_trap_trace,
                    handler_effects_visible: facts.handler_effects_visible,
                    environment_restore: facts.environment_restore,
                    architectural_memory_address_domain: facts
                        .architectural_memory_address_domain
                        .map(|domain| match domain.as_str() {
                            "virtual" => Ok(crate::ArchitecturalMemoryAddressDomain::Virtual),
                            "physical" => Ok(crate::ArchitecturalMemoryAddressDomain::Physical),
                            _ => Err(format!(
                                "unknown architectural store address domain `{domain}`"
                            )),
                        })
                        .transpose()?,
                    supervisor_mode_at_target_entry: facts.supervisor_mode_at_target_entry,
                    fixed_satp_at_target_entry: facts.fixed_satp_at_target_entry,
                    supervisor_interrupts_disabled_at_target_entry: facts
                        .supervisor_interrupts_disabled_at_target_entry,
                })
            })
            .transpose()?,
        complete_trap_csr_write_events: message.complete_trap_csr_write_events,
        trap_handler_establishes_recovery_baseline: message
            .trap_handler_establishes_recovery_baseline,
        complete_trap_csr_readback_events: message.complete_trap_csr_readback_events,
    };
    if !facts.is_well_formed() {
        return Err(
            "core metadata.strict_multihart_facts contains malformed or overlapping RAM ranges"
                .to_string(),
        );
    }
    Ok(facts)
}

fn isa_profile_map_to_proto(
    profiles: &IsaExecutionProfileMap,
) -> Result<pb::IsaExecutionProfileMap, String> {
    Ok(pb::IsaExecutionProfileMap {
        rv32: Some(isa_profile_to_proto(&profiles.rv32)?),
        rv64: Some(isa_profile_to_proto(&profiles.rv64)?),
    })
}

fn isa_profile_map_from_proto(
    message: pb::IsaExecutionProfileMap,
) -> Result<IsaExecutionProfileMap, String> {
    Ok(IsaExecutionProfileMap {
        rv32: isa_profile_from_proto(required(message.rv32, "isa profile map.rv32")?)?,
        rv64: isa_profile_from_proto(required(message.rv64, "isa profile map.rv64")?)?,
    })
}

fn isa_profile_to_proto(profile: &IsaExecutionProfile) -> Result<pb::IsaExecutionProfile, String> {
    Ok(pb::IsaExecutionProfile {
        supported: profile.supported,
        supports_dual_hart: profile.supports_dual_hart,
        max_hart_count: profile.effective_max_hart_count(),
        coverage_mode_support: Some(pb::CoverageModeSupport {
            off: profile.coverage_mode_support.off,
            light: profile.coverage_mode_support.light,
            full: profile.coverage_mode_support.full,
        }),
        unaligned_access_support: Some(pb::UnalignedAccessSupport {
            aligned: profile.unaligned_access_support.aligned,
            unaligned: profile.unaligned_access_support.unaligned,
        }),
        extensions: Some(encode_extensions(&profile.extensions)?),
        lr_sc_reservation_set_strategy: match profile.lr_sc_reservation_set_strategy {
            LrScReservationSetStrategy::Unknown => pb::LrScReservationSetStrategy::Unknown as i32,
            LrScReservationSetStrategy::ExactAccess => {
                pb::LrScReservationSetStrategy::ExactAccess as i32
            }
            LrScReservationSetStrategy::NaturallyAligned64Bytes => {
                pb::LrScReservationSetStrategy::NaturallyAligned64Bytes as i32
            }
            LrScReservationSetStrategy::NaturallyAligned128Bytes => {
                pb::LrScReservationSetStrategy::NaturallyAligned128Bytes as i32
            }
        },
        sync_atomic_pma: profile.sync_atomic_pma.as_ref().map(|declaration| {
            pb::SyncAtomicPmaDeclaration {
                ram_ranges: declaration
                    .ram_ranges
                    .iter()
                    .map(|(start, end)| pb::SyncAtomicPmaRange {
                        start: *start,
                        end: *end,
                    })
                    .collect(),
                widths_bytes: declaration
                    .widths_bytes
                    .iter()
                    .map(|width| u32::from(*width))
                    .collect(),
                supports_lrsc: declaration.supports_lrsc,
                supports_cas: declaration.supports_cas,
            }
        }),
    })
}

fn isa_profile_from_proto(message: pb::IsaExecutionProfile) -> Result<IsaExecutionProfile, String> {
    Ok(IsaExecutionProfile {
        supported: message.supported,
        supports_dual_hart: message.supports_dual_hart,
        max_hart_count: message.max_hart_count,
        coverage_mode_support: coverage_mode_support_from_proto(required(
            message.coverage_mode_support,
            "isa profile.coverage_mode_support",
        )?),
        unaligned_access_support: unaligned_access_support_from_proto(required(
            message.unaligned_access_support,
            "isa profile.unaligned_access_support",
        )?),
        lr_sc_reservation_set_strategy: match pb::LrScReservationSetStrategy::try_from(
            message.lr_sc_reservation_set_strategy,
        )
        .map_err(|_| {
            format!(
                "unknown LR/SC reservation-set strategy {}",
                message.lr_sc_reservation_set_strategy
            )
        })? {
            pb::LrScReservationSetStrategy::Unknown => LrScReservationSetStrategy::Unknown,
            pb::LrScReservationSetStrategy::ExactAccess => LrScReservationSetStrategy::ExactAccess,
            pb::LrScReservationSetStrategy::NaturallyAligned64Bytes => {
                LrScReservationSetStrategy::NaturallyAligned64Bytes
            }
            pb::LrScReservationSetStrategy::NaturallyAligned128Bytes => {
                LrScReservationSetStrategy::NaturallyAligned128Bytes
            }
        },
        sync_atomic_pma: message
            .sync_atomic_pma
            .map(|declaration| {
                let widths_bytes = declaration
                    .widths_bytes
                    .into_iter()
                    .map(|width| {
                        u8::try_from(width)
                            .map_err(|_| format!("atomic PMA width {width} does not fit in u8"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok::<SyncAtomicPmaDeclaration, String>(SyncAtomicPmaDeclaration {
                    ram_ranges: declaration
                        .ram_ranges
                        .into_iter()
                        .map(|range| (range.start, range.end))
                        .collect(),
                    widths_bytes,
                    supports_lrsc: declaration.supports_lrsc,
                    supports_cas: declaration.supports_cas,
                })
            })
            .transpose()?,
        extensions: decode_extensions(message.extensions, "isa profile.extensions")?,
    })
}

fn coverage_mode_support_from_proto(message: pb::CoverageModeSupport) -> CoverageModeSupport {
    CoverageModeSupport {
        off: message.off,
        light: message.light,
        full: message.full,
    }
}

fn unaligned_access_support_from_proto(
    message: pb::UnalignedAccessSupport,
) -> UnalignedAccessSupport {
    UnalignedAccessSupport {
        aligned: message.aligned,
        unaligned: message.unaligned,
    }
}
