//! Bounded N-hart termination stress for the typed shared-memory catalog.
//!
//! The existing two-hart exit-stress runner remains the detailed regression
//! anchor.  This module adds a deterministic 2/3/4/5/8-hart capsule that
//! reuses the same typed target generator and exact extension-set contract.
//! It deliberately checks liveness only: target retirement, per-hart marker,
//! bounded rendezvous and the sole `tohost=1` write.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;

use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
use riscv_instruction::march_util::lookup_instruction_metadata;
use riscv_instruction_schema::MemoryConcurrencyClass;
use riscv_instruction_types::{
    MultihartAliasRelation, MultihartMemoryLayoutContract, MultihartMemoryObject,
    MultihartMemoryOwnership, MultihartPmaDomain,
};
use serde::{Deserialize, Serialize};

use super::{
    Args, CatalogAuditPlan, CatalogAuditStatus, CatalogInstructionAuditPlan,
    CatalogVariantAuditPlan, FROZEN_UNIFIED_DB_COMMIT, ISABase, MINIMAL_LINKER_SCRIPT,
    MultiHartExitStressStatus, artifact_paths, build_elf_with_extensions, dependency_error,
    derive_sweep_root_seed, disassembly_label_address, exact_runtime_extensions,
    generate_multi_hart_exit_target, io_error, is_multi_hart_exit_stress_eligible,
    run_multihart_spike_with_limit, spike_log_has_illegal_instruction,
    spike_log_has_successful_tohost_store, write_json, write_multihart_spike_command_with_limit,
};

/// Keep the N-way capsule finite even when one hart never reaches its start
/// flag.  The external wall-clock timeout remains a second independent guard.
const N_WAY_WAIT_BUDGET: u64 = 2_048;
// Four runnable harts plus secondary WFI park loops need more scheduling room
// than the compact two-hart stress capsule.  The local 2,048-iteration
// countdown remains the primary liveness bound; this is only a second guard.
const N_WAY_INSTRUCTION_LIMIT: u64 = 100_000;
const DEFAULT_N_WAY_HART_COUNTS: [usize; 5] = [2, 3, 4, 5, 8];
const DEFAULT_N_WAY_EPOCH_COUNTS: [usize; 4] = [1, 2, 4, 8];

/// Value domains used by the N-way liveness capsules.  These values are
/// deliberately selected independently from the catalog generator's normal
/// seed: a shared object and every hart's data/compare register therefore
/// receive reproducible boundary patterns without changing a typed opcode or
/// making the target's result a completion condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum NWayValuePattern {
    Zero,
    One,
    AllOnes,
    MinSigned,
    MaxSigned,
    Alternating,
    HighBitAndOne,
    SparseBit,
    SeededEntropy,
    ByteLaneSentinel,
    Aba,
    HartTagged,
    WalkingOne,
    WalkingZero,
    DenseBits,
    AbaTriplet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
enum NWayScheduleShape {
    Synchronized,
    AscendingSkew,
    DescendingSkew,
    AlternatingEdges,
    BurstByHart,
    Wavefront,
    Convoy,
    BarrierSkew,
    ClusterFirst,
    RoundRobin,
    PairwisePingPong,
    ProducerFirst,
    ConsumerFirst,
    LateJoin,
    EarlyExit,
    OwnerRotation,
    BoundedShuffle,
    EpochStagger,
    FanOutFanIn,
    RelayWave,
    Seeded,
}

impl NWayScheduleShape {
    const fn name(self) -> &'static str {
        match self {
            Self::Synchronized => "synchronized",
            Self::AscendingSkew => "ascending-skew",
            Self::DescendingSkew => "descending-skew",
            Self::AlternatingEdges => "alternating-edges",
            Self::BurstByHart => "burst-by-hart",
            Self::Wavefront => "wavefront",
            Self::Convoy => "convoy",
            Self::BarrierSkew => "barrier-skew",
            Self::ClusterFirst => "cluster-first",
            Self::RoundRobin => "round-robin",
            Self::PairwisePingPong => "pairwise-ping-pong",
            Self::ProducerFirst => "producer-first",
            Self::ConsumerFirst => "consumer-first",
            Self::LateJoin => "late-join",
            Self::EarlyExit => "early-exit",
            Self::OwnerRotation => "owner-rotation",
            Self::BoundedShuffle => "bounded-shuffle",
            Self::EpochStagger => "epoch-stagger",
            Self::FanOutFanIn => "fan-out-fan-in",
            Self::RelayWave => "relay-wave",
            Self::Seeded => "seeded",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "synchronized" | "sync" => Some(Self::Synchronized),
            "ascending-skew" | "ascending" => Some(Self::AscendingSkew),
            "descending-skew" | "descending" => Some(Self::DescendingSkew),
            "alternating-edges" | "alternating" => Some(Self::AlternatingEdges),
            "burst-by-hart" | "burst" => Some(Self::BurstByHart),
            "wavefront" | "wave" => Some(Self::Wavefront),
            "convoy" => Some(Self::Convoy),
            "barrier-skew" | "barrier" => Some(Self::BarrierSkew),
            "cluster-first" | "cluster" => Some(Self::ClusterFirst),
            "round-robin" | "roundrobin" | "rr" => Some(Self::RoundRobin),
            "pairwise-ping-pong" | "pairwise" | "ping-pong" => Some(Self::PairwisePingPong),
            "producer-first" | "producer" => Some(Self::ProducerFirst),
            "consumer-first" | "consumer" => Some(Self::ConsumerFirst),
            "late-join" | "late" => Some(Self::LateJoin),
            "early-exit" | "early" => Some(Self::EarlyExit),
            "owner-rotation" | "owner" | "rotation" => Some(Self::OwnerRotation),
            "bounded-shuffle" | "shuffle" | "bounded-random" => Some(Self::BoundedShuffle),
            "epoch-stagger" | "stagger" => Some(Self::EpochStagger),
            "fan-out-fan-in" | "fanout-fanin" | "fanin" => Some(Self::FanOutFanIn),
            "relay-wave" | "relay" => Some(Self::RelayWave),
            "seeded" | "jitter" | "random" => Some(Self::Seeded),
            _ => None,
        }
    }
}

impl NWayValuePattern {
    const DEFAULT: [Self; 7] = [
        Self::Zero,
        Self::AllOnes,
        Self::Alternating,
        Self::HighBitAndOne,
        Self::ByteLaneSentinel,
        Self::Aba,
        Self::HartTagged,
    ];

    const ALL: [Self; 16] = [
        Self::Zero,
        Self::One,
        Self::AllOnes,
        Self::MinSigned,
        Self::MaxSigned,
        Self::Alternating,
        Self::HighBitAndOne,
        Self::SparseBit,
        Self::SeededEntropy,
        Self::ByteLaneSentinel,
        Self::Aba,
        Self::HartTagged,
        Self::WalkingOne,
        Self::WalkingZero,
        Self::DenseBits,
        Self::AbaTriplet,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::One => "one",
            Self::AllOnes => "all-ones",
            Self::MinSigned => "min-signed",
            Self::MaxSigned => "max-signed",
            Self::Alternating => "alternating",
            Self::HighBitAndOne => "high-bit-and-one",
            Self::SparseBit => "sparse-bit",
            Self::SeededEntropy => "seeded-entropy",
            Self::ByteLaneSentinel => "byte-lane-sentinel",
            Self::Aba => "aba",
            Self::HartTagged => "hart-tagged",
            Self::WalkingOne => "walking-one",
            Self::WalkingZero => "walking-zero",
            Self::DenseBits => "dense-bits",
            Self::AbaTriplet => "aba-triplet",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "zero" | "0" => Some(Self::Zero),
            "one" | "1" => Some(Self::One),
            "all-ones" | "all_ones" | "ones" | "2" => Some(Self::AllOnes),
            "min-signed" | "min_signed" | "min" | "3" => Some(Self::MinSigned),
            "max-signed" | "max_signed" | "max" | "4" => Some(Self::MaxSigned),
            "alternating" | "alt" | "5" => Some(Self::Alternating),
            "high-bit-and-one" | "high_bit_and_one" | "high" | "6" => Some(Self::HighBitAndOne),
            "sparse-bit" | "sparse_bit" | "sparse" | "7" => Some(Self::SparseBit),
            "seeded-entropy" | "seeded_entropy" | "seeded" | "8" => Some(Self::SeededEntropy),
            "byte-lane-sentinel" | "byte_lane_sentinel" | "lanes" | "9" => {
                Some(Self::ByteLaneSentinel)
            }
            "aba" | "10" => Some(Self::Aba),
            "hart-tagged" | "hart_tagged" | "hart" | "11" => Some(Self::HartTagged),
            "walking-one" | "walking_one" | "walk-one" | "12" => Some(Self::WalkingOne),
            "walking-zero" | "walking_zero" | "walk-zero" | "13" => Some(Self::WalkingZero),
            "dense-bits" | "dense_bits" | "dense" | "14" => Some(Self::DenseBits),
            "aba-triplet" | "aba_triplet" | "15" => Some(Self::AbaTriplet),
            _ => None,
        }
    }
}

fn configured_value_patterns() -> Result<Vec<NWayValuePattern>, String> {
    let Some(raw) = env::var_os("RISCV_NWAY_VALUE_PATTERNS") else {
        return Ok(NWayValuePattern::DEFAULT.to_vec());
    };
    let raw = raw.to_string_lossy();
    let mut patterns = Vec::new();
    for item in raw.split(',').filter(|item| !item.trim().is_empty()) {
        let pattern = NWayValuePattern::parse(item).ok_or_else(|| {
            format!(
                "RISCV_NWAY_VALUE_PATTERNS contains unknown pattern `{item}`; valid names: {}",
                NWayValuePattern::ALL
                    .iter()
                    .map(|pattern| pattern.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        if patterns.contains(&pattern) {
            return Err(format!(
                "RISCV_NWAY_VALUE_PATTERNS contains duplicate `{}`",
                pattern.name()
            ));
        }
        patterns.push(pattern);
    }
    if patterns.is_empty() {
        return Err("RISCV_NWAY_VALUE_PATTERNS must contain at least one pattern".to_string());
    }
    Ok(patterns)
}

/// Optionally force one finite schedule shape for a complete N-way sweep.
/// Without the override, value patterns retain their historical one-to-one
/// schedule mapping.  The override is useful for running the newly added
/// interaction schedules across every value domain without multiplying the
/// default baseline denominator.
fn configured_schedule_shape_override() -> Result<Option<NWayScheduleShape>, String> {
    let Some(raw) = env::var_os("RISCV_NWAY_SCHEDULE_SHAPE") else {
        return Ok(None);
    };
    let raw = raw.to_string_lossy();
    let shape = NWayScheduleShape::parse(&raw).ok_or_else(|| {
        format!(
            "RISCV_NWAY_SCHEDULE_SHAPE contains unknown shape `{raw}`; valid names: synchronized, ascending-skew, descending-skew, alternating-edges, burst-by-hart, wavefront, convoy, barrier-skew, cluster-first, round-robin, pairwise-ping-pong, producer-first, consumer-first, late-join, early-exit, owner-rotation, bounded-shuffle, epoch-stagger, fan-out-fan-in, relay-wave, seeded"
        )
    })?;
    Ok(Some(shape))
}

fn schedule_shape_for_value_pattern(pattern: NWayValuePattern) -> NWayScheduleShape {
    match pattern {
        NWayValuePattern::Zero => NWayScheduleShape::Synchronized,
        NWayValuePattern::AllOnes => NWayScheduleShape::AscendingSkew,
        NWayValuePattern::Alternating => NWayScheduleShape::DescendingSkew,
        NWayValuePattern::HighBitAndOne => NWayScheduleShape::AlternatingEdges,
        NWayValuePattern::MinSigned => NWayScheduleShape::BarrierSkew,
        NWayValuePattern::MaxSigned => NWayScheduleShape::ClusterFirst,
        NWayValuePattern::ByteLaneSentinel => NWayScheduleShape::BurstByHart,
        NWayValuePattern::Aba => NWayScheduleShape::Wavefront,
        NWayValuePattern::HartTagged => NWayScheduleShape::Convoy,
        NWayValuePattern::WalkingOne => NWayScheduleShape::BoundedShuffle,
        NWayValuePattern::WalkingZero => NWayScheduleShape::EpochStagger,
        NWayValuePattern::DenseBits => NWayScheduleShape::FanOutFanIn,
        NWayValuePattern::AbaTriplet => NWayScheduleShape::RelayWave,
        _ => NWayScheduleShape::Seeded,
    }
}

fn realize_delays(shape: NWayScheduleShape, hart_count: usize, seed: u64) -> Vec<usize> {
    let mut rng = StdRng::seed_from_u64(seed ^ 0x5343_4845_4455_4c45);
    match shape {
        NWayScheduleShape::Synchronized => vec![0; hart_count],
        NWayScheduleShape::AscendingSkew => (0..hart_count)
            .map(|hart| {
                if hart_count <= 1 {
                    0
                } else {
                    hart * 31 / (hart_count - 1)
                }
            })
            .collect(),
        NWayScheduleShape::DescendingSkew => (0..hart_count)
            .map(|hart| {
                if hart_count <= 1 {
                    0
                } else {
                    (hart_count - 1 - hart) * 31 / (hart_count - 1)
                }
            })
            .collect(),
        NWayScheduleShape::AlternatingEdges => (0..hart_count)
            .map(|hart| if hart % 2 == 0 { 0 } else { 31 })
            .collect(),
        NWayScheduleShape::BurstByHart => (0..hart_count)
            .map(|hart| if hart == 0 { 31 } else { hart % 4 })
            .collect(),
        NWayScheduleShape::Wavefront => (0..hart_count).map(|hart| (hart * 7) % 32).collect(),
        NWayScheduleShape::Convoy => (0..hart_count)
            .map(|hart| if hart == 0 { 31 } else { (hart * 3) % 8 })
            .collect(),
        NWayScheduleShape::BarrierSkew => (0..hart_count)
            .map(|hart| ((hart + 1) * 5).min(31))
            .collect(),
        NWayScheduleShape::ClusterFirst => (0..hart_count)
            .map(|hart| if hart < hart_count.div_ceil(2) { 0 } else { 24 })
            .collect(),
        NWayScheduleShape::RoundRobin => (0..hart_count)
            .map(|hart| ((hart + (seed as usize & 7)) * 7) % 32)
            .collect(),
        NWayScheduleShape::PairwisePingPong => (0..hart_count)
            .map(|hart| {
                let pair = hart / 2;
                if (pair + (seed as usize & 1)) % 2 == hart % 2 {
                    0
                } else {
                    31
                }
            })
            .collect(),
        NWayScheduleShape::ProducerFirst => (0..hart_count)
            .map(|hart| {
                if hart == 0 {
                    0
                } else {
                    hart * 31 / hart_count.max(1)
                }
            })
            .collect(),
        NWayScheduleShape::ConsumerFirst => (0..hart_count)
            .map(|hart| if hart == 0 { 31 } else { 0 })
            .collect(),
        NWayScheduleShape::LateJoin => (0..hart_count)
            .map(|hart| {
                if hart >= hart_count.div_ceil(2) {
                    31
                } else {
                    0
                }
            })
            .collect(),
        NWayScheduleShape::EarlyExit => (0..hart_count)
            .map(|hart| {
                if hart >= hart_count.div_ceil(2) {
                    0
                } else {
                    31
                }
            })
            .collect(),
        NWayScheduleShape::OwnerRotation => (0..hart_count)
            .map(|hart| {
                let leader = (seed as usize) % hart_count.max(1);
                if hart == leader { 0 } else { 23 }
            })
            .collect(),
        NWayScheduleShape::BoundedShuffle => (0..hart_count)
            .map(|hart| {
                let mixed = splitmix64(seed ^ ((hart as u64) << 32) ^ 0x424f_554e_4445_445f);
                (mixed as usize) % 32
            })
            .collect(),
        NWayScheduleShape::EpochStagger => (0..hart_count)
            .map(|hart| {
                let epoch_bias = ((seed >> 8) as usize) & 7;
                ((hart * 9).saturating_add(epoch_bias)) % 32
            })
            .collect(),
        NWayScheduleShape::FanOutFanIn => (0..hart_count)
            .map(|hart| if hart < hart_count.div_ceil(2) { 0 } else { 27 })
            .collect(),
        NWayScheduleShape::RelayWave => (0..hart_count)
            .map(|hart| ((hart * 11) ^ ((seed as usize) & 15)) % 32)
            .collect(),
        NWayScheduleShape::Seeded => (0..hart_count).map(|_| rng.random_range(0..=31)).collect(),
    }
}

fn configured_hart_counts() -> Result<Vec<usize>, String> {
    let values = configured_domain("RISCV_NWAY_HART_COUNTS", &DEFAULT_N_WAY_HART_COUNTS)?;
    if values.iter().any(|count| !(2..=32).contains(count))
        || values.windows(2).any(|window| window[0] >= window[1])
    {
        return Err(format!(
            "invalid N-way hart domain {:?}; require strictly increasing values in 2..=32",
            values
        ));
    }
    Ok(values)
}

fn configured_epoch_counts() -> Result<Vec<usize>, String> {
    let values = configured_domain("RISCV_NWAY_EPOCH_COUNTS", &DEFAULT_N_WAY_EPOCH_COUNTS)?;
    if values.iter().any(|count| !(1..=1024).contains(count))
        || values.windows(2).any(|window| window[0] >= window[1])
    {
        return Err(format!(
            "invalid N-way epoch domain {:?}; require strictly increasing values in 1..=1024",
            values
        ));
    }
    Ok(values)
}

fn configured_domain<const N: usize>(
    name: &str,
    defaults: &[usize; N],
) -> Result<Vec<usize>, String> {
    let Some(raw) = env::var_os(name) else {
        return Ok(defaults.to_vec());
    };
    let raw = raw.to_string_lossy();
    let values = raw
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<usize>()
                .map_err(|error| format!("{name} contains {part}: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err(format!("{name} must contain at least one integer"));
    }
    Ok(values)
}

fn xlen_mask(isa_base: ISABase) -> u64 {
    match isa_base {
        ISABase::RV32 => u64::from(u32::MAX),
        ISABase::RV64 => u64::MAX,
    }
}

fn format_value(value: u64, isa_base: ISABase) -> String {
    match isa_base {
        ISABase::RV32 => format!("0x{:08x}", value as u32),
        ISABase::RV64 => format!("0x{value:016x}"),
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Return the initial shared word and the per-hart x10/x11/x12/x13 operands.  Hart 0
/// receives a matching x10 compare value for CAS targets; other harts get a
/// deterministic perturbation so both compare-success and compare-failure
/// paths remain reachable without making either path control termination.
fn realize_value_domain(
    pattern: NWayValuePattern,
    isa_base: ISABase,
    seed: u64,
    target_classes: &[Vec<MemoryConcurrencyClass>],
) -> (u64, Vec<[u64; 4]>) {
    let mask = xlen_mask(isa_base);
    let bits: usize = match isa_base {
        ISABase::RV32 => 32,
        ISABase::RV64 => 64,
    };
    let base = match pattern {
        NWayValuePattern::Zero => 0,
        NWayValuePattern::One => 1,
        NWayValuePattern::AllOnes => mask,
        NWayValuePattern::MinSigned => 1_u64 << (bits - 1),
        NWayValuePattern::MaxSigned => (1_u64 << (bits - 1)) - 1,
        NWayValuePattern::Alternating => {
            if bits == 32 {
                0xaaaa_aaaa
            } else {
                0xaaaa_aaaa_aaaa_aaaa
            }
        }
        NWayValuePattern::HighBitAndOne => (1_u64 << (bits - 1)) | 1,
        NWayValuePattern::SparseBit => 1,
        NWayValuePattern::SeededEntropy => splitmix64(seed),
        NWayValuePattern::ByteLaneSentinel => {
            if bits == 32 {
                0x00ff_00ff
            } else {
                0x00ff_00ff_00ff_00ff
            }
        }
        NWayValuePattern::Aba => {
            if bits == 32 {
                0x1111_1111
            } else {
                0x1111_1111_1111_1111
            }
        }
        NWayValuePattern::HartTagged => {
            if bits == 32 {
                0x0101_0101
            } else {
                0x0101_0101_0101_0101
            }
        }
        NWayValuePattern::WalkingOne => 1,
        NWayValuePattern::WalkingZero => mask,
        NWayValuePattern::DenseBits => {
            if bits == 32 {
                0xf0f0_f0f0
            } else {
                0xf0f0_f0f0_f0f0_f0f0
            }
        }
        NWayValuePattern::AbaTriplet => {
            if bits == 32 {
                0x1111_1111
            } else {
                0x1111_1111_1111_1111
            }
        }
    } & mask;
    let mut operands = Vec::with_capacity(target_classes.len());
    for (hart, classes) in target_classes.iter().enumerate() {
        let lane = match pattern {
            NWayValuePattern::Zero => hart as u64,
            NWayValuePattern::One => 1_u64.wrapping_add(hart as u64),
            NWayValuePattern::AllOnes => mask.wrapping_sub(hart as u64),
            NWayValuePattern::MinSigned => base.wrapping_add(hart as u64) & mask,
            NWayValuePattern::MaxSigned => base.wrapping_sub(hart as u64) & mask,
            NWayValuePattern::Alternating => base ^ ((hart as u64) & 1),
            NWayValuePattern::HighBitAndOne => base ^ ((hart as u64) << 1),
            NWayValuePattern::SparseBit => 1_u64 << ((hart * 7) % bits),
            NWayValuePattern::SeededEntropy => splitmix64(seed ^ ((hart as u64) << 32)) & mask,
            NWayValuePattern::ByteLaneSentinel => {
                let rotation = ((hart % (bits / 8)) * 8) as u32;
                base.rotate_left(rotation)
            }
            NWayValuePattern::Aba => {
                if hart % 2 == 0 {
                    base
                } else {
                    (!base).wrapping_add(1)
                }
            }
            NWayValuePattern::HartTagged => base.wrapping_mul(hart as u64 + 1),
            NWayValuePattern::WalkingOne => 1_u64 << ((hart * 7) % bits),
            NWayValuePattern::WalkingZero => mask ^ (1_u64 << ((hart * 7) % bits)),
            NWayValuePattern::DenseBits => {
                if hart % 2 == 0 {
                    base
                } else {
                    !base
                }
            }
            NWayValuePattern::AbaTriplet => match hart % 3 {
                0 | 2 => base,
                _ => (!base).wrapping_add(1),
            },
        } & mask;
        let data = lane;
        let has_cas = classes
            .iter()
            .any(|class| *class == MemoryConcurrencyClass::CompareAndSwap);
        let compare = if has_cas && hart == 0 {
            base
        } else if has_cas && lane == base {
            lane ^ if bits == 32 { 1 } else { 1_u64 << 32 }
        } else {
            lane
        } & mask;
        let high_lane = splitmix64(seed ^ 0xa5a5_5a5a_0000_0000 ^ ((hart as u64) << 16)) & mask;
        let compare_high = if has_cas && hart == 0 {
            base
        } else {
            high_lane
        };
        operands.push([compare, compare_high, data, high_lane]);
    }
    (base, operands)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct NWayTarget {
    instruction_name: String,
    extension: String,
    memory_class: MemoryConcurrencyClass,
    source_typed_opcode: String,
    generated_instruction: String,
    /// Effective instruction-generation seed after per-hart/slot derivation.
    /// Older persisted scenarios do not contain this field, so replay treats
    /// it as unavailable instead of inventing a seed from the schedule seed.
    #[serde(default)]
    pub(super) generation_seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
struct NWayScenario {
    scenario_id: String,
    anchor_instruction: String,
    extension: String,
    isa_base: ISABase,
    hart_count: usize,
    exact_requested_extension_set: Vec<String>,
    /// Persist the root input alongside each standalone scenario. The report
    /// also carries it, but failures are commonly copied without that report.
    root_seed: u64,
    generation_seed: u64,
    schedule_seed: u64,
    schedule_shape: NWayScheduleShape,
    value_pattern: NWayValuePattern,
    initial_memory_value_hex: String,
    hart_operand_values_hex: Vec<[String; 4]>,
    value_coverage_cycle_index: usize,
    target_epoch_count: usize,
    delay_nops: Vec<usize>,
    lifecycle_wait_budget: u64,
    memory_layout_contract: MultihartMemoryLayoutContract,
    memory_objects: Vec<MultihartMemoryObject>,
    targets: Vec<Vec<NWayTarget>>,
    target_pcs: Vec<Vec<Option<u64>>>,
    marker_pcs: Vec<Option<u64>>,
    target_commits: Vec<usize>,
    markers_reached: Vec<bool>,
    last_successful_marker: Option<String>,
    first_unreached_target: Option<String>,
    expected_exception_policy: String,
    observed_exception: Option<String>,
    continuation_resume_observed: Option<bool>,
    normal_exit: bool,
    final_status: MultiHartExitStressStatus,
    failure_detail: Option<String>,
    artifact_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
struct NWaySummary {
    catalog_total: usize,
    eligible_records: usize,
    eligible_variants: usize,
    hart_counts: Vec<usize>,
    configured_epoch_counts: Vec<usize>,
    configured_value_patterns: Vec<String>,
    configured_schedule_shape_override: Option<String>,
    realized_hart_count_scenarios: BTreeMap<usize, usize>,
    realized_epoch_count_scenarios: BTreeMap<usize, usize>,
    target_slots_per_hart: usize,
    planned_scenarios: usize,
    reported_scenarios: usize,
    silently_omitted: usize,
    mutually_exclusive_status_total: usize,
    status_counts: BTreeMap<MultiHartExitStressStatus, usize>,
    target_commit_total: usize,
    marker_reached_all: usize,
    normal_exit: usize,
}

#[derive(Debug, Serialize)]
struct NWayCoverageLedger {
    hart_epoch_counts: BTreeMap<String, usize>,
    anchor_xlen_counts: BTreeMap<String, usize>,
    value_cycle_counts: BTreeMap<String, usize>,
    value_pattern_counts: BTreeMap<String, usize>,
    schedule_shape_counts: BTreeMap<String, usize>,
    schedule_delay_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Serialize)]
struct NWayReport {
    schema_version: u32,
    frozen_unified_db_commit: &'static str,
    root_seed: u64,
    scope: &'static str,
    non_claims: &'static str,
    scenarios: Vec<NWayScenario>,
    summary: NWaySummary,
    coverage: NWayCoverageLedger,
}

pub(crate) fn run_nway_exit_stress(args: &Args, plan: &CatalogAuditPlan) -> Result<(), String> {
    let hart_counts = configured_hart_counts()?;
    let epoch_counts = configured_epoch_counts()?;
    let value_patterns = configured_value_patterns()?;
    let schedule_shape_override = configured_schedule_shape_override()?;
    let eligible = plan
        .instructions
        .iter()
        .filter(|instruction| is_multi_hart_exit_stress_eligible(instruction))
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return Err("N-way exit stress found no typed shared-memory records".to_string());
    }
    let eligible_variants = eligible
        .iter()
        .map(|instruction| instruction.variants.len())
        .sum::<usize>();
    #[derive(Clone, Copy)]
    struct Task {
        ordinal: usize,
        eligible_index: usize,
        variant_index: usize,
        sweep_index: usize,
        epoch_index: usize,
        value_pattern_index: usize,
        hart_count: usize,
        epoch_count: usize,
    }
    let mut tasks = Vec::new();
    for &hart_count in &hart_counts {
        for (eligible_index, instruction) in eligible.iter().enumerate() {
            for variant_index in 0..instruction.variants.len() {
                for (epoch_index, &epoch_count) in epoch_counts.iter().enumerate() {
                    for sweep_index in 0..args.seed_count {
                        for value_pattern_index in 0..value_patterns.len() {
                            tasks.push(Task {
                                ordinal: tasks.len(),
                                eligible_index,
                                variant_index,
                                sweep_index,
                                epoch_index,
                                value_pattern_index,
                                hart_count,
                                epoch_count,
                            });
                        }
                    }
                }
            }
        }
    }
    let queue = Arc::new(Mutex::new(VecDeque::from(tasks)));
    let results = Arc::new(Mutex::new(Vec::new()));
    let worker_count = args.jobs.max(1).min(queue.lock().unwrap().len().max(1));
    let eligible_ref = &eligible;
    let value_patterns_ref = &value_patterns;
    let args_ref = args;
    let plan_ref = plan;
    thread::scope(|scope| {
        for _ in 0..worker_count {
            let queue = Arc::clone(&queue);
            let results = Arc::clone(&results);
            scope.spawn(move || {
                loop {
                    let task = queue.lock().expect("N-way task queue poisoned").pop_front();
                    let Some(task) = task else {
                        break;
                    };
                    let instruction = eligible_ref[task.eligible_index];
                    let variant = &instruction.variants[task.variant_index];
                    let selected = super::variant_for_sweep(
                        variant,
                        args_ref.seed,
                        task.sweep_index
                            .wrapping_mul(0x9e37_79b9)
                            .wrapping_add(task.epoch_index),
                    );
                    let result = run_scenario(
                        args_ref,
                        plan_ref,
                        instruction,
                        &selected,
                        task.sweep_index,
                        task.hart_count,
                        task.epoch_count,
                        value_patterns_ref[task.value_pattern_index],
                        task.value_pattern_index,
                        schedule_shape_override,
                    );
                    results
                        .lock()
                        .expect("N-way result queue poisoned")
                        .push((task.ordinal, result));
                }
            });
        }
    });
    let mut collected = results
        .lock()
        .expect("N-way result queue poisoned")
        .drain(..)
        .collect::<Vec<_>>();
    collected.sort_by_key(|(ordinal, _)| *ordinal);
    let mut scenarios = Vec::with_capacity(collected.len());
    for (_, result) in collected {
        scenarios.push(result?);
    }
    let mut status_counts = BTreeMap::new();
    let mut realized_hart_count_scenarios = BTreeMap::new();
    let mut realized_epoch_count_scenarios = BTreeMap::new();
    for scenario in &scenarios {
        *status_counts.entry(scenario.final_status).or_insert(0) += 1;
        *realized_hart_count_scenarios
            .entry(scenario.hart_count)
            .or_insert(0) += 1;
        *realized_epoch_count_scenarios
            .entry(scenario.target_epoch_count)
            .or_insert(0) += 1;
    }
    let summary = NWaySummary {
        catalog_total: plan.catalog_total,
        eligible_records: eligible.len(),
        eligible_variants,
        hart_counts: hart_counts.clone(),
        configured_epoch_counts: epoch_counts.clone(),
        configured_value_patterns: value_patterns
            .iter()
            .map(|pattern| pattern.name().to_string())
            .collect(),
        configured_schedule_shape_override: schedule_shape_override
            .map(|shape| shape.name().to_string()),
        realized_hart_count_scenarios,
        realized_epoch_count_scenarios,
        target_slots_per_hart: args.multi_hart_targets_per_hart,
        planned_scenarios: scenarios.len(),
        reported_scenarios: scenarios.len(),
        silently_omitted: 0,
        mutually_exclusive_status_total: status_counts.values().sum(),
        status_counts,
        target_commit_total: scenarios
            .iter()
            .flat_map(|scenario| scenario.target_commits.iter())
            .sum(),
        marker_reached_all: scenarios
            .iter()
            .filter(|scenario| scenario.markers_reached.iter().all(|reached| *reached))
            .count(),
        normal_exit: scenarios
            .iter()
            .filter(|scenario| scenario.normal_exit)
            .count(),
    };
    if summary.planned_scenarios != summary.reported_scenarios
        || summary.silently_omitted != 0
        || summary.mutually_exclusive_status_total != summary.reported_scenarios
    {
        return Err(format!(
            "N-way exit-stress invariant failed: planned={} reported={} omitted={} status_total={}",
            summary.planned_scenarios,
            summary.reported_scenarios,
            summary.silently_omitted,
            summary.mutually_exclusive_status_total
        ));
    }
    let mut hart_epoch_counts = BTreeMap::new();
    let mut anchor_xlen_counts = BTreeMap::new();
    let mut value_cycle_counts = BTreeMap::new();
    let mut value_pattern_counts = BTreeMap::new();
    let mut schedule_shape_counts = BTreeMap::new();
    let mut schedule_delay_counts = BTreeMap::new();
    for scenario in &scenarios {
        *hart_epoch_counts
            .entry(format!(
                "h{}:e{}",
                scenario.hart_count, scenario.target_epoch_count
            ))
            .or_insert(0) += 1;
        *anchor_xlen_counts
            .entry(format!(
                "{}:{}",
                scenario.anchor_instruction, scenario.isa_base
            ))
            .or_insert(0) += 1;
        *value_cycle_counts
            .entry(scenario.value_coverage_cycle_index.to_string())
            .or_insert(0) += 1;
        *value_pattern_counts
            .entry(scenario.value_pattern.name().to_string())
            .or_insert(0) += 1;
        *schedule_shape_counts
            .entry(scenario.schedule_shape.name().to_string())
            .or_insert(0) += 1;
        for delay in &scenario.delay_nops {
            *schedule_delay_counts.entry(delay.to_string()).or_insert(0) += 1;
        }
    }
    for &hart_count in &hart_counts {
        for &epoch_count in &epoch_counts {
            let key = format!("h{hart_count}:e{epoch_count}");
            let observed = hart_epoch_counts.get(&key).copied().unwrap_or(0);
            let expected = eligible_variants * args.seed_count * value_patterns.len();
            if observed != expected {
                return Err(format!(
                    "N-way coverage invariant failed: {key} has {observed}, expected {expected}"
                ));
            }
        }
    }
    if value_cycle_counts.values().sum::<usize>() != scenarios.len()
        || schedule_delay_counts.values().sum::<usize>()
            != scenarios
                .iter()
                .map(|scenario| scenario.hart_count)
                .sum::<usize>()
    {
        return Err(
            "N-way coverage invariant failed: value/schedule ledger totals do not match scenarios"
                .to_string(),
        );
    }
    for pattern in &value_patterns {
        let observed = value_pattern_counts
            .get(pattern.name())
            .copied()
            .unwrap_or(0);
        let expected = eligible_variants * hart_counts.len() * epoch_counts.len() * args.seed_count;
        if observed != expected {
            return Err(format!(
                "N-way coverage invariant failed: value pattern `{}` has {observed}, expected {expected}",
                pattern.name()
            ));
        }
    }
    let mut expected_schedule_shapes = BTreeMap::new();
    if let Some(shape) = schedule_shape_override {
        expected_schedule_shapes.insert(
            shape.name(),
            eligible_variants
                * hart_counts.len()
                * epoch_counts.len()
                * args.seed_count
                * value_patterns.len(),
        );
    } else {
        for pattern in &value_patterns {
            *expected_schedule_shapes
                .entry(schedule_shape_for_value_pattern(*pattern).name())
                .or_insert(0usize) +=
                eligible_variants * hart_counts.len() * epoch_counts.len() * args.seed_count;
        }
    }
    for (shape, expected) in expected_schedule_shapes {
        let observed = schedule_shape_counts.get(shape).copied().unwrap_or(0);
        if observed != expected {
            return Err(format!(
                "N-way coverage invariant failed: schedule shape `{shape}` has {observed}, expected {expected}"
            ));
        }
    }
    let report = NWayReport {
        schema_version: 6,
        frozen_unified_db_commit: FROZEN_UNIFIED_DB_COMMIT,
        root_seed: args.seed,
        scope: "Typed N-way shared-memory termination stress for AMO, CAS, LR/SC, and acquire/release targets with explicit boundary-value domains.",
        non_claims: "PASS proves only target retirement, bounded marker rendezvous and normal Spike exit. It is not a memory-model, coherence, reservation-set, PMA or architectural-correctness oracle; value patterns are stress inputs, not result expectations.",
        scenarios,
        summary,
        coverage: NWayCoverageLedger {
            hart_epoch_counts,
            anchor_xlen_counts,
            value_cycle_counts,
            value_pattern_counts,
            schedule_shape_counts,
            schedule_delay_counts,
        },
    };
    write_json(args.output.join("nway_exit_stress.json"), &report)?;
    fs::write(
        args.output.join("nway_exit_stress.md"),
        render_markdown(&report),
    )
    .map_err(io_error)?;
    fs::remove_dir_all(args.output.join("work")).map_err(io_error)?;
    let actionable = report
        .scenarios
        .iter()
        .filter(|scenario| {
            !matches!(
                scenario.final_status,
                MultiHartExitStressStatus::Pass
                    | MultiHartExitStressStatus::AssemblerUnsupported
                    | MultiHartExitStressStatus::SpikeUnsupported
                    | MultiHartExitStressStatus::DependencyRejected
            )
        })
        .count();
    if actionable != 0 {
        return Err(format!(
            "N-way exit stress found {actionable} actionable failures; report={}",
            args.output.join("nway_exit_stress.json").display()
        ));
    }
    println!(
        "N-way exit stress complete: harts={} scenarios={} normal_exit={} output={}",
        report
            .summary
            .hart_counts
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(","),
        report.summary.reported_scenarios,
        report.summary.normal_exit,
        args.output.display()
    );
    Ok(())
}

fn render_markdown(report: &NWayReport) -> String {
    let summary = &report.summary;
    let mut output = format!(
        "# N-way multi-hart exit stress\n\n- Unified DB: `{}`\n- harts: `{}`\n- eligible records / variants: `{}` / `{}`\n- targets per hart: `{}`\n- scenarios: `{}` / `{}`\n- silently omitted: `{}`\n- all markers / normal exits: `{}` / `{}`\n\n## Final statuses\n\n| Status | Scenarios |\n| --- | ---: |\n",
        report.frozen_unified_db_commit,
        summary
            .hart_counts
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(","),
        summary.eligible_records,
        summary.eligible_variants,
        summary.target_slots_per_hart,
        summary.reported_scenarios,
        summary.planned_scenarios,
        summary.silently_omitted,
        summary.marker_reached_all,
        summary.normal_exit,
    );
    output.push_str(&format!(
        "\n- configured epoch counts: `{}`\n- configured value patterns: `{}`\n- schedule shape override: `{}`\n- realized hart counts: `{:?}`\n- realized epoch counts: `{:?}`\n",
        summary
            .configured_epoch_counts
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(","),
        summary.configured_value_patterns.join(","),
        summary
            .configured_schedule_shape_override
            .as_deref()
            .unwrap_or("derived-from-value-pattern"),
        summary.realized_hart_count_scenarios,
        summary.realized_epoch_count_scenarios,
    ));
    output.push_str(
        "\n## Coverage ledger\n\n### Hart × epoch\n\n| Cell | Scenarios |\n| --- | ---: |\n",
    );
    for (cell, count) in &report.coverage.hart_epoch_counts {
        output.push_str(&format!("| `{cell}` | {count} |\n"));
    }
    output.push_str("\n### Anchor × XLEN\n\n| Cell | Scenarios |\n| --- | ---: |\n");
    for (cell, count) in &report.coverage.anchor_xlen_counts {
        output.push_str(&format!("| `{cell}` | {count} |\n"));
    }
    output.push_str("\n### Value coverage cycle\n\n| Cycle | Scenarios |\n| --- | ---: |\n");
    for (cycle, count) in &report.coverage.value_cycle_counts {
        output.push_str(&format!("| `{cycle}` | {count} |\n"));
    }
    output.push_str("\n### Value pattern counts\n\n| Pattern | Scenarios |\n| --- | ---: |\n");
    for (pattern, count) in &report.coverage.value_pattern_counts {
        output.push_str(&format!("| `{pattern}` | {count} |\n"));
    }
    output.push_str("\n### Schedule shape counts\n\n| Shape | Scenarios |\n| --- | ---: |\n");
    for (shape, count) in &report.coverage.schedule_shape_counts {
        output.push_str(&format!("| `{shape}` | {count} |\n"));
    }
    output.push_str(
        "\n### Schedule delay counts\n\n| Delay NOPs | Hart observations |\n| --- | ---: |\n",
    );
    for (delay, count) in &report.coverage.schedule_delay_counts {
        output.push_str(&format!("| `{delay}` | {count} |\n"));
    }
    output.push_str("\n## Final status counts\n\n| Status | Scenarios |\n| --- | ---: |\n");
    for (status, count) in &summary.status_counts {
        output.push_str(&format!("| `{status:?}` | {count} |\n"));
    }
    output.push_str(&format!("\n{}\n", report.non_claims));
    output
}

fn run_scenario(
    args: &Args,
    plan: &CatalogAuditPlan,
    anchor: &CatalogInstructionAuditPlan,
    variant: &CatalogVariantAuditPlan,
    sweep_index: usize,
    hart_count: usize,
    configured_epoch_count: usize,
    value_pattern: NWayValuePattern,
    value_pattern_index: usize,
    schedule_shape_override: Option<NWayScheduleShape>,
) -> Result<NWayScenario, String> {
    let base_slug = format!(
        "{:04}_{}_{}_seed_{sweep_index:04}_{:016x}",
        anchor.trace_id,
        super::sanitize_component(&anchor.instruction_name),
        match variant.isa_base {
            ISABase::RV32 => "rv32",
            ISABase::RV64 => "rv64",
        },
        variant.generation_seed,
    );
    let schedule_seed = derive_sweep_root_seed(
        args.seed
            ^ variant.generation_seed
            ^ 0x4e57_4159_4558_4954
            ^ ((hart_count as u64) << 48)
            ^ ((value_pattern_index as u64) << 40),
        sweep_index,
    );
    let mut rng = StdRng::seed_from_u64(schedule_seed);
    let target_epoch_count = configured_epoch_count;
    let schedule_shape =
        schedule_shape_override.unwrap_or_else(|| schedule_shape_for_value_pattern(value_pattern));
    let value_coverage_cycle_index = (variant.generation_seed as usize)
        .wrapping_add(sweep_index)
        .wrapping_add(hart_count)
        .wrapping_add(target_epoch_count);
    let slug = format!("{base_slug}_h{hart_count}_e{target_epoch_count}_v{value_pattern_index}");
    let work_dir = args.output.join("work").join("nway_exit").join(&slug);
    fs::create_dir_all(&work_dir).map_err(io_error)?;
    let delays = realize_delays(schedule_shape, hart_count, schedule_seed);
    let memory_layout_contract = MultihartMemoryLayoutContract {
        cache_block_size_bytes: Some(64),
        ..MultihartMemoryLayoutContract::default()
    };
    memory_layout_contract
        .validate()
        .map_err(|error| format!("invalid N-way memory layout contract: {error}"))?;
    let memory_objects = vec![MultihartMemoryObject {
        object_id: "nway_shared_object".to_string(),
        virtual_address: None,
        physical_address: None,
        size_bytes: 64,
        alignment_bytes: 64,
        pma: MultihartPmaDomain::CacheableCoherentMainMemory,
        ownership: MultihartMemoryOwnership::Shared,
        owner_hart: None,
        alias_relation: MultihartAliasRelation::NoAlias,
        readable: true,
        writable: true,
        executable: false,
        cacheable: true,
        coherent: true,
    }];
    memory_layout_contract
        .validate_object(&memory_objects[0])
        .map_err(|error| format!("invalid N-way memory object: {error}"))?;
    let mut scenario = NWayScenario {
        scenario_id: format!("nway-exit-{slug}-epochs-{target_epoch_count}"),
        anchor_instruction: anchor.instruction_name.clone(),
        extension: anchor.extension.clone(),
        isa_base: variant.isa_base,
        hart_count,
        exact_requested_extension_set: variant.exact_requested_extension_set.clone(),
        root_seed: args.seed,
        generation_seed: variant.generation_seed,
        schedule_seed,
        schedule_shape,
        value_pattern,
        initial_memory_value_hex: String::new(),
        hart_operand_values_hex: Vec::new(),
        value_coverage_cycle_index,
        target_epoch_count,
        delay_nops: delays,
        lifecycle_wait_budget: N_WAY_WAIT_BUDGET,
        memory_layout_contract,
        memory_objects,
        targets: vec![Vec::new(); hart_count],
        target_pcs: vec![Vec::new(); hart_count],
        marker_pcs: vec![None; hart_count],
        target_commits: vec![0; hart_count],
        markers_reached: vec![false; hart_count],
        last_successful_marker: None,
        first_unreached_target: None,
        expected_exception_policy: "NONE_EXPECTED".to_string(),
        observed_exception: None,
        continuation_resume_observed: None,
        normal_exit: false,
        final_status: MultiHartExitStressStatus::GenerationFailed,
        failure_detail: None,
        artifact_paths: Vec::new(),
    };
    write_json(work_dir.join("scenario.json"), &scenario)?;
    write_json(
        work_dir.join("memory_layout_contract.json"),
        &scenario.memory_layout_contract,
    )?;
    write_json(
        work_dir.join("memory_objects.json"),
        &scenario.memory_objects,
    )?;

    let peers = plan
        .instructions
        .iter()
        .flat_map(|instruction| {
            instruction
                .variants
                .iter()
                .map(move |candidate| (instruction, candidate))
        })
        .filter(|(instruction, candidate)| {
            is_multi_hart_exit_stress_eligible(instruction)
                && instruction.extension == anchor.extension
                && candidate.isa_base == variant.isa_base
                && candidate.exact_requested_extension_set == variant.exact_requested_extension_set
        })
        .collect::<Vec<_>>();
    if peers.is_empty() {
        scenario.final_status = MultiHartExitStressStatus::HarnessProtocolFailed;
        scenario.failure_detail = Some("no exact-extension peer was available".to_string());
        return preserve_failure(args, scenario, &work_dir);
    }
    let config = super::audit_random_config(
        variant.isa_base,
        &variant.exact_requested_extension_set,
        super::AuditMode::ValueSweep,
        value_coverage_cycle_index,
        false,
    );
    for hart in 0..hart_count {
        for slot in 0..args.multi_hart_targets_per_hart {
            let (instruction, peer_variant) = if hart == 0 && slot == 0 {
                (anchor, variant)
            } else {
                peers[rng.random_range(0..peers.len())]
            };
            let generated_variant = super::variant_for_sweep(
                peer_variant,
                schedule_seed ^ ((hart as u64) << 32) ^ slot as u64,
                slot + 1,
            );
            let target =
                match generate_multi_hart_exit_target(instruction, &generated_variant, &config) {
                    Ok(target) => target,
                    Err((status, detail)) => {
                        scenario.final_status = if status == CatalogAuditStatus::DependencyRejected
                        {
                            MultiHartExitStressStatus::DependencyRejected
                        } else {
                            MultiHartExitStressStatus::GenerationFailed
                        };
                        scenario.failure_detail = Some(detail);
                        return preserve_failure(args, scenario, &work_dir);
                    }
                };
            let Some(memory_class) = lookup_instruction_metadata(&instruction.instruction_name)
                .and_then(|metadata| metadata.concurrency_semantics())
                .map(|semantics| semantics.class)
            else {
                scenario.final_status = MultiHartExitStressStatus::GenerationFailed;
                scenario.failure_detail = Some(format!(
                    "{} has no typed concurrency class for N-way target",
                    instruction.instruction_name
                ));
                return preserve_failure(args, scenario, &work_dir);
            };
            scenario.targets[hart].push(NWayTarget {
                instruction_name: target.instruction_name,
                extension: target.extension,
                memory_class,
                source_typed_opcode: target.source_typed_opcode,
                generated_instruction: target.generated_instruction,
                generation_seed: Some(generated_variant.generation_seed),
            });
        }
    }
    let target_classes = scenario
        .targets
        .iter()
        .map(|targets| targets.iter().map(|target| target.memory_class).collect())
        .collect::<Vec<Vec<_>>>();
    let (initial_memory_value, hart_operand_values) = realize_value_domain(
        value_pattern,
        variant.isa_base,
        schedule_seed,
        &target_classes,
    );
    scenario.initial_memory_value_hex = format_value(initial_memory_value, variant.isa_base);
    scenario.hart_operand_values_hex = hart_operand_values
        .iter()
        .map(|values| {
            [
                format_value(values[0], variant.isa_base),
                format_value(values[1], variant.isa_base),
                format_value(values[2], variant.isa_base),
                format_value(values[3], variant.isa_base),
            ]
        })
        .collect();
    let extensions = match exact_runtime_extensions(variant) {
        Ok(extensions) => extensions,
        Err(detail) => {
            scenario.final_status = MultiHartExitStressStatus::DependencyRejected;
            scenario.failure_detail = Some(detail);
            return preserve_failure(args, scenario, &work_dir);
        }
    };
    let asm_path = work_dir.join("scenario.s");
    fs::write(
        &asm_path,
        render_assembly(
            variant.isa_base,
            &scenario.targets,
            &scenario.delay_nops,
            args.multi_hart_targets_per_hart,
            scenario.target_epoch_count,
            initial_memory_value,
            &hart_operand_values,
        ),
    )
    .map_err(io_error)?;
    write_json(work_dir.join("scenario.json"), &scenario)?;
    let build = match build_elf_with_extensions(&asm_path, &extensions, MINIMAL_LINKER_SCRIPT) {
        Ok(build) => build,
        Err(error) => {
            let detail = error.to_string();
            scenario.final_status = if dependency_error(&detail) {
                MultiHartExitStressStatus::DependencyRejected
            } else {
                MultiHartExitStressStatus::AssemblerUnsupported
            };
            scenario.failure_detail = Some(detail);
            return preserve_failure(args, scenario, &work_dir);
        }
    };
    let disassembly = fs::read_to_string(&build.disassembly_file).map_err(io_error)?;
    for hart in 0..hart_count {
        let mut target_pcs =
            Vec::with_capacity(args.multi_hart_targets_per_hart * scenario.target_epoch_count);
        for epoch in 0..scenario.target_epoch_count {
            for slot in 0..args.multi_hart_targets_per_hart {
                target_pcs.push(Some(disassembly_label_address(
                    &disassembly,
                    &format!("nway_h{hart}_target_{epoch}_{slot}"),
                )?));
            }
        }
        scenario.target_pcs[hart] = target_pcs;
        scenario.marker_pcs[hart] = Some(disassembly_label_address(
            &disassembly,
            &format!("nway_h{hart}_marker"),
        )?);
    }
    let tohost = disassembly_label_address(&disassembly, "nway_tohost")?;
    write_multihart_spike_command_with_limit(
        work_dir.join("spike_command.txt"),
        args,
        &extensions,
        &build.executable_file,
        hart_count,
        N_WAY_INSTRUCTION_LIMIT,
    )?;
    let spike = run_multihart_spike_with_limit(
        args,
        &work_dir,
        &extensions,
        &build.executable_file,
        hart_count,
        N_WAY_INSTRUCTION_LIMIT,
    )?;
    if spike.timed_out {
        scenario.final_status = MultiHartExitStressStatus::TimeoutOrHang;
        scenario.failure_detail = Some(format!("Spike exceeded {} seconds", args.timeout_secs));
        return preserve_failure(args, scenario, &work_dir);
    }
    if !spike.success {
        let lower = spike.stderr.to_ascii_lowercase();
        scenario.final_status = if spike_log_has_illegal_instruction(&spike.stderr)
            || lower.contains("unsupported extension")
            || lower.contains("bad --isa option")
        {
            MultiHartExitStressStatus::SpikeUnsupported
        } else {
            MultiHartExitStressStatus::HarnessProtocolFailed
        };
        scenario.failure_detail = Some(format!("Spike exited unsuccessfully: {}", spike.stderr));
        return preserve_failure(args, scenario, &work_dir);
    }
    scenario.observed_exception = spike
        .stderr
        .lines()
        .find(|line| line.to_ascii_lowercase().contains("exception"))
        .map(str::to_string);
    let committed_pcs = committed_pcs_by_hart(&spike.stderr, hart_count);
    for hart in 0..hart_count {
        scenario.target_commits[hart] = scenario.target_pcs[hart]
            .iter()
            .flatten()
            .filter(|pc| committed_pcs[hart].contains(pc))
            .count();
        scenario.markers_reached[hart] =
            scenario.marker_pcs[hart].is_some_and(|pc| committed_pcs[hart].contains(&pc));
    }
    scenario.continuation_resume_observed =
        Some(scenario.markers_reached.iter().all(|reached| *reached));
    scenario.last_successful_marker = scenario
        .markers_reached
        .iter()
        .enumerate()
        .filter(|(_, reached)| **reached)
        .map(|(hart, _)| format!("nway_h{hart}_marker"))
        .last();
    scenario.first_unreached_target =
        scenario
            .target_commits
            .iter()
            .enumerate()
            .find_map(|(hart, committed)| {
                (*committed < args.multi_hart_targets_per_hart * scenario.target_epoch_count).then(
                    || {
                        let epoch = *committed / args.multi_hart_targets_per_hart;
                        let slot = *committed % args.multi_hart_targets_per_hart;
                        format!("nway_h{hart}_target_{epoch}_{slot}")
                    },
                )
            });
    scenario.normal_exit = spike_log_has_successful_tohost_store(&spike.stderr, tohost);
    if scenario
        .target_commits
        .iter()
        .any(|count| *count != args.multi_hart_targets_per_hart * scenario.target_epoch_count)
    {
        scenario.final_status = MultiHartExitStressStatus::TargetNotCommitted;
        scenario.failure_detail = Some("one or more N-way targets did not commit".to_string());
        return preserve_failure(args, scenario, &work_dir);
    }
    if scenario.markers_reached.iter().any(|reached| !reached) {
        scenario.final_status = MultiHartExitStressStatus::MarkerNotReached;
        scenario.failure_detail = Some("one or more N-way markers did not commit".to_string());
        return preserve_failure(args, scenario, &work_dir);
    }
    if !scenario.normal_exit {
        scenario.final_status = MultiHartExitStressStatus::NormalExitFailed;
        scenario.failure_detail = Some("N-way tohost exit was not observed".to_string());
        return preserve_failure(args, scenario, &work_dir);
    }
    scenario.final_status = MultiHartExitStressStatus::Pass;
    fs::remove_dir_all(&work_dir).map_err(io_error)?;
    Ok(scenario)
}

/// Parse one commit log once per hart.  N-way epoch capsules can contain
/// dozens of target PCs; repeatedly rescanning a several-hundred-kilobyte
/// Spike log for every PC made a full 2/3/4/5/8-hart sweep unnecessarily
/// quadratic in the number of epochs.
fn committed_pcs_by_hart(log: &str, hart_count: usize) -> Vec<HashSet<u64>> {
    let mut committed = vec![HashSet::new(); hart_count];
    for line in log.lines() {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 4 || fields[0] != "core" {
            continue;
        }
        let Some(hart) = fields[1].trim_end_matches(':').parse::<usize>().ok() else {
            continue;
        };
        if hart >= hart_count {
            continue;
        }
        let Some(pc) = fields[3]
            .strip_prefix("0x")
            .or_else(|| fields[3].strip_prefix("0X"))
            .and_then(|value| u64::from_str_radix(value, 16).ok())
        else {
            continue;
        };
        committed[hart].insert(pc);
    }
    committed
}

fn preserve_failure(
    args: &Args,
    mut scenario: NWayScenario,
    work_dir: &Path,
) -> Result<NWayScenario, String> {
    let failure_dir = args.output.join("failures").join(&scenario.scenario_id);
    fs::rename(work_dir, &failure_dir).map_err(io_error)?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    write_json(
        failure_dir.join("failure_locator.json"),
        &serde_json::json!({
            "scenario_id": scenario.scenario_id,
            "anchor_instruction": scenario.anchor_instruction,
            "hart_count": scenario.hart_count,
            "target_epoch_count": scenario.target_epoch_count,
            "last_successful_marker": scenario.last_successful_marker,
            "first_unreached_target": scenario.first_unreached_target,
            "target_commits": scenario.target_commits,
            "markers_reached": scenario.markers_reached,
            "normal_exit": scenario.normal_exit,
        }),
    )?;
    scenario.artifact_paths = artifact_paths(&failure_dir);
    write_json(failure_dir.join("scenario.json"), &scenario)?;
    Ok(scenario)
}

pub(super) fn render_assembly(
    isa_base: ISABase,
    targets: &[Vec<NWayTarget>],
    delays: &[usize],
    target_slots: usize,
    target_epoch_count: usize,
    initial_memory_value: u64,
    hart_operand_values: &[[u64; 4]],
) -> String {
    debug_assert!(targets.iter().all(|hart| hart.len() == target_slots));
    let tohost_store = match isa_base {
        ISABase::RV32 => "sw x21, 0(x24)",
        ISABase::RV64 => "sd x21, 0(x24)",
    };
    let nops = |count: usize| {
        (0..count)
            .map(|_| "    addi x0, x0, 0")
            .collect::<Vec<_>>()
            .join("\n")
    };
    let target_lines = |hart: usize, epoch: usize| {
        targets[hart]
            .iter()
            .enumerate()
            .map(|(slot, target)| {
                format!(
                    "nway_h{hart}_target_{epoch}_{slot}:\n    li x10, {}\n    li x11, {}\n    li x12, {}\n    li x13, {}\n    {}",
                    format_value(hart_operand_values[hart][0], isa_base),
                    format_value(hart_operand_values[hart][1], isa_base),
                    format_value(hart_operand_values[hart][2], isa_base),
                    format_value(hart_operand_values[hart][3], isa_base),
                    target.generated_instruction,
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let hart_count = targets.len();
    let marker_checks = (1..hart_count)
        .map(|hart| {
            format!(
                "    la x24, nway_marker\n    lw x22, {}(x24)\n    beqz x22, nway_h0_missing_marker",
                hart * 4
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let dispatch = (1..hart_count)
        .map(|hart| format!("    li x11, {hart}\n    beq x10, x11, nway_h{hart}"))
        .collect::<Vec<_>>()
        .join("\n");
    let dispatch = format!("    li x11, 0\n    beq x10, x11, nway_h0\n{dispatch}");
    let object_zeroing = match isa_base {
        ISABase::RV32 => (0..16)
            .map(|index| format!("    sw x0, {}(x14)", index * 4))
            .collect::<Vec<_>>()
            .join("\n"),
        ISABase::RV64 => (0..8)
            .map(|index| format!("    sd x0, {}(x14)", index * 8))
            .collect::<Vec<_>>()
            .join("\n"),
    };
    let mut sections = vec![
        ".section .text".to_string(),
        ".globl _start".to_string(),
        "_start:".to_string(),
        "    csrr x10, mhartid".to_string(),
        dispatch,
        "    j nway_timeout".to_string(),
        "".to_string(),
        "nway_h0:".to_string(),
        "    la x14, nway_object".to_string(),
        object_zeroing,
        format!(
            "    li x22, {}\n    {} x22, 0(x14)",
            format_value(initial_memory_value, isa_base),
            if matches!(isa_base, ISABase::RV32) {
                "sw"
            } else {
                "sd"
            }
        ),
        "    la x24, nway_start".to_string(),
        "    sw x0, 0(x24)".to_string(),
        "    la x24, nway_done".to_string(),
    ];
    sections.extend((0..hart_count).map(|hart| format!("    sw x0, {}(x24)", hart * 4)));
    sections.extend(["    la x24, nway_marker".to_string()]);
    sections.extend((0..hart_count).map(|hart| format!("    sw x0, {}(x24)", hart * 4)));
    sections.extend([
        "    fence rw, rw".to_string(),
        "    li x21, 1".to_string(),
        "    la x24, nway_start".to_string(),
        "    sw x21, 0(x24)".to_string(),
        "    fence rw, rw".to_string(),
        "    la x14, nway_object".to_string(),
        "    li x10, 0x13579bdf".to_string(),
        "    li x12, 0x2468ace1".to_string(),
        "    fence rw, rw".to_string(),
        "    li x21, 1".to_string(),
        "    la x24, nway_done".to_string(),
        "    sw x21, 0(x24)".to_string(),
        "nway_h0_marker:".to_string(),
        "    li x31, 2400".to_string(),
        "    li x21, 1".to_string(),
        "    la x24, nway_marker".to_string(),
        "    sw x21, 0(x24)".to_string(),
        "    fence rw, rw".to_string(),
        format!("    li x23, {N_WAY_WAIT_BUDGET}"),
        "nway_h0_wait_markers:".to_string(),
        marker_checks,
        "    j nway_h0_exit".to_string(),
        "nway_h0_missing_marker:".to_string(),
        "    addi x23, x23, -1".to_string(),
        "    bnez x23, nway_h0_wait_markers".to_string(),
        "    j nway_timeout".to_string(),
        "nway_h0_exit:".to_string(),
        "    li x21, 1".to_string(),
        "    la x24, nway_tohost".to_string(),
        format!("    {tohost_store}"),
        "1:  wfi".to_string(),
        "    j 1b".to_string(),
        "".to_string(),
    ]);
    let hart0_target_insert = sections
        .iter()
        .position(|line| line == "    li x12, 0x2468ace1")
        .expect("hart 0 target setup")
        + 1;
    let mut hart0_target_block = Vec::new();
    for epoch in 0..target_epoch_count {
        hart0_target_block.push(nops(delays[0]));
        hart0_target_block.push(target_lines(0, epoch));
    }
    sections.splice(hart0_target_insert..hart0_target_insert, hart0_target_block);
    // Hart 0 is the sole exit owner.  It observes every secondary marker and
    // either exits successfully or reports a bounded protocol timeout.
    for hart in 1..hart_count {
        sections.extend([
            format!("nway_h{hart}:"),
            format!("    li x23, {N_WAY_WAIT_BUDGET}"),
            format!("nway_h{hart}_wait_start:"),
            "    la x24, nway_start".to_string(),
            "    lw x22, 0(x24)".to_string(),
            format!("    bnez x22, nway_h{hart}_start"),
            "    addi x23, x23, -1".to_string(),
            format!("    bnez x23, nway_h{hart}_wait_start"),
            "    j nway_timeout".to_string(),
            format!("nway_h{hart}_start:"),
            "    fence rw, rw".to_string(),
            "    la x14, nway_object".to_string(),
            format!("    li x10, 0x{:x}", 0x1000_u64 + hart as u64),
            format!("    li x12, 0x{:x}", 0x2000_u64 + hart as u64),
            "    fence rw, rw".to_string(),
            "    li x21, 1".to_string(),
            "    la x24, nway_done".to_string(),
            format!("    sw x21, {}(x24)", hart * 4),
            "    fence rw, rw".to_string(),
            format!("nway_h{hart}_marker:"),
            format!("    li x31, {}", 2400 + hart),
            "    la x24, nway_marker".to_string(),
            format!("    sw x21, {}(x24)", hart * 4),
            "    fence rw, rw".to_string(),
            "2:  wfi".to_string(),
            "    j 2b".to_string(),
            "".to_string(),
        ]);
        let setup = format!("    li x12, 0x{:x}", 0x2000_u64 + hart as u64);
        let insertion = sections
            .iter()
            .rposition(|line| line == &setup)
            .expect("secondary hart target setup")
            + 1;
        let mut target_block = Vec::new();
        for epoch in 0..target_epoch_count {
            target_block.push(nops(delays[hart]));
            target_block.push(target_lines(hart, epoch));
        }
        sections.splice(insertion..insertion, target_block);
    }
    sections.extend([
        "nway_timeout:".to_string(),
        "    li x21, 3".to_string(),
        "    la x24, nway_tohost".to_string(),
        format!("    {tohost_store}"),
        "3:  wfi".to_string(),
        "    j 3b".to_string(),
        ".section .data".to_string(),
        ".align 6".to_string(),
        "nway_object: .zero 64".to_string(),
        ".align 6".to_string(),
        "nway_start: .word 0".to_string(),
        ".align 6".to_string(),
        format!("nway_done: .zero {}", hart_count * 4),
        ".align 6".to_string(),
        format!("nway_marker: .zero {}", hart_count * 4),
        ".align 6".to_string(),
        "nway_tohost: .dword 0".to_string(),
    ]);
    sections.join("\n") + "\n"
}
