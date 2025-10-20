use std::fmt::Display;
use std::path::Path;
use std::time::Duration;

use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use strum_macros::EnumIter;

use crate::{
    error::{ConfigError, ExecutionError},
    execution_output::ExecutionOutput,
    extension_map::ExtensionMap,
    impls,
    isa_base::ISABase,
};

#[derive(
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Clone,
    Copy,
    Serialize,
    Deserialize,
    Hash,
    EnumIter,
    ValueEnum,
)]
pub enum RiscVImpl {
    Spike,
    Rocket,
    PicoRV32,
    CVA6,
}

impl Display for RiscVImpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            RiscVImpl::Spike => "Spike",
            RiscVImpl::Rocket => "Rocket",
            RiscVImpl::PicoRV32 => "PicoRV32",
            RiscVImpl::CVA6 => "CVA6",
        };
        write!(f, "{name}")
    }
}

impl RiscVImpl {
    pub fn supported_isa_bases(&self) -> Vec<ISABase> {
        match self {
            RiscVImpl::Spike => impls::spike::supported_isa_bases(),
            RiscVImpl::Rocket => impls::rocket::supported_isa_bases(),
            RiscVImpl::PicoRV32 => impls::picorv32::supported_isa_bases(),
            RiscVImpl::CVA6 => impls::cva6::supported_isa_bases(),
        }
    }

    pub fn extension_map(&self) -> ExtensionMap {
        match self {
            RiscVImpl::Spike => impls::spike::extensions(),
            RiscVImpl::Rocket => impls::rocket::extensions(),
            RiscVImpl::PicoRV32 => impls::picorv32::extensions(),
            RiscVImpl::CVA6 => impls::cva6::extensions(),
        }
    }

    pub fn linker_script_content(&self) -> &'static str {
        match self {
            RiscVImpl::Spike => impls::spike::linker_script_content(),
            RiscVImpl::Rocket => impls::rocket::linker_script_content(),
            RiscVImpl::PicoRV32 => impls::picorv32::linker_script_content(),
            RiscVImpl::CVA6 => impls::cva6::linker_script_content(),
        }
    }

    pub fn user_mem_range(&self) -> (u64, u64) {
        match self {
            RiscVImpl::Spike => impls::spike::user_mem_range(),
            RiscVImpl::Rocket => impls::rocket::user_mem_range(),
            RiscVImpl::PicoRV32 => impls::picorv32::user_mem_range(),
            RiscVImpl::CVA6 => impls::cva6::user_mem_range(),
        }
    }

    pub fn user_mem_start(&self) -> u64 {
        self.user_mem_range().0
    }

    pub fn build_asm_content(
        &self,
        user_insts: &[String],
        isa_base: ISABase,
    ) -> Result<String, ConfigError> {
        match self {
            RiscVImpl::Spike => impls::spike::build_asm_content(user_insts, isa_base),
            RiscVImpl::Rocket => impls::rocket::build_asm_content(user_insts, isa_base),
            RiscVImpl::PicoRV32 => impls::picorv32::build_asm_content(user_insts, isa_base),
            RiscVImpl::CVA6 => impls::cva6::build_asm_content(user_insts, isa_base),
        }
    }

    pub fn execute<P: AsRef<Path>>(
        &self,
        run_root: P,
        isa_base: ISABase,
        user_insts: &[String],
        timeout: Option<Duration>,
    ) -> Result<ExecutionOutput, ExecutionError> {
        let run_root = run_root.as_ref();
        let impl_name = format!("{:?}", self);
        let isa_base_name = format!("{:?}", isa_base);

        if !self.supported_isa_bases().contains(&isa_base) {
            return Err(ExecutionError::UnsupportedIsaBase {
                impl_name: impl_name.clone(),
                isa_base: isa_base_name.clone(),
            });
        }

        match self {
            RiscVImpl::Spike => impls::spike::execute(run_root, isa_base, user_insts, timeout)
                .map_err(|e| ExecutionError::ImplementationFailed {
                    impl_name: impl_name.clone(),
                    isa_base: isa_base_name.clone(),
                    source: e,
                }),
            RiscVImpl::Rocket => impls::rocket::execute(run_root, isa_base, user_insts, timeout)
                .map_err(|e| ExecutionError::ImplementationFailed {
                    impl_name: impl_name.clone(),
                    isa_base: isa_base_name.clone(),
                    source: e,
                }),
            RiscVImpl::PicoRV32 => {
                impls::picorv32::execute(run_root, isa_base, user_insts, timeout).map_err(|e| {
                    ExecutionError::ImplementationFailed {
                        impl_name: impl_name.clone(),
                        isa_base: isa_base_name.clone(),
                        source: e,
                    }
                })
            }
            RiscVImpl::CVA6 => impls::cva6::execute(run_root, isa_base, user_insts, timeout)
                .map_err(|e| ExecutionError::ImplementationFailed {
                    impl_name: impl_name.clone(),
                    isa_base: isa_base_name.clone(),
                    source: e,
                }),
        }
    }
}
