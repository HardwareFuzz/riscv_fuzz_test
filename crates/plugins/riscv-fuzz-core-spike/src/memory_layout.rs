//! Physical memory planning for Spike's own wrapper and a shared testcase.
//!
//! Testcase bytes retain the addresses selected for the DUT. Only the Spike
//! wrapper moves; its final PCs and all ordinary writes remain observable.

use super::metadata::additional_ordinary_ram_ranges;

const PAGE_SIZE: u64 = 0x1000;
const RAM_START: u64 = 0x8000_0000;
const RAM_SIZE: u64 = 0x8000_0000;
const PROFILED_RAM_END: u64 = 0x9000_0000;
const IMAGE_SIZE: u64 = 0x10_0000;
const BOOT_ROM: (u64, u64) = (0x1000, 0x2000);

fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn owned_layout_argument(argument: &str) -> bool {
    argument.starts_with("-m")
        || argument.starts_with("-p")
        || [
            "--memory",
            "--pc",
            "--pcs",
            "--hartids",
            "--dtb",
            "--dtb-discovery",
            "--disable-dtb",
            "--device",
            "--extlib",
            "--kernel",
            "--initrd",
        ]
        .iter()
        .any(|name| argument == *name || argument.starts_with(&format!("{name}=")))
}

#[derive(Debug)]
pub(crate) struct SpikeMemoryLayout {
    pub(crate) image_start: u64,
    testcase: Option<(u64, u64)>,
    additional_ram: Option<(u64, u64)>,
    direct_boot: bool,
}

impl SpikeMemoryLayout {
    pub(crate) fn plan(
        testcase_inclusive: Option<(u64, u64)>,
        custom_arguments: &[String],
    ) -> Result<Self, String> {
        let mut layout = Self {
            image_start: RAM_START,
            testcase: None,
            additional_ram: None,
            direct_boot: false,
        };
        let Some((start, inclusive_end)) = testcase_inclusive else {
            return Ok(layout);
        };
        if start > inclusive_end {
            return Err("testcase RAM start exceeds its inclusive end".into());
        }
        let end = inclusive_end
            .checked_add(1)
            .ok_or("testcase RAM exclusive end overflows")?;
        if let Some(argument) = custom_arguments
            .iter()
            .find(|argument| owned_layout_argument(argument))
        {
            return Err(format!(
                "provider-owned physical memory/startup conflicts with custom Spike argument `{argument}`"
            ));
        }
        layout.testcase = Some((start, end));
        if !(RAM_START <= start && end <= PROFILED_RAM_END) {
            let page_start = start & !(PAGE_SIZE - 1);
            let page_end = end
                .checked_add(PAGE_SIZE - 1)
                .ok_or("testcase RAM page-aligned end overflows")?
                & !(PAGE_SIZE - 1);
            if !additional_ordinary_ram_ranges()
                .iter()
                .any(|&(allowed_start, allowed_end)| {
                    allowed_start <= page_start && page_end <= allowed_end
                })
            {
                return Err(format!(
                    "testcase RAM [0x{start:x},0x{end:x}) is outside the explicitly supported ordinary RAM windows"
                ));
            }
            layout.additional_ram = Some((page_start, page_end));
            // In the supported Spike, sim_t::reset skips set_rom() when DTB
            // is disabled; its constructor creates ordinary mem_t devices
            // without adding CLINT/PLIC/ROM. Per-hart --pcs overrides the
            // processor reset PC directly, rather than changing a ROM target.
            layout.direct_boot = overlaps((page_start, page_end), BOOT_ROM);
        }

        // Reserve a whole image window, including both hart slots, wrapper,
        // synchronization data, trap scratch and any linker-created padding.
        // Choosing it before assembly makes the selection independent of
        // executed DUT values and preserves the same generated input bytes.
        while overlaps(
            (layout.image_start, layout.image_start + IMAGE_SIZE),
            (start, end),
        ) {
            layout.image_start += IMAGE_SIZE;
            if layout.image_start + IMAGE_SIZE > PROFILED_RAM_END {
                return Err(format!(
                    "no complete Spike image window remains outside testcase RAM [0x{start:x},0x{end:x})"
                ));
            }
        }
        Ok(layout)
    }

    pub(crate) fn memory_map_argument(&self) -> Option<String> {
        self.additional_ram.map(|(start, end)| {
            // Supplying -m replaces Spike's default map; retain its high RAM
            // for the ELF, then add the same physical data bytes as the DUT.
            format!(
                "-m0x{RAM_START:x}:0x{RAM_SIZE:x},0x{start:x}:0x{:x}",
                end - start
            )
        })
    }

    pub(crate) fn boot_arguments(&self, entry: u64, hart_count: u32) -> Vec<String> {
        if !self.direct_boot {
            return Vec::new();
        }
        let pcs = (0..hart_count)
            .map(|hart| format!("{hart}:0x{entry:x}"))
            .collect::<Vec<_>>()
            .join(",");
        vec!["--disable-dtb".into(), format!("--pcs={pcs}")]
    }

    /// Inspect the actual ELF load headers, including zero-fill memory. This
    /// catches orphans/absolute sections outside the planned wrapper, and is
    /// repeated when reusing a previously prepared image.
    pub(crate) fn validate_elf(&self, bytes: &[u8]) -> Result<ValidatedElfLayout, String> {
        if bytes.get(..4) != Some(b"\x7fELF".as_slice())
            || bytes.get(5) != Some(&1)
            || bytes.get(6) != Some(&1)
            || read_le(bytes, 16, 2)? != 2
            || read_le(bytes, 18, 2)? != 243
        {
            return Err("Spike image must be a little-endian RISC-V executable ELF".into());
        }
        let is_64 = match bytes.get(4) {
            Some(1) => false,
            Some(2) => true,
            _ => return Err("Spike image has an unsupported ELF class".into()),
        };
        let word = if is_64 { 8 } else { 4 };
        let entry = read_le(bytes, 24, word)?;
        let (phoff_offset, phsize_offset, phnum_offset, min_phsize) = if is_64 {
            (32, 54, 56, 56)
        } else {
            (28, 42, 44, 32)
        };
        let phoff = read_le(bytes, phoff_offset, word)?;
        let phsize = read_le(bytes, phsize_offset, 2)?;
        let phnum = read_le(bytes, phnum_offset, 2)?;
        // fesvr's ELF loader walks fixed-size Elf32/64_Phdr records; accept
        // only the same stride so validation and loading see identical data.
        if phsize != min_phsize || phnum == 0 || phnum == 0xffff {
            return Err("Spike image has invalid or unsupported program headers".into());
        }
        let mut segments = Vec::new();
        for index in 0..phnum {
            let offset = index
                .checked_mul(phsize)
                .and_then(|offset| phoff.checked_add(offset))
                .ok_or("Spike ELF program-header offset overflows")?;
            let offset =
                usize::try_from(offset).map_err(|_| "Spike ELF header offset is too large")?;
            let get = |field: usize, size| -> Result<u64, String> {
                read_le(
                    bytes,
                    offset
                        .checked_add(field)
                        .ok_or("Spike ELF field offset overflows")?,
                    size,
                )
            };
            if get(0, 4)? != 1 {
                continue;
            }
            let (file_offset, virtual_address, address, file_size, memory_size, flags) = if is_64 {
                (
                    get(8, 8)?,
                    get(16, 8)?,
                    get(24, 8)?,
                    get(32, 8)?,
                    get(40, 8)?,
                    get(4, 4)?,
                )
            } else {
                (
                    get(4, 4)?,
                    get(8, 4)?,
                    get(12, 4)?,
                    get(16, 4)?,
                    get(20, 4)?,
                    get(24, 4)?,
                )
            };
            if file_size > memory_size
                || file_offset
                    .checked_add(file_size)
                    .is_none_or(|end| end > bytes.len() as u64)
            {
                return Err(format!(
                    "Spike ELF PT_LOAD {index} has invalid file/memory sizes"
                ));
            }
            if memory_size == 0 {
                continue;
            }
            let end = address
                .checked_add(memory_size)
                .ok_or("Spike ELF PT_LOAD end overflows")?;
            if virtual_address != address {
                return Err(format!(
                    "Spike ELF PT_LOAD {index} requires an unconfigured VMA/PMA translation"
                ));
            }
            if address < self.image_start || end > self.image_start + IMAGE_SIZE {
                return Err(format!(
                    "Spike ELF PT_LOAD {index} [0x{address:x},0x{end:x}) escapes its reserved image [0x{:x},0x{:x})",
                    self.image_start,
                    self.image_start + IMAGE_SIZE
                ));
            }
            if self
                .testcase
                .is_some_and(|ram| overlaps((address, end), ram))
            {
                return Err(format!(
                    "Spike ELF PT_LOAD {index} overlaps physical testcase RAM"
                ));
            }
            segments.push(LoadSegment {
                start: address,
                end,
                flags,
            });
        }
        if !segments
            .iter()
            .any(|segment| segment.flags & 1 != 0 && segment.start <= entry && entry < segment.end)
        {
            return Err("Spike ELF entry is outside its executable load segments".into());
        }
        Ok(ValidatedElfLayout { entry, segments })
    }

    pub(crate) fn evidence_json(&self, elf: &ValidatedElfLayout, hart_count: u32) -> String {
        fn range_json(range: Option<(u64, u64)>) -> String {
            range.map_or_else(|| "null".into(), |(start, end)| format!("[{start},{end}]"))
        }
        let segments = elf
            .segments
            .iter()
            .map(|segment| {
                format!(
                    "{{\"start\":{},\"end_exclusive\":{},\"flags\":{}}}",
                    segment.start, segment.end, segment.flags
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let boot_arguments = self
            .boot_arguments(elf.entry, hart_count)
            .iter()
            .map(|argument| format!("\"{argument}\""))
            .collect::<Vec<_>>()
            .join(",");
        let memory_argument = self
            .memory_map_argument()
            .map_or_else(|| "null".into(), |argument| format!("\"{argument}\""));
        format!(
            "{{\n  \"schema_version\": 1,\n  \"image_range\": [{},{}],\n  \"testcase_range\": {},\n  \"additional_ram_range\": {},\n  \"boot_rom_installed\": {},\n  \"elf_entry\": {},\n  \"hart_count\": {},\n  \"memory_argument\": {},\n  \"boot_arguments\": [{}],\n  \"load_segments\": [{}]\n}}\n",
            self.image_start,
            self.image_start + IMAGE_SIZE,
            range_json(self.testcase),
            range_json(self.additional_ram),
            !self.direct_boot,
            elf.entry,
            hart_count,
            memory_argument,
            boot_arguments,
            segments
        )
    }
}

fn read_le(bytes: &[u8], offset: usize, width: usize) -> Result<u64, String> {
    let end = offset
        .checked_add(width)
        .ok_or("Spike ELF field end overflows")?;
    let field = bytes.get(offset..end).ok_or("truncated Spike ELF")?;
    Ok(field.iter().enumerate().fold(0, |value, (index, byte)| {
        value | (u64::from(*byte) << (index * 8))
    }))
}

pub(crate) struct ValidatedElfLayout {
    pub(crate) entry: u64,
    segments: Vec<LoadSegment>,
}

struct LoadSegment {
    start: u64,
    end: u64,
    flags: u64,
}
