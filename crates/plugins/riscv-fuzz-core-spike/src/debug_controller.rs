use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpStream};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Duration, Instant};

const IR_DMI: u64 = 0x11;
const IR_DTMCS: u64 = 0x10;
const IR_LENGTH: usize = 5;
const DMI_ABITS: usize = 7;
const DMI_LENGTH: usize = DMI_ABITS + 34;

const DMI_OP_NOP: u64 = 0;
const DMI_OP_READ: u64 = 1;
const DMI_OP_WRITE: u64 = 2;
const DMI_STATUS_SUCCESS: u8 = 0;
const DMI_STATUS_FAILED: u8 = 2;
const DMI_STATUS_BUSY: u8 = 3;

const DM_DATA0: u32 = 0x04;
const DM_DMCONTROL: u32 = 0x10;
const DM_DMSTATUS: u32 = 0x11;
const DM_ABSTRACTCS: u32 = 0x16;
const DM_COMMAND: u32 = 0x17;
const DM_PROGBUF0: u32 = 0x20;

const DMCONTROL_DMACTIVE: u32 = 1;
const DMCONTROL_RESUMEREQ: u32 = 1 << 30;
const DMCONTROL_HALTREQ: u32 = 1 << 31;
const DMSTATUS_ALLRESUMEACK: u32 = 1 << 17;
const DMSTATUS_ANYHALTED: u32 = 1 << 8;
const ABSTRACTCS_BUSY: u32 = 1 << 12;
const ABSTRACTCS_CMDERR_MASK: u32 = 0x7 << 8;
const ABSTRACTCS_CMDERR_BUSY: u32 = 1;

const ACCESS_REGISTER_AARSIZE_OFFSET: u32 = 20;
const ACCESS_REGISTER_POSTEXEC: u32 = 1 << 18;
const ACCESS_REGISTER_TRANSFER: u32 = 1 << 17;
const ACCESS_REGISTER_WRITE: u32 = 1 << 16;
const AARSIZE_32: u32 = 2;
const AARSIZE_64: u32 = 3;

const CSR_DCSR: u16 = 0x7b0;
const CSR_DPC: u16 = 0x7b1;
const DCSR_EBREAKM: u32 = 1 << 15;
const DCSR_STEP: u32 = 1 << 2;

// Program Buffer sequence used after the DRET capsule's EBREAK has entered Debug Mode:
//   csrrw x31, dpc, x24  -- x31 = generated DRET PC, dpc = local continuation from x24
//   sw    x0, 0x108(x0)  -- report RESUMING to Spike's Debug Module bookkeeping
//   jalr  x0, x31, 0     -- fetch the generated DRET while still in Debug Mode
const CSRRW_X31_DPC_X24: u32 = ((CSR_DPC as u32) << 20) | (24 << 15) | (1 << 12) | (31 << 7) | 0x73;
const SW_X0_DEBUG_RESUMING: u32 = (0x08 << 25) | (2 << 12) | (0x08 << 7) | 0x23;
const JALR_X0_X31_0: u32 = (31 << 15) | 0x67;

#[derive(Debug, Clone, Copy)]
struct DmiResponse {
    status: u8,
    data: u32,
}

struct RemoteBitBang {
    stream: TcpStream,
}

impl RemoteBitBang {
    fn connect(port: u16, deadline: Instant) -> Result<Self, String> {
        let address = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
        loop {
            match TcpStream::connect(address) {
                Ok(stream) => {
                    let socket_timeout = deadline
                        .saturating_duration_since(Instant::now())
                        .clamp(Duration::from_millis(1), Duration::from_secs(10));
                    stream
                        .set_nodelay(true)
                        .map_err(|error| format!("enable TCP_NODELAY: {error}"))?;
                    stream
                        .set_read_timeout(Some(socket_timeout))
                        .map_err(|error| format!("set remote-bitbang read timeout: {error}"))?;
                    stream
                        .set_write_timeout(Some(socket_timeout))
                        .map_err(|error| format!("set remote-bitbang write timeout: {error}"))?;
                    return Ok(Self { stream });
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::ConnectionRefused
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::AddrNotAvailable
                    ) && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(error) => {
                    return Err(format!(
                        "connect to Spike remote-bitbang port {port}: {error}"
                    ));
                }
            }
        }
    }

    fn pin(tck: bool, tms: bool, tdi: bool) -> u8 {
        b'0' + ((tck as u8) << 2) + ((tms as u8) << 1) + tdi as u8
    }

    fn append_clock(commands: &mut Vec<u8>, tms: bool, tdi: bool) {
        commands.push(Self::pin(false, tms, tdi));
        commands.push(Self::pin(true, tms, tdi));
        commands.push(Self::pin(false, tms, tdi));
    }

    fn transact(&mut self, commands: &[u8], response_bits: usize) -> Result<u64, String> {
        self.stream
            .write_all(commands)
            .map_err(|error| format!("write remote-bitbang commands: {error}"))?;
        self.stream
            .flush()
            .map_err(|error| format!("flush remote-bitbang commands: {error}"))?;

        let mut responses = vec![0u8; response_bits];
        self.stream.read_exact(&mut responses).map_err(|error| {
            if matches!(
                error.kind(),
                io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionAborted
            ) {
                format!("remote-bitbang transport closed: {error}")
            } else {
                format!("read remote-bitbang TDO responses: {error}")
            }
        })?;
        let mut value = 0u64;
        for (bit, response) in responses.into_iter().enumerate() {
            match response {
                b'0' => {}
                b'1' => value |= 1u64 << bit,
                other => {
                    return Err(format!(
                        "invalid remote-bitbang TDO response byte 0x{other:02x}"
                    ));
                }
            }
        }
        Ok(value)
    }

    fn reset(&mut self) -> Result<(), String> {
        let mut commands = vec![b'r'];
        Self::append_clock(&mut commands, false, false);
        self.transact(&commands, 0)?;
        Ok(())
    }

    fn set_ir(&mut self, instruction: u64) -> Result<(), String> {
        let mut commands = Vec::new();
        Self::append_clock(&mut commands, true, false); // Select-DR
        Self::append_clock(&mut commands, true, false); // Select-IR
        Self::append_clock(&mut commands, false, false); // Capture-IR
        Self::append_clock(&mut commands, false, false); // Shift-IR
        for bit in 0..IR_LENGTH {
            Self::append_clock(
                &mut commands,
                bit + 1 == IR_LENGTH,
                ((instruction >> bit) & 1) != 0,
            );
        }
        Self::append_clock(&mut commands, true, false); // Update-IR
        Self::append_clock(&mut commands, false, false); // Run-Test/Idle
        self.transact(&commands, 0)?;
        Ok(())
    }

    fn scan_dr(&mut self, input: u64, bits: usize) -> Result<u64, String> {
        let mut commands = Vec::with_capacity(bits * 4 + 16);
        Self::append_clock(&mut commands, true, false); // Select-DR
        Self::append_clock(&mut commands, false, false); // Capture-DR
        Self::append_clock(&mut commands, false, false); // Shift-DR
        for bit in 0..bits {
            commands.push(b'R');
            Self::append_clock(&mut commands, bit + 1 == bits, ((input >> bit) & 1) != 0);
        }
        Self::append_clock(&mut commands, true, false); // Update-DR
        Self::append_clock(&mut commands, false, false); // Run-Test/Idle
        self.transact(&commands, bits)
    }

    fn reset_dmi(&mut self) -> Result<(), String> {
        self.set_ir(IR_DTMCS)?;
        self.scan_dr(1 << 16, 32)?;
        self.set_ir(IR_DMI)
    }

    fn dmi_exchange(&mut self, address: u32, data: u32, op: u64) -> Result<DmiResponse, String> {
        let request = ((address as u64) << 34) | ((data as u64) << 2) | op;
        self.scan_dr(request, DMI_LENGTH)?;
        let raw = self.scan_dr(DMI_OP_NOP, DMI_LENGTH)?;
        Ok(DmiResponse {
            status: (raw & 0x3) as u8,
            data: ((raw >> 2) & 0xffff_ffff) as u32,
        })
    }

    fn dmi_operation(&mut self, address: u32, data: u32, op: u64) -> Result<u32, String> {
        for _ in 0..16 {
            let response = self.dmi_exchange(address, data, op)?;
            match response.status {
                DMI_STATUS_SUCCESS => return Ok(response.data),
                DMI_STATUS_BUSY => {
                    self.reset_dmi()?;
                    thread::yield_now();
                }
                DMI_STATUS_FAILED => {
                    return Err(format!("DMI operation failed at address 0x{address:x}"));
                }
                status => {
                    return Err(format!(
                        "reserved DMI status {status} at address 0x{address:x}"
                    ));
                }
            }
        }
        Err(format!(
            "DMI operation remained busy at address 0x{address:x}"
        ))
    }

    fn dmi_read(&mut self, address: u32) -> Result<u32, String> {
        self.dmi_operation(address, 0, DMI_OP_READ)
    }

    fn dmi_write(&mut self, address: u32, data: u32) -> Result<(), String> {
        self.dmi_operation(address, data, DMI_OP_WRITE)?;
        Ok(())
    }
}

fn is_remote_transport_closed(error: &str) -> bool {
    error.contains("remote-bitbang transport closed:")
}

struct DebugController {
    transport: RemoteBitBang,
    xlen: u32,
    deadline: Instant,
    progress: Sender<()>,
}

impl DebugController {
    fn new(port: u16, xlen: u32, deadline: Instant, progress: Sender<()>) -> Result<Self, String> {
        let mut transport = RemoteBitBang::connect(port, deadline)?;
        transport
            .reset()
            .map_err(|error| format!("reset JTAG TAP: {error}"))?;
        transport
            .set_ir(IR_DMI)
            .map_err(|error| format!("select JTAG DMI instruction: {error}"))?;
        Ok(Self {
            transport,
            xlen,
            deadline,
            progress,
        })
    }

    fn ensure_deadline(&self, operation: &str) -> Result<(), String> {
        if Instant::now() >= self.deadline {
            Err(format!("timed out while {operation}"))
        } else {
            Ok(())
        }
    }

    fn dmcontrol(hart: u32, flags: u32) -> u32 {
        let hartsel_lo = (hart & 0x3ff) << 16;
        let hartsel_hi = ((hart >> 10) & 0x3ff) << 6;
        DMCONTROL_DMACTIVE | hartsel_lo | hartsel_hi | flags
    }

    fn select_hart(&mut self, hart: u32) -> Result<(), String> {
        self.transport
            .dmi_write(DM_DMCONTROL, Self::dmcontrol(hart, 0))
    }

    fn wait_status(&mut self, mask: u32, operation: &str) -> Result<u32, String> {
        loop {
            self.ensure_deadline(operation)?;
            let status = self.transport.dmi_read(DM_DMSTATUS)?;
            if status & mask != 0 {
                return Ok(status);
            }
            thread::yield_now();
        }
    }

    fn wait_abstract_command(&mut self) -> Result<(), String> {
        let mut polls = 0u64;
        loop {
            self.ensure_deadline("waiting for an abstract Debug Module command")?;
            let abstractcs = self.transport.dmi_read(DM_ABSTRACTCS)?;
            polls += 1;
            if abstractcs & ABSTRACTCS_BUSY == 0 {
                let error = (abstractcs & ABSTRACTCS_CMDERR_MASK) >> 8;
                if error == ABSTRACTCS_CMDERR_BUSY {
                    // cmderr is sticky. A repeated DMI observation can leave BUSY set even
                    // though Spike's original abstract command has completed and its result is
                    // available. Clear only this explicitly recoverable status after BUSY drops;
                    // all architectural command errors remain fatal.
                    self.transport
                        .dmi_write(DM_ABSTRACTCS, ABSTRACTCS_CMDERR_MASK)?;
                    let cleared = self.transport.dmi_read(DM_ABSTRACTCS)?;
                    if cleared & (ABSTRACTCS_BUSY | ABSTRACTCS_CMDERR_MASK) == 0 {
                        return Ok(());
                    }
                    return Err(format!(
                        "failed to clear completed abstract command's sticky busy status: abstractcs=0x{cleared:08x}"
                    ));
                }
                if error != 0 {
                    return Err(format!(
                        "abstract Debug Module command failed after {polls} status poll(s): abstractcs=0x{abstractcs:08x}, cmderr={error}"
                    ));
                }
                return Ok(());
            }
            thread::yield_now();
        }
    }

    fn access_register_command(&self, size: u32, register: u16, write: bool) -> u32 {
        (size << ACCESS_REGISTER_AARSIZE_OFFSET)
            | ACCESS_REGISTER_TRANSFER
            | if write { ACCESS_REGISTER_WRITE } else { 0 }
            | register as u32
    }

    fn read_register(&mut self, register: u16, size: u32) -> Result<u64, String> {
        let command = self.access_register_command(size, register, false);
        self.transport.dmi_write(DM_COMMAND, command)?;
        self.wait_abstract_command()?;
        let low = self.transport.dmi_read(DM_DATA0)? as u64;
        let high = if size == AARSIZE_64 {
            (self.transport.dmi_read(DM_DATA0 + 1)? as u64) << 32
        } else {
            0
        };
        Ok(low | high)
    }

    fn write_register(&mut self, register: u16, size: u32, value: u64) -> Result<(), String> {
        self.transport.dmi_write(DM_DATA0, value as u32)?;
        if size == AARSIZE_64 {
            self.transport
                .dmi_write(DM_DATA0 + 1, (value >> 32) as u32)?;
        }
        let command = self.access_register_command(size, register, true);
        self.transport.dmi_write(DM_COMMAND, command)?;
        self.wait_abstract_command()
    }

    fn prepare_hart(&mut self, hart: u32) -> Result<(), String> {
        self.transport
            .dmi_write(DM_DMCONTROL, Self::dmcontrol(hart, DMCONTROL_HALTREQ))
            .map_err(|error| format!("request initial halt for hart {hart}: {error}"))?;
        self.wait_status(DMSTATUS_ANYHALTED, "waiting for initial Debug Mode entry")
            .map_err(|error| format!("wait for initial halt of hart {hart}: {error}"))?;
        self.select_hart(hart)
            .map_err(|error| format!("select initially halted hart {hart}: {error}"))?;

        let dcsr = self
            .read_register(CSR_DCSR, AARSIZE_32)
            .map_err(|error| format!("read initial dcsr for hart {hart}: {error}"))?
            as u32;
        let controlled = (dcsr | DCSR_EBREAKM) & !DCSR_STEP;
        self.write_register(CSR_DCSR, AARSIZE_32, controlled as u64)
            .map_err(|error| format!("write controlled dcsr for hart {hart}: {error}"))?;
        let confirmed = self
            .read_register(CSR_DCSR, AARSIZE_32)
            .map_err(|error| format!("verify controlled dcsr for hart {hart}: {error}"))?
            as u32;
        if confirmed & DCSR_EBREAKM == 0 || confirmed & DCSR_STEP != 0 {
            return Err(format!(
                "failed to establish DCSR Debug Mode entry policy for hart {hart}: wrote 0x{controlled:08x}, read 0x{confirmed:08x}"
            ));
        }
        self.resume_hart(hart)
            .map_err(|error| format!("resume prepared hart {hart}: {error}"))
    }

    fn resume_hart(&mut self, hart: u32) -> Result<(), String> {
        self.transport
            .dmi_write(DM_DMCONTROL, Self::dmcontrol(hart, DMCONTROL_RESUMEREQ))?;
        self.wait_status(
            DMSTATUS_ALLRESUMEACK,
            "waiting for Debug Module resume acknowledgement",
        )?;
        self.select_hart(hart)?;
        let _ = self.progress.send(());
        Ok(())
    }

    fn execute_generated_dret(&mut self, hart: u32, dret_pc: u64) -> Result<(), String> {
        let size = if self.xlen == 64 {
            AARSIZE_64
        } else {
            AARSIZE_32
        };
        self.write_register(CSR_DPC, size, dret_pc)
            .map_err(|error| format!("redirect hart {hart} dpc to DRET 0x{dret_pc:x}: {error}"))?;

        for (offset, instruction) in [CSRRW_X31_DPC_X24, SW_X0_DEBUG_RESUMING, JALR_X0_X31_0]
            .into_iter()
            .enumerate()
        {
            self.transport
                .dmi_write(DM_PROGBUF0 + offset as u32, instruction)?;
        }

        let command = (size << ACCESS_REGISTER_AARSIZE_OFFSET) | ACCESS_REGISTER_POSTEXEC;
        self.transport.dmi_write(DM_COMMAND, command)?;

        // The Program Buffer deliberately leaves Debug Mode through the generated DRET
        // instead of returning to the Debug ROM, so abstractcs stays busy. Its explicit
        // RESUMING store creates a resume acknowledgement even if the program immediately
        // enters Debug Mode again; reset only the Debug Module bookkeeping afterward so another
        // EBREAK/DRET pair can be serviced.
        self.wait_status(
            DMSTATUS_ALLRESUMEACK,
            "waiting for the DRET Program Buffer to report resume",
        )?;
        self.transport.dmi_write(DM_DMCONTROL, 0)?;
        self.transport
            .dmi_write(DM_DMCONTROL, Self::dmcontrol(hart, 0))?;
        let dmcontrol = self.transport.dmi_read(DM_DMCONTROL)?;
        if dmcontrol & DMCONTROL_DMACTIVE == 0 {
            return Err(format!(
                "failed to reactivate Debug Module after DRET on hart {hart}: dmcontrol=0x{dmcontrol:08x}"
            ));
        }
        let _ = self.progress.send(());
        Ok(())
    }

    fn run(
        &mut self,
        hart_count: u32,
        expected_dret_sites: &BTreeMap<u64, u64>,
        breakpoint_widths: &BTreeMap<u64, u64>,
    ) -> Result<(), String> {
        if hart_count == 0 {
            return Err("Debug controller requires at least one hart".to_string());
        }
        for hart in 0..hart_count {
            self.prepare_hart(hart)?;
        }

        let expected_dret_pcs = expected_dret_sites
            .values()
            .copied()
            .collect::<BTreeSet<_>>();
        let mut observed = BTreeSet::new();
        loop {
            self.ensure_deadline("monitoring Debug Mode entries")?;
            for hart in 0..hart_count {
                if let Err(error) = self.select_hart(hart) {
                    if observed == expected_dret_pcs && is_remote_transport_closed(&error) {
                        return Ok(());
                    }
                    return Err(format!(
                        "select hart {hart} while monitoring Debug Mode: {error}"
                    ));
                }
                let status = match self.transport.dmi_read(DM_DMSTATUS) {
                    Ok(status) => status,
                    Err(error)
                        if observed == expected_dret_pcs && is_remote_transport_closed(&error) =>
                    {
                        return Ok(());
                    }
                    Err(error) => {
                        return Err(format!(
                            "debug transport ended before every DRET executed ({observed:?} of {expected_dret_pcs:?}): {error}"
                        ));
                    }
                };
                if status & DMSTATUS_ANYHALTED == 0 {
                    continue;
                }

                let dpc_size = if self.xlen == 64 {
                    AARSIZE_64
                } else {
                    AARSIZE_32
                };
                let dpc = match self.read_register(CSR_DPC, dpc_size) {
                    Ok(dpc) => dpc,
                    Err(error)
                        if observed == expected_dret_pcs && is_remote_transport_closed(&error) =>
                    {
                        return Ok(());
                    }
                    Err(error) => {
                        return Err(format!(
                            "read hart {hart} dpc while monitoring Debug Mode: {error}"
                        ));
                    }
                };
                if let Some(&dret_pc) = expected_dret_sites.get(&dpc) {
                    let final_expected_dret = observed
                        .iter()
                        .copied()
                        .chain(std::iter::once(dret_pc))
                        .collect::<BTreeSet<_>>()
                        == expected_dret_pcs;
                    match self.execute_generated_dret(hart, dret_pc) {
                        Ok(()) => {
                            observed.insert(dret_pc);
                        }
                        Err(error) if final_expected_dret && is_remote_transport_closed(&error) => {
                            // The final DRET may return directly into the program's exit path,
                            // closing remote-bitbang before the Debug Module acknowledgement can
                            // be sampled. Spike's process status and traced DRET row remain
                            // available to validate architectural completion.
                            return Ok(());
                        }
                        Err(error) => return Err(error),
                    }
                } else if let Some(&width) = breakpoint_widths.get(&dpc) {
                    let continuation = dpc.checked_add(width).ok_or_else(|| {
                        format!("breakpoint continuation overflow for hart {hart} at dpc=0x{dpc:x}")
                    })?;
                    self.write_register(CSR_DPC, dpc_size, continuation)
                        .map_err(|error| {
                            format!("advance hart {hart} past breakpoint at 0x{dpc:x}: {error}")
                        })?;
                    if let Err(error) = self.resume_hart(hart) {
                        if observed == expected_dret_pcs && is_remote_transport_closed(&error) {
                            return Ok(());
                        }
                        return Err(format!(
                            "resume hart {hart} after breakpoint at 0x{dpc:x}: {error}"
                        ));
                    }
                } else {
                    return Err(format!(
                        "hart {hart} entered Debug Mode at unexpected dpc=0x{dpc:x}; no generated DRET capsule or EBREAK/C.EBREAK exists there"
                    ));
                }
            }
            thread::yield_now();
        }
    }
}

pub(crate) fn drive_dret_debug_mode(
    port: u16,
    xlen: u32,
    hart_count: u32,
    expected_dret_sites: BTreeMap<u64, u64>,
    breakpoint_widths: BTreeMap<u64, u64>,
    timeout: Duration,
    progress: Sender<()>,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    let mut controller = DebugController::new(port, xlen, deadline, progress)?;
    controller.run(hart_count, &expected_dret_sites, &breakpoint_widths)
}

