//! Pure-Rust Motorola DSP56300 emulator and MCPX DSP DMA engine.
//!
//! Emulates the Xbox MCPX APU's Global Processor (GP) and Encode Processor (EP) cores,
//! including 56-bit fixed-point Data ALU arithmetic, parallel moves, linear/modulo/bit-reverse
//! addressing, hardware `DO`/`REP` loops, core interrupt pipeline, peripheral registers, and
//! scatter-gather DMA transfers to guest scratch RAM and FIFOs.

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android"),
    feature = "dsp-recompiler"
))]
mod a64;
pub mod cpu;
pub mod dma;
pub mod emu;
pub mod rec;
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android"),
    feature = "dsp-recompiler"
))]
mod rec_a64;
#[cfg(all(
    feature = "dsp-recompiler",
    any(
        all(target_arch = "x86_64", any(unix, windows)),
        all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        )
    )
))]
mod rec_decode;
#[cfg(all(
    feature = "dsp-recompiler",
    any(
        all(target_arch = "x86_64", any(unix, windows)),
        all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        )
    )
))]
mod rec_test;
pub mod regs;
#[cfg(all(target_arch = "x86_64", any(unix, windows), feature = "dsp-recompiler"))]
mod x64;

use xb_types::state::{StateIo, Stateful};

pub use cpu::{DspCore, DspPeriph, OPCACHE_EMPTY};
pub use dma::{DmaReg, DspDma};
pub use rec::{has_recompiler, rec_selftest};
use regs::{
    DMA_CONTROL_RUNNING, DMA_CONTROL_STOPPED, DSP_SPACE_P, DSP_SPACE_X, DSP_SPACE_Y,
    INTERRUPT_DMA_EOL, INTERRUPT_START_FRAME,
};

/// Guest-RAM transfer callbacks used by DSP bootstrap and DMA operations.
///
/// The `write_to_ram` flag matches the reference's `dir` boolean convention:
/// * `true`: DSP writes data to guest RAM (scratch write or output FIFO write);
/// * `false`: DSP reads data from guest RAM (scratch read, P-RAM bootstrap, or input FIFO read).
pub trait DspBus {
    /// Transfers `buf.len()` bytes between the DSP and guest scratch memory at byte offset `addr`.
    fn scratch_rw(&mut self, buf: &mut [u8], addr: u32, write_to_ram: bool);

    /// Transfers `buf.len()` bytes between the DSP and guest FIFO channel `index` (`0..4`).
    fn fifo_rw(&mut self, buf: &mut [u8], index: u32, write_to_ram: bool);

    /// Writes `buf` from the DSP to guest scratch memory at byte offset `addr` without needing
    /// mutable access to `buf`.
    fn scratch_write(&mut self, buf: &[u8], addr: u32) {
        let mut tmp = buf.to_vec();
        self.scratch_rw(&mut tmp, addr, true);
    }

    /// Writes `buf` from the DSP to guest output FIFO channel `index` (`0..4`) without needing
    /// mutable access to `buf`.
    fn fifo_write(&mut self, buf: &[u8], index: u32) {
        let mut tmp = buf.to_vec();
        self.fifo_rw(&mut tmp, index, true);
    }
}

/// Complete state of a single MCPX DSP unit (core, DMA engine, cycle accumulator, and interrupts).
#[derive(Debug)]
pub struct DspState {
    /// Underlying Motorola DSP56300 core (`#[repr(C)]` for JIT offset access).
    pub core: Box<DspCore>,
    /// Scatter-gather DMA engine attached to peripherals `X:0xFFFFD4..=0xFFFFD7`.
    pub dma: DspDma,
    /// Signed cycle budget carried across [`DspState::run`] invocations.
    pub save_cycles: i32,
    /// Pending MCPX peripheral interrupt flags (`X:0xFFFFC5`).
    pub interrupts: u32,
    /// True for the Global Processor (GP), false for the Encode Processor (EP).
    pub is_gp: bool,
    /// Optional x86-64 JIT recompiler instance (lazily initialized on GP runs).
    rec: Option<Box<rec::DspRec>>,
    /// Tracks whether lazy JIT initialization has already been attempted.
    rec_init_attempted: bool,
}

/// Stack-allocated peripheral dispatch context borrowing DMA, interrupts, and the guest bus.
struct PeriphCtx<'a> {
    dma: &'a mut DspDma,
    interrupts: &'a mut u32,
    bus: &'a mut dyn DspBus,
}

impl DspPeriph for PeriphCtx<'_> {
    fn read_peripheral(&mut self, _core: &mut DspCore, address: u32) -> u32 {
        match address {
            0xFF_FFB3 => 0,
            0xFF_FFC5 => {
                let mut v = *self.interrupts;
                if self.dma.eol {
                    v |= INTERRUPT_DMA_EOL;
                }
                v
            }
            0xFF_FFD4 => self.dma.read(DmaReg::NextBlock),
            0xFF_FFD5 => self.dma.read(DmaReg::StartBlock),
            0xFF_FFD6 => self.dma.read(DmaReg::Control),
            0xFF_FFD7 => self.dma.read(DmaReg::Configuration),
            _ => 0x000A_BABA,
        }
    }

    fn write_peripheral(&mut self, core: &mut DspCore, address: u32, value: u32) {
        match address {
            0xFF_FFC4 => {
                if (value & 1) != 0 {
                    core.is_idle = true;
                }
            }
            0xFF_FFC5 => {
                *self.interrupts &= !value;
                if (value & INTERRUPT_DMA_EOL) != 0 {
                    self.dma.eol = false;
                }
            }
            0xFF_FFD4 => self.dma.write(DmaReg::NextBlock, value, core, self.bus),
            0xFF_FFD5 => self.dma.write(DmaReg::StartBlock, value, core, self.bus),
            0xFF_FFD6 => self.dma.write(DmaReg::Control, value, core, self.bus),
            0xFF_FFD7 => self.dma.write(DmaReg::Configuration, value, core, self.bus),
            _ => {}
        }
    }

    #[cfg(all(
        feature = "dsp-recompiler",
        any(
            all(target_arch = "x86_64", any(unix, windows)),
            all(
                target_arch = "aarch64",
                any(target_os = "macos", target_os = "linux", target_os = "android")
            )
        )
    ))]
    fn dma_running(&self) -> bool {
        (self.dma.control & DMA_CONTROL_RUNNING) != 0
    }

    fn tick_dma(&mut self, timer: &mut i32) {
        if (self.dma.control & DMA_CONTROL_RUNNING) != 0 {
            *timer += 1;
        }
        if *timer > 2 {
            *timer = 0;
            self.dma.control &= !DMA_CONTROL_RUNNING;
            self.dma.control |= DMA_CONTROL_STOPPED;
        }
    }
}

/// Maps a memory-space character (`'X'`, `'Y'`, `'P'`, case-insensitive) to its space constant.
fn parse_space(space: char) -> Option<u32> {
    match space {
        'X' | 'x' => Some(DSP_SPACE_X),
        'Y' | 'y' => Some(DSP_SPACE_Y),
        'P' | 'p' => Some(DSP_SPACE_P),
        _ => None,
    }
}

impl DspState {
    /// Creates a new DSP unit (`is_gp = true` for GP, `false` for EP) in its reset state.
    #[must_use]
    pub fn new(is_gp: bool) -> Self {
        Self {
            core: DspCore::new(is_gp),
            dma: DspDma::new(),
            save_cycles: 0,
            interrupts: 0,
            is_gp,
            rec: None,
            rec_init_attempted: false,
        }
    }

    /// Lazily initializes the JIT recompiler if this is the GP and the recompiler is enabled.
    fn ensure_rec(&mut self) -> Option<&mut rec::DspRec> {
        if !self.is_gp || !rec::rec_enabled() {
            return None;
        }
        if !self.rec_init_attempted {
            self.rec_init_attempted = true;
            self.rec = rec::DspRec::new(self.core.pram_gen, &self.core.pram).map(Box::new);
        }
        self.rec.as_deref_mut()
    }

    /// Returns true if the DSP56300 JIT recompiler is active and ready for this DSP unit.
    pub fn rec_ready(&mut self) -> bool {
        self.ensure_rec().is_some_and(|r| r.is_available())
    }

    /// Resets the DSP core and clears the saved cycle budget, preserving DSP memories.
    pub fn reset(&mut self) {
        self.core.reset();
        self.save_cycles = 0;
    }

    /// Loads the first `0x800` 24-bit words of P RAM from scratch offset `0` (boot ROM DMA),
    /// invalidates the opcode decode cache, and increments `core.pram_gen`.
    pub fn bootstrap(&mut self, bus: &mut dyn DspBus) {
        const BOOT_WORDS: usize = 0x800;
        let mut raw = vec![0u8; BOOT_WORDS * 4];
        bus.scratch_rw(&mut raw, 0, false);

        for (i, &chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            let word = u32::from_le_bytes(chunk);
            if (word & 0xFF00_0000) != 0 {
                log::trace!(target: "apu", "dsp bootstrap {i:04x}: {word:08x}");
            }
            self.core.pram[i] = word & 0x00FF_FFFF;
        }
        self.core.invalidate_pram_cache();
    }

    /// Signals the start-of-frame interrupt bit (`X:0xFFFFC5` bit 1).
    pub fn start_frame(&mut self) {
        self.interrupts |= INTERRUPT_START_FRAME;
    }

    /// Executes a single DSP56300 instruction.
    #[cfg(test)]
    pub fn step(&mut self, bus: &mut dyn DspBus) {
        let mut periph = PeriphCtx { dma: &mut self.dma, interrupts: &mut self.interrupts, bus };
        self.core.execute_instruction(&mut periph);
    }

    /// Runs the DSP for up to `cycles` cycles (using the x86-64 JIT recompiler on GP when
    /// available and enabled, otherwise falling back to the interpreter), stopping early if idle.
    pub fn run(&mut self, cycles: i32, bus: &mut dyn DspBus) {
        if self.is_gp && rec::rec_enabled() {
            if !self.rec_init_attempted {
                self.rec_init_attempted = true;
                self.rec = rec::DspRec::new(self.core.pram_gen, &self.core.pram).map(Box::new);
            }
            if let Some(rec) = self.rec.as_deref_mut() {
                let mut periph =
                    PeriphCtx { dma: &mut self.dma, interrupts: &mut self.interrupts, bus };
                if rec.run(&mut self.core, &mut self.save_cycles, cycles, &mut periph) {
                    return;
                }
            }
        }
        self.run_interp(cycles, bus);
    }

    /// Runs the DSP interpreter directly for up to `cycles` cycles, stopping early if idle.
    pub fn run_interp(&mut self, cycles: i32, bus: &mut dyn DspBus) {
        self.save_cycles = self.save_cycles.saturating_add(cycles);
        if self.save_cycles <= 0 {
            return;
        }

        let mut dma_timer = 0i32;

        while self.save_cycles > 0 {
            let mut periph =
                PeriphCtx { dma: &mut self.dma, interrupts: &mut self.interrupts, bus };
            self.core.execute_instruction(&mut periph);
            self.save_cycles -= i32::from(self.core.instr_cycle);
            self.core.cycle_count = self.core.cycle_count.wrapping_add(1);
            periph.tick_dma(&mut dma_timer);

            if self.core.is_idle {
                break;
            }
        }
    }

    /// Reads a 24-bit word from `'X'`, `'Y'`, or `'P'` memory space at `addr`.
    pub fn read_memory(&mut self, space: char, addr: u32, bus: &mut dyn DspBus) -> u32 {
        let Some(space_id) = parse_space(space) else {
            return 0;
        };
        let mut periph = PeriphCtx { dma: &mut self.dma, interrupts: &mut self.interrupts, bus };
        self.core.read_memory(space_id, addr, &mut periph)
    }

    /// Writes a 24-bit word to `'X'`, `'Y'`, or `'P'` memory space at `addr`.
    pub fn write_memory(&mut self, space: char, addr: u32, val: u32, bus: &mut dyn DspBus) {
        let Some(space_id) = parse_space(space) else {
            return;
        };
        let mut periph = PeriphCtx { dma: &mut self.dma, interrupts: &mut self.interrupts, bus };
        self.core.write_memory(space_id, addr, val, &mut periph);
    }

    /// Saves or loads the entire DSP unit (core registers, memories, stack, interrupts, DMA,
    /// and cycle budget) through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        self.core.state(io);
        self.dma.state(io);
        self.save_cycles.state(io);
        self.interrupts.state(io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use regs::*;

    struct MockBus {
        scratch: Vec<u8>,
        fifos: [Vec<u8>; 4],
    }

    impl MockBus {
        fn new(scratch_len: usize) -> Self {
            Self {
                scratch: vec![0u8; scratch_len],
                fifos: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            }
        }
    }

    impl DspBus for MockBus {
        fn scratch_rw(&mut self, buf: &mut [u8], addr: u32, write_to_ram: bool) {
            let start = addr as usize;
            let end = start + buf.len();
            if end <= self.scratch.len() {
                if write_to_ram {
                    self.scratch[start..end].copy_from_slice(buf);
                } else {
                    buf.copy_from_slice(&self.scratch[start..end]);
                }
            }
        }

        fn fifo_rw(&mut self, buf: &mut [u8], index: u32, write_to_ram: bool) {
            if write_to_ram {
                self.fifos[index as usize].extend_from_slice(buf);
            } else {
                buf.fill(0);
            }
        }
    }

    #[test]
    fn dsp_core_repr_c_offsets_are_accessible() {
        assert_eq!(std::mem::offset_of!(DspCore, is_gp), 0);
        assert!(std::mem::offset_of!(DspCore, pc) > 0);
        assert!(std::mem::offset_of!(DspCore, registers) > 0);
        assert!(std::mem::offset_of!(DspCore, xram) > 0);
        assert!(std::mem::offset_of!(DspCore, yram) > 0);
        assert!(std::mem::offset_of!(DspCore, pram) > 0);
        assert!(std::mem::offset_of!(DspCore, mixbuffer) > 0);
        assert!(std::mem::offset_of!(DspCore, pram_gen) > 0);
        assert!(std::mem::offset_of!(DspCore, sr_ext) > 0);
    }

    #[test]
    fn parallel_mac_and_sm_saturation_behave_as_specified() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        // X0 = 0x400000 (+0.5), Y0 = 0x400000 (+0.5)
        // Parallel ALU-only (0x2000xx): 0x2000_D0 = mpy +y0,x0,a -> A = +0.25 = 00:200000:000000
        dsp.core.registers[DSP_REG_X0] = 0x40_0000;
        dsp.core.registers[DSP_REG_Y0] = 0x40_0000;
        dsp.write_memory('P', 0, 0x20_00D0, &mut bus);
        dsp.step(&mut bus);

        assert_eq!(dsp.core.registers[DSP_REG_A2], 0x00);
        assert_eq!(dsp.core.registers[DSP_REG_A1], 0x20_0000);
        assert_eq!(dsp.core.registers[DSP_REG_A0], 0x00_0000);

        // Enable SM (bit 20 in sr_ext), set A = 00:600000:000000, B = 00:400000:000000,
        // execute `add b,a` (0x200010): sum is 00:A00000:000000 -> bits 55=0, 48=0, 47=1
        // -> saturates to 00:7FFFFF:FFFFFF with V and L set.
        dsp.core.sr_ext = DSP_SR_SM_BIT;
        dsp.core.registers[DSP_REG_A2] = 0;
        dsp.core.registers[DSP_REG_A1] = 0x60_0000;
        dsp.core.registers[DSP_REG_A0] = 0;
        dsp.core.registers[DSP_REG_B2] = 0;
        dsp.core.registers[DSP_REG_B1] = 0x40_0000;
        dsp.core.registers[DSP_REG_B0] = 0;
        dsp.write_memory('P', 1, 0x20_0010, &mut bus);
        dsp.step(&mut bus);

        assert_eq!(dsp.core.registers[DSP_REG_A2], 0x00);
        assert_eq!(dsp.core.registers[DSP_REG_A1], 0x7F_FFFF);
        assert_eq!(dsp.core.registers[DSP_REG_A0], 0xFF_FFFF);
        assert_ne!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_V), 0);
        assert_ne!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_L), 0);
    }

    #[test]
    fn hardware_do_loop_and_zero_count_skip_work() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        // P:0 = `do #5, $0002` (00000110_00000101_10000000 = 0x060580), P:1 = 0x000002 (LA)
        // P:2 = `inc a` (0x000008)
        // P:3 = `do #0, $0005` (0x060080), P:4 = 0x000005 (LA)
        // P:5 = `inc a` (must be skipped!)
        // P:6 = `nop`
        dsp.write_memory('P', 0, 0x06_0580, &mut bus);
        dsp.write_memory('P', 1, 0x00_0002, &mut bus);
        dsp.write_memory('P', 2, 0x00_0008, &mut bus);
        dsp.write_memory('P', 3, 0x06_0080, &mut bus);
        dsp.write_memory('P', 4, 0x00_0005, &mut bus);
        dsp.write_memory('P', 5, 0x00_0008, &mut bus);
        dsp.write_memory('P', 6, 0x00_0000, &mut bus);

        // Step through `do #5` + 5 iterations of `inc a` + `do #0` skip.
        for _ in 0..7 {
            dsp.step(&mut bus);
        }

        assert_eq!(dsp.core.registers[DSP_REG_A0], 5);
        assert_eq!(dsp.core.pc, 6);
        assert_eq!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_LF), 0);
    }

    #[test]
    fn rep_loop_repeats_single_instruction_and_restores_lc() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        dsp.core.registers[DSP_REG_LC] = 0x1234;
        // P:0 = `rep #4` (00000110_00000100_10100000 = 0x0604A0)
        // P:1 = `inc a` (0x000008)
        // P:2 = `nop`
        dsp.write_memory('P', 0, 0x06_04A0, &mut bus);
        dsp.write_memory('P', 1, 0x00_0008, &mut bus);
        dsp.write_memory('P', 2, 0x00_0000, &mut bus);

        for _ in 0..5 {
            dsp.step(&mut bus);
        }

        assert_eq!(dsp.core.registers[DSP_REG_A0], 4);
        assert_eq!(dsp.core.pc, 2);
        assert_eq!(dsp.core.registers[DSP_REG_LC], 0x1234);
        assert_eq!(dsp.core.loop_rep, 0);
    }

    #[test]
    fn modulo_addressing_wraps_around_buffer_bounds() {
        let mut dsp = DspState::new(true);
        dsp.core.registers[DSP_REG_R0] = 0x0100;
        dsp.core.registers[DSP_REG_M0] = 4; // modulo 5 buffer at 0x0100..=0x0104

        for expected in [0x0101, 0x0102, 0x0103, 0x0104, 0x0100, 0x0101] {
            emu::update_rn(&mut dsp.core, 0, 1);
            assert_eq!(dsp.core.registers[DSP_REG_R0], expected);
        }
        emu::update_rn(&mut dsp.core, 0, -2);
        assert_eq!(dsp.core.registers[DSP_REG_R0], 0x0104);
    }

    #[test]
    fn dma_transfers_to_pram_bump_pram_gen_and_interleaved_fifo_writes() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        // Place two 24-bit words in scratch RAM at offset 0x100.
        bus.scratch[0x100..0x104].copy_from_slice(&0x0012_3456u32.to_le_bytes());
        bus.scratch[0x104..0x108].copy_from_slice(&0x00AB_CDEFu32.to_le_bytes());

        // Descriptor 0 at X:0x0010 -> RAM to P:0x0020 (unified addr 0x2820), format 2 (24-bit),
        // buf_id = 0xF (linear scratch), EOL set on next_block.
        dsp.write_memory('X', 0x10, NODE_POINTER_EOL, &mut bus);
        dsp.write_memory('X', 0x11, (0xF << 5) | (2 << 10), &mut bus); // dir=0 (RAM->DSP)
        dsp.write_memory('X', 0x12, 2, &mut bus); // count = 2 words
        dsp.write_memory('X', 0x13, 0x2820, &mut bus); // P:0x0020
        dsp.write_memory('X', 0x14, 0x0100, &mut bus); // scratch_offset
        dsp.write_memory('X', 0x15, 0x0000, &mut bus); // scratch_base
        dsp.write_memory('X', 0x16, 0x0FFF, &mut bus); // scratch_size - 1

        let gen_before = dsp.core.pram_gen;
        dsp.write_memory('X', 0xFF_FFD4, 0x10, &mut bus); // DMA_NEXT_BLOCK
        dsp.write_memory('X', 0xFF_FFD6, DMA_CONTROL_ACTION_START, &mut bus); // DMA_CONTROL

        assert_eq!(dsp.core.pram[0x20], 0x0012_3456);
        assert_eq!(dsp.core.pram[0x21], 0x00AB_CDEF);
        assert_eq!(dsp.core.pram_gen, gen_before + 2);
        assert!(dsp.dma.eol);
        assert_ne!(dsp.read_memory('X', 0xFF_FFC5, &mut bus) & INTERRUPT_DMA_EOL, 0);

        // Clear EOL via X:0xFFFFC5 write.
        dsp.write_memory('X', 0xFF_FFC5, INTERRUPT_DMA_EOL, &mut bus);
        assert!(!dsp.dma.eol);

        // Test interleaved 16-bit DSP->FIFO0 transfer: 2 channels x 2 samples (count = (2<<4)|(2-1) = 0x21).
        dsp.write_memory('X', 0x40, 0x11_2200, &mut bus); // ch0 s0 -> 0x1122
        dsp.write_memory('X', 0x41, 0x33_4400, &mut bus); // ch0 s1 -> 0x3344
        dsp.write_memory('X', 0x42, 0x55_6600, &mut bus); // ch1 s0 -> 0x5566
        dsp.write_memory('X', 0x43, 0x77_8800, &mut bus); // ch1 s1 -> 0x7788

        dsp.write_memory('X', 0x20, NODE_POINTER_EOL, &mut bus);
        dsp.write_memory(
            'X',
            0x21,
            1 | NODE_CONTROL_DIRECTION | (1 << 10), // interleave=1, dir=1, buf_id=0 (fifo0), format=1 (16-bit)
            &mut bus,
        );
        dsp.write_memory('X', 0x22, (2 << 4) | 1, &mut bus); // block_count=2, channel_count=2
        dsp.write_memory('X', 0x23, 0x40, &mut bus);
        dsp.write_memory('X', 0x24, 0, &mut bus);
        dsp.write_memory('X', 0x25, 0, &mut bus);
        dsp.write_memory('X', 0x26, 0xFF, &mut bus);

        dsp.write_memory('X', 0xFF_FFD4, 0x20, &mut bus);
        dsp.write_memory('X', 0xFF_FFD6, DMA_CONTROL_ACTION_START, &mut bus);

        let expected: Vec<u8> =
            [0x1122u16, 0x5566, 0x3344, 0x7788].into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(bus.fifos[0], expected);
    }

    #[test]
    fn bootstrap_and_savestate_round_trip_preserve_state() {
        let mut bus = MockBus::new(0x4000);
        bus.scratch[0..4].copy_from_slice(&0xFF00_0008u32.to_le_bytes()); // `inc a` with high byte masked off
        bus.scratch[4..8].copy_from_slice(&0x0000_0000u32.to_le_bytes()); // `nop`
        bus.scratch[8..12].copy_from_slice(&0x000A_8420u32.to_le_bytes()); // `bset #0,x:$ffffc4` (idle)

        let mut dsp = DspState::new(true);
        dsp.bootstrap(&mut bus);
        assert_eq!(dsp.core.pram[0], 0x0000_0008);
        assert_eq!(dsp.core.pram_gen, 1);

        dsp.start_frame();
        assert_eq!(dsp.rec_ready(), has_recompiler() && rec::rec_enabled());
        dsp.run(100, &mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_A0], 1);
        assert_eq!(dsp.core.pc, 3);
        assert!(dsp.core.is_idle);

        let mut save_io = StateIo::save();
        dsp.state(&mut save_io);
        let bytes = save_io.into_bytes();

        let mut restored = DspState::new(true);
        let mut load_io = StateIo::load(bytes);
        restored.state(&mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(restored.core.pc, dsp.core.pc);
        assert_eq!(restored.core.registers, dsp.core.registers);
        assert_eq!(restored.core.pram[0], dsp.core.pram[0]);
        assert_eq!(restored.interrupts, dsp.interrupts);
        assert_eq!(restored.save_cycles, dsp.save_cycles);
        assert_eq!(restored.core.pram_gen, 1);
    }

    #[test]
    fn bitfield_clb_cmpu_max_and_dmac_instructions_behave_as_specified() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        // 1. EXTRACTU #CO, A, B: template 00001100_00011000_100s000D -> s=0, D=1 -> 0x0C1881
        //    CO = (width=8 << 12) | (offset=24) = 0x008018
        dsp.core.registers[DSP_REG_A2] = 0;
        dsp.core.registers[DSP_REG_A1] = 0x12_34AB;
        dsp.core.registers[DSP_REG_A0] = 0x56_7890;
        dsp.write_memory('P', 0, 0x0C_1881, &mut bus);
        dsp.write_memory('P', 1, 0x00_8018, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_B2], 0);
        assert_eq!(dsp.core.registers[DSP_REG_B1], 0);
        assert_eq!(dsp.core.registers[DSP_REG_B0], 0xAB);

        // 2. EXTRACT #CO, A, B (signed): 0x0C1801, same CO -> 0xAB sign-extended to 56-bit negative
        dsp.write_memory('P', 2, 0x0C_1801, &mut bus);
        dsp.write_memory('P', 3, 0x00_8018, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_B2], 0xFF);
        assert_eq!(dsp.core.registers[DSP_REG_B1], 0xFF_FFFF);
        assert_eq!(dsp.core.registers[DSP_REG_B0], 0xFF_FFAB);

        // 3. CLB A, B: 00001100_00011110_000000SD -> S=0, D=1 -> 0x0C1E01
        //    A = 00:000001:000000 -> bit 24 is 1, 31 leading zeros -> 9 - 31 = -22 = 0xFFFFEA
        dsp.core.registers[DSP_REG_A2] = 0;
        dsp.core.registers[DSP_REG_A1] = 1;
        dsp.core.registers[DSP_REG_A0] = 0;
        dsp.write_memory('P', 4, 0x0C_1E01, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_B1], (-22i32 as u32) & 0xFF_FFFF);
        assert_eq!(dsp.core.registers[DSP_REG_B2], 0xFF);
        assert_eq!(dsp.core.registers[DSP_REG_B0], 0);

        // 4. CMPU X0, A: 00001100_00011111_1111gggd -> ggg=4 (X0), d=0 -> 0x0C1FF8
        //    A[47:0] = 0x000001:000000 < X0<<24 = 0x800000:000000 -> C=1, Z=0
        dsp.core.registers[DSP_REG_X0] = 0x80_0000;
        dsp.write_memory('P', 5, 0x0C_1FF8, &mut bus);
        dsp.step(&mut bus);
        assert_ne!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_C), 0);
        assert_eq!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_Z), 0);

        // 5. MAX A, B (parallel ALU 0x20001D): A = +5, B = +2 -> A > B so A -> B and C cleared
        dsp.core.registers[DSP_REG_A2] = 0;
        dsp.core.registers[DSP_REG_A1] = 5;
        dsp.core.registers[DSP_REG_A0] = 0;
        dsp.core.registers[DSP_REG_B2] = 0;
        dsp.core.registers[DSP_REG_B1] = 2;
        dsp.core.registers[DSP_REG_B0] = 0;
        dsp.write_memory('P', 6, 0x20_001D, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_B1], 5);
        assert_eq!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_C), 0);

        // 6. DMACss +X0, X0, A: 00000001_0010010s_1sdkQQQQ -> s=0, s=0, d=0, k=0, QQQQ=0 -> 0x012480
        //    A = 00:000004:000000 (>>24 = 4), X0 = 0x000010 -> p = 16*16*2 = 512 -> A0 = 516
        dsp.core.registers[DSP_REG_A2] = 0;
        dsp.core.registers[DSP_REG_A1] = 4;
        dsp.core.registers[DSP_REG_A0] = 0;
        dsp.core.registers[DSP_REG_X0] = 16;
        dsp.write_memory('P', 7, 0x01_2480, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_A0], 516);
        assert_eq!(dsp.core.registers[DSP_REG_A1], 0);
    }

    #[test]
    fn ifcc_dual_xy_move_and_circular_scratch_dma_work() {
        let mut dsp = DspState::new(true);
        let mut bus = MockBus::new(0x4000);

        // IFcc (0x202Cxx): cc=10 (EQ = 0xA), ALU = `clr a` (0x13) -> 0x202A13 (without .U, preserves CCR)
        dsp.core.registers[DSP_REG_A1] = 0x12_3456;
        dsp.core.registers[DSP_REG_SR] = (1 << DSP_SR_Z) | (1 << DSP_SR_C);
        dsp.write_memory('P', 0, 0x20_2A13, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_A1], 0);
        // Without .U, U flag was NOT set even though `clr a` sets U.
        assert_eq!(dsp.core.registers[DSP_REG_SR] & (1 << DSP_SR_U), 0);

        // Dual X:Y parallel move (PM8): load X:(R0)+ -> X0 and Y:(R4)+ -> Y0, ALU = nop (0x00)
        // 1wmm eeff WrrM MRRR 00000000:
        // w=1 (Y read), mm=11 ((R4)+), ee=00 (X0), ff=00 (Y0), W=1 (X read), rr=00 (R4), MM=11 ((R0)+), RRR=000 (R0)
        // = 1111_0000_1001_1000_0000_0000 = 0xF09800
        dsp.core.registers[DSP_REG_R0] = 0x10;
        dsp.core.registers[DSP_REG_R4] = 0x20;
        dsp.write_memory('X', 0x10, 0x11_2233, &mut bus);
        dsp.write_memory('Y', 0x20, 0x44_5566, &mut bus);
        dsp.write_memory('P', 1, 0xF0_9800, &mut bus);
        dsp.step(&mut bus);
        assert_eq!(dsp.core.registers[DSP_REG_X0], 0x11_2233);
        assert_eq!(dsp.core.registers[DSP_REG_Y0], 0x44_5566);
        assert_eq!(dsp.core.registers[DSP_REG_R0], 0x11);
        assert_eq!(dsp.core.registers[DSP_REG_R4], 0x21);

        // Circular scratch DMA read (buf_id = 0xE) wrapping around a 6-byte (3 x 16-bit) buffer
        // starting at offset 4, transferring 3 samples (6 bytes): reads [4..6] then wraps to [0..4].
        bus.scratch[0x200..0x202].copy_from_slice(&0x1111u16.to_le_bytes());
        bus.scratch[0x202..0x204].copy_from_slice(&0x2222u16.to_le_bytes());
        bus.scratch[0x204..0x206].copy_from_slice(&0x3333u16.to_le_bytes());

        dsp.write_memory('X', 0x30, NODE_POINTER_EOL, &mut bus);
        dsp.write_memory('X', 0x31, (1 << 4) | (0xE << 5) | (1 << 10), &mut bus); // wb=1, circular, 16-bit, RAM->DSP
        dsp.write_memory('X', 0x32, 3, &mut bus); // 3 items = 6 bytes
        dsp.write_memory('X', 0x33, 0x50, &mut bus); // X:0x50
        dsp.write_memory('X', 0x34, 4, &mut bus); // scratch_offset = 4
        dsp.write_memory('X', 0x35, 0x200, &mut bus); // scratch_base = 0x200
        dsp.write_memory('X', 0x36, 5, &mut bus); // scratch_size = 6

        dsp.write_memory('X', 0xFF_FFD4, 0x30, &mut bus);
        dsp.write_memory('X', 0xFF_FFD6, DMA_CONTROL_ACTION_START, &mut bus);

        assert_eq!(dsp.read_memory('X', 0x50, &mut bus), 0x33_3300);
        assert_eq!(dsp.read_memory('X', 0x51, &mut bus), 0x11_1100);
        assert_eq!(dsp.read_memory('X', 0x52, &mut bus), 0x22_2200);
        // Updated scratch_offset written back to descriptor word 4 (wrapped from 6 to 0, then +4 = 4).
        assert_eq!(dsp.read_memory('X', 0x34, &mut bus), 4);
    }
}
