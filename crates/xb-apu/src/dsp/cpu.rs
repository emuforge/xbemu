//! Motorola DSP56300 CPU core state, memory routing, stack, interrupts, and 56-bit math.
//!
//! [`DspCore`] uses `#[repr(C)]` so a host JIT recompiler can access registers, memory arrays,
//! and execution counters directly by field offset (`std::mem::offset_of!`).

use std::sync::atomic::{AtomicBool, Ordering};

use xb_types::state::{StateIo, Stateful};

use super::emu;
use super::regs::{
    DSP_INTER_COUNT, DSP_INTER_STACK_ERROR, DSP_INTER_TRACE, DSP_INTERRUPT_DISABLED,
    DSP_INTERRUPT_LONG, DSP_INTERRUPT_NAMES, DSP_INTERRUPT_NONE, DSP_INTERRUPT_VECTORS,
    DSP_MIXBUFFER_ALIAS, DSP_MIXBUFFER_BASE, DSP_MIXBUFFER_SIZE, DSP_PERIPH_BASE, DSP_PERIPH_SIZE,
    DSP_PRAM_SIZE, DSP_REG_A, DSP_REG_A0, DSP_REG_A1, DSP_REG_A2, DSP_REG_B, DSP_REG_B0,
    DSP_REG_B1, DSP_REG_B2, DSP_REG_LA, DSP_REG_LC, DSP_REG_LCSAVE, DSP_REG_M0, DSP_REG_MAX,
    DSP_REG_OMR, DSP_REG_SP, DSP_REG_SR, DSP_REG_SSH, DSP_REG_SSL, DSP_SP_SE, DSP_SP_UF,
    DSP_SPACE_P, DSP_SPACE_X, DSP_SPACE_Y, DSP_SR_C, DSP_SR_I0, DSP_SR_I1, DSP_SR_L, DSP_SR_LF,
    DSP_SR_S0, DSP_SR_S1, DSP_SR_T, DSP_SR_V, DSP_XRAM_SIZE, DSP_YRAM_SIZE, REGISTERS_MASK,
    bitmask,
};

/// Sentinel value in [`DspCore::pram_opcache`] indicating an uncached P-memory slot.
pub const OPCACHE_EMPTY: u16 = u16::MAX;

/// Sentinel value in [`DspCore::pram_opcache`] indicating a decoded undefined non-parallel opcode.
pub const OPCACHE_UNDEFINED: u16 = u16::MAX - 1;

/// Peripheral bus interface for X-memory accesses at `0xFFFF80..=0xFFFFFF`.
pub trait DspPeriph {
    /// Reads a 24-bit peripheral register at `address` (`>= 0xFFFF80`).
    fn read_peripheral(&mut self, core: &mut DspCore, address: u32) -> u32;

    /// Writes a 24-bit peripheral register at `address` (`>= 0xFFFF80`).
    fn write_peripheral(&mut self, core: &mut DspCore, address: u32, value: u32);

    /// Returns true while a scatter-gather DMA transfer is active.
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
        false
    }

    /// Advances the DMA completion timer after an interpreter instruction tick.
    fn tick_dma(&mut self, _timer: &mut i32) {}
}

/// Logs an out-of-range guest DSP memory access once per site.
fn log_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        log::debug!(target: "apu", "dsp core: {msg} (logged once)");
    }
}

/// Architectural and execution state of a Motorola DSP56300 core.
///
/// Kept `#[repr(C)]` with plain fixed-size arrays so an x86-64 JIT recompiler can address
/// fields directly via `std::mem::offset_of!`.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct DspCore {
    /// True for the Global Processor (GP), false for the Encode Processor (EP).
    pub is_gp: bool,
    /// Set when the DSP writes bit 0 of peripheral `X:0xFFFFC4` to signal frame completion.
    pub is_idle: bool,
    /// Number of instructions executed since the start of the current frame.
    pub cycle_count: u32,
    /// Cycle cost of the instruction currently being executed.
    pub instr_cycle: u16,

    /// Program counter (24-bit P-memory word address).
    pub pc: u32,
    /// Register file indexed by `DSP_REG_*` constants.
    pub registers: [u32; DSP_REG_MAX],
    /// Hardware system stack: `stack[0]` holds SSH values, `stack[1]` holds SSL values.
    pub stack: [[u32; 16]; 2],

    /// Internal X data RAM (4096 x 24-bit words).
    pub xram: [u32; DSP_XRAM_SIZE],
    /// Internal Y data RAM (2048 x 24-bit words).
    pub yram: [u32; DSP_YRAM_SIZE],
    /// Internal P program RAM (4096 x 24-bit words).
    pub pram: [u32; DSP_PRAM_SIZE],
    /// Cached decoded non-parallel opcode index per P-memory word.
    pub pram_opcache: [u16; DSP_PRAM_SIZE],

    /// 32-mixbin x 32-sample audio mix buffer mapped at `X:0x1400..0x1800` and `X:0x0C00..0x1000`.
    pub mixbuffer: [u32; DSP_MIXBUFFER_SIZE],
    /// Peripheral register backing array (`X:0xFFFF80..=0xFFFFFF`).
    pub periph: [u32; DSP_PERIPH_SIZE],

    /// Non-zero while executing a hardware `REP` single-instruction repeat loop.
    pub loop_rep: u32,
    /// Non-zero on the cycle the `REP` instruction itself executes (delays first LC decrement).
    pub pc_on_rep: u32,

    /// Interrupt pipeline state (`DSP_INTERRUPT_NONE`, `DISABLED`, or `LONG`).
    pub interrupt_state: u16,
    /// Vector address of the interrupt currently being fetched (`0xFFFF` when idle).
    pub interrupt_instr_fetch: u16,
    /// Saved PC to return to after a fast interrupt (`0xFFFF` when idle).
    pub interrupt_save_pc: u16,
    /// Number of currently pending core interrupts.
    pub interrupt_counter: u16,
    /// New interrupt priority level (IPL) to install in SR when entering a long interrupt.
    pub interrupt_ipl_to_raise: u16,
    /// Pipeline countdown (5 down to 0) for interrupt prefetch and fast-interrupt completion.
    pub interrupt_pipeline_count: u16,
    /// Configured IPL for each of the 12 core interrupt sources (`-1` = disabled).
    pub interrupt_ipl: [i16; DSP_INTER_COUNT],
    /// Pending flag (`0` or `1`) for each of the 12 core interrupt sources.
    pub interrupt_is_pending: [u16; DSP_INTER_COUNT],

    /// Cumulative instruction cycles executed since reset.
    pub num_inst: u32,
    /// Length in words of the current instruction (`0` if PC was explicitly modified by a branch).
    pub cur_inst_len: u32,
    /// 24-bit opcode word of the instruction currently executing.
    pub cur_inst: u32,

    /// Monotonically incremented on every write to P memory (used to invalidate JIT code).
    pub pram_gen: u32,
    /// Bits 23:16 of SR (extended mode register, including SM arithmetic saturation bit 20).
    pub sr_ext: u32,
}

impl DspCore {
    /// Allocates a new zeroed `DspCore` on the heap and applies CPU reset defaults.
    #[must_use]
    pub fn new(is_gp: bool) -> Box<Self> {
        let mut core = Box::new(Self {
            is_gp,
            is_idle: false,
            cycle_count: 0,
            instr_cycle: 0,
            pc: 0,
            registers: [0; DSP_REG_MAX],
            stack: [[0; 16]; 2],
            xram: [0; DSP_XRAM_SIZE],
            yram: [0; DSP_YRAM_SIZE],
            pram: [0; DSP_PRAM_SIZE],
            pram_opcache: [OPCACHE_EMPTY; DSP_PRAM_SIZE],
            mixbuffer: [0; DSP_MIXBUFFER_SIZE],
            periph: [0; DSP_PERIPH_SIZE],
            loop_rep: 0,
            pc_on_rep: 0,
            interrupt_state: DSP_INTERRUPT_NONE,
            interrupt_instr_fetch: u16::MAX,
            interrupt_save_pc: u16::MAX,
            interrupt_counter: 0,
            interrupt_ipl_to_raise: 0,
            interrupt_pipeline_count: 0,
            interrupt_ipl: [0; DSP_INTER_COUNT],
            interrupt_is_pending: [0; DSP_INTER_COUNT],
            num_inst: 0,
            cur_inst_len: 0,
            cur_inst: 0,
            pram_gen: 0,
            sr_ext: 0,
        });
        core.reset();
        core
    }

    /// Resets CPU registers, stack, peripherals, and interrupt state, keeping X/Y/P/mixbuffer RAM
    /// intact as the reference does.
    pub fn reset(&mut self) {
        self.periph.fill(0);
        self.stack = [[0; 16]; 2];
        self.registers.fill(0);
        self.sr_ext = 0;

        self.pc = 0;
        self.registers[DSP_REG_OMR] = 0x02;
        for i in 0..8 {
            self.registers[DSP_REG_M0 + i] = 0x00_FFFF;
        }

        self.interrupt_is_pending.fill(0);
        self.interrupt_state = DSP_INTERRUPT_NONE;
        self.interrupt_instr_fetch = u16::MAX;
        self.interrupt_save_pc = u16::MAX;
        self.interrupt_counter = 0;
        self.interrupt_pipeline_count = 0;
        self.interrupt_ipl[..5].fill(3);
        self.interrupt_ipl[5..].fill(-1);

        self.loop_rep = 0;
        self.pc_on_rep = 0;
        self.num_inst = 0;
    }

    /// Invalidates all cached decoded P-memory opcodes and increments [`DspCore::pram_gen`].
    pub fn invalidate_pram_cache(&mut self) {
        self.pram_opcache.fill(OPCACHE_EMPTY);
        self.pram_gen = self.pram_gen.wrapping_add(1);
    }

    /// Reads a 24-bit instruction/data word from P memory; out-of-range reads return `0` (NOP).
    #[must_use]
    pub fn read_memory_p(&self, address: u32) -> u32 {
        static SAID_P_RD: AtomicBool = AtomicBool::new(false);
        let idx = address as usize;
        if idx < DSP_PRAM_SIZE {
            self.pram[idx] & 0x00FF_FFFF
        } else {
            log_once(&SAID_P_RD, "P-memory read past PRAM end; returning 0");
            0
        }
    }

    /// Reads X, Y, or P memory directly without peripheral dispatch (used by the DMA engine).
    #[inline]
    #[must_use]
    pub fn read_memory_direct(&self, space: u32, address: u32) -> u32 {
        static SAID_X_RD: AtomicBool = AtomicBool::new(false);
        static SAID_Y_RD: AtomicBool = AtomicBool::new(false);
        let addr = address & 0x00FF_FFFF;
        match space {
            DSP_SPACE_X => {
                if (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
                {
                    self.mixbuffer[(addr - DSP_MIXBUFFER_BASE) as usize]
                } else if (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
                {
                    self.mixbuffer[(addr - DSP_MIXBUFFER_ALIAS) as usize]
                } else if (addr as usize) < DSP_XRAM_SIZE {
                    self.xram[addr as usize]
                } else {
                    log_once(&SAID_X_RD, "X-memory read past XRAM end; returning 0xFFFFFF");
                    0x00FF_FFFF
                }
            }
            DSP_SPACE_Y => {
                if (addr as usize) < DSP_YRAM_SIZE {
                    self.yram[addr as usize]
                } else {
                    log_once(&SAID_Y_RD, "Y-memory read past YRAM end; returning 0");
                    0
                }
            }
            DSP_SPACE_P => self.read_memory_p(addr),
            _ => 0,
        }
    }

    /// Writes X, Y, or P memory directly without peripheral dispatch (used by the DMA engine).
    /// Writes to P memory invalidate the corresponding opcode cache slot and increment `pram_gen`.
    #[inline]
    pub fn write_memory_direct(&mut self, space: u32, address: u32, value: u32) {
        static SAID_X_WR: AtomicBool = AtomicBool::new(false);
        static SAID_Y_WR: AtomicBool = AtomicBool::new(false);
        static SAID_P_WR: AtomicBool = AtomicBool::new(false);
        let addr = address & 0x00FF_FFFF;
        let val = value & 0x00FF_FFFF;
        match space {
            DSP_SPACE_X => {
                if (DSP_MIXBUFFER_BASE..DSP_MIXBUFFER_BASE + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
                {
                    self.mixbuffer[(addr - DSP_MIXBUFFER_BASE) as usize] = val;
                } else if (DSP_MIXBUFFER_ALIAS..DSP_MIXBUFFER_ALIAS + DSP_MIXBUFFER_SIZE as u32)
                    .contains(&addr)
                {
                    self.mixbuffer[(addr - DSP_MIXBUFFER_ALIAS) as usize] = val;
                } else if (addr as usize) < DSP_XRAM_SIZE {
                    self.xram[addr as usize] = val;
                } else {
                    log_once(&SAID_X_WR, "X-memory write past XRAM end; dropped");
                }
            }
            DSP_SPACE_Y => {
                if (addr as usize) < DSP_YRAM_SIZE {
                    self.yram[addr as usize] = val;
                } else {
                    log_once(&SAID_Y_WR, "Y-memory write past YRAM end; dropped");
                }
            }
            DSP_SPACE_P => {
                if (addr as usize) < DSP_PRAM_SIZE {
                    let idx = addr as usize;
                    self.pram[idx] = val;
                    self.pram_opcache[idx] = OPCACHE_EMPTY;
                    self.pram_gen = self.pram_gen.wrapping_add(1);
                } else {
                    log_once(&SAID_P_WR, "P-memory write past PRAM end; dropped");
                }
            }
            _ => {}
        }
    }

    /// Reads X, Y, or P memory, routing X addresses `>= 0xFFFF80` through `periph`.
    pub fn read_memory(&mut self, space: u32, address: u32, periph: &mut dyn DspPeriph) -> u32 {
        let addr = address & 0x00FF_FFFF;
        if space == DSP_SPACE_X && addr >= DSP_PERIPH_BASE {
            return periph.read_peripheral(self, addr);
        }
        self.read_memory_direct(space, addr)
    }

    /// Writes X, Y, or P memory, routing X addresses `>= 0xFFFF80` through `periph`.
    pub fn write_memory(
        &mut self,
        space: u32,
        address: u32,
        value: u32,
        periph: &mut dyn DspPeriph,
    ) {
        let addr = address & 0x00FF_FFFF;
        let val = value & 0x00FF_FFFF;
        if space == DSP_SPACE_X && addr >= DSP_PERIPH_BASE {
            periph.write_peripheral(self, addr, val);
            return;
        }
        self.write_memory_direct(space, addr, val);
    }

    /// Writes a DSP register applying register-specific side effects (accumulator sign extension,
    /// SR/OMR masking, SP error detection, and SSH/SSL stack updates).
    pub fn write_reg(&mut self, numreg: usize, value: u32) {
        match numreg {
            DSP_REG_A => {
                self.registers[DSP_REG_A0] = 0;
                self.registers[DSP_REG_A1] = value & 0x00FF_FFFF;
                self.registers[DSP_REG_A2] = if (value & (1 << 23)) != 0 { 0xFF } else { 0 };
            }
            DSP_REG_B => {
                self.registers[DSP_REG_B0] = 0;
                self.registers[DSP_REG_B1] = value & 0x00FF_FFFF;
                self.registers[DSP_REG_B2] = if (value & (1 << 23)) != 0 { 0xFF } else { 0 };
            }
            DSP_REG_OMR => {
                self.registers[DSP_REG_OMR] = value & 0xC7;
            }
            DSP_REG_SR => {
                // Keep S (bit 7, sticky scaling flag); bits 23:16 live in `sr_ext`.
                self.registers[DSP_REG_SR] = value & 0xAFFF;
            }
            DSP_REG_SP => {
                let stack_error = self.registers[DSP_REG_SP] & (3 << DSP_SP_SE);
                if stack_error == 0 && (value & (3 << DSP_SP_SE)) != 0 {
                    self.add_interrupt(DSP_INTER_STACK_ERROR);
                    self.registers[DSP_REG_SP] = value & (3 << DSP_SP_SE);
                    log::debug!(target: "apu", "dsp: stack overflow or underflow via SP write");
                } else {
                    self.registers[DSP_REG_SP] = value & bitmask(6);
                }
                self.compute_ssh_ssl();
            }
            DSP_REG_SSH => {
                self.stack_push(value, 0, true);
            }
            DSP_REG_SSL => {
                let slot = (self.registers[DSP_REG_SP] & bitmask(4)) as usize;
                let masked = if slot == 0 { 0 } else { value & bitmask(16) };
                self.stack[1][slot] = masked;
                self.registers[DSP_REG_SSL] = masked;
            }
            _ => {
                let idx = numreg & (DSP_REG_MAX - 1);
                self.registers[idx] = value & bitmask(REGISTERS_MASK[idx]);
            }
        }
    }

    /// Pushes `(curpc, cursr)` onto the 16-entry hardware system stack.
    ///
    /// When `ssh_only` is true (e.g. `MOVEC xx, SSH`), SSL at the new slot is preserved.
    pub fn stack_push(&mut self, curpc: u32, cursr: u32, ssh_only: bool) {
        let stack_error = self.registers[DSP_REG_SP] & (1 << DSP_SP_SE);
        let underflow = self.registers[DSP_REG_SP] & (1 << DSP_SP_UF);
        let mut stack = (self.registers[DSP_REG_SP] & bitmask(4)).wrapping_add(1);

        if stack_error == 0 && (stack & (1 << DSP_SP_SE)) != 0 {
            self.add_interrupt(DSP_INTER_STACK_ERROR);
            log::debug!(target: "apu", "dsp: hardware stack overflow at pc=0x{:04x}", self.pc);
        }

        self.registers[DSP_REG_SP] = (underflow | stack_error | stack) & bitmask(6);
        stack &= bitmask(4);

        let slot = stack as usize;
        if slot != 0 {
            self.stack[0][slot] = curpc & bitmask(16);
            if !ssh_only {
                self.stack[1][slot] = cursr & bitmask(16);
            }
        } else {
            self.stack[0][0] = 0;
            self.stack[1][0] = 0;
        }

        self.registers[DSP_REG_SSH] = self.stack[0][slot];
        self.registers[DSP_REG_SSL] = self.stack[1][slot];
    }

    /// Pops the top `(SSH, SSL)` pair from the hardware system stack.
    pub fn stack_pop(&mut self) -> (u32, u32) {
        let stack_error = self.registers[DSP_REG_SP] & (1 << DSP_SP_SE);
        let underflow = self.registers[DSP_REG_SP] & (1 << DSP_SP_UF);
        let mut stack = (self.registers[DSP_REG_SP] & bitmask(4)).wrapping_sub(1);

        if stack_error == 0 && (stack & (1 << DSP_SP_SE)) != 0 {
            self.add_interrupt(DSP_INTER_STACK_ERROR);
            log::debug!(target: "apu", "dsp: hardware stack underflow at pc=0x{:04x}", self.pc);
        }

        self.registers[DSP_REG_SP] = (underflow | stack_error | stack) & bitmask(6);
        stack &= bitmask(4);

        let newpc = self.registers[DSP_REG_SSH];
        let newsr = self.registers[DSP_REG_SSL];

        let slot = stack as usize;
        self.registers[DSP_REG_SSH] = self.stack[0][slot];
        self.registers[DSP_REG_SSL] = self.stack[1][slot];

        (newpc, newsr)
    }

    /// Synchronizes the cached `SSH` and `SSL` registers with the current stack pointer slot.
    pub fn compute_ssh_ssl(&mut self) {
        let slot = (self.registers[DSP_REG_SP] & bitmask(4)) as usize;
        self.registers[DSP_REG_SSH] = self.stack[0][slot];
        self.registers[DSP_REG_SSL] = self.stack[1][slot];
    }

    /// Marks core interrupt source `inter` (`0..12`) as pending if enabled.
    pub fn add_interrupt(&mut self, inter: usize) {
        if inter >= DSP_INTER_COUNT || self.interrupt_ipl[inter] == -1 {
            return;
        }
        if self.interrupt_is_pending[inter] == 0 {
            self.interrupt_is_pending[inter] = 1;
            self.interrupt_counter = self.interrupt_counter.wrapping_add(1);
        }
    }

    /// Executes a single DSP56300 instruction, updates PC/loop state, and services interrupts.
    pub fn execute_instruction(&mut self, periph: &mut dyn DspPeriph) {
        self.cur_inst = self.read_memory_p(self.pc);
        self.cur_inst_len = 1;
        self.instr_cycle = 2;

        if self.cur_inst < 0x10_0000 {
            let in_pram = (self.pc as usize) < DSP_PRAM_SIZE;
            let mut cached =
                if in_pram { self.pram_opcache[self.pc as usize] } else { OPCACHE_EMPTY };
            if cached == OPCACHE_EMPTY {
                cached = emu::lookup_opcode(self.cur_inst);
                if in_pram {
                    self.pram_opcache[self.pc as usize] = cached;
                }
            }
            emu::execute_nonparallel(self, cached, periph);
        } else {
            emu::execute_parallel(self, periph);
        }

        if self.loop_rep == 0 && (self.registers[DSP_REG_SR] & (1 << DSP_SR_LF)) == 0 {
            self.pc = self.pc.wrapping_add(self.cur_inst_len);
        } else {
            self.postexecute_update_pc();
        }

        if self.interrupt_counter > 0
            || self.interrupt_state != DSP_INTERRUPT_NONE
            || (self.registers[DSP_REG_SR] & (1 << DSP_SR_T)) != 0
        {
            self.postexecute_interrupts();
        }

        self.num_inst = self.num_inst.wrapping_add(u32::from(self.instr_cycle));
    }

    /// Completes a hardware `DO` loop when `LC` reaches zero (restoring LF, LA, and LC from stack).
    pub fn loop_end(&mut self) {
        let (_saved_pc, saved_sr) = self.stack_pop();
        // Only LF is restored from SSL at end of loop, as specified by the DSP56300 manual.
        self.registers[DSP_REG_SR] &= !(1u32 << DSP_SR_LF);
        self.registers[DSP_REG_SR] |= saved_sr & (1 << DSP_SR_LF);
        let (la, lc) = self.stack_pop();
        self.registers[DSP_REG_LA] = la;
        self.registers[DSP_REG_LC] = lc;
    }

    /// Checks hardware `DO` loop termination after PC has already advanced.
    pub fn loop_check(&mut self) {
        if (self.registers[DSP_REG_SR] & (1 << DSP_SR_LF)) != 0
            && self.pc == self.registers[DSP_REG_LA].wrapping_add(1)
        {
            self.registers[DSP_REG_LC] = self.registers[DSP_REG_LC].wrapping_sub(1) & bitmask(16);
            if self.registers[DSP_REG_LC] == 0 {
                self.loop_end();
            } else {
                self.pc = self.registers[DSP_REG_SSH];
            }
        }
    }

    /// Advances PC with `REP` repeat-loop and `DO` hardware-loop handling.
    fn postexecute_update_pc(&mut self) {
        if self.loop_rep != 0 {
            if self.pc_on_rep == 0 {
                self.registers[DSP_REG_LC] =
                    self.registers[DSP_REG_LC].wrapping_sub(1) & bitmask(16);
                if self.registers[DSP_REG_LC] > 0 {
                    self.cur_inst_len = 0;
                } else {
                    self.loop_rep = 0;
                    self.registers[DSP_REG_LC] = self.registers[DSP_REG_LCSAVE];
                }
            } else {
                if self.registers[DSP_REG_LC] == 0 {
                    self.registers[DSP_REG_LC] = 0x01_0000;
                }
                self.pc_on_rep = 0;
            }
        }

        self.pc = self.pc.wrapping_add(self.cur_inst_len);
        self.loop_check();
    }

    /// Advances the core interrupt pipeline and arbitrates pending core interrupts.
    pub fn postexecute_interrupts(&mut self) {
        if self.loop_rep != 0 {
            return;
        }

        if self.interrupt_state == DSP_INTERRUPT_DISABLED {
            match self.interrupt_pipeline_count {
                5 => {
                    self.interrupt_pipeline_count -= 1;
                    return;
                }
                4 => {
                    self.interrupt_save_pc = self.pc as u16;
                    self.pc = u32::from(self.interrupt_instr_fetch);

                    let instr = self.read_memory_p(u32::from(self.interrupt_instr_fetch));
                    if (instr & 0xFF_F000) == 0x0D_0000 || (instr & 0xFF_C0FF) == 0x0B_C080 {
                        self.interrupt_state = DSP_INTERRUPT_LONG;
                        self.stack_push(
                            u32::from(self.interrupt_save_pc),
                            self.registers[DSP_REG_SR],
                            false,
                        );
                        self.registers[DSP_REG_SR] &= bitmask(16)
                            - ((1 << DSP_SR_LF)
                                | (1 << DSP_SR_T)
                                | (1 << DSP_SR_S1)
                                | (1 << DSP_SR_S0)
                                | (1 << DSP_SR_I0)
                                | (1 << DSP_SR_I1));
                        self.registers[DSP_REG_SR] |=
                            u32::from(self.interrupt_ipl_to_raise) << DSP_SR_I0;
                    }
                    self.interrupt_pipeline_count -= 1;
                    return;
                }
                3 => {
                    if self.pc == u32::from(self.interrupt_instr_fetch).wrapping_add(1) {
                        let instr = self.read_memory_p(self.pc);
                        if (instr & 0xFF_F000) == 0x0D_0000 || (instr & 0xFF_C0FF) == 0x0B_C080 {
                            self.interrupt_state = DSP_INTERRUPT_LONG;
                            self.stack_push(
                                u32::from(self.interrupt_save_pc),
                                self.registers[DSP_REG_SR],
                                false,
                            );
                            self.registers[DSP_REG_SR] &= bitmask(16)
                                - ((1 << DSP_SR_LF)
                                    | (1 << DSP_SR_T)
                                    | (1 << DSP_SR_S1)
                                    | (1 << DSP_SR_S0)
                                    | (1 << DSP_SR_I0)
                                    | (1 << DSP_SR_I1));
                            self.registers[DSP_REG_SR] |=
                                u32::from(self.interrupt_ipl_to_raise) << DSP_SR_I0;
                        }
                    }
                    self.interrupt_pipeline_count -= 1;
                    return;
                }
                2 => {
                    if self.pc == u32::from(self.interrupt_instr_fetch).wrapping_add(2) {
                        self.pc = u32::from(self.interrupt_save_pc);
                    }
                    self.interrupt_pipeline_count -= 1;
                    return;
                }
                1 => {
                    self.interrupt_pipeline_count -= 1;
                    return;
                }
                0 => {
                    self.interrupt_save_pc = u16::MAX;
                    self.interrupt_instr_fetch = u16::MAX;
                    self.interrupt_state = DSP_INTERRUPT_NONE;
                }
                _ => {}
            }
        }

        if (self.registers[DSP_REG_SR] & (1 << DSP_SR_T)) != 0 {
            self.add_interrupt(DSP_INTER_TRACE);
        }

        if self.interrupt_counter == 0 {
            return;
        }

        let ipl_sr = ((self.registers[DSP_REG_SR] >> DSP_SR_I0) & bitmask(2)) as i32;
        let mut chosen: Option<usize> = None;
        let mut ipl_to_raise: i32 = -1;

        for i in 0..DSP_INTER_COUNT {
            if self.interrupt_is_pending[i] == 1 {
                let ipl = i32::from(self.interrupt_ipl[i]);
                if ipl == 3 {
                    chosen = Some(i);
                    break;
                }
                if ipl < ipl_sr || ipl <= ipl_to_raise {
                    continue;
                }
                chosen = Some(i);
                ipl_to_raise = ipl;
            }
        }

        let Some(index) = chosen else {
            return;
        };

        self.interrupt_is_pending[index] = 0;
        self.interrupt_counter = self.interrupt_counter.wrapping_sub(1);

        let new_ipl = (i32::from(self.interrupt_ipl[index]) + 1).min(3) as u16;
        self.interrupt_instr_fetch = DSP_INTERRUPT_VECTORS[index];
        self.interrupt_pipeline_count = 5;
        self.interrupt_state = DSP_INTERRUPT_DISABLED;
        self.interrupt_ipl_to_raise = new_ipl;

        log::debug!(target: "apu", "dsp interrupt: {}", DSP_INTERRUPT_NAMES[index]);

        if matches!(self.interrupt_instr_fetch, 0x0E | 0x12 | 0xFF) {
            log::debug!(
                target: "apu",
                "dsp: unimplemented SSI/host interrupt vector 0x{:02x}",
                self.interrupt_instr_fetch
            );
        }
    }

    /// Saves or loads all architectural state of the core.
    ///
    /// On load, the opcode decode cache is cleared and [`DspCore::pram_gen`] is incremented.
    pub fn state(&mut self, io: &mut StateIo) {
        self.is_idle.state(io);
        self.cycle_count.state(io);
        self.instr_cycle.state(io);
        self.pc.state(io);
        self.registers.state(io);
        self.stack.state(io);
        self.xram.state(io);
        self.yram.state(io);
        self.pram.state(io);
        self.mixbuffer.state(io);
        self.periph.state(io);
        self.loop_rep.state(io);
        self.pc_on_rep.state(io);
        self.interrupt_state.state(io);
        self.interrupt_instr_fetch.state(io);
        self.interrupt_save_pc.state(io);
        self.interrupt_counter.state(io);
        self.interrupt_ipl_to_raise.state(io);
        self.interrupt_pipeline_count.state(io);
        self.interrupt_ipl.state(io);
        self.interrupt_is_pending.state(io);
        self.num_inst.state(io);
        self.cur_inst_len.state(io);
        self.cur_inst.state(io);
        self.sr_ext.state(io);

        if io.loading() && io.failed().is_none() {
            self.invalidate_pram_cache();
        }
    }
}

// 56-bit fixed-point arithmetic helpers (limb layout: `[0]=55:48, [1]=47:24, [2]=23:0`).

/// Computes `|dest|` in 56-bit two's complement and returns SR flag bits (`L | V | C`).
pub(crate) fn dsp_abs56(dest: &mut [u32; 3]) -> u16 {
    if (dest[0] & (1 << 7)) != 0 {
        let mut zero = [0u32; 3];
        let newsr = dsp_sub56(dest, &mut zero);
        *dest = zero;
        newsr
    } else {
        0
    }
}

/// Arithmetic left shift of a 56-bit accumulator by `n` bits, returning SR bits `L | V | C`.
pub(crate) fn dsp_asl56(dest: &mut [u32; 3], n: u32) -> u16 {
    let dest_v = u64::from(dest[2]) | (u64::from(dest[1]) << 24) | (u64::from(dest[0]) << 48);

    let carry = if n > 0 && n <= 56 { ((dest_v >> (56 - n)) & 1) as u16 } else { 0 };

    let dest_s = if n < 64 { dest_v << n } else { 0 };
    dest[2] = (dest_s as u32) & bitmask(24);
    dest[1] = ((dest_s >> 24) as u32) & bitmask(24);
    dest[0] = ((dest_s >> 48) as u32) & bitmask(8);

    let mut v = 0u16;
    if n > 0 {
        let top = 55u32.saturating_sub(n);
        let field_mask = (1u64 << (56 - top)) - 1;
        let field = (dest_v >> top) & field_mask;
        if field != 0 && field != field_mask {
            v = 1;
        }
    }

    (v << DSP_SR_L) | (v << DSP_SR_V) | (carry << DSP_SR_C)
}

/// Arithmetic right shift of a 56-bit accumulator by `n` bits, returning SR bit `C`.
pub(crate) fn dsp_asr56(dest: &mut [u32; 3], n: u32) -> u16 {
    let dest_v = u64::from(dest[2]) | (u64::from(dest[1]) << 24) | (u64::from(dest[0]) << 48);

    // Sign-extend from 56 bits to 64 bits so bit 55 is preserved during right shift.
    let sv = ((dest_v << 8) as i64) >> 8;
    let carry = if n > 0 { ((sv >> (n - 1).min(63)) & 1) as u16 } else { 0 };

    let shifted = (sv >> n.min(63)) as u64;
    dest[2] = (shifted as u32) & bitmask(24);
    dest[1] = ((shifted >> 24) as u32) & bitmask(24);
    dest[0] = ((shifted >> 48) as u32) & bitmask(8);

    carry << DSP_SR_C
}

/// Adds 56-bit `source` into `dest` (`dest = dest + source`), returning SR bits `L | V | C`.
pub(crate) fn dsp_add56(source: &[u32; 3], dest: &mut [u32; 3]) -> u16 {
    let flg_s = ((source[0] >> 7) & 1) as u16;
    let flg_d = ((dest[0] >> 7) & 1) as u16;

    dest[2] = dest[2].wrapping_add(source[2]);
    dest[1] = dest[1].wrapping_add(source[1]).wrapping_add((dest[2] >> 24) & 1);
    dest[0] = dest[0].wrapping_add(source[0]).wrapping_add((dest[1] >> 24) & 1);

    let carry = ((dest[0] >> 8) & 1) as u16;

    dest[2] &= bitmask(24);
    dest[1] &= bitmask(24);
    dest[0] &= bitmask(8);

    let flg_r = ((dest[0] >> 7) & 1) as u16;
    let overflow = (flg_s ^ flg_r) & (flg_d ^ flg_r);

    (overflow << DSP_SR_L) | (overflow << DSP_SR_V) | (carry << DSP_SR_C)
}

/// Subtracts 56-bit `source` from `dest` (`dest = dest - source`), returning SR bits `L | V | C`.
pub(crate) fn dsp_sub56(source: &[u32; 3], dest: &mut [u32; 3]) -> u16 {
    let dest_save = dest[0];

    dest[2] = dest[2].wrapping_sub(source[2]);
    dest[1] = dest[1].wrapping_sub(source[1].wrapping_add((dest[2] >> 24) & 1));
    dest[0] = dest[0].wrapping_sub(source[0].wrapping_add((dest[1] >> 24) & 1));

    let carry = ((dest[0] >> 8) & 1) as u16;

    dest[2] &= bitmask(24);
    dest[1] &= bitmask(24);
    dest[0] &= bitmask(8);

    let flg_s = ((source[0] >> 7) & 1) as u16;
    let flg_d = ((dest_save >> 7) & 1) as u16;
    let flg_r = ((dest[0] >> 7) & 1) as u16;
    let overflow = (flg_s ^ flg_d) & (flg_r ^ flg_d);

    (overflow << DSP_SR_L) | (overflow << DSP_SR_V) | (carry << DSP_SR_C)
}

/// Signed 24x24 fractional multiply producing a 56-bit accumulator value in `dest`,
/// negated if `negate` is true.
pub(crate) fn dsp_mul56(mut source1: u32, mut source2: u32, dest: &mut [u32; 3], mut negate: bool) {
    if (source1 & (1 << 23)) != 0 {
        negate = !negate;
        source1 = (1 << 24) - source1;
    }
    if (source2 & (1 << 23)) != 0 {
        negate = !negate;
        source2 = (1 << 24) - source2;
    }

    let part0 = (source1 & bitmask(12)) * (source2 & bitmask(12));
    let part1 = ((source1 >> 12) & bitmask(12)) * (source2 & bitmask(12));
    let part2 = (source1 & bitmask(12)) * ((source2 >> 12) & bitmask(12));
    let part3 = ((source1 >> 12) & bitmask(12)) * ((source2 >> 12) & bitmask(12));

    dest[2] =
        part0.wrapping_add((part1 & bitmask(12)) << 12).wrapping_add((part2 & bitmask(12)) << 12);
    dest[1] =
        ((part1 >> 12) & bitmask(12)).wrapping_add((part2 >> 12) & bitmask(12)).wrapping_add(part3);
    dest[0] = 0;

    let carry2 = (dest[2] >> 24) & bitmask(8);
    if carry2 != 0 {
        dest[1] = dest[1].wrapping_add(carry2);
        dest[2] &= bitmask(24);
    }
    let carry1 = (dest[1] >> 24) & bitmask(8);
    if carry1 != 0 {
        dest[0] = dest[0].wrapping_add(carry1);
        dest[1] &= bitmask(24);
    }

    // Shift left 1 to remove the redundant fractional sign bit.
    dsp_asl56(dest, 1);

    if negate {
        let mut zero = [0u32; 3];
        dsp_sub56(dest, &mut zero);
        *dest = zero;
    }
}

/// Convergent rounds a 56-bit accumulator according to SR scaling bits `S0`/`S1`,
/// returning the rounding addition's `L | V | C` flags.
pub(crate) fn dsp_rnd56(dsp: &DspCore, dest: &mut [u32; 3]) -> u16 {
    let sr = dsp.registers[DSP_REG_SR];
    if (sr & (1 << DSP_SR_S0)) != 0 {
        let rnd_const = [0, 1, 0];
        let newsr = dsp_add56(&rnd_const, dest);
        if dest[2] == 0 && (dest[1] & 1) == 0 {
            dest[1] &= 0xFF_FFFF - 0x3;
        }
        dest[1] &= 0xFF_FFFE;
        dest[2] = 0;
        newsr
    } else if (sr & (1 << DSP_SR_S1)) != 0 {
        let rnd_const = [0, 0, 1 << 22];
        let newsr = dsp_add56(&rnd_const, dest);
        if (dest[2] & 0x7F_FFFF) == 0 {
            dest[2] = 0;
        }
        dest[2] &= 0x80_0000;
        newsr
    } else {
        let rnd_const = [0, 0, 1 << 23];
        let newsr = dsp_add56(&rnd_const, dest);
        if dest[2] == 0 {
            dest[1] &= 0xFF_FFFE;
        }
        dest[2] = 0;
        newsr
    }
}

/// Sign-extends a `bits`-wide unsigned integer to 32 bits (`bits` in `1..32`).
#[must_use]
pub(crate) const fn dsp_signextend(bits: u32, v: u32) -> u32 {
    let shift = 32 - bits;
    (((v << shift) as i32) >> shift) as u32
}
