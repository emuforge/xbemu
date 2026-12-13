//! MCPX DSP DMA engine for transferring audio blocks and code between DSP memory and guest RAM.
//!
//! Descriptors live in DSP memory as 7-word nodes linked by `next_block` until the end-of-list
//! bit ([`NODE_POINTER_EOL`]) is set. Transfers support 16-bit and 24-bit packed formats, linear
//! and circular scratch buffers, output FIFOs, and channel interleaving, matching the reference
//! behavior.

use std::sync::atomic::{AtomicBool, Ordering};

use xb_types::state::{StateIo, Stateful};

use super::DspBus;
use super::cpu::DspCore;
use super::regs::{
    DMA_CONTROL_ACTION, DMA_CONTROL_ACTION_FREEZE, DMA_CONTROL_ACTION_START,
    DMA_CONTROL_ACTION_STOP, DMA_CONTROL_ACTION_UNFREEZE, DMA_CONTROL_FROZEN, DMA_CONTROL_RUNNING,
    DMA_CONTROL_STOPPED, DSP_MIXBUFFER_ALIAS, DSP_MIXBUFFER_BASE, DSP_MIXBUFFER_SIZE, DSP_SPACE_P,
    DSP_SPACE_X, DSP_SPACE_Y, DSP_YRAM_SIZE, NODE_CONTROL_DIRECTION, NODE_POINTER_EOL,
    NODE_POINTER_VAL,
};

/// Memory-mapped DMA register selector (`X:0xFFFFD4..=0xFFFFD7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaReg {
    /// DMA configuration register (`X:0xFFFFD7`).
    Configuration,
    /// DMA control and status register (`X:0xFFFFD6`).
    Control,
    /// DMA start descriptor block address (`X:0xFFFFD5`).
    StartBlock,
    /// DMA next descriptor block pointer (`X:0xFFFFD4`).
    NextBlock,
}

/// State of a DSP's scatter-gather DMA engine.
#[derive(Debug, Default)]
pub struct DspDma {
    /// Configuration register value.
    pub configuration: u32,
    /// Control and status register value (running, stopped, frozen).
    pub control: u32,
    /// Start block descriptor address register.
    pub start_block: u32,
    /// Next block descriptor pointer register (low 14 bits address, bit 14 EOL).
    pub next_block: u32,
    /// Latched DMA error status flag.
    pub error: bool,
    /// Latched end-of-list interrupt flag.
    pub eol: bool,
    /// Reusable staging buffer for packing/unpacking DMA transfers.
    scratch_buf: Vec<u8>,
}

/// Logs a guest-triggered DMA anomaly at most once per call site.
fn log_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        log::debug!(target: "apu", "dsp dma: {msg} (logged once)");
    }
}

/// Returns a direct slice of DSP words when the transfer lies entirely inside X RAM,
/// the mix buffer (or its alias at `X:0x0C00`), or Y RAM. P-memory transfers return `None`
/// so writes go through [`DspCore::write_memory_direct`] and bump `pram_gen`.
fn dma_words(core: &DspCore, space: u32, addr: u32, count: u32) -> Option<&[u32]> {
    let start = addr as usize;
    let end = start.checked_add(count as usize)?;
    if space == DSP_SPACE_X {
        if end <= DSP_MIXBUFFER_ALIAS as usize {
            return Some(&core.xram[start..end]);
        }
        let mix_base = DSP_MIXBUFFER_BASE as usize;
        if start >= mix_base && end <= mix_base + DSP_MIXBUFFER_SIZE {
            return Some(&core.mixbuffer[start - mix_base..end - mix_base]);
        }
        let alias = DSP_MIXBUFFER_ALIAS as usize;
        if start >= alias && end <= alias + DSP_MIXBUFFER_SIZE {
            return Some(&core.mixbuffer[start - alias..end - alias]);
        }
    } else if space == DSP_SPACE_Y && end <= DSP_YRAM_SIZE {
        return Some(&core.yram[start..end]);
    }
    None
}

/// Mutable counterpart of [`dma_words`].
fn dma_words_mut(core: &mut DspCore, space: u32, addr: u32, count: u32) -> Option<&mut [u32]> {
    let start = addr as usize;
    let end = start.checked_add(count as usize)?;
    if space == DSP_SPACE_X {
        if end <= DSP_MIXBUFFER_ALIAS as usize {
            return Some(&mut core.xram[start..end]);
        }
        let mix_base = DSP_MIXBUFFER_BASE as usize;
        if start >= mix_base && end <= mix_base + DSP_MIXBUFFER_SIZE {
            return Some(&mut core.mixbuffer[start - mix_base..end - mix_base]);
        }
        let alias = DSP_MIXBUFFER_ALIAS as usize;
        if start >= alias && end <= alias + DSP_MIXBUFFER_SIZE {
            return Some(&mut core.mixbuffer[start - alias..end - alias]);
        }
    } else if space == DSP_SPACE_Y && end <= DSP_YRAM_SIZE {
        return Some(&mut core.yram[start..end]);
    }
    None
}

/// Parameters describing a circular scratch-memory transfer.
struct CircularScratch {
    base: u32,
    size: u32,
    item_size: usize,
    write_to_ram: bool,
}

/// Writes a circular scratch buffer in whole aligned items (2 or 4 bytes), wrapping after
/// the item that reaches `params.size`.
fn scratch_circular_write(
    bus: &mut dyn DspBus,
    params: &CircularScratch,
    scratch_offset: &mut u32,
    scratch_buf: &[u8],
) {
    if *scratch_offset >= params.size {
        *scratch_offset = 0;
    }

    let mut transfer_size = scratch_buf.len();
    let mut buf_offset = 0usize;
    let align_mask = !(params.item_size as u32 - 1);

    while transfer_size > 0 {
        let remaining = (params.size - *scratch_offset) as usize;
        let items_until_wrap = remaining.div_ceil(params.item_size);
        let chunk_size = transfer_size.min(items_until_wrap * params.item_size);
        let scratch_addr = params.base.wrapping_add(*scratch_offset) & align_mask;

        bus.scratch_write(&scratch_buf[buf_offset..buf_offset + chunk_size], scratch_addr);

        *scratch_offset = scratch_offset.wrapping_add(chunk_size as u32);
        if *scratch_offset >= params.size {
            *scratch_offset = 0;
        }

        transfer_size -= chunk_size;
        buf_offset += chunk_size;
    }
}

/// Copies a circular scratch buffer in whole aligned items (2 or 4 bytes), wrapping after
/// the item that reaches `params.size` (as the reference does for unaligned delay lines).
fn scratch_circular_copy(
    bus: &mut dyn DspBus,
    params: &CircularScratch,
    scratch_offset: &mut u32,
    scratch_buf: &mut [u8],
) {
    if *scratch_offset >= params.size {
        *scratch_offset = 0;
    }

    let mut transfer_size = scratch_buf.len();
    let mut buf_offset = 0usize;
    let align_mask = !(params.item_size as u32 - 1);

    while transfer_size > 0 {
        let remaining = (params.size - *scratch_offset) as usize;
        let items_until_wrap = remaining.div_ceil(params.item_size);
        let chunk_size = transfer_size.min(items_until_wrap * params.item_size);
        let scratch_addr = params.base.wrapping_add(*scratch_offset) & align_mask;

        bus.scratch_rw(
            &mut scratch_buf[buf_offset..buf_offset + chunk_size],
            scratch_addr,
            params.write_to_ram,
        );

        *scratch_offset = scratch_offset.wrapping_add(chunk_size as u32);
        if *scratch_offset >= params.size {
            *scratch_offset = 0;
        }

        transfer_size -= chunk_size;
        buf_offset += chunk_size;
    }
}

/// Decodes a unified 14-bit DMA address into `(memory_space, local_offset)`, requiring
/// `[addr, addr + span)` (strictly `< upper`, matching the reference) to fit inside X, Y, or P.
fn decode_dma_region(addr: u32, span: u32) -> Option<(u32, u32)> {
    let end = addr.checked_add(span)?;
    if addr < 0x1800 && end < 0x1800 {
        Some((DSP_SPACE_X, addr))
    } else if (0x1800..0x2000).contains(&addr) && end < 0x2000 {
        Some((DSP_SPACE_Y, addr - 0x1800))
    } else if (0x2800..0x3800).contains(&addr) && end < 0x3800 {
        Some((DSP_SPACE_P, addr - 0x2800))
    } else {
        None
    }
}

impl DspDma {
    /// Creates a new DMA engine in its reset (zeroed) state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads one of the four DMA peripheral registers.
    #[must_use]
    pub const fn read(&self, reg: DmaReg) -> u32 {
        match reg {
            DmaReg::Configuration => self.configuration,
            DmaReg::Control => self.control,
            DmaReg::StartBlock => self.start_block,
            DmaReg::NextBlock => self.next_block,
        }
    }

    /// Writes a DMA peripheral register; writing [`DmaReg::Control`] applies the requested
    /// action and immediately runs pending descriptor blocks if running and not frozen.
    pub fn write(&mut self, reg: DmaReg, v: u32, core: &mut DspCore, bus: &mut dyn DspBus) {
        match reg {
            DmaReg::Configuration => {
                self.configuration = v;
            }
            DmaReg::Control => {
                match v & DMA_CONTROL_ACTION {
                    DMA_CONTROL_ACTION_START => {
                        self.control |= DMA_CONTROL_RUNNING;
                        self.control &= !DMA_CONTROL_STOPPED;
                    }
                    DMA_CONTROL_ACTION_STOP => {
                        self.control |= DMA_CONTROL_STOPPED;
                        self.control &= !DMA_CONTROL_RUNNING;
                    }
                    DMA_CONTROL_ACTION_FREEZE => {
                        self.control |= DMA_CONTROL_FROZEN;
                    }
                    DMA_CONTROL_ACTION_UNFREEZE => {
                        self.control &= !DMA_CONTROL_FROZEN;
                    }
                    other => {
                        static SAID_ACTION: AtomicBool = AtomicBool::new(false);
                        if !SAID_ACTION.swap(true, Ordering::Relaxed) {
                            log::debug!(
                                target: "apu",
                                "dsp dma: unhandled control action {other} (logged once)"
                            );
                        }
                    }
                }
                self.execute(core, bus);
            }
            DmaReg::StartBlock => {
                self.start_block = v;
            }
            DmaReg::NextBlock => {
                self.next_block = v;
            }
        }
    }

    /// Executes the linked list of DMA descriptor nodes starting at `next_block` until
    /// [`NODE_POINTER_EOL`] is reached or an out-of-range descriptor terminates the chain.
    pub fn execute(&mut self, core: &mut DspCore, bus: &mut dyn DspBus) {
        static SAID_DESC: AtomicBool = AtomicBool::new(false);
        static SAID_FMT: AtomicBool = AtomicBool::new(false);
        static SAID_MEM: AtomicBool = AtomicBool::new(false);
        static SAID_BUF_OUT: AtomicBool = AtomicBool::new(false);
        static SAID_BUF_IN: AtomicBool = AtomicBool::new(false);

        if (self.control & DMA_CONTROL_RUNNING) == 0 || (self.control & DMA_CONTROL_FROZEN) != 0 {
            return;
        }

        while (self.next_block & NODE_POINTER_EOL) == 0 {
            let addr = self.next_block & NODE_POINTER_VAL;
            let Some((block_space, block_addr)) = decode_dma_region(addr, 6) else {
                log_once(&SAID_DESC, "descriptor outside DSP memory; ending chain");
                self.next_block |= NODE_POINTER_EOL;
                self.eol = true;
                break;
            };

            let (
                next_block,
                control,
                count,
                dsp_offset,
                mut scratch_offset,
                scratch_base,
                scratch_size_raw,
            ) = if let Some(d) = dma_words(core, block_space, block_addr, 7) {
                (d[0], d[1], d[2], d[3], d[4], d[5], d[6])
            } else {
                (
                    core.read_memory_direct(block_space, block_addr),
                    core.read_memory_direct(block_space, block_addr + 1),
                    core.read_memory_direct(block_space, block_addr + 2),
                    core.read_memory_direct(block_space, block_addr + 3),
                    core.read_memory_direct(block_space, block_addr + 4),
                    core.read_memory_direct(block_space, block_addr + 5),
                    core.read_memory_direct(block_space, block_addr + 6),
                )
            };
            let scratch_size = scratch_size_raw.wrapping_add(1);

            self.next_block = next_block;
            if (self.next_block & NODE_POINTER_EOL) != 0 {
                self.eol = true;
            }

            let dsp_interleave = (control & 1) != 0;
            let write_to_ram = (control & NODE_CONTROL_DIRECTION) != 0;
            let buffer_offset_writeback = ((control >> 4) & 1) != 0;
            let buf_id = (control >> 5) & 0xF;
            let format = (control >> 10) & 0x7;

            let channel_count = (count & 0xF) + 1;
            let block_count = count >> 4;

            let (item_size, item_mask): (usize, u32) = match format {
                1 => (2, 0x0000_FFFF),
                2 | 6 => (4, 0x00FF_FFFF),
                _ => {
                    log_once(&SAID_FMT, "unknown DMA sample format");
                    (4, 0x00FF_FFFF)
                }
            };

            let scratch_addr = scratch_base.wrapping_add(scratch_offset) & !(item_size as u32 - 1);
            let Some((mem_space, mem_address)) = decode_dma_region(dsp_offset, count) else {
                log_once(&SAID_MEM, "transfer outside DSP memory; skipped");
                continue;
            };

            let transfer_size = if write_to_ram && dsp_interleave {
                (block_count as usize) * item_size * (channel_count as usize)
            } else {
                (count as usize) * item_size
            };

            if write_to_ram {
                // Fast zero-copy path on little-endian hosts for 4-byte non-interleaved transfers
                // directly out of X RAM, the mix buffer, or Y RAM.
                #[cfg(target_endian = "little")]
                if !dsp_interleave
                    && item_size == 4
                    && let Some(words) = dma_words(core, mem_space, mem_address, count)
                {
                    // SAFETY: `words` is a valid initialized `[u32]` slice of length `count`,
                    // `transfer_size == words.len() * 4`, and the host is little-endian.
                    let raw = unsafe {
                        std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), transfer_size)
                    };
                    match buf_id {
                        0x0..=0x3 => bus.fifo_write(raw, buf_id),
                        0xE => scratch_circular_write(
                            bus,
                            &CircularScratch {
                                base: scratch_base,
                                size: scratch_size,
                                item_size,
                                write_to_ram: true,
                            },
                            &mut scratch_offset,
                            raw,
                        ),
                        0xF => bus.scratch_write(raw, scratch_addr),
                        _ => log_once(&SAID_BUF_OUT, "unknown outbound DMA buffer"),
                    }
                    if buffer_offset_writeback {
                        core.write_memory_direct(
                            block_space,
                            block_addr + 4,
                            scratch_offset & 0x00FF_FFFF,
                        );
                    }
                    continue;
                }

                if transfer_size > self.scratch_buf.len() {
                    self.scratch_buf.resize(transfer_size, 0);
                }
                let buf = &mut self.scratch_buf[..transfer_size];

                // DSP memory -> guest RAM / output FIFO.
                if dsp_interleave {
                    let total_words = block_count.saturating_mul(channel_count);
                    if let Some(words) = dma_words(core, mem_space, mem_address, total_words) {
                        let bc = block_count as usize;
                        let cc = channel_count as usize;
                        if item_size == 2 {
                            let chunks = buf.as_chunks_mut::<2>().0;
                            for i in 0..bc {
                                for ch in 0..cc {
                                    let v = words[ch * bc + i];
                                    chunks[i * cc + ch] = ((v >> 8) as u16).to_le_bytes();
                                }
                            }
                        } else {
                            let chunks = buf.as_chunks_mut::<4>().0;
                            for i in 0..bc {
                                for ch in 0..cc {
                                    chunks[i * cc + ch] = words[ch * bc + i].to_le_bytes();
                                }
                            }
                        }
                    } else {
                        for i in 0..block_count {
                            for ch in 0..channel_count {
                                let v = core.read_memory_direct(
                                    mem_space,
                                    mem_address + ch * block_count + i,
                                );
                                let idx =
                                    (i as usize * channel_count as usize + ch as usize) * item_size;
                                if item_size == 2 {
                                    let sample = (v >> 8) as u16;
                                    buf[idx..idx + 2].copy_from_slice(&sample.to_le_bytes());
                                } else {
                                    buf[idx..idx + 4].copy_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
                    }
                } else if let Some(words) = dma_words(core, mem_space, mem_address, count) {
                    if item_size == 4 {
                        for (&w, chunk) in words.iter().zip(buf.as_chunks_mut::<4>().0) {
                            *chunk = w.to_le_bytes();
                        }
                    } else {
                        for (&w, chunk) in words.iter().zip(buf.as_chunks_mut::<2>().0) {
                            *chunk = ((w >> 8) as u16).to_le_bytes();
                        }
                    }
                } else {
                    for i in 0..count {
                        let v = core.read_memory_direct(mem_space, mem_address + i);
                        let off = i as usize * item_size;
                        if item_size == 2 {
                            let sample = (v >> 8) as u16;
                            buf[off..off + 2].copy_from_slice(&sample.to_le_bytes());
                        } else {
                            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }

                match buf_id {
                    0x0..=0x3 => bus.fifo_write(buf, buf_id),
                    0xE => scratch_circular_write(
                        bus,
                        &CircularScratch {
                            base: scratch_base,
                            size: scratch_size,
                            item_size,
                            write_to_ram: true,
                        },
                        &mut scratch_offset,
                        buf,
                    ),
                    0xF => bus.scratch_write(buf, scratch_addr),
                    _ => log_once(&SAID_BUF_OUT, "unknown outbound DMA buffer"),
                }
            } else {
                // Fast zero-copy path on little-endian hosts for 4-byte inbound transfers
                // directly into X RAM, the mix buffer, or Y RAM.
                #[cfg(target_endian = "little")]
                if item_size == 4
                    && let Some(words) = dma_words_mut(core, mem_space, mem_address, count)
                {
                    // SAFETY: `words` is a valid mutable `[u32]` slice of length `count`,
                    // `transfer_size == words.len() * 4`, all bit patterns are valid for `u32`,
                    // and the host is little-endian.
                    let raw = unsafe {
                        std::slice::from_raw_parts_mut(
                            words.as_mut_ptr().cast::<u8>(),
                            transfer_size,
                        )
                    };
                    match buf_id {
                        0xE => scratch_circular_copy(
                            bus,
                            &CircularScratch {
                                base: scratch_base,
                                size: scratch_size,
                                item_size,
                                write_to_ram: false,
                            },
                            &mut scratch_offset,
                            raw,
                        ),
                        0xF => bus.scratch_rw(raw, scratch_addr, false),
                        _ => log_once(&SAID_BUF_IN, "unknown inbound DMA buffer"),
                    }
                    for dst in words.iter_mut() {
                        *dst &= item_mask;
                    }
                    if buffer_offset_writeback {
                        core.write_memory_direct(
                            block_space,
                            block_addr + 4,
                            scratch_offset & 0x00FF_FFFF,
                        );
                    }
                    continue;
                }

                if transfer_size > self.scratch_buf.len() {
                    self.scratch_buf.resize(transfer_size, 0);
                }
                let buf = &mut self.scratch_buf[..transfer_size];

                // Guest RAM -> DSP memory.
                match buf_id {
                    0xE => scratch_circular_copy(
                        bus,
                        &CircularScratch {
                            base: scratch_base,
                            size: scratch_size,
                            item_size,
                            write_to_ram: false,
                        },
                        &mut scratch_offset,
                        buf,
                    ),
                    0xF => bus.scratch_rw(buf, scratch_addr, false),
                    _ => log_once(&SAID_BUF_IN, "unknown inbound DMA buffer"),
                }

                if let Some(words) = dma_words_mut(core, mem_space, mem_address, count) {
                    if item_size == 4 {
                        for (dst, chunk) in words.iter_mut().zip(buf.as_chunks::<4>().0) {
                            *dst = u32::from_le_bytes(*chunk) & item_mask;
                        }
                    } else {
                        for (dst, chunk) in words.iter_mut().zip(buf.as_chunks::<2>().0) {
                            *dst = u32::from(u16::from_le_bytes(*chunk)) << 8;
                        }
                    }
                } else {
                    for i in 0..count {
                        let off = i as usize * item_size;
                        let v = if item_size == 2 {
                            let sample = u16::from_le_bytes([buf[off], buf[off + 1]]);
                            u32::from(sample) << 8
                        } else {
                            let raw = u32::from_le_bytes([
                                buf[off],
                                buf[off + 1],
                                buf[off + 2],
                                buf[off + 3],
                            ]);
                            raw & item_mask
                        };
                        // Writes to P memory pass through here and bump `pram_gen`.
                        core.write_memory_direct(mem_space, mem_address + i, v);
                    }
                }
            }

            if buffer_offset_writeback {
                core.write_memory_direct(block_space, block_addr + 4, scratch_offset & 0x00FF_FFFF);
            }
        }
    }

    /// Saves or loads the DMA engine's architectural state.
    pub fn state(&mut self, io: &mut StateIo) {
        self.configuration.state(io);
        self.control.state(io);
        self.start_block.state(io);
        self.next_block.state(io);
        self.error.state(io);
        self.eol.state(io);
    }
}
