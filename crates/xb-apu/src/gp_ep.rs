//! Global Processor (GP) and Encode Processor (EP) DSP wrappers.
//!
//! Bridges the two Motorola DSP56300 cores to guest RAM scatter-gather scratch
//! and circular FIFO tables, handles their MMIO windows (`0x30000` and
//! `0x50000`), selects the active audio monitor point, and folds the GP's six
//! speaker outputs into stereo or 5.1 frames.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use xb_types::state::{StateIo, Stateful};

use crate::dsp::{DspBus, DspState};
use crate::regs::{
    EP_INPUT_FIFO_COUNT, EP_OUTPUT_FIFO_COUNT, GP_DSP_MIXBUF_BASE, GP_INPUT_FIFO_COUNT,
    GP_OUTPUT_FIFO_COUNT, MonitorPoint, NUM_MIXBINS, NUM_SAMPLES_PER_FRAME, NV_PAPU_EPFADDR,
    NV_PAPU_EPFMAXSGE, NV_PAPU_EPIFBASE0, NV_PAPU_EPIFCUR0, NV_PAPU_EPIFEND0, NV_PAPU_EPOFBASE0,
    NV_PAPU_EPOFCUR0, NV_PAPU_EPOFEND0, NV_PAPU_EPPMEM, NV_PAPU_EPRST, NV_PAPU_EPSADDR,
    NV_PAPU_EPSMAXSGE, NV_PAPU_EPXMEM, NV_PAPU_EPYMEM, NV_PAPU_GPFADDR, NV_PAPU_GPFMAXSGE,
    NV_PAPU_GPIFBASE0, NV_PAPU_GPIFCUR0, NV_PAPU_GPIFEND0, NV_PAPU_GPMIXBUF, NV_PAPU_GPOFBASE0,
    NV_PAPU_GPOFBASE0_VALUE, NV_PAPU_GPOFCUR0, NV_PAPU_GPOFCUR0_VALUE, NV_PAPU_GPOFEND0,
    NV_PAPU_GPOFEND0_VALUE, NV_PAPU_GPPMEM, NV_PAPU_GPRST, NV_PAPU_GPRST_GPDSPRST,
    NV_PAPU_GPRST_GPRST, NV_PAPU_GPSADDR, NV_PAPU_GPSMAXSGE, NV_PAPU_GPXMEM, NV_PAPU_GPYMEM,
    float_to_24b, get_mask,
};
use crate::shared::ApuShared;
use crate::sink::Channels;

/// Page size used by the DSP scatter-gather entry tables.
const APU_PAGE_SIZE: u32 = 4096;

/// One hardware GP frame of cycles (160 MHz / 1500 Hz).
const GP_FRAME_CYCLES: i32 = 160_000_000 / 1500;

/// Number of `u32` register slots in each DSP's MMIO window (`0x10000` bytes).
const DSP_REGS_LEN: usize = 0x1_0000;

/// Size of an EP stereo frame in bytes (256 frames * 2 channels * 2 bytes).
const EP_FRAME_BYTES: usize = 256 * 2 * 2;

/// Masks host DSP memory writes to the 24-bit DSP word width.
#[inline]
const fn dsp_word(v: u32) -> u32 {
    v & 0x00FF_FFFF
}

/// Stack-allocated coalescer for physical pages written by DSP DMA during a
/// single audio frame, collapsing dozens of repeated writes into the same
/// delay-line pages into one `ram_written` report per unique page.
struct DirtyPages {
    pages: [u32; 32],
    len: usize,
}

impl DirtyPages {
    const fn new() -> Self {
        Self { pages: [0; 32], len: 0 }
    }

    #[inline]
    fn record(&mut self, shared: &ApuShared, pa: u32, len: u32) {
        if len == 0 {
            return;
        }
        let first = pa & !(APU_PAGE_SIZE - 1);
        let last = pa.saturating_add(len - 1) & !(APU_PAGE_SIZE - 1);
        let mut page = first;
        loop {
            if !self.pages[..self.len].contains(&page) {
                if self.len == self.pages.len() {
                    self.flush(shared);
                }
                self.pages[self.len] = page;
                self.len += 1;
            }
            if page == last {
                break;
            }
            page = page.saturating_add(APU_PAGE_SIZE);
        }
    }

    fn flush(&mut self, shared: &ApuShared) {
        if self.len == 0 {
            return;
        }
        for &page in &self.pages[..self.len] {
            shared.host.ram_written(page, APU_PAGE_SIZE);
        }
        self.len = 0;
    }
}

/// Writes `buf` through a guest scatter-gather page table (`sge_base`).
fn scatter_gather_write(
    shared: &ApuShared,
    sge_base: u64,
    max_sge: u32,
    buf: &[u8],
    addr: u32,
    mut dirty: Option<&mut DirtyPages>,
) {
    let mut page_entry = addr / APU_PAGE_SIZE;
    let mut offset_in_page = addr % APU_PAGE_SIZE;
    let mut bytes_to_copy = (APU_PAGE_SIZE - offset_in_page) as usize;
    let mut pos = 0usize;
    let mut remaining = buf.len();

    while remaining > 0 {
        if page_entry > max_sge {
            break;
        }
        let prd_address = shared.ram_ld32(sge_base + u64::from(page_entry) * 8);
        let paddr = u64::from(prd_address) + u64::from(offset_in_page);
        let chunk = bytes_to_copy.min(remaining);
        if let Some(d) = dirty.as_deref_mut() {
            if shared.ram_write_slice_deferred(paddr, &buf[pos..pos + chunk]) {
                d.record(shared, paddr as u32, chunk as u32);
            }
        } else {
            shared.ram_write_slice(paddr, &buf[pos..pos + chunk]);
        }

        pos += chunk;
        remaining -= chunk;
        page_entry = page_entry.saturating_add(1);
        bytes_to_copy = APU_PAGE_SIZE as usize;
        offset_in_page = 0;
    }
}

/// Transfers `buf` through a guest scatter-gather page table (`sge_base`).
fn scatter_gather_rw(
    shared: &ApuShared,
    sge_base: u64,
    max_sge: u32,
    buf: &mut [u8],
    addr: u32,
    write_to_ram: bool,
    mut dirty: Option<&mut DirtyPages>,
) {
    let mut page_entry = addr / APU_PAGE_SIZE;
    let mut offset_in_page = addr % APU_PAGE_SIZE;
    let mut bytes_to_copy = (APU_PAGE_SIZE - offset_in_page) as usize;
    let mut pos = 0usize;
    let mut remaining = buf.len();

    while remaining > 0 {
        if page_entry > max_sge {
            break;
        }
        let prd_address = shared.ram_ld32(sge_base + u64::from(page_entry) * 8);
        let paddr = u64::from(prd_address) + u64::from(offset_in_page);
        let chunk = bytes_to_copy.min(remaining);
        let slice = &mut buf[pos..pos + chunk];

        if write_to_ram {
            if let Some(d) = dirty.as_deref_mut() {
                if shared.ram_write_slice_deferred(paddr, slice) {
                    d.record(shared, paddr as u32, chunk as u32);
                }
            } else {
                shared.ram_write_slice(paddr, slice);
            }
        } else {
            shared.ram_read_slice(paddr, slice);
        }

        pos += chunk;
        remaining -= chunk;
        page_entry = page_entry.saturating_add(1);
        bytes_to_copy = APU_PAGE_SIZE as usize;
        offset_in_page = 0;
    }
}

/// Geometry of a circular scatter-gather FIFO transfer.
struct FifoRange {
    sge_base: u64,
    max_sge: u32,
    base: u32,
    end: u32,
}

/// Writes `buf` through a circular scatter-gather FIFO in `[base, end)`.
fn circular_scatter_gather_write(
    shared: &ApuShared,
    range: FifoRange,
    buf: &[u8],
    mut cur: u32,
    mut dirty: Option<&mut DirtyPages>,
) -> u32 {
    if !(range.base <= cur && cur < range.end) {
        return cur;
    }
    let mut pos = 0usize;
    let mut remaining = buf.len();
    while remaining > 0 {
        let chunk = ((range.end - cur) as usize).min(remaining);
        scatter_gather_write(
            shared,
            range.sge_base,
            range.max_sge,
            &buf[pos..pos + chunk],
            cur,
            dirty.as_deref_mut(),
        );
        pos += chunk;
        remaining -= chunk;
        cur += chunk as u32;
        if cur >= range.end {
            cur = range.base;
        }
    }
    cur
}

/// Transfers `buf` through a circular scatter-gather FIFO in `[base, end)`.
fn circular_scatter_gather_rw(
    shared: &ApuShared,
    range: FifoRange,
    buf: &mut [u8],
    mut cur: u32,
    write_to_ram: bool,
    mut dirty: Option<&mut DirtyPages>,
) -> u32 {
    if !(range.base <= cur && cur < range.end) {
        return cur;
    }
    let mut pos = 0usize;
    let mut remaining = buf.len();
    while remaining > 0 {
        let chunk = ((range.end - cur) as usize).min(remaining);
        scatter_gather_rw(
            shared,
            range.sge_base,
            range.max_sge,
            &mut buf[pos..pos + chunk],
            cur,
            write_to_ram,
            dirty.as_deref_mut(),
        );
        pos += chunk;
        remaining -= chunk;
        cur += chunk as u32;
        if cur >= range.end {
            cur = range.base;
        }
    }
    cur
}

/// Bus implementation for the Global Processor (GP).
struct GpBus<'a> {
    shared: &'a ApuShared,
    dirty: Option<&'a mut DirtyPages>,
}

impl DspBus for GpBus<'_> {
    fn scratch_rw(&mut self, buf: &mut [u8], addr: u32, write_to_ram: bool) {
        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_GPSADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_GPSMAXSGE);
        scatter_gather_rw(
            self.shared,
            sge_base,
            max_sge,
            buf,
            addr,
            write_to_ram,
            self.dirty.as_deref_mut(),
        );
    }

    fn scratch_write(&mut self, buf: &[u8], addr: u32) {
        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_GPSADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_GPSMAXSGE);
        scatter_gather_write(self.shared, sge_base, max_sge, buf, addr, self.dirty.as_deref_mut());
    }

    fn fifo_write(&mut self, buf: &[u8], index: u32) {
        if (index as usize) >= GP_OUTPUT_FIFO_COUNT {
            return;
        }
        let off = 0x10 * index;
        let base = get_mask(self.shared.reg_load(NV_PAPU_GPOFBASE0 + off), NV_PAPU_GPOFBASE0_VALUE);
        let end = get_mask(self.shared.reg_load(NV_PAPU_GPOFEND0 + off), NV_PAPU_GPOFEND0_VALUE);
        let cur_reg = NV_PAPU_GPOFCUR0 + off;

        let mut cur = get_mask(self.shared.reg_load(cur_reg), NV_PAPU_GPOFCUR0_VALUE);
        if cur >= end {
            return;
        }
        if cur < base {
            cur = base;
        }

        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_GPFADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_GPFMAXSGE);
        cur = circular_scatter_gather_write(
            self.shared,
            FifoRange { sge_base, max_sge, base, end },
            buf,
            cur,
            self.dirty.as_deref_mut(),
        );
        self.shared.reg_set_mask(cur_reg, NV_PAPU_GPOFCUR0_VALUE, cur);
    }

    fn fifo_rw(&mut self, buf: &mut [u8], index: u32, write_to_ram: bool) {
        let (base, end, cur_reg) = if write_to_ram {
            if (index as usize) >= GP_OUTPUT_FIFO_COUNT {
                return;
            }
            let off = 0x10 * index;
            (
                get_mask(self.shared.reg_load(NV_PAPU_GPOFBASE0 + off), NV_PAPU_GPOFBASE0_VALUE),
                get_mask(self.shared.reg_load(NV_PAPU_GPOFEND0 + off), NV_PAPU_GPOFEND0_VALUE),
                NV_PAPU_GPOFCUR0 + off,
            )
        } else {
            if (index as usize) >= GP_INPUT_FIFO_COUNT {
                return;
            }
            let off = 0x10 * index;
            (
                get_mask(self.shared.reg_load(NV_PAPU_GPIFBASE0 + off), NV_PAPU_GPOFBASE0_VALUE),
                get_mask(self.shared.reg_load(NV_PAPU_GPIFEND0 + off), NV_PAPU_GPOFEND0_VALUE),
                NV_PAPU_GPIFCUR0 + off,
            )
        };

        let mut cur = get_mask(self.shared.reg_load(cur_reg), NV_PAPU_GPOFCUR0_VALUE);
        if cur >= end {
            return;
        }
        if cur < base {
            cur = base;
        }

        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_GPFADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_GPFMAXSGE);
        cur = circular_scatter_gather_rw(
            self.shared,
            FifoRange { sge_base, max_sge, base, end },
            buf,
            cur,
            write_to_ram,
            self.dirty.as_deref_mut(),
        );
        self.shared.reg_set_mask(cur_reg, NV_PAPU_GPOFCUR0_VALUE, cur);
    }
}

/// Bus implementation for the Encode Processor (EP).
struct EpBus<'a> {
    shared: &'a ApuShared,
    frame_buf: Option<&'a mut [[i16; 2]; 256]>,
    dirty: Option<&'a mut DirtyPages>,
}

impl EpBus<'_> {
    fn sink_samples(&mut self, data: &[u8]) -> bool {
        let mon = self.shared.monitor_point();
        if mon == MonitorPoint::Ac97 {
            return false;
        }
        if (mon == MonitorPoint::Ep || mon == MonitorPoint::GpOrEp)
            && data.len() == EP_FRAME_BYTES
            && let Some(fb) = self.frame_buf.as_deref_mut()
        {
            for (i, pair) in fb.iter_mut().enumerate() {
                let off = i * 4;
                pair[0] = i16::from_le_bytes([data[off], data[off + 1]]);
                pair[1] = i16::from_le_bytes([data[off + 2], data[off + 3]]);
            }
        }
        true
    }
}

impl DspBus for EpBus<'_> {
    fn scratch_rw(&mut self, buf: &mut [u8], addr: u32, write_to_ram: bool) {
        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_EPSADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_EPSMAXSGE);
        scatter_gather_rw(
            self.shared,
            sge_base,
            max_sge,
            buf,
            addr,
            write_to_ram,
            self.dirty.as_deref_mut(),
        );
    }

    fn scratch_write(&mut self, buf: &[u8], addr: u32) {
        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_EPSADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_EPSMAXSGE);
        scatter_gather_write(self.shared, sge_base, max_sge, buf, addr, self.dirty.as_deref_mut());
    }

    fn fifo_write(&mut self, buf: &[u8], index: u32) {
        static SILENCE: [u8; EP_FRAME_BYTES] = [0u8; EP_FRAME_BYTES];
        if (index as usize) >= EP_OUTPUT_FIFO_COUNT {
            return;
        }
        let off = 0x10 * index;
        let base = get_mask(self.shared.reg_load(NV_PAPU_EPOFBASE0 + off), NV_PAPU_GPOFBASE0_VALUE);
        let end = get_mask(self.shared.reg_load(NV_PAPU_EPOFEND0 + off), NV_PAPU_GPOFEND0_VALUE);
        let cur_reg = NV_PAPU_EPOFCUR0 + off;

        let mut cur = get_mask(self.shared.reg_load(cur_reg), NV_PAPU_GPOFCUR0_VALUE);
        let transfer_buf = if index == 0 && self.sink_samples(buf) {
            if buf.len() > SILENCE.len() {
                return;
            }
            &SILENCE[..buf.len()]
        } else {
            buf
        };

        if end <= base {
            return;
        }
        if cur >= end {
            cur %= end - base;
        }
        if cur < base {
            cur = base;
        }

        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_EPFADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_EPFMAXSGE);
        cur = circular_scatter_gather_write(
            self.shared,
            FifoRange { sge_base, max_sge, base, end },
            transfer_buf,
            cur,
            self.dirty.as_deref_mut(),
        );
        self.shared.reg_set_mask(cur_reg, NV_PAPU_GPOFCUR0_VALUE, cur);
    }

    fn fifo_rw(&mut self, buf: &mut [u8], index: u32, write_to_ram: bool) {
        if write_to_ram {
            self.fifo_write(buf, index);
            return;
        }
        if (index as usize) >= EP_INPUT_FIFO_COUNT {
            return;
        }
        let off = 0x10 * index;
        let base = get_mask(self.shared.reg_load(NV_PAPU_EPIFBASE0 + off), NV_PAPU_GPOFBASE0_VALUE);
        let end = get_mask(self.shared.reg_load(NV_PAPU_EPIFEND0 + off), NV_PAPU_GPOFEND0_VALUE);
        let cur_reg = NV_PAPU_EPIFCUR0 + off;

        let mut cur = get_mask(self.shared.reg_load(cur_reg), NV_PAPU_GPOFCUR0_VALUE);
        if end <= base {
            return;
        }
        if cur >= end {
            cur %= end - base;
        }
        if cur < base {
            cur = base;
        }

        let sge_base = u64::from(self.shared.reg_load(NV_PAPU_EPFADDR));
        let max_sge = self.shared.reg_load(NV_PAPU_EPFMAXSGE);
        cur = circular_scatter_gather_rw(
            self.shared,
            FifoRange { sge_base, max_sge, base, end },
            buf,
            cur,
            false,
            None,
        );
        self.shared.reg_set_mask(cur_reg, NV_PAPU_GPOFCUR0_VALUE, cur);
    }
}

/// Applies a write to a DSP's reset register (`GPRST` or `EPRST`).
fn proc_rst_write(dsp: &mut DspState, oldval: u32, val: u32, bus: &mut dyn DspBus) {
    let mask = NV_PAPU_GPRST_GPRST | NV_PAPU_GPRST_GPDSPRST;
    if (val & mask) != mask {
        dsp.reset();
    } else if (oldval & mask) != mask {
        dsp.bootstrap(bus);
    }
}

/// Holds both the Global Processor (GP) and Encode Processor (EP) state.
pub struct DspPair {
    shared: Arc<ApuShared>,
    /// Global Processor DSP state.
    pub gp_dsp: DspState,
    /// Global Processor MMIO registers.
    pub gp_regs: Box<[u32]>,
    /// Whether the GP runs frames to completion.
    pub gp_realtime: bool,
    /// Encode Processor DSP state.
    pub ep_dsp: DspState,
    /// Encode Processor MMIO registers.
    pub ep_regs: Box<[u32]>,
    /// Whether the EP runs frames to completion.
    pub ep_realtime: bool,
    /// Set once the GP runs a compiled program cleanly.
    gp_out_started: bool,
    /// Set if the GP program repeatedly fails to finish frames within budget.
    gp_out_failed: bool,
    /// Consecutive frames where the realtime GP hit its cycle cap.
    gp_unfinished: u32,
    /// Last applied DSP preference mode (`None` until initialized).
    last_pref: Option<u8>,
}

impl DspPair {
    /// Initializes both GP and EP DSP cores and fills uninitialized DSP memory
    /// with the sentinel pattern used by the reference.
    #[must_use]
    pub fn new(shared: Arc<ApuShared>) -> Self {
        let mut gp_dsp = DspState::new(true);
        gp_dsp.core.pram.fill(0xCACA_CACA);
        gp_dsp.core.pram_opcache.fill(crate::dsp::OPCACHE_EMPTY);
        gp_dsp.core.is_idle = false;
        gp_dsp.core.cycle_count = 0;

        let mut ep_dsp = DspState::new(false);
        ep_dsp.core.pram.fill(0xCACA_CACA);
        ep_dsp.core.pram_opcache.fill(crate::dsp::OPCACHE_EMPTY);
        ep_dsp.core.xram.fill(0xCACA_CACA);
        ep_dsp.core.yram.fill(0xCACA_CACA);
        ep_dsp.core.is_idle = false;
        ep_dsp.core.cycle_count = 0;

        let mut pair = Self {
            shared,
            gp_dsp,
            gp_regs: vec![0u32; DSP_REGS_LEN].into_boxed_slice(),
            gp_realtime: false,
            ep_dsp,
            ep_regs: vec![0u32; DSP_REGS_LEN].into_boxed_slice(),
            ep_realtime: false,
            gp_out_started: false,
            gp_out_failed: false,
            gp_unfinished: 0,
            last_pref: None,
        };
        pair.update_preference();
        pair
    }

    /// Resets GP/EP output selection and invalidates compiled program caches.
    pub fn reset_on_apu_reset(&mut self) {
        self.gp_dsp.core.pram_opcache.fill(crate::dsp::OPCACHE_EMPTY);
        self.ep_dsp.core.pram_opcache.fill(crate::dsp::OPCACHE_EMPTY);
        self.gp_dsp.core.pram_gen = self.gp_dsp.core.pram_gen.wrapping_add(1);
        self.ep_dsp.core.pram_gen = self.ep_dsp.core.pram_gen.wrapping_add(1);
        self.gp_out_started = false;
        self.gp_out_failed = false;
        self.gp_unfinished = 0;
        self.last_pref = None;
        self.update_preference();
    }

    /// Updates which stage's output is heard (`VP`, `GP`, or `GP_OR_EP`).
    pub fn update_preference(&mut self) {
        let gp_rst = self.gp_regs[NV_PAPU_GPRST as usize];
        let gp_on = (gp_rst & NV_PAPU_GPRST_GPRST) != 0 && (gp_rst & NV_PAPU_GPRST_GPDSPRST) != 0;
        let use_dsp = self.shared.full_dsp.load(Ordering::Relaxed);
        if !use_dsp && gp_on && !self.gp_out_failed && self.gp_dsp.rec_ready() {
            self.gp_out_started = true;
        }
        let want: u8 = if use_dsp {
            2
        } else if self.gp_out_started && !self.gp_out_failed {
            1
        } else {
            0
        };

        if self.last_pref == Some(want) {
            return;
        }

        match want {
            2 => {
                self.shared.set_monitor_point(MonitorPoint::GpOrEp);
                self.gp_realtime = true;
                self.ep_realtime = true;
            }
            1 => {
                self.shared.set_monitor_point(MonitorPoint::Gp);
                self.gp_realtime = true;
                self.ep_realtime = false;
            }
            _ => {
                self.shared.set_monitor_point(MonitorPoint::Vp);
                self.gp_realtime = false;
                self.ep_realtime = false;
            }
        }

        if self.last_pref.is_some() || want != 0 {
            let desc = match want {
                2 => "the GP's and the EP's programs (full_dsp)",
                1 => "the title's DSP program (GP), compiled",
                _ => "the voices' own mix",
            };
            log::debug!(target: "apu", "audio: {desc}");
        }
        self.last_pref = Some(want);
    }

    /// Handles a 32-bit read from the Global Processor MMIO window (`0x30000`).
    pub fn gp_read(&mut self, addr: u32) -> u32 {
        let mut bus = GpBus { shared: &self.shared, dirty: None };
        if (NV_PAPU_GPXMEM..NV_PAPU_GPXMEM + 0x1000 * 4).contains(&addr) {
            self.gp_dsp.read_memory('X', (addr - NV_PAPU_GPXMEM) / 4, &mut bus)
        } else if (NV_PAPU_GPMIXBUF..NV_PAPU_GPMIXBUF + 0x400 * 4).contains(&addr) {
            self.gp_dsp.read_memory(
                'X',
                GP_DSP_MIXBUF_BASE + (addr - NV_PAPU_GPMIXBUF) / 4,
                &mut bus,
            )
        } else if (NV_PAPU_GPYMEM..NV_PAPU_GPYMEM + 0x800 * 4).contains(&addr) {
            self.gp_dsp.read_memory('Y', (addr - NV_PAPU_GPYMEM) / 4, &mut bus)
        } else if (NV_PAPU_GPPMEM..NV_PAPU_GPPMEM + 0x1000 * 4).contains(&addr) {
            self.gp_dsp.read_memory('P', (addr - NV_PAPU_GPPMEM) / 4, &mut bus)
        } else {
            self.gp_regs.get(addr as usize).copied().unwrap_or(0)
        }
    }

    /// Handles a 32-bit write to the Global Processor MMIO window (`0x30000`).
    pub fn gp_write(&mut self, addr: u32, val: u32) {
        let mut bus = GpBus { shared: &self.shared, dirty: None };
        if (NV_PAPU_GPXMEM..NV_PAPU_GPXMEM + 0x1000 * 4).contains(&addr) {
            self.gp_dsp.write_memory('X', (addr - NV_PAPU_GPXMEM) / 4, dsp_word(val), &mut bus);
        } else if (NV_PAPU_GPMIXBUF..NV_PAPU_GPMIXBUF + 0x400 * 4).contains(&addr) {
            self.gp_dsp.write_memory(
                'X',
                GP_DSP_MIXBUF_BASE + (addr - NV_PAPU_GPMIXBUF) / 4,
                dsp_word(val),
                &mut bus,
            );
        } else if (NV_PAPU_GPYMEM..NV_PAPU_GPYMEM + 0x800 * 4).contains(&addr) {
            self.gp_dsp.write_memory('Y', (addr - NV_PAPU_GPYMEM) / 4, dsp_word(val), &mut bus);
        } else if (NV_PAPU_GPPMEM..NV_PAPU_GPPMEM + 0x1000 * 4).contains(&addr) {
            self.gp_dsp.write_memory('P', (addr - NV_PAPU_GPPMEM) / 4, dsp_word(val), &mut bus);
        } else if addr == NV_PAPU_GPRST {
            let old = self.gp_regs[NV_PAPU_GPRST as usize];
            proc_rst_write(&mut self.gp_dsp, old, val, &mut bus);
            self.gp_regs[NV_PAPU_GPRST as usize] = val;
        } else if let Some(slot) = self.gp_regs.get_mut(addr as usize) {
            *slot = val;
        }
    }

    /// Handles a 32-bit read from the Encode Processor MMIO window (`0x50000`).
    pub fn ep_read(&mut self, addr: u32) -> u32 {
        let mut bus = EpBus { shared: &self.shared, frame_buf: None, dirty: None };
        if (NV_PAPU_EPXMEM..NV_PAPU_EPXMEM + 0xC00 * 4).contains(&addr) {
            self.ep_dsp.read_memory('X', (addr - NV_PAPU_EPXMEM) / 4, &mut bus)
        } else if (NV_PAPU_EPYMEM..NV_PAPU_EPYMEM + 0x100 * 4).contains(&addr) {
            self.ep_dsp.read_memory('Y', (addr - NV_PAPU_EPYMEM) / 4, &mut bus)
        } else if (NV_PAPU_EPPMEM..NV_PAPU_EPPMEM + 0x1000 * 4).contains(&addr) {
            self.ep_dsp.read_memory('P', (addr - NV_PAPU_EPPMEM) / 4, &mut bus)
        } else {
            self.ep_regs.get(addr as usize).copied().unwrap_or(0)
        }
    }

    /// Handles a 32-bit write to the Encode Processor MMIO window (`0x50000`).
    /// Returns `true` if `EPRST` was written (caller resets `ep_frame_div`).
    pub fn ep_write(&mut self, addr: u32, val: u32) -> bool {
        let mut bus = EpBus { shared: &self.shared, frame_buf: None, dirty: None };
        if (NV_PAPU_EPXMEM..NV_PAPU_EPXMEM + 0xC00 * 4).contains(&addr) {
            self.ep_dsp.write_memory('X', (addr - NV_PAPU_EPXMEM) / 4, dsp_word(val), &mut bus);
            false
        } else if (NV_PAPU_EPYMEM..NV_PAPU_EPYMEM + 0x100 * 4).contains(&addr) {
            self.ep_dsp.write_memory('Y', (addr - NV_PAPU_EPYMEM) / 4, dsp_word(val), &mut bus);
            false
        } else if (NV_PAPU_EPPMEM..NV_PAPU_EPPMEM + 0x1000 * 4).contains(&addr) {
            self.ep_dsp.write_memory('P', (addr - NV_PAPU_EPPMEM) / 4, dsp_word(val), &mut bus);
            false
        } else if addr == NV_PAPU_EPRST {
            let old = self.ep_regs[NV_PAPU_EPRST as usize];
            proc_rst_write(&mut self.ep_dsp, old, val, &mut bus);
            self.ep_regs[NV_PAPU_EPRST as usize] = val;
            true
        } else {
            if let Some(slot) = self.ep_regs.get_mut(addr as usize) {
                *slot = val;
            }
            false
        }
    }

    /// Runs one GP frame (and every 8th frame, one EP frame), converting VP
    /// mixbins into the GP mix buffer and collecting the stereo or 5.1 output.
    pub fn frame(
        &mut self,
        mixbins: &[[f32; NUM_SAMPLES_PER_FRAME]; NUM_MIXBINS],
        frame_buf: &mut [[i16; 2]; 256],
        frame6: &mut [[i16; 6]; 256],
        ep_frame_div: usize,
    ) {
        let mon = self.shared.monitor_point();
        let mixbuf = &mut self.gp_dsp.core.mixbuffer;
        if mon == MonitorPoint::Vp {
            mixbuf.fill(0);
        } else {
            for (mixbin, samples) in mixbins.iter().enumerate() {
                let any = samples.iter().fold(0u32, |acc, &s| acc | s.to_bits());
                let dst = &mut mixbuf
                    [mixbin * NUM_SAMPLES_PER_FRAME..(mixbin + 1) * NUM_SAMPLES_PER_FRAME];
                if (any & 0x7FFF_FFFF) == 0 {
                    dst.fill(0);
                    continue;
                }
                for (out, &sample) in dst.iter_mut().zip(samples.iter()) {
                    *out = float_to_24b(sample);
                }
            }
        }

        let ep_rst = self.ep_regs[NV_PAPU_EPRST as usize];
        let ep_enabled =
            (ep_rst & NV_PAPU_GPRST_GPRST) != 0 && (ep_rst & NV_PAPU_GPRST_GPDSPRST) != 0;

        let gp_rst = self.gp_regs[NV_PAPU_GPRST as usize];
        let gp_enabled =
            (gp_rst & NV_PAPU_GPRST_GPRST) != 0 && (gp_rst & NV_PAPU_GPRST_GPDSPRST) != 0;

        if gp_enabled {
            self.gp_dsp.start_frame();
            self.gp_dsp.core.is_idle = false;
            self.gp_dsp.core.cycle_count = 0;

            let boost = !self.gp_realtime
                && self.shared.gp_boost_until_us.load(Ordering::Relaxed) > self.shared.host_us();

            let mut dirty = DirtyPages::new();
            {
                let mut gp_bus = GpBus { shared: &self.shared, dirty: Some(&mut dirty) };
                if self.gp_realtime {
                    self.gp_dsp.save_cycles = 0;
                    self.gp_dsp.run(16 * GP_FRAME_CYCLES, &mut gp_bus);
                } else {
                    loop {
                        self.gp_dsp.run(1000, &mut gp_bus);
                        if self.gp_dsp.core.is_idle
                            || !boost
                            || self.gp_dsp.core.cycle_count >= GP_FRAME_CYCLES as u32
                        {
                            break;
                        }
                    }
                }
            }
            dirty.flush(&self.shared);

            if self.gp_realtime && !self.gp_dsp.core.is_idle && mon == MonitorPoint::Gp {
                self.gp_unfinished += 1;
                if self.gp_unfinished == 30 {
                    self.gp_out_failed = true;
                    log::debug!(
                        target: "apu",
                        "the title's DSP program does not finish its frames here (at p:{:04x}): the voices' own mix from now on",
                        self.gp_dsp.core.pc,
                    );
                    self.update_preference();
                }
            }

            let mon = self.shared.monitor_point();
            let off = (ep_frame_div % 8) * NUM_SAMPLES_PER_FRAME;
            let mixbuf = &self.gp_dsp.core.mixbuffer;

            if self.shared.channels == Channels::Surround51 && mon != MonitorPoint::Vp {
                for c in 0..6 {
                    for i in 0..NUM_SAMPLES_PER_FRAME {
                        let v = mixbuf[c * 0x20 + i];
                        frame6[off + i][c] = (v >> 8) as i16;
                    }
                }
            }

            if mon == MonitorPoint::Gp || (mon == MonitorPoint::GpOrEp && !ep_enabled) {
                let mut s = [[0i32; NUM_SAMPLES_PER_FRAME]; 6];
                for (c, ch) in s.iter_mut().enumerate() {
                    for (i, slot) in ch.iter_mut().enumerate() {
                        let v = mixbuf[c * 0x20 + i];
                        *slot = ((v << 8) as i32) >> 8;
                    }
                }
                fold_gp_stereo(&s, &mut frame_buf[off..off + NUM_SAMPLES_PER_FRAME]);
            }
        }

        if ep_enabled && ep_frame_div.is_multiple_of(8) {
            self.ep_dsp.start_frame();
            self.ep_dsp.core.is_idle = false;
            self.ep_dsp.core.cycle_count = 0;
            let mut dirty = DirtyPages::new();
            {
                let mut ep_bus = EpBus {
                    shared: &self.shared,
                    frame_buf: Some(frame_buf),
                    dirty: Some(&mut dirty),
                };
                let step = if self.ep_realtime { 16 * GP_FRAME_CYCLES } else { 1000 };
                loop {
                    self.ep_dsp.run(step, &mut ep_bus);
                    if self.ep_dsp.core.is_idle || !self.ep_realtime {
                        break;
                    }
                }
            }
            dirty.flush(&self.shared);
        }
    }

    /// Saves or restores the GP and EP DSP state and register windows.
    pub fn state(&mut self, io: &mut StateIo) {
        self.gp_dsp.state(io);
        for reg in &mut self.gp_regs {
            reg.state(io);
        }
        self.ep_dsp.state(io);
        for reg in &mut self.ep_regs {
            reg.state(io);
        }
        if io.loading() {
            self.gp_dsp.core.pram_gen = self.gp_dsp.core.pram_gen.wrapping_add(1);
            self.ep_dsp.core.pram_gen = self.ep_dsp.core.pram_gen.wrapping_add(1);
            self.gp_out_started = false;
            self.gp_out_failed = false;
            self.gp_unfinished = 0;
            self.last_pref = None;
        }
    }
}

/// Folds the GP's six 24-bit signed speaker outputs (L, R, C, LFE, Ls, Rs)
/// into stereo `i16` samples, matching the console's analog downmix:
/// `L + 0.707 * (C + Ls)` and `R + 0.707 * (C + Rs)`, dropping LFE, applied
/// unconditionally to every frame (Colin McRae Rally 3 and Max Payne play music
/// on all six speakers, so skipping the fold when pairs match causes a 7.6 dB
/// level jump whenever another sound plays in the front pair).
fn fold_gp_stereo(s: &[[i32; NUM_SAMPLES_PER_FRAME]; 6], out: &mut [[i16; 2]]) {
    // -3 dB (0.70710678) in 16.16 fixed point.
    const SIDE: i64 = 46_341;
    for (i, dst) in out.iter_mut().enumerate().take(NUM_SAMPLES_PER_FRAME) {
        let l = (i64::from(s[0][i]) << 16) + SIDE * (i64::from(s[2][i]) + i64::from(s[4][i]));
        let r = (i64::from(s[1][i]) << 16) + SIDE * (i64::from(s[2][i]) + i64::from(s[5][i]));
        dst[0] = (l >> 24).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        dst[1] = (r >> 24).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gp_stereo_fold_always_applies_center_and_rear_gain_even_when_all_pairs_match() {
        // When all three speaker pairs carry identical samples (previously
        // detected as `pair3`), the -3 dB fold must still be applied so music
        // played across all speakers does not jump when another sound enters.
        let sample_l = 0x10_0000_i32; // 4096 after >> 8
        let sample_r = -0x08_0000_i32; // -2048 after >> 8
        let mut s = [[0i32; NUM_SAMPLES_PER_FRAME]; 6];
        for i in 0..NUM_SAMPLES_PER_FRAME {
            s[0][i] = sample_l;
            s[1][i] = sample_r;
            s[2][i] = sample_l;
            s[3][i] = sample_r;
            s[4][i] = sample_l;
            s[5][i] = sample_r;
        }
        let mut out = [[0i16; 2]; NUM_SAMPLES_PER_FRAME];
        fold_gp_stereo(&s, &mut out);

        // L = s[0] + 0.70710678 * (s[2] + s[4]) = 4096 * (1 + 2 * 46341/65536)
        let expected_l =
            (((i64::from(sample_l) << 16) + 46_341 * (i64::from(sample_l) * 2)) >> 24) as i16;
        // R = s[1] + 0.70710678 * (s[2] + s[5])
        let expected_r = (((i64::from(sample_r) << 16)
            + 46_341 * (i64::from(sample_l) + i64::from(sample_r)))
            >> 24) as i16;
        assert_eq!(out[0], [expected_l, expected_r]);
        assert!(out[0][0] > 4096, "center and rear must fold into front left");
        assert!(out.iter().all(|&pair| pair == [expected_l, expected_r]));
    }

    #[test]
    fn gp_stereo_fold_drops_lfe_and_clamps_saturation() {
        let mut s = [[0i32; NUM_SAMPLES_PER_FRAME]; 6];
        // LFE alone produces silence.
        s[3][0] = 0x7F_FFFF;
        // Full-scale positive on L, C, Ls saturates cleanly to i16::MAX.
        s[0][1] = 0x7F_FFFF;
        s[2][1] = 0x7F_FFFF;
        s[4][1] = 0x7F_FFFF;
        // Full-scale negative on R, C, Rs saturates cleanly to i16::MIN.
        s[1][2] = -0x80_0000;
        s[2][2] = -0x80_0000;
        s[5][2] = -0x80_0000;

        let mut out = [[0i16; 2]; NUM_SAMPLES_PER_FRAME];
        fold_gp_stereo(&s, &mut out);
        assert_eq!(out[0], [0, 0]);
        assert_eq!(out[1][0], i16::MAX);
        assert_eq!(out[2][1], i16::MIN);
    }
}
