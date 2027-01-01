//! NV2A PFIFO DMA push-buffer decoder.
//!
//! Reads command words between `DMA_GET` and `DMA_PUT` from a push-buffer DMA
//! object, follows old/new jumps, single-level subroutine calls and returns,
//! splits increasing and non-increasing method packets across kicks, and
//! delivers method writes (or batched runs) to a [`PbSink`].

use std::fmt;

/// Maximum words fetched in one chunk for a method packet's data.
pub const PB_FETCH_MAX: usize = 1024;

/// Maximum consecutive branch words without a method before aborting as a loop.
pub const PB_BRANCH_MAX: u32 = 65_536;

/// `run_map` bit enabling batched [`PbSink::run`] delivery for increasing
/// method packets.
pub const PB_RUN_INC: u8 = 1;

/// `run_map` bit enabling batched [`PbSink::run`] delivery for non-increasing
/// method packets.
pub const PB_RUN_NONINC: u8 = 2;

/// Fatal push-buffer stream error recorded by [`Pusher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum PbError {
    /// Command word is neither a valid packet header nor a branch.
    Invalid = 1,
    /// `CALL` encountered while already inside a subroutine call.
    Call = 2,
    /// `RETURN` encountered outside a subroutine call.
    Return = 3,
    /// `DMA_GET` exceeded `dma_limit`.
    Limit = 4,
    /// Guest memory fetch failed (address outside guest RAM).
    Fetch = 5,
    /// Consecutive branches exceeded [`PB_BRANCH_MAX`] or total words exceeded
    /// [`Pusher::budget`].
    Loop = 6,
}

impl PbError {
    /// Human-readable description matching the diagnostic error names.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Invalid => "invalid command",
            Self::Call => "call inside a call",
            Self::Return => "return outside a call",
            Self::Limit => "past the DMA object's limit",
            Self::Fetch => "not in guest RAM",
            Self::Loop => "branches that never reach PUT",
        }
    }

    /// Converts an integer error code (`1..=6`) back to a [`PbError`].
    #[must_use]
    pub const fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(Self::Invalid),
            2 => Some(Self::Call),
            3 => Some(Self::Return),
            4 => Some(Self::Limit),
            5 => Some(Self::Fetch),
            6 => Some(Self::Loop),
            _ => None,
        }
    }
}

impl fmt::Display for PbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for PbError {}

/// Flow-control result returned by [`PbSink::method`] and [`PbSink::run`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PbStep {
    /// Continue decoding the push buffer.
    #[default]
    Go,
    /// Stop after consuming this method (for example, a PGRAPH trap).
    Stall,
    /// Stop without consuming this method so it is re-delivered on the next
    /// run (for example, when PGRAPH FIFO access is disabled).
    Hold,
}

/// Receiver of decoded NV2A push-buffer methods and branch notifications.
pub trait PbSink {
    /// Handles a single method write on `subch` at byte offset `method`.
    fn method(&mut self, subch: u8, method: u32, value: u32) -> PbStep;

    /// Optional batch handler for contiguous words of one packet.
    ///
    /// Returns `(consumed, step)`. Returning `(0, PbStep::Go)` falls back to
    /// word-by-word [`Self::method`] delivery. Must never return
    /// [`PbStep::Hold`] with `consumed > 0`; return `0` to let [`Self::method`]
    /// hold.
    fn run(&mut self, _subch: u8, _method: u32, _noninc: bool, _words: &[u32]) -> (usize, PbStep) {
        (0, PbStep::Go)
    }

    /// Optional hook called with the current `DMA_GET` byte offset before
    /// dispatching a contiguous chunk of packet data words.
    #[inline]
    fn at_get(&mut self, _get: u32) {}

    /// Optional hook called with full packet state (`get`, `left`, `subch`,
    /// `noninc`, `method`) immediately before dispatching a chunk of data words
    /// so sinks can peek ahead in the push buffer.
    #[inline]
    fn at_chunk(&mut self, _get: u32, _left: u32, _subch: u8, _noninc: bool, _method: u32) {}

    /// Optional hook called immediately before a `CALL` or `RETURN` checks
    /// subroutine state, allowing the sink to sync guest writes to
    /// `DMA_SUBROUTINE`.
    fn branch(&mut self, _pusher: &mut Pusher) {}

    /// Optional 2048-entry lookup table (indexed by `method >> 2`) specifying
    /// which methods accept batched [`Self::run`] calls via [`PB_RUN_INC`] and
    /// [`PB_RUN_NONINC`]. `None` allows [`Self::run`] to inspect every method.
    fn run_map(&self) -> Option<&[u8; 2048]> {
        None
    }
}

/// Stateful NV2A PFIFO DMA pusher for one channel.
#[derive(Clone, Debug, Default)]
pub struct Pusher {
    /// Physical base address of the push-buffer DMA object.
    pub dma_base: u32,
    /// Inclusive byte limit of the push-buffer DMA object.
    pub dma_limit: u32,
    /// Current `DMA_GET` offset within the DMA object.
    pub get: u32,
    /// `true` while executing inside a single-level `CALL` subroutine.
    pub sub_active: bool,
    /// Saved return `DMA_GET` offset for the active subroutine call.
    pub sub_return: u32,
    /// Current packet method byte offset.
    pub method: u32,
    /// Remaining data words in the current packet.
    pub left: u32,
    /// Total data words declared by the current packet header.
    pub count: u32,
    /// Subchannel index (`0..8`) of the current packet.
    pub subch: u8,
    /// `true` for non-increasing method packets (`0x4000_0000`).
    pub noninc: bool,
    /// First sticky error encountered, if any.
    pub error: Option<PbError>,
    /// `DMA_GET` offset where [`Self::error`] occurred.
    pub error_get: u32,
    /// Raw command word that caused [`Self::error`].
    pub error_word: u32,
    /// Optional word limit per [`Self::run`] call (`0` = unlimited).
    pub budget: u32,
    /// Cumulative command and data words processed.
    pub words: u64,
    /// Cumulative method packet headers decoded.
    pub headers: u64,
    /// Cumulative method data words dispatched.
    pub data: u64,
    /// Cumulative jump, call, and return branches followed.
    pub branches: u64,
    /// Reusable prefetch staging buffer (avoids zeroing 4 KB on every `run`).
    fetch_buf: Vec<u32>,
}

impl Pusher {
    /// Creates an empty pusher bound to DMA object `[dma_base, dma_base + dma_limit]`.
    #[must_use]
    pub fn new(dma_base: u32, dma_limit: u32) -> Self {
        Self { dma_base, dma_limit, ..Self::default() }
    }

    /// Resets all pusher state and rebinds it to `[dma_base, dma_limit]`.
    pub fn reset(&mut self, dma_base: u32, dma_limit: u32) {
        let fetch_buf = std::mem::take(&mut self.fetch_buf);
        *self = Self { dma_base, dma_limit, fetch_buf, ..Self::default() };
    }

    fn fail(&mut self, err: PbError, word: u32) -> PbError {
        if self.error.is_none() {
            self.error = Some(err);
            self.error_get = self.get;
            self.error_word = word;
        }
        err
    }

    #[inline]
    const fn room(&self) -> u32 {
        if self.get <= self.dma_limit { (self.dma_limit - self.get) / 4 + 1 } else { 0 }
    }

    fn dispatch_words<S>(&mut self, words: &[u32], sink: &mut S) -> (PbStep, bool)
    where
        S: PbSink,
    {
        let mut step = PbStep::Go;
        let mut invalidate = false;
        let run_bit = if self.noninc { PB_RUN_NONINC } else { PB_RUN_INC };
        let run_map = sink.run_map().map(|m| m as *const [u8; 2048]);
        let mut i = 0usize;
        let n_sz = words.len();
        while i < n_sz && step == PbStep::Go {
            let allow_run = match run_map {
                // SAFETY: `run_map` returns a static or immutable table on `sink` whose address
                // does not change during `dispatch_words`; if a sink returns a non-static table,
                // we still only read it when `sink` is not mutated concurrently.
                Some(ptr) => unsafe {
                    ((*ptr)[((self.method >> 2) & 0x7FF) as usize] & run_bit) != 0
                },
                None => true,
            };
            let mut k = 0usize;
            if allow_run {
                let (taken, run_step) = sink.run(self.subch, self.method, self.noninc, &words[i..]);
                k = taken.min(n_sz - i);
                if k > 0 {
                    step = run_step;
                }
            }
            if k == 0 {
                let m = self.method;
                step = sink.method(self.subch, m, words[i]);
                if step == PbStep::Hold {
                    return (PbStep::Stall, true);
                }
                if m == 0x0100 || m == 0x0308 || m == 0x0328 {
                    invalidate = true;
                }
                k = 1;
            }
            let k32 = k as u32;
            self.get = self.get.wrapping_add(4 * k32);
            self.left -= k32;
            self.data += u64::from(k32);
            self.words += u64::from(k32);
            if !self.noninc {
                self.method = self.method.wrapping_add(4 * k32);
            }
            i += k;
        }
        (step, invalidate)
    }

    /// Runs from `self.get` until `self.get == put`, `sink` stalls/holds, or a
    /// stream error occurs.
    ///
    /// `fetch(pa, out)` reads `out.len()` little-endian `u32` words from guest
    /// physical address `pa`, returning `false` if out of bounds.
    ///
    /// # Errors
    ///
    /// Returns [`PbError`] if the push-buffer stream is malformed, exceeds
    /// limits, fails to fetch, or loops past budget.
    pub fn run<F, S>(&mut self, put: u32, fetch: &mut F, sink: &mut S) -> Result<(), PbError>
    where
        F: FnMut(u32, &mut [u32]) -> bool,
        S: PbSink,
    {
        const PB_PREFETCH_WORDS: u32 = 256;
        if let Some(err) = self.error {
            return Err(err);
        }
        let mut buf = std::mem::take(&mut self.fetch_buf);
        if buf.len() < PB_FETCH_MAX {
            buf.resize(PB_FETCH_MAX, 0);
        }
        let res = self.run_with_buf(put, fetch, sink, &mut buf);
        self.fetch_buf = buf;
        res
    }

    fn run_with_buf<F, S>(
        &mut self,
        put: u32,
        fetch: &mut F,
        sink: &mut S,
        buf: &mut [u32],
    ) -> Result<(), PbError>
    where
        F: FnMut(u32, &mut [u32]) -> bool,
        S: PbSink,
    {
        const PB_PREFETCH_WORDS: u32 = 256;
        let mut buf_get = 0u32;
        let mut buf_len = 0usize;
        let mut branch_run = 0u32;
        let words0 = self.words;

        while self.get != put {
            if self.budget != 0 && self.words - words0 > u64::from(self.budget) {
                return Err(self.fail(PbError::Loop, 0));
            }
            if self.left != 0 {
                branch_run = 0;
                let mut n = self.left;
                if put > self.get {
                    n = n.min((put - self.get) / 4);
                }
                n = n.min(PB_FETCH_MAX as u32).min(self.room());
                if n == 0 {
                    return Err(self.fail(PbError::Limit, 0));
                }
                let n_sz = n as usize;
                let off_in_buf =
                    if buf_len > 0 && self.get >= buf_get && ((self.get - buf_get) & 3) == 0 {
                        let o = ((self.get - buf_get) >> 2) as usize;
                        (o < buf_len).then_some(o)
                    } else {
                        None
                    };
                let (slice_off, slice_len) = if let Some(off) = off_in_buf {
                    (off, (buf_len - off).min(n_sz))
                } else {
                    let mut fetch_n = self.room();
                    if put > self.get {
                        fetch_n = fetch_n.min((put - self.get) / 4);
                    }
                    let cap = if n > PB_PREFETCH_WORDS { n } else { PB_PREFETCH_WORDS };
                    fetch_n = fetch_n.min(cap).max(n);
                    let pa = self.dma_base.wrapping_add(self.get);
                    if !fetch(pa, &mut buf[..fetch_n as usize]) {
                        if fetch_n > n && fetch(pa, &mut buf[..n_sz]) {
                            fetch_n = n;
                        } else {
                            return Err(self.fail(PbError::Fetch, 0));
                        }
                    }
                    buf_get = self.get;
                    buf_len = fetch_n as usize;
                    (0, n_sz)
                };
                sink.at_get(self.get);
                sink.at_chunk(self.get, self.left, self.subch, self.noninc, self.method);
                let (step, invalidate) =
                    self.dispatch_words(&buf[slice_off..slice_off + slice_len], sink);
                if invalidate {
                    buf_len = 0;
                }
                if step == PbStep::Stall {
                    return match self.error {
                        Some(err) => Err(err),
                        None => Ok(()),
                    };
                }
                continue;
            }
            if self.room() == 0 {
                return Err(self.fail(PbError::Limit, 0));
            }
            let w = if buf_len > 0
                && self.get >= buf_get
                && ((self.get - buf_get) & 3) == 0
                && (((self.get - buf_get) >> 2) as usize) < buf_len
            {
                buf[((self.get - buf_get) >> 2) as usize]
            } else {
                let mut fetch_n = self.room();
                if put > self.get {
                    fetch_n = fetch_n.min((put - self.get) / 4);
                }
                fetch_n = fetch_n.clamp(1, PB_PREFETCH_WORDS);
                let pa = self.dma_base.wrapping_add(self.get);
                if !fetch(pa, &mut buf[..fetch_n as usize]) {
                    if fetch_n > 1 && fetch(pa, &mut buf[..1]) {
                        fetch_n = 1;
                    } else {
                        return Err(self.fail(PbError::Fetch, 0));
                    }
                }
                buf_get = self.get;
                buf_len = fetch_n as usize;
                buf[0]
            };

            let is_old_jump = (w & 0xE000_0003) == 0x2000_0000;
            let is_jump = (w & 3) == 1;
            let is_call = (w & 3) == 2;
            let is_ret = w == 0x0002_0000;

            if is_old_jump || is_jump || is_call || is_ret {
                buf_len = 0;
                branch_run += 1;
                if branch_run > PB_BRANCH_MAX {
                    return Err(self.fail(PbError::Loop, w));
                }
                self.branches += 1;
                self.words += 1;
                if is_old_jump {
                    self.get = w & 0x1FFF_FFFC;
                } else if is_jump {
                    self.get = w & !3u32;
                } else if is_call {
                    sink.branch(self);
                    if self.sub_active {
                        return Err(self.fail(PbError::Call, w));
                    }
                    self.sub_active = true;
                    self.sub_return = self.get.wrapping_add(4);
                    self.get = w & !3u32;
                } else {
                    sink.branch(self);
                    if !self.sub_active {
                        return Err(self.fail(PbError::Return, w));
                    }
                    self.sub_active = false;
                    self.get = self.sub_return;
                }
                continue;
            }

            let kind = w & 0xE003_0003;
            if kind != 0 && kind != 0x4000_0000 {
                return Err(self.fail(PbError::Invalid, w));
            }
            branch_run = 0;
            self.get = self.get.wrapping_add(4);
            self.words += 1;
            self.headers += 1;
            self.method = w & 0x1FFC;
            self.subch = ((w >> 13) & 7) as u8;
            self.left = (w >> 18) & 0x7FF;
            self.count = self.left;
            self.noninc = kind != 0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RecordingSink {
        log: Vec<(u8, u32, u32)>,
        hold_on: Option<u32>,
        stall_on: Option<u32>,
        use_run: bool,
        run_calls: usize,
    }

    impl RecordingSink {
        fn new() -> Self {
            Self { log: Vec::new(), hold_on: None, stall_on: None, use_run: false, run_calls: 0 }
        }
    }

    impl PbSink for RecordingSink {
        fn method(&mut self, subch: u8, method: u32, value: u32) -> PbStep {
            if self.hold_on == Some(method) {
                self.hold_on = None;
                return PbStep::Hold;
            }
            self.log.push((subch, method, value));
            if self.stall_on == Some(method) {
                self.stall_on = None;
                return PbStep::Stall;
            }
            PbStep::Go
        }

        fn run(&mut self, subch: u8, method: u32, noninc: bool, words: &[u32]) -> (usize, PbStep) {
            if !self.use_run || self.hold_on.is_some() || self.stall_on.is_some() {
                return (0, PbStep::Go);
            }
            self.run_calls += 1;
            for (i, &w) in words.iter().enumerate() {
                let m = if noninc { method } else { method + 4 * (i as u32) };
                self.log.push((subch, m, w));
            }
            (words.len(), PbStep::Go)
        }
    }

    fn hdr_inc(subch: u32, method: u32, count: u32) -> u32 {
        (count << 18) | (subch << 13) | method
    }

    fn hdr_noninc(subch: u32, method: u32, count: u32) -> u32 {
        0x4000_0000 | (count << 18) | (subch << 13) | method
    }

    fn mem_fetch(mem: &[u32]) -> impl FnMut(u32, &mut [u32]) -> bool + '_ {
        move |pa: u32, dst: &mut [u32]| {
            if (pa & 3) != 0 {
                return false;
            }
            let start = (pa / 4) as usize;
            if start + dst.len() > mem.len() {
                return false;
            }
            dst.copy_from_slice(&mem[start..start + dst.len()]);
            true
        }
    }

    #[test]
    fn pusher_decodes_inc_noninc_jump_call_and_return() {
        let mut pb = vec![0u32; 64];
        // 0x00: INC 2 words to subch 0 method 0x0300
        pb[0] = hdr_inc(0, 0x0300, 2);
        pb[1] = 0xAA;
        pb[2] = 0xBB;
        // 0x0C: CALL subroutine at 0x40 (word 16)
        pb[3] = 0x40 | 2;
        // 0x10: new JUMP to 0x20 (word 8)
        pb[4] = 0x20 | 1;
        // 0x20 (word 8): NONINC 2 words to subch 1 method 0x1800
        pb[8] = hdr_noninc(1, 0x1800, 2);
        pb[9] = 11;
        pb[10] = 22;
        // 0x2C (word 11): old JUMP to 0x38 (word 14)
        pb[11] = 0x2000_0000 | 0x38;
        // 0x38 (word 14): PUT target

        // Subroutine at 0x40 (word 16): INC 1 word to subch 2 method 0x0400, then RETURN.
        pb[16] = hdr_inc(2, 0x0400, 1);
        pb[17] = 0xCC;
        pb[18] = 0x0002_0000;

        let mut pusher = Pusher::new(0, (pb.len() * 4 - 1) as u32);
        let mut sink = RecordingSink::new();
        let mut fetch = mem_fetch(&pb);
        pusher.run(0x38, &mut fetch, &mut sink).expect("run ok");

        assert_eq!(pusher.get, 0x38);
        assert!(!pusher.sub_active);
        assert_eq!(pusher.headers, 3);
        assert_eq!(pusher.data, 5);
        assert_eq!(pusher.branches, 4);
        assert_eq!(
            sink.log,
            vec![
                (0, 0x0300, 0xAA),
                (0, 0x0304, 0xBB),
                (2, 0x0400, 0xCC),
                (1, 0x1800, 11),
                (1, 0x1800, 22),
            ]
        );
    }

    #[test]
    fn pusher_reports_nested_call_stray_return_and_handles_hold_and_stall() {
        // Nested CALL -> PbError::Call
        let mut pb = vec![0u32; 16];
        pb[0] = 0x10 | 2; // call 0x10
        pb[4] = 0x20 | 2; // nested call -> error
        let mut p = Pusher::new(0, 63);
        let mut sink = RecordingSink::new();
        let mut fetch = mem_fetch(&pb);
        assert_eq!(p.run(0x30, &mut fetch, &mut sink), Err(PbError::Call));

        // Stray RETURN -> PbError::Return
        let pb2 = [0x0002_0000u32, 0];
        let mut p2 = Pusher::new(0, 7);
        let mut fetch2 = mem_fetch(&pb2);
        assert_eq!(p2.run(4, &mut fetch2, &mut sink), Err(PbError::Return));

        // Hold leaves GET unchanged; Stall advances GET and pauses.
        let pb3 = [hdr_inc(0, 0x0100, 3), 1, 2, 3];
        let mut p3 = Pusher::new(0, 15);
        sink.log.clear();
        sink.hold_on = Some(0x0104);
        sink.stall_on = Some(0x0104);
        let mut fetch3 = mem_fetch(&pb3);
        p3.run(16, &mut fetch3, &mut sink).expect("hold stops cleanly");
        assert_eq!(p3.get, 8);
        assert_eq!(p3.left, 2);
        assert_eq!(sink.log, vec![(0, 0x0100, 1)]);

        // Next run consumes 0x0104 and stalls after it.
        p3.run(16, &mut fetch3, &mut sink).expect("stall stops cleanly");
        assert_eq!(p3.get, 12);
        assert_eq!(p3.left, 1);
        assert_eq!(sink.log, vec![(0, 0x0100, 1), (0, 0x0104, 2)]);

        // Final run finishes packet using batched run().
        sink.use_run = true;
        p3.run(16, &mut fetch3, &mut sink).expect("finish");
        assert_eq!(p3.get, 16);
        assert_eq!(p3.left, 0);
        assert_eq!(sink.run_calls, 1);
        assert_eq!(sink.log, vec![(0, 0x0100, 1), (0, 0x0104, 2), (0, 0x0108, 3)]);
    }
}
