//! 31-tap Head-Related Transfer Function (HRTF) binaural filter for 3D voices.
//!
//! Performs per-ear 31-tap HRIR convolution with fractional interaural time
//! difference (ITD) linear interpolation and per-frame parameter ramping across
//! 32 samples, using a mirrored delay line and reversed, zero-padded tap arrays
//! so each convolution window is contiguous, as the reference does.

use xb_types::state::{StateIo, Stateful};

use crate::regs::NUM_SAMPLES_PER_FRAME;

/// Number of samples processed per HRTF frame.
pub const HRTF_SAMPLES_PER_FRAME: usize = NUM_SAMPLES_PER_FRAME;

/// Number of active HRIR convolution taps per ear.
pub const HRTF_NUM_TAPS: usize = 31;

/// Padded tap array length (31 taps plus 1 trailing zero tap for 32-wide alignment).
pub const HRTF_TAPS_PADDED: usize = 32;

/// Maximum interaural time difference delay in samples.
pub const HRTF_MAX_DELAY_SAMPLES: usize = 42;

/// Single-copy delay line length (`HRTF_NUM_TAPS + HRTF_MAX_DELAY_SAMPLES`).
pub const HRTF_BUFLEN: usize = HRTF_NUM_TAPS + HRTF_MAX_DELAY_SAMPLES;

/// Total number of entries in the voice processor's HRTF table.
pub const HRTF_ENTRY_COUNT: usize = crate::regs::HRTF_ENTRY_COUNT;

/// Mirrored delay buffer length (two copies of [`HRTF_BUFLEN`] plus 2 guard slots).
const HRTF_MIRROR_BUF_LEN: usize = 2 * HRTF_BUFLEN + 2;

/// A single entry in the voice processor's HRTF lookup table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HrtfEntry {
    /// 31-tap HRIR filter coefficients for `[left, right]` ears.
    pub hrir: [[f32; HRTF_NUM_TAPS]; 2],
    /// Precomputed autocorrelation weights of `hrir` (`acf[0] = sum h[k]^2`,
    /// `acf[m] = 2 * sum h[k] * h[k + m]` for `1 <= m < HRTF_NUM_TAPS`, zero-padded
    /// to 32) for O(N) HRTF-off power-gain evaluation.
    pub(crate) hrir_acf: [[f32; HRTF_TAPS_PADDED]; 2],
    /// Interaural time difference in samples (positive delays left, negative delays right).
    pub itd: f32,
}

impl HrtfEntry {
    /// Creates a zero-initialized HRTF table entry.
    #[must_use]
    pub const fn new() -> Self {
        Self { hrir: [[0.0; HRTF_NUM_TAPS]; 2], hrir_acf: [[0.0; HRTF_TAPS_PADDED]; 2], itd: 0.0 }
    }

    /// Recomputes [`Self::hrir_acf`] for a single ear channel (`0` or `1`).
    pub(crate) fn recompute_acf_channel(&mut self, ch: usize) {
        let h = &self.hrir[ch];
        let out = &mut self.hrir_acf[ch];
        let mut s0 = 0.0_f32;
        for &v in h {
            s0 += v * v;
        }
        out[0] = s0;
        for m in 1..HRTF_NUM_TAPS {
            let mut s = 0.0_f32;
            for k in 0..(HRTF_NUM_TAPS - m) {
                s += h[k] * h[k + m];
            }
            out[m] = 2.0 * s;
        }
        out[HRTF_NUM_TAPS] = 0.0;
    }

    /// Recomputes [`Self::hrir_acf`] for both ear channels.
    pub(crate) fn recompute_acf(&mut self) {
        self.recompute_acf_channel(0);
        self.recompute_acf_channel(1);
    }

    /// Saves or loads the HRTF entry through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.hrir);
        io.io(&mut self.itd);
        if io.loading() {
            self.recompute_acf();
        }
    }
}

impl Default for HrtfEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl Stateful for HrtfEntry {
    fn state(&mut self, io: &mut StateIo) {
        Self::state(self, io);
    }
}

/// Per-ear delay line and reversed HRIR coefficient state for [`HrtfFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HrtfChannel {
    /// Mirrored delay line holding the last [`HRTF_BUFLEN`] samples at `i` and
    /// `i + HRTF_BUFLEN`, with two guard elements for the padded zero tap.
    pub buf: [f32; HRTF_MIRROR_BUF_LEN],
    /// Active HRIR coefficients stored reversed (`tap k` at `HRTF_NUM_TAPS - 1 - k`)
    /// with a trailing zero at index `HRTF_NUM_TAPS`.
    pub hrir_coeff_cur: [f32; HRTF_TAPS_PADDED],
    /// Target HRIR coefficients for the current frame, in the same reversed layout.
    pub hrir_coeff_tar: [f32; HRTF_TAPS_PADDED],
}

impl HrtfChannel {
    /// Creates a zero-initialized HRTF channel state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buf: [0.0; HRTF_MIRROR_BUF_LEN],
            hrir_coeff_cur: [0.0; HRTF_TAPS_PADDED],
            hrir_coeff_tar: [0.0; HRTF_TAPS_PADDED],
        }
    }

    /// Saves or loads the channel state through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.buf);
        io.io(&mut self.hrir_coeff_cur);
        io.io(&mut self.hrir_coeff_tar);
    }
}

impl Default for HrtfChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl Stateful for HrtfChannel {
    fn state(&mut self, io: &mut StateIo) {
        Self::state(self, io);
    }
}

/// Stateful stereo HRTF convolution filter for a single 3D voice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HrtfFilter {
    /// Current write position in the mirrored delay line (`0..HRTF_BUFLEN`).
    pub buf_pos: usize,
    /// Per-ear delay lines and HRIR coefficients (`[left, right]`).
    pub ch: [HrtfChannel; 2],
    /// Current interaural time difference (samples).
    pub itd_cur: f32,
    /// Target interaural time difference (samples).
    pub itd_tar: f32,
    /// Whether parameters have been established from a previous frame. When false,
    /// the next frame starts immediately at the target parameters without ramping.
    pub params_set: bool,
}

impl HrtfFilter {
    /// Creates a zero-initialized HRTF filter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buf_pos: 0,
            ch: [HrtfChannel::new(), HrtfChannel::new()],
            itd_cur: 0.0,
            itd_tar: 0.0,
            params_set: false,
        }
    }

    /// Resets the entire filter (delay lines, coefficients, ITD, and ramp flag) to zero.
    #[inline]
    pub fn init(&mut self) {
        *self = Self::new();
    }

    /// Clears only the delay-line history and write position, preserving coefficients.
    #[inline]
    pub fn clear_history(&mut self) {
        self.buf_pos = 0;
        self.ch[0].buf.fill(0.0);
        self.ch[1].buf.fill(0.0);
    }

    /// Sets the target HRIR coefficients and ITD for the next frame.
    ///
    /// Taps are applied as written without normalization, reversed into the padded
    /// internal buffer, and `itd` is clamped to `[-HRTF_MAX_DELAY_SAMPLES, HRTF_MAX_DELAY_SAMPLES]`,
    /// matching hardware behavior as the reference does.
    #[inline]
    pub fn set_target_params(&mut self, hrir_coeff: &[[f32; HRTF_NUM_TAPS]; 2], itd: f32) {
        let max_delay = HRTF_MAX_DELAY_SAMPLES as f32;
        self.itd_tar = itd.min(max_delay).max(-max_delay);

        for (channel, coeff) in self.ch.iter_mut().zip(hrir_coeff.iter()) {
            for (dst, &src) in
                channel.hrir_coeff_tar[..HRTF_NUM_TAPS].iter_mut().rev().zip(coeff.iter())
            {
                *dst = src;
            }
            channel.hrir_coeff_tar[HRTF_NUM_TAPS] = 0.0;
        }
    }

    /// Sets target parameters directly from an [`HrtfEntry`].
    #[inline]
    pub fn set_target_entry(&mut self, entry: &HrtfEntry) {
        self.set_target_params(&entry.hrir, entry.itd);
    }

    /// Commits target HRIR coefficients and ITD into the current active parameters.
    #[inline]
    pub fn settle_parameters(&mut self) {
        for channel in &mut self.ch {
            channel.hrir_coeff_cur = channel.hrir_coeff_tar;
        }
        self.itd_cur = self.itd_tar;
    }

    /// Returns `true` when current ITD and HRIR coefficients match their targets,
    /// allowing per-sample coefficient interpolation to be skipped.
    #[inline]
    #[must_use]
    pub fn is_settled(&self) -> bool {
        if self.itd_cur != self.itd_tar {
            return false;
        }
        for channel in &self.ch {
            for (&cur, &tar) in channel.hrir_coeff_cur.iter().zip(channel.hrir_coeff_tar.iter()) {
                if cur.to_bits() != tar.to_bits() {
                    return false;
                }
            }
        }
        true
    }

    /// Processes one 32-sample stereo frame through the HRTF filter.
    ///
    /// On a voice's first frame (`!self.params_set`), parameters snap immediately to
    /// their target values. On subsequent frames where parameters changed, HRIR taps
    /// and ITD ramp linearly across the 32 samples and settle at the end of the frame,
    /// as the reference does.
    pub fn process(
        &mut self,
        input: &[[f32; 2]; HRTF_SAMPLES_PER_FRAME],
        output: &mut [[f32; 2]; HRTF_SAMPLES_PER_FRAME],
    ) {
        if !self.params_set {
            self.settle_parameters();
            self.params_set = true;
        }
        let settled = self.is_settled();

        for (n, (inp, out)) in input.iter().zip(output.iter_mut()).enumerate() {
            let iw = (n as f32) / (HRTF_SAMPLES_PER_FRAME as f32);
            let itd = if settled {
                self.itd_cur
            } else {
                self.itd_cur + (self.itd_tar - self.itd_cur) * iw
            };
            let pos = self.buf_pos % HRTF_BUFLEN;

            for (ch, channel) in self.ch.iter_mut().enumerate() {
                // Push new sample into both copies of the mirrored delay line.
                let sample = inp[ch];
                channel.buf[pos] = sample;
                channel.buf[pos + HRTF_BUFLEN] = sample;

                // Interaural time difference (channel delay): positive delays left,
                // negative delays right.
                let sign = if ch == 0 { 1.0_f32 } else { -1.0_f32 };
                let d = (itd * sign).clamp(0.0, HRTF_MAX_DELAY_SAMPLES as f32);
                let di = d as usize;
                let dfrac = d - (di as f32);

                // HRIR convolution: tap k reads the sample (di + k) back,
                // buf[pos + HRTF_BUFLEN - di - k], traversed reversed from tap 30 up.
                let w_base = pos + HRTF_BUFLEN - di - (HRTF_NUM_TAPS - 1);
                let tar = (!settled).then_some(&channel.hrir_coeff_tar);
                out[ch] = hrtf_dot(&channel.hrir_coeff_cur, tar, iw, &channel.buf, w_base, dfrac);
            }

            self.buf_pos = (pos + 1) % HRTF_BUFLEN;
        }

        self.settle_parameters();
    }

    /// Saves or loads the filter state through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.buf_pos);
        io.io(&mut self.ch);
        io.io(&mut self.itd_cur);
        io.io(&mut self.itd_tar);
        io.io(&mut self.params_set);
        if io.loading() {
            self.buf_pos %= HRTF_BUFLEN;
        }
    }
}

impl Default for HrtfFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl Stateful for HrtfFilter {
    fn state(&mut self, io: &mut StateIo) {
        Self::state(self, io);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// AVX2/FMA 32-element HRIR dot product over padded coefficient and delay slices.
///
/// # Safety
///
/// Caller must ensure AVX2 and FMA CPU features are available, and that
/// `w_base >= 1` and `w_base + HRTF_TAPS_PADDED <= buf.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hrtf_dot_avx2(
    c: &[f32; HRTF_TAPS_PADDED],
    tar: Option<&[f32; HRTF_TAPS_PADDED]>,
    iw: f32,
    buf: &[f32; HRTF_MIRROR_BUF_LEN],
    w_base: usize,
    dfrac: f32,
) -> f32 {
    use std::arch::x86_64::*;

    let interp = dfrac > 0.0;
    let w0v = _mm256_set1_ps(1.0 - dfrac);
    let dfv = _mm256_set1_ps(dfrac);
    let iwv = _mm256_set1_ps(iw);
    let mut acc = _mm256_setzero_ps();

    let cp = c.as_ptr();
    // SAFETY: caller verified `w_base >= 1` and `w_base + 32 <= buf.len()`.
    let wp = unsafe { buf.as_ptr().add(w_base) };
    // SAFETY: `w_base >= 1` ensures `w_base - 1 + 32 <= buf.len()`.
    let wpp = unsafe { buf.as_ptr().add(w_base - 1) };

    match (tar, interp) {
        (None, false) => {
            for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                // SAFETY: `i + 8 <= 32 == HRTF_TAPS_PADDED`.
                unsafe {
                    let cv = _mm256_loadu_ps(cp.add(i));
                    let wv = _mm256_loadu_ps(wp.add(i));
                    acc = _mm256_fmadd_ps(cv, wv, acc);
                }
            }
        }
        (None, true) => {
            for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                // SAFETY: `i + 8 <= 32 == HRTF_TAPS_PADDED`.
                unsafe {
                    let cv = _mm256_loadu_ps(cp.add(i));
                    let wv = _mm256_loadu_ps(wp.add(i));
                    let pv = _mm256_loadu_ps(wpp.add(i));
                    let s = _mm256_fmadd_ps(pv, dfv, _mm256_mul_ps(wv, w0v));
                    acc = _mm256_fmadd_ps(cv, s, acc);
                }
            }
        }
        (Some(tar), false) => {
            let tp = tar.as_ptr();
            for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                // SAFETY: `i + 8 <= 32 == HRTF_TAPS_PADDED`.
                unsafe {
                    let cv = _mm256_loadu_ps(cp.add(i));
                    let tv = _mm256_loadu_ps(tp.add(i));
                    let coeff = _mm256_fmadd_ps(_mm256_sub_ps(tv, cv), iwv, cv);
                    let wv = _mm256_loadu_ps(wp.add(i));
                    acc = _mm256_fmadd_ps(coeff, wv, acc);
                }
            }
        }
        (Some(tar), true) => {
            let tp = tar.as_ptr();
            for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                // SAFETY: `i + 8 <= 32 == HRTF_TAPS_PADDED`.
                unsafe {
                    let cv = _mm256_loadu_ps(cp.add(i));
                    let tv = _mm256_loadu_ps(tp.add(i));
                    let coeff = _mm256_fmadd_ps(_mm256_sub_ps(tv, cv), iwv, cv);
                    let wv = _mm256_loadu_ps(wp.add(i));
                    let pv = _mm256_loadu_ps(wpp.add(i));
                    let s = _mm256_fmadd_ps(pv, dfv, _mm256_mul_ps(wv, w0v));
                    acc = _mm256_fmadd_ps(coeff, s, acc);
                }
            }
        }
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

/// AArch64 NEON 32-element HRIR dot product over padded coefficient and delay slices.
///
/// # Safety
///
/// Caller must ensure `w_base >= 1` and `w_base + HRTF_TAPS_PADDED <= buf.len()`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn hrtf_dot_neon(
    c: &[f32; HRTF_TAPS_PADDED],
    tar: Option<&[f32; HRTF_TAPS_PADDED]>,
    iw: f32,
    buf: &[f32; HRTF_MIRROR_BUF_LEN],
    w_base: usize,
    dfrac: f32,
) -> f32 {
    use core::arch::aarch64::*;

    let interp = dfrac > 0.0;
    // SAFETY: NEON is mandatory on AArch64; caller verified `w_base >= 1` and
    // `w_base + 32 <= buf.len()`.
    unsafe {
        let w0v = vdupq_n_f32(1.0 - dfrac);
        let dfv = vdupq_n_f32(dfrac);
        let iwv = vdupq_n_f32(iw);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);

        let cp = c.as_ptr();
        let wp = buf.as_ptr().add(w_base);
        let wpp = buf.as_ptr().add(w_base - 1);

        match (tar, interp) {
            (None, false) => {
                for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(cp.add(i)), vld1q_f32(wp.add(i)));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(cp.add(i + 4)), vld1q_f32(wp.add(i + 4)));
                }
            }
            (None, true) => {
                for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                    let s0 =
                        vfmaq_f32(vmulq_f32(vld1q_f32(wp.add(i)), w0v), vld1q_f32(wpp.add(i)), dfv);
                    let s1 = vfmaq_f32(
                        vmulq_f32(vld1q_f32(wp.add(i + 4)), w0v),
                        vld1q_f32(wpp.add(i + 4)),
                        dfv,
                    );
                    acc0 = vfmaq_f32(acc0, vld1q_f32(cp.add(i)), s0);
                    acc1 = vfmaq_f32(acc1, vld1q_f32(cp.add(i + 4)), s1);
                }
            }
            (Some(tar), false) => {
                let tp = tar.as_ptr();
                for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                    let c0 = vld1q_f32(cp.add(i));
                    let c1 = vld1q_f32(cp.add(i + 4));
                    let coeff0 = vfmaq_f32(c0, vsubq_f32(vld1q_f32(tp.add(i)), c0), iwv);
                    let coeff1 = vfmaq_f32(c1, vsubq_f32(vld1q_f32(tp.add(i + 4)), c1), iwv);
                    acc0 = vfmaq_f32(acc0, coeff0, vld1q_f32(wp.add(i)));
                    acc1 = vfmaq_f32(acc1, coeff1, vld1q_f32(wp.add(i + 4)));
                }
            }
            (Some(tar), true) => {
                let tp = tar.as_ptr();
                for i in (0..HRTF_TAPS_PADDED).step_by(8) {
                    let c0 = vld1q_f32(cp.add(i));
                    let c1 = vld1q_f32(cp.add(i + 4));
                    let coeff0 = vfmaq_f32(c0, vsubq_f32(vld1q_f32(tp.add(i)), c0), iwv);
                    let coeff1 = vfmaq_f32(c1, vsubq_f32(vld1q_f32(tp.add(i + 4)), c1), iwv);
                    let s0 =
                        vfmaq_f32(vmulq_f32(vld1q_f32(wp.add(i)), w0v), vld1q_f32(wpp.add(i)), dfv);
                    let s1 = vfmaq_f32(
                        vmulq_f32(vld1q_f32(wp.add(i + 4)), w0v),
                        vld1q_f32(wpp.add(i + 4)),
                        dfv,
                    );
                    acc0 = vfmaq_f32(acc0, coeff0, s0);
                    acc1 = vfmaq_f32(acc1, coeff1, s1);
                }
            }
        }

        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

/// Evaluates the 32-element dot product of padded HRIR coefficients against a
/// contiguous delay window, optionally interpolating taps across the frame (`tar`)
/// and delay samples fractionally (`dfrac`).
#[inline]
fn hrtf_dot(
    c: &[f32; HRTF_TAPS_PADDED],
    tar: Option<&[f32; HRTF_TAPS_PADDED]>,
    iw: f32,
    buf: &[f32; HRTF_MIRROR_BUF_LEN],
    w_base: usize,
    dfrac: f32,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && w_base >= 1 && w_base + HRTF_TAPS_PADDED <= buf.len() {
        // SAFETY: `has_avx2_fma()` verified AVX2/FMA and bounds were checked above.
        return unsafe { hrtf_dot_avx2(c, tar, iw, buf, w_base, dfrac) };
    }

    #[cfg(target_arch = "aarch64")]
    if w_base >= 1 && w_base + HRTF_TAPS_PADDED <= buf.len() {
        // SAFETY: NEON is mandatory on AArch64 and bounds were checked above.
        return unsafe { hrtf_dot_neon(c, tar, iw, buf, w_base, dfrac) };
    }

    let interp = dfrac > 0.0;
    let w0 = 1.0 - dfrac;
    let w = &buf[w_base..w_base + HRTF_TAPS_PADDED];
    let w_prev = &buf[w_base - 1..w_base - 1 + HRTF_TAPS_PADDED];
    let mut acc = 0.0_f32;

    match (tar, interp) {
        (None, false) => {
            for (&cm, &wm) in c.iter().zip(w.iter()) {
                acc += cm * wm;
            }
        }
        (None, true) => {
            for ((&cm, &wm), &wp) in c.iter().zip(w.iter()).zip(w_prev.iter()) {
                let s = wm * w0 + wp * dfrac;
                acc += cm * s;
            }
        }
        (Some(tar), false) => {
            for ((&cm, &tm), &wm) in c.iter().zip(tar.iter()).zip(w.iter()) {
                let coeff = cm + (tm - cm) * iw;
                acc += coeff * wm;
            }
        }
        (Some(tar), true) => {
            for (((&cm, &tm), &wm), &wp) in
                c.iter().zip(tar.iter()).zip(w.iter()).zip(w_prev.iter())
            {
                let coeff = cm + (tm - cm) * iw;
                let s = wm * w0 + wp * dfrac;
                acc += coeff * s;
            }
        }
    }

    acc
}

/// Computes the 32-element dot product of `a` and `b` using AVX2/FMA or NEON when available.
#[inline]
pub(crate) fn dot_f32_32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() >= 32 && b.len() >= 32);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && a.len() >= 32 && b.len() >= 32 {
        // SAFETY: `has_avx2_fma()` verified AVX2/FMA and both slices have at least 32 floats.
        return unsafe { dot_f32_32_avx2(a.as_ptr(), b.as_ptr()) };
    }
    #[cfg(target_arch = "aarch64")]
    if a.len() >= 32 && b.len() >= 32 {
        // SAFETY: NEON is mandatory on AArch64 and both slices have at least 32 floats.
        return unsafe { dot_f32_32_neon(a.as_ptr(), b.as_ptr()) };
    }
    let mut acc = 0.0_f32;
    for i in 0..32 {
        acc += a[i] * b[i];
    }
    acc
}

/// # Safety
/// Caller must guarantee both pointers are valid for reading 32 `f32` values.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_32_neon(ap: *const f32, bp: *const f32) -> f32 {
    use core::arch::aarch64::*;
    // SAFETY: NEON is mandatory on AArch64; caller guarantees 32 readable `f32`s at `ap` and `bp`.
    unsafe {
        let mut acc0 = vmulq_f32(vld1q_f32(ap), vld1q_f32(bp));
        let mut acc1 = vmulq_f32(vld1q_f32(ap.add(4)), vld1q_f32(bp.add(4)));
        for i in (8..32).step_by(8) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

/// # Safety
/// Caller must guarantee AVX2 and FMA are supported and both pointers are valid
/// for reading 32 `f32` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_32_avx2(ap: *const f32, bp: *const f32) -> f32 {
    use core::arch::x86_64::*;
    // SAFETY: Caller guarantees 32 readable `f32`s at `ap` and `bp` and AVX2+FMA.
    unsafe {
        let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(ap), _mm256_loadu_ps(bp));
        let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(ap.add(8)), _mm256_loadu_ps(bp.add(8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(16)), _mm256_loadu_ps(bp.add(16)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(24)), _mm256_loadu_ps(bp.add(24)), acc1);
        let sum = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(sum);
        let hi = _mm256_extractf128_ps(sum, 1);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let s64 = _mm_add_ps(s128, shuf);
        let hi64 = _mm_movehl_ps(shuf, s64);
        _mm_cvtss_f32(_mm_add_ss(s64, hi64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_unit_tap_applies_fractional_itd_delay_to_left_channel() {
        let mut filter = HrtfFilter::new();
        let mut hrir = [[0.0_f32; HRTF_NUM_TAPS]; 2];
        hrir[0][0] = 1.0;
        hrir[1][0] = 1.0;
        // Positive ITD delays left channel by 2.5 samples, right channel by 0.
        filter.set_target_params(&hrir, 2.5);

        let mut input = [[0.0_f32; 2]; HRTF_SAMPLES_PER_FRAME];
        input[0] = [1.0, 1.0];
        let mut output = [[0.0_f32; 2]; HRTF_SAMPLES_PER_FRAME];
        filter.process(&input, &mut output);

        // Right channel sees impulse immediately at sample 0.
        assert_eq!(output[0][1], 1.0);
        assert_eq!(output[1][1], 0.0);

        // Left channel sees impulse split equally between samples 2 and 3.
        assert_eq!(output[0][0], 0.0);
        assert_eq!(output[1][0], 0.0);
        assert!((output[2][0] - 0.5).abs() < 1e-6);
        assert!((output[3][0] - 0.5).abs() < 1e-6);
        assert_eq!(output[4][0], 0.0);
    }

    #[test]
    fn coefficient_change_ramps_linearly_over_32_samples() {
        let mut filter = HrtfFilter::new();
        let mut hrir = [[0.0_f32; HRTF_NUM_TAPS]; 2];
        hrir[0][0] = 1.0;
        hrir[1][0] = 1.0;
        filter.set_target_params(&hrir, 0.0);

        // Prime first frame with DC = 1.0 (snaps directly to 1.0).
        let dc = [[1.0_f32, 1.0_f32]; HRTF_SAMPLES_PER_FRAME];
        let mut out = [[0.0_f32; 2]; HRTF_SAMPLES_PER_FRAME];
        filter.process(&dc, &mut out);
        assert_eq!(out[0][0], 1.0);
        assert_eq!(out[31][0], 1.0);

        // Change tap 0 to 0.0; next frame ramps across 32 steps.
        hrir[0][0] = 0.0;
        filter.set_target_params(&hrir, 0.0);
        assert!(!filter.is_settled());
        filter.process(&dc, &mut out);
        assert!(filter.is_settled());

        assert!((out[0][0] - 1.0).abs() < 1e-6);
        assert!((out[16][0] - 0.5).abs() < 1e-6);
        assert!((out[31][0] - (1.0 / 32.0)).abs() < 1e-6);
    }

    #[test]
    fn maximum_itd_delay_stays_within_bounds_over_many_frames() {
        let mut filter = HrtfFilter::new();
        let mut entry = HrtfEntry::new();
        entry.hrir[0][HRTF_NUM_TAPS - 1] = 0.5;
        entry.hrir[1][HRTF_NUM_TAPS - 1] = 0.5;
        entry.itd = 100.0; // Clamped to +HRTF_MAX_DELAY_SAMPLES (42).
        filter.set_target_entry(&entry);
        assert_eq!(filter.itd_tar, HRTF_MAX_DELAY_SAMPLES as f32);

        let input = [[0.25_f32, -0.25_f32]; HRTF_SAMPLES_PER_FRAME];
        let mut output = [[0.0_f32; 2]; HRTF_SAMPLES_PER_FRAME];
        for _ in 0..8 {
            filter.process(&input, &mut output);
        }
        assert!((output[31][0] - 0.125).abs() < 1e-6);
        assert!((output[31][1] + 0.125).abs() < 1e-6);
    }

    #[test]
    fn hrtf_savestate_round_trips_exact_state() {
        let mut filter = HrtfFilter::new();
        let mut entry = HrtfEntry::new();
        entry.hrir[0][0] = 0.75;
        entry.hrir[1][5] = -0.25;
        entry.itd = -3.25;
        filter.set_target_entry(&entry);

        let input = [[0.5_f32, -0.5_f32]; HRTF_SAMPLES_PER_FRAME];
        let mut output = [[0.0_f32; 2]; HRTF_SAMPLES_PER_FRAME];
        filter.process(&input, &mut output);

        let mut save = StateIo::save();
        filter.state(&mut save);
        let bytes = save.into_bytes();

        let mut restored = HrtfFilter::new();
        let mut load = StateIo::load(bytes);
        restored.state(&mut load);
        assert!(load.failed().is_none());
        assert_eq!(restored, filter);
    }

    #[test]
    fn hrir_acf_dot_matches_toeplitz_quadratic_form() {
        let mut entry = HrtfEntry::new();
        for (ch, taps) in entry.hrir.iter_mut().enumerate() {
            for (k, tap) in taps.iter_mut().enumerate() {
                *tap = (((k * 7 + ch * 13) as f32) * 0.19).sin() * 0.5;
            }
        }
        entry.recompute_acf();
        let mut acf = [0.0_f32; 32];
        for (m, slot) in acf.iter_mut().enumerate().take(HRTF_NUM_TAPS) {
            *slot = (-(m as f32) * 0.15).exp() * ((m as f32) * 0.4).cos();
        }
        for ch in 0..2 {
            let mut ref_p = 0.0_f32;
            for k in 0..HRTF_NUM_TAPS {
                let mut hr = 0.0_f32;
                for j in 0..HRTF_NUM_TAPS {
                    hr += entry.hrir[ch][j] * acf[k.abs_diff(j)];
                }
                ref_p += entry.hrir[ch][k] * hr;
            }
            let fast_p = dot_f32_32(&entry.hrir_acf[ch], &acf);
            assert!((fast_p - ref_p).abs() < 1e-5, "ch {ch}: fast={fast_p} ref={ref_p}");
        }
    }
}
