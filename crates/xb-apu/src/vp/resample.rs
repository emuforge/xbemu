//! Voice processor 8-point Lagrange resampler, pitch-step generator,
//! float-to-16-bit PCM output conversion, and mixbin accumulation helpers.
//!
//! Hardware resamples voices with an 8-point Lagrange interpolator whose
//! 256-phase polyphase table weights are rounded to `1 / 65536`, linearly
//! interpolating between adjacent rows for sub-256th positions, as the
//! reference does.

use crate::regs::NUM_SAMPLES_PER_FRAME;

/// Number of input samples in each Lagrange interpolation window.
pub const LAGRANGE_TAPS: usize = 8;

/// Number of quantized fractional phases in the polyphase table (`0..=256`).
pub const LAGRANGE_PHASES: usize = 256;

/// Compile-time round-half-away-from-zero for finite `f64` values within `i64` range.
const fn round_half_away(x: f64) -> f64 {
    if x.is_sign_negative() {
        let r = ((x - 0.5) as i64) as f64;
        if r == 0.0 { -0.0 } else { r }
    } else {
        ((x + 0.5) as i64) as f64
    }
}

/// Computes the 257x8 Lagrange polyphase kernel table with weights quantized to `1 / 65536`.
const fn build_lagrange_rows() -> [[f32; LAGRANGE_TAPS]; LAGRANGE_PHASES + 1] {
    let mut rows = [[0.0_f32; LAGRANGE_TAPS]; LAGRANGE_PHASES + 1];
    let mut r = 0_usize;
    while r <= LAGRANGE_PHASES {
        let frac = (r as f64) / (LAGRANGE_PHASES as f64);
        let mut k = -3_i32;
        while k <= 4 {
            let mut w = 1.0_f64;
            let mut j = -3_i32;
            while j <= 4 {
                if j != k {
                    w *= (frac - (j as f64)) / ((k - j) as f64);
                }
                j += 1;
            }
            rows[r][(k + 3) as usize] = (round_half_away(w * 65_536.0) / 65_536.0) as f32;
            k += 1;
        }
        r += 1;
    }
    rows
}

/// 8-point Lagrange interpolation weight table for phases `r / 256` (`r = 0..=256`).
///
/// Row `r` holds the weights for input samples `-3..=4` around the sample cursor at
/// `r / 256` of a sample past sample 0, each weight quantized to `1 / 65536` as the
/// reference does.
pub const LAGRANGE_ROWS: [[f32; LAGRANGE_TAPS]; LAGRANGE_PHASES + 1] = build_lagrange_rows();

/// Computes the 8 interpolated Lagrange weights for a 0.16 fixed-point fractional
/// sample position `frac`.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[allow(dead_code)]
#[inline]
#[must_use]
pub fn lagrange_weights(frac: u16) -> [f32; LAGRANGE_TAPS] {
    let row = usize::from(frac >> 8);
    let sub = frac & 0x00FF;
    let lo = &LAGRANGE_ROWS[row];
    if sub == 0 {
        return *lo;
    }
    let hi = &LAGRANGE_ROWS[row + 1];
    let alpha = f32::from(sub) * (1.0 / 256.0);
    let mut w = [0.0_f32; LAGRANGE_TAPS];
    for ((out, &l), &h) in w.iter_mut().zip(lo.iter()).zip(hi.iter()) {
        *out = l + (h - l) * alpha;
    }
    w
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

/// Evaluates the 8-point Lagrange resampler at fractional position `frac` (0.16)
/// over an 8-sample stereo window (`window[3]` is at the cursor, `window[4]` one
/// sample ahead) using AVX2/FMA.
///
/// # Safety
///
/// Caller must ensure AVX2 and FMA CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resample_point_avx2(
    window: &[[f32; 2]; LAGRANGE_TAPS],
    frac: u16,
    channels: usize,
) -> [f32; 2] {
    use std::arch::x86_64::*;

    let row = usize::from(frac >> 8);
    let sub = frac & 0x00FF;
    // SAFETY: `row <= 255` and `LAGRANGE_ROWS` has 257 rows of 8 `f32` values.
    let w = unsafe {
        let lo = _mm256_loadu_ps(LAGRANGE_ROWS[row].as_ptr());
        if sub == 0 {
            lo
        } else {
            let hi = _mm256_loadu_ps(LAGRANGE_ROWS[row + 1].as_ptr());
            let alpha = _mm256_set1_ps(f32::from(sub) * (1.0 / 256.0));
            _mm256_fmadd_ps(_mm256_sub_ps(hi, lo), alpha, lo)
        }
    };

    // Load 8 interleaved stereo samples as two 256-bit registers:
    // v0 = [L0, R0, L1, R1, L2, R2, L3, R3]
    // v1 = [L4, R4, L5, R5, L6, R6, L7, R7]
    // SAFETY: `window` holds 8 `[f32; 2]` pairs = 16 contiguous `f32` values.
    let (v0, v1) = unsafe {
        let ptr = window.as_ptr().cast::<f32>();
        (_mm256_loadu_ps(ptr), _mm256_loadu_ps(ptr.add(8)))
    };

    // Deinterleave L and R lanes into linear order [0, 1, 2, 3, 4, 5, 6, 7].
    let l_lo = _mm256_shuffle_ps(v0, v1, 0x88); // [L0, L1, L4, L5, L2, L3, L6, L7]
    let l_vec = _mm256_permute4x64_pd(_mm256_castps_pd(l_lo), 0xD8); // [L0, L1, L2, L3, L4, L5, L6, L7]
    let prod0 = _mm256_mul_ps(w, _mm256_castpd_ps(l_vec));
    // SAFETY: `resample_point_avx2` requires AVX2.
    let acc0 = unsafe { hsum256_ps(prod0) };

    let acc1 = if channels == 2 {
        let r_lo = _mm256_shuffle_ps(v0, v1, 0xDD); // [R0, R1, R4, R5, R2, R3, R6, R7]
        let r_vec = _mm256_permute4x64_pd(_mm256_castps_pd(r_lo), 0xD8);
        let prod1 = _mm256_mul_ps(w, _mm256_castpd_ps(r_vec));
        // SAFETY: `resample_point_avx2` requires AVX2.
        unsafe { hsum256_ps(prod1) }
    } else {
        acc0
    };
    [acc0, acc1]
}

/// Horizontal sum of 8 `f32` lanes in an AVX2 register.
///
/// # Safety
///
/// Caller must ensure AVX2 CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

/// Evaluates the 8-point Lagrange resampler at fractional position `frac` (0.16)
/// over an 8-sample stereo window using AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
fn resample_point_neon(window: &[[f32; 2]; LAGRANGE_TAPS], frac: u16, channels: usize) -> [f32; 2] {
    use core::arch::aarch64::*;

    let row = usize::from(frac >> 8);
    let sub = frac & 0x00FF;
    // SAFETY: NEON is mandatory on AArch64; `row <= 255` so `row + 1 <= 256`
    // in `LAGRANGE_ROWS` (257 rows of 8 `f32`), and `window` holds 16 `f32`s.
    unsafe {
        let lo_p = LAGRANGE_ROWS[row].as_ptr();
        let (w0, w1) = if sub == 0 {
            (vld1q_f32(lo_p), vld1q_f32(lo_p.add(4)))
        } else {
            let hi_p = LAGRANGE_ROWS[row + 1].as_ptr();
            let alpha = vdupq_n_f32(f32::from(sub) * (1.0 / 256.0));
            let l0 = vld1q_f32(lo_p);
            let l1 = vld1q_f32(lo_p.add(4));
            let h0 = vld1q_f32(hi_p);
            let h1 = vld1q_f32(hi_p.add(4));
            (vfmaq_f32(l0, vsubq_f32(h0, l0), alpha), vfmaq_f32(l1, vsubq_f32(h1, l1), alpha))
        };

        let ptr = window.as_ptr().cast::<f32>();
        let a = vld2q_f32(ptr);
        let b = vld2q_f32(ptr.add(8));
        let acc0 = vaddvq_f32(vfmaq_f32(vmulq_f32(w0, a.0), w1, b.0));
        let acc1 =
            if channels == 2 { vaddvq_f32(vfmaq_f32(vmulq_f32(w0, a.1), w1, b.1)) } else { acc0 };
        [acc0, acc1]
    }
}

/// Evaluates the 8-point Lagrange resampler at fractional position `frac` (0.16)
/// over an 8-sample stereo window (`window[3]` is at the cursor, `window[4]` one
/// sample ahead).
///
/// When `channels != 2`, only channel 0 is interpolated and duplicated into channel 1,
/// matching the reference's mono and 3D voice path.
#[inline]
#[must_use]
pub fn resample_point(window: &[[f32; 2]; LAGRANGE_TAPS], frac: u16, channels: usize) -> [f32; 2] {
    if frac == 0 {
        let s0 = window[3][0];
        let s1 = if channels == 2 { window[3][1] } else { s0 };
        return [s0, s1];
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        return unsafe { resample_point_avx2(window, frac, channels) };
    }

    #[cfg(target_arch = "aarch64")]
    {
        resample_point_neon(window, frac, channels)
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let w = lagrange_weights(frac);
        let mut acc0 = 0.0_f32;
        for (&wk, sample) in w.iter().zip(window.iter()) {
            acc0 += wk * sample[0];
        }
        let acc1 = if channels == 2 {
            let mut acc = 0.0_f32;
            for (&wk, sample) in w.iter().zip(window.iter()) {
                acc += wk * sample[1];
            }
            acc
        } else {
            acc0
        };
        [acc0, acc1]
    }
}

/// Computes the 16.16 fixed-point cursor advance per sample across one 32-sample frame,
/// ramping logarithmically in pitch (`2^(pitch / 4096)`) from `from` to `to`, as the
/// reference does.
pub fn voice_pitch_steps(steps: &mut [u32; NUM_SAMPLES_PER_FRAME], from: f64, to: f64) {
    let mut s = (from / 4096.0).exp2() * 65_536.0;
    if from == to {
        steps.fill(s as u32);
        return;
    }
    let ratio = ((to - from) / ((NUM_SAMPLES_PER_FRAME as f64) * 4096.0)).exp2();
    for slot in steps.iter_mut() {
        *slot = s as u32;
        s *= ratio;
    }
}

/// Converts normalized `[-1.0, 1.0]` floating-point samples into signed 16-bit PCM.
///
/// Clamps each sample to `[-1.0, 1.0]` and scales by `32767.0` with truncation toward
/// zero over `input.len().min(output.len())` samples, matching the reference's VP
/// stereo mix output conversion.
pub fn src_float_to_short_array(input: &[f32], output: &mut [i16]) {
    for (&v, out) in input.iter().zip(output.iter_mut()) {
        let clamped = v.clamp(-1.0, 1.0);
        *out = (clamped * 32_767.0) as i16;
    }
}

/// Accumulates `g * src[i]` into `dst[i]` across one voice frame using scalar arithmetic.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[allow(dead_code)]
#[inline]
pub fn mix_one_bin_scalar(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: f32,
) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += g * s;
    }
}

/// Accumulates `g * src[i]` into `dst[i]` across one voice frame using AVX2/FMA.
///
/// # Safety
///
/// Caller must ensure AVX2 and FMA CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_one_bin_avx2(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: f32,
) {
    use std::arch::x86_64::*;
    let gv = _mm256_set1_ps(g);
    let mut i = 0usize;
    while i < NUM_SAMPLES_PER_FRAME {
        // SAFETY: `NUM_SAMPLES_PER_FRAME` is 32 (multiple of 8) and `i + 8 <= 32`.
        unsafe {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(gv, s, d));
        }
        i += 8;
    }
}

/// Accumulates `g[i] * src[i]` into `dst[i]` across one voice frame using AVX2/FMA.
///
/// # Safety
///
/// Caller must ensure AVX2 and FMA CPU features are available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_one_bin_ramp_avx2(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: &[f32; NUM_SAMPLES_PER_FRAME],
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < NUM_SAMPLES_PER_FRAME {
        // SAFETY: `NUM_SAMPLES_PER_FRAME` is 32 (multiple of 8) and `i + 8 <= 32`.
        unsafe {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(gv, s, d));
        }
        i += 8;
    }
}

/// Accumulates `g * src[i]` into `dst[i]` across one voice frame using AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
fn mix_one_bin_neon(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: f32,
) {
    use core::arch::aarch64::*;
    // SAFETY: NEON is mandatory on AArch64 and `NUM_SAMPLES_PER_FRAME` is 32 (multiple of 4).
    unsafe {
        let gv = vdupq_n_f32(g);
        let mut i = 0usize;
        while i < NUM_SAMPLES_PER_FRAME {
            let d = vld1q_f32(dst.as_ptr().add(i));
            let s = vld1q_f32(src.as_ptr().add(i));
            vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d, gv, s));
            i += 4;
        }
    }
}

/// Accumulates `g[i] * src[i]` into `dst[i]` across one voice frame using AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
fn mix_one_bin_ramp_neon(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: &[f32; NUM_SAMPLES_PER_FRAME],
) {
    use core::arch::aarch64::*;
    // SAFETY: NEON is mandatory on AArch64 and `NUM_SAMPLES_PER_FRAME` is 32 (multiple of 4).
    unsafe {
        let mut i = 0usize;
        while i < NUM_SAMPLES_PER_FRAME {
            let d = vld1q_f32(dst.as_ptr().add(i));
            let s = vld1q_f32(src.as_ptr().add(i));
            let gv = vld1q_f32(g.as_ptr().add(i));
            vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d, gv, s));
            i += 4;
        }
    }
}

/// Accumulates `g * src[i]` into `dst[i]` across one voice frame.
#[inline]
pub fn mix_one_bin(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: f32,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe {
            mix_one_bin_avx2(dst, src, g);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        mix_one_bin_neon(dst, src, g);
    }
    #[cfg(not(target_arch = "aarch64"))]
    mix_one_bin_scalar(dst, src, g);
}

/// Accumulates `g[i] * src[i]` into `dst[i]` across one voice frame with per-sample gain.
#[inline]
pub fn mix_one_bin_ramp(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: &[f32; NUM_SAMPLES_PER_FRAME],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe {
            mix_one_bin_ramp_avx2(dst, src, g);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        mix_one_bin_ramp_neon(dst, src, g);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for ((d, &s), &gain) in dst.iter_mut().zip(src.iter()).zip(g.iter()) {
        *d += gain * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lagrange_table_matches_runtime_formula_and_half_sample_kernel() {
        for (r, row) in LAGRANGE_ROWS.iter().enumerate() {
            let frac = (r as f64) / 256.0;
            for k in -3_i32..=4 {
                let mut w = 1.0_f64;
                for j in -3_i32..=4 {
                    if j != k {
                        w *= (frac - f64::from(j)) / f64::from(k - j);
                    }
                }
                let expected = ((w * 65_536.0).round() / 65_536.0) as f32;
                assert_eq!(row[(k + 3) as usize].to_bits(), expected.to_bits());
            }
        }

        // Exact half-sample (r = 128) impulse response: [-5, 49, -245, 1225, 1225, -245, 49, -5] / 2048.
        let half_expected = [
            -5.0 / 2048.0,
            49.0 / 2048.0,
            -245.0 / 2048.0,
            1225.0 / 2048.0,
            1225.0 / 2048.0,
            -245.0 / 2048.0,
            49.0 / 2048.0,
            -5.0 / 2048.0,
        ];
        assert_eq!(LAGRANGE_ROWS[128], half_expected);

        // Endpoint rows select sample 0 (index 3) and sample 1 (index 4).
        assert_eq!(LAGRANGE_ROWS[0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(LAGRANGE_ROWS[256], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn resample_point_preserves_dc_and_duplicates_mono() {
        let mut window = [[0.0_f32; 2]; LAGRANGE_TAPS];
        for sample in &mut window {
            *sample = [0.75, -0.25];
        }
        let stereo = resample_point(&window, 0x8080, 2);
        assert!((stereo[0] - 0.75).abs() < 1e-4);
        assert!((stereo[1] + 0.25).abs() < 1e-4);

        let mono = resample_point(&window, 0x4000, 1);
        assert_eq!(mono[0], mono[1]);
        assert!((mono[0] - 0.75).abs() < 1e-4);
    }

    #[test]
    fn voice_pitch_steps_matches_octave_down_ramp_advance() {
        let mut steps = [0u32; NUM_SAMPLES_PER_FRAME];
        voice_pitch_steps(&mut steps, 0.0, -4096.0);
        let total_whole_samples: u64 = steps.iter().map(|&s| u64::from(s)).sum::<u64>() >> 16;
        // Sum of 2^(-n/32) for n=0..31 is ~23.33 samples.
        assert_eq!(total_whole_samples, 23);

        voice_pitch_steps(&mut steps, 0.0, 0.0);
        assert!(steps.iter().all(|&s| s == 0x1_0000));
    }

    #[test]
    fn src_float_to_short_array_clamps_and_truncates() {
        let input = [-1.5_f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        let mut out = [0_i16; 7];
        src_float_to_short_array(&input, &mut out);
        assert_eq!(out, [-32_767, -32_767, -16_383, 0, 16_383, 32_767, 32_767]);
    }

    #[test]
    fn mix_one_bin_and_ramp_accumulate_into_destination() {
        let mut dst = [1.0_f32; NUM_SAMPLES_PER_FRAME];
        let src = [2.0_f32; NUM_SAMPLES_PER_FRAME];
        mix_one_bin(&mut dst, &src, 0.25);
        assert!(dst.iter().all(|&x| (x - 1.5).abs() < 1e-6));

        let mut ramp = [0.0_f32; NUM_SAMPLES_PER_FRAME];
        for (i, g) in ramp.iter_mut().enumerate() {
            *g = (i as f32) / (NUM_SAMPLES_PER_FRAME as f32);
        }
        mix_one_bin_ramp(&mut dst, &src, &ramp);
        for (i, &x) in dst.iter().enumerate() {
            let expected = 1.5 + 2.0 * (i as f32) / (NUM_SAMPLES_PER_FRAME as f32);
            assert!((x - expected).abs() < 1e-6);
        }
    }
}
