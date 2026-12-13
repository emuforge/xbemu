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

/// Accumulates `g * src[i]` into `dst[i]` across one voice frame.
#[inline]
pub fn mix_one_bin(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: f32,
) {
    mix_one_bin_scalar(dst, src, g);
}

/// Accumulates `g[i] * src[i]` into `dst[i]` across one voice frame with per-sample gain.
#[inline]
pub fn mix_one_bin_ramp(
    dst: &mut [f32; NUM_SAMPLES_PER_FRAME],
    src: &[f32; NUM_SAMPLES_PER_FRAME],
    g: &[f32; NUM_SAMPLES_PER_FRAME],
) {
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
