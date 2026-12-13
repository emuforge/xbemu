//! Second-order state-variable filter (SVF) for the MCPX voice processor.
//!
//! Used by both the DLS2 low-pass filter and the parametric EQ stage. Hardware
//! keeps filter values rounded to 1/16 of a 24-bit sample (`1 / 524288`) with
//! halves rounded up, as the reference does.

use xb_types::state::{StateIo, Stateful};

/// Filter output mode: low-pass (`l`).
pub const F_LP: i32 = 1;
/// Filter output mode: high-pass (`h`).
pub const F_HP: i32 = 2;
/// Filter output mode: band-pass (`b`).
pub const F_BP: i32 = 3;
/// Filter output mode: band-reject / notch (`l + h`).
pub const F_BR: i32 = 4;
/// Filter output mode: all-pass / peaking (`l - h`).
#[cfg(test)]
pub const F_AP: i32 = 5;

/// Quantizes an intermediate filter state value to 1/16 of a 24-bit sample (`1 / 524288`)
/// with halves rounded up, matching hardware DLS2 and ParaEQ precision as the reference does.
#[inline]
#[must_use]
pub fn svf_round(x: f32) -> f32 {
    (x * 524_288.0 + 0.5).floor() / 524_288.0
}

/// State and parameters of a single channel's state-variable filter.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SvFilter {
    /// Frequency coefficient (`f`).
    pub f: f32,
    /// Damping / resonance coefficient (`q`).
    pub q: f32,
    /// High-pass output state.
    pub h: f32,
    /// Band-pass output state.
    pub b: f32,
    /// Low-pass output state.
    pub l: f32,
    /// Output tap selector (`F_LP`, `F_HP`, `F_BP`, `F_BR`, or `F_AP`).
    pub filter_type: i32,
}

impl SvFilter {
    /// Creates a zero-initialized state-variable filter.
    #[must_use]
    pub const fn new() -> Self {
        Self { f: 0.0, q: 0.0, h: 0.0, b: 0.0, l: 0.0, filter_type: 0 }
    }

    /// Sets the frequency coefficient, damping factor, and output tap selector.
    #[inline]
    pub fn setup(&mut self, fc: f32, q: f32, filter_type: i32) {
        self.f = fc;
        self.q = q;
        self.filter_type = filter_type;
    }

    /// Runs one sample through the filter and returns the selected tap output.
    ///
    /// Matches hardware behavior as the reference does: linear with unity passband
    /// gain at any resonance, updating high-pass, band-pass, then low-pass with
    /// [`svf_round`] applied at each step.
    #[inline]
    pub fn step(&mut self, input: f32) -> f32 {
        self.h = svf_round(input - self.l - self.q * self.b);
        self.b = svf_round(self.b + self.f * self.h);
        self.l = svf_round(self.l + self.f * self.b);
        match self.filter_type {
            F_LP => self.l,
            F_HP => self.h,
            F_BP => self.b,
            F_BR => self.l + self.h,
            _ => self.l - self.h,
        }
    }

    /// Saves or loads the filter state through `io`.
    pub fn state(&mut self, io: &mut StateIo) {
        io.io(&mut self.f);
        io.io(&mut self.q);
        io.io(&mut self.h);
        io.io(&mut self.b);
        io.io(&mut self.l);
        io.io(&mut self.filter_type);
    }
}

impl Stateful for SvFilter {
    fn state(&mut self, io: &mut StateIo) {
        Self::state(self, io);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svf_round_quantizes_halves_up() {
        let step = 1.0 / 524_288.0;
        assert_eq!(svf_round(0.0), 0.0);
        assert_eq!(svf_round(0.5 * step), step);
        assert_eq!(svf_round(-0.5 * step), 0.0);
        assert_eq!(svf_round(-1.5 * step), -step);
    }

    #[test]
    fn lowpass_converges_to_unity_dc_gain() {
        let mut svf = SvFilter::new();
        svf.setup(0.25, 0.707, F_LP);
        let mut y = 0.0;
        for _ in 0..256 {
            y = svf.step(0.5);
        }
        assert!((y - 0.5).abs() < 1e-4, "expected ~0.5, got {y}");
    }

    #[test]
    fn all_output_modes_select_expected_combinations() {
        let mut svf = SvFilter::new();
        svf.setup(0.5, 0.5, F_LP);
        let lp = svf.step(1.0);
        assert_eq!(lp, svf.l);

        let mut svf_hp = SvFilter::new();
        svf_hp.setup(0.5, 0.5, F_HP);
        assert_eq!(svf_hp.step(1.0), svf.h);

        let mut svf_bp = SvFilter::new();
        svf_bp.setup(0.5, 0.5, F_BP);
        assert_eq!(svf_bp.step(1.0), svf.b);

        let mut svf_br = SvFilter::new();
        svf_br.setup(0.5, 0.5, F_BR);
        assert_eq!(svf_br.step(1.0), svf.l + svf.h);

        let mut svf_ap = SvFilter::new();
        svf_ap.setup(0.5, 0.5, F_AP);
        assert_eq!(svf_ap.step(1.0), svf.l - svf.h);
    }

    #[test]
    fn svf_savestate_round_trips_exact_state() {
        let mut original = SvFilter::new();
        original.setup(0.375, 0.8, F_BP);
        for _ in 0..8 {
            let _ = original.step(0.75);
        }

        let mut save = StateIo::save();
        original.state(&mut save);
        let bytes = save.into_bytes();

        let mut restored = SvFilter::new();
        let mut load = StateIo::load(bytes);
        restored.state(&mut load);
        assert!(load.failed().is_none());
        assert_eq!(restored, original);
    }
}
