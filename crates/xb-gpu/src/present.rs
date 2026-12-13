//! Presentation settings, picture placement, overlay validation, and
//! frame-rate counters.
//!
//! Front ends draw the picture themselves via [`crate::share`]
//! ([`crate::Gpu::shared_picture`] or [`crate::Gpu::read_picture`]); this
//! module holds the shared presentation settings, aspect letterboxing helper,
//! overlay image validation, and the frame-rate counter updated as frames are
//! taken.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use xb_types::settings::Aspect;

use crate::engine::EngineShared;
use crate::nv2a::lock;

/// Presentation settings, changeable from any thread at any time.
pub(crate) struct PresentSettings {
    aspect: AtomicU8,
    fxaa: AtomicBool,
    show_fps: AtomicBool,
}

impl PresentSettings {
    pub(crate) fn new(aspect: Aspect, fxaa: bool, show_fps: bool) -> Self {
        Self {
            aspect: AtomicU8::new(aspect_code(aspect)),
            fxaa: AtomicBool::new(fxaa),
            show_fps: AtomicBool::new(show_fps),
        }
    }

    pub(crate) fn set_aspect(&self, a: Aspect) {
        self.aspect.store(aspect_code(a), Ordering::Relaxed);
    }

    pub(crate) fn set_fxaa(&self, on: bool) {
        self.fxaa.store(on, Ordering::Relaxed);
    }

    pub(crate) fn set_show_fps(&self, on: bool) {
        self.show_fps.store(on, Ordering::Relaxed);
    }

    pub(crate) fn fxaa(&self) -> bool {
        self.fxaa.load(Ordering::Relaxed)
    }
}

fn aspect_code(a: Aspect) -> u8 {
    match a {
        Aspect::Standard => 0,
        Aspect::Wide => 1,
        Aspect::Stretch => 2,
    }
}

/// An RGBA image for [`crate::Presenter::set_overlay`]: `width * height`
/// pixels, rows top to bottom, four bytes a pixel (R, G, B, A), straight
/// (not premultiplied) alpha.
#[derive(Clone, Copy, Debug)]
pub struct OverlayImage<'a> {
    /// Width in pixels, 1 to 8192.
    pub width: u32,
    /// Height in pixels, 1 to 8192.
    pub height: u32,
    /// `width * height * 4` bytes.
    pub rgba: &'a [u8],
}

/// Frame-rate figures measured from the frames that reached the display.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// Frames the guest flipped to the display per second, over the last
    /// second or so (0 when nothing new was shown for two seconds).
    pub fps: f32,
    /// Mean time between those frames, milliseconds.
    pub avg_frame_ms: f32,
    /// Time between the last two, milliseconds.
    pub last_frame_ms: f32,
    /// Since presentation started: frames that came more than half a mean
    /// frame late or early (an uneven pace, whatever the rate), and the
    /// longest time between two frames since [`FrameStats::fps`] was last
    /// worked out, milliseconds.
    pub uneven: u64,
    /// See `uneven`.
    pub worst_frame_ms: f32,
}

/// Internal frame-counter state.
#[derive(Default)]
struct PresentState {
    win_presented: u64,
    win_start_ns: u64,
    last_present_ns: u64,
    seen_presented: u64,
    win_worst_ms: f32,
    stats: FrameStats,
}

impl PresentState {
    /// Frames over the time between the first and the last of them seen, a
    /// second or more apart.
    fn count_frames(&mut self, now: u64, presented: u64) {
        if self.win_start_ns == 0 {
            self.win_start_ns = now;
            self.win_presented = presented;
            self.seen_presented = presented;
            return;
        }
        if presented > self.seen_presented {
            if self.last_present_ns != 0 {
                let gap = (now - self.last_present_ns) as f32 / 1e6;
                self.stats.last_frame_ms = gap / (presented - self.seen_presented) as f32;
                let mean = self.stats.avg_frame_ms;
                if mean > 0.0 && (gap > mean * 1.5 || gap < mean * 0.5) {
                    self.stats.uneven += 1;
                }
                self.win_worst_ms = self.win_worst_ms.max(gap);
            }
            self.last_present_ns = now;
            self.seen_presented = presented;
        }
        if self.last_present_ns > self.win_start_ns
            && self.last_present_ns - self.win_start_ns >= 1_000_000_000
        {
            let n = presented - self.win_presented;
            let ms = (self.last_present_ns - self.win_start_ns) as f32 / 1e6;
            self.stats.fps = n as f32 * 1000.0 / ms;
            self.stats.avg_frame_ms = if n != 0 { ms / n as f32 } else { 0.0 };
            self.stats.worst_frame_ms = std::mem::take(&mut self.win_worst_ms);
            self.win_start_ns = self.last_present_ns;
            self.win_presented = presented;
        } else if now - self.win_start_ns >= 2_000_000_000 {
            self.stats.fps = 0.0;
            self.stats.avg_frame_ms = 0.0;
            self.win_start_ns = now;
            self.win_presented = presented;
        }
    }
}

/// What the presenter shares between threads.
pub(crate) struct PresentShared {
    pub(crate) settings: PresentSettings,
    state: Mutex<PresentState>,
    /// Bit patterns of `FrameStats`, readable without the present lock.
    fps: AtomicU32,
    avg_ms: AtomicU32,
    last_ms: AtomicU32,
    uneven: AtomicU64,
    worst_ms: AtomicU32,
    shown: AtomicBool,
}

impl PresentShared {
    pub(crate) fn new(settings: PresentSettings) -> Self {
        Self {
            settings,
            state: Mutex::new(PresentState::default()),
            fps: AtomicU32::new(0),
            avg_ms: AtomicU32::new(0),
            last_ms: AtomicU32::new(0),
            uneven: AtomicU64::new(0),
            worst_ms: AtomicU32::new(0),
            shown: AtomicBool::new(false),
        }
    }

    pub(crate) fn stats(&self) -> FrameStats {
        FrameStats {
            fps: f32::from_bits(self.fps.load(Ordering::Relaxed)),
            avg_frame_ms: f32::from_bits(self.avg_ms.load(Ordering::Relaxed)),
            last_frame_ms: f32::from_bits(self.last_ms.load(Ordering::Relaxed)),
            uneven: self.uneven.load(Ordering::Relaxed),
            worst_frame_ms: f32::from_bits(self.worst_ms.load(Ordering::Relaxed)),
        }
    }

    pub(crate) fn shown(&self) -> bool {
        self.shown.load(Ordering::Relaxed)
    }

    /// A picture of the title was handed to the front end.
    pub(crate) fn set_shown(&self) {
        self.shown.store(true, Ordering::Relaxed);
    }

    /// Updates the frame counter from `presented` flips at timestamp `now`.
    pub(crate) fn count(&self, now: u64, presented: u64) {
        let mut st = lock(&self.state);
        st.count_frames(now, presented);
        self.fps.store(st.stats.fps.to_bits(), Ordering::Relaxed);
        self.avg_ms.store(st.stats.avg_frame_ms.to_bits(), Ordering::Relaxed);
        self.last_ms.store(st.stats.last_frame_ms.to_bits(), Ordering::Relaxed);
        self.uneven.store(st.stats.uneven, Ordering::Relaxed);
        self.worst_ms.store(st.stats.worst_frame_ms.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn set_overlay(&self, image: Option<OverlayImage<'_>>) -> bool {
        match image {
            None => true,
            Some(img) => {
                let bytes = img.width as usize * img.height as usize * 4;
                img.width != 0
                    && img.height != 0
                    && img.width <= 8192
                    && img.height <= 8192
                    && img.rgba.len() >= bytes
            }
        }
    }

    /// Returns once no present lock is held.
    pub(crate) fn wait_idle(&self) {
        drop(lock(&self.state));
    }
}

/// The frame's half size in the window in clip space (1: the whole axis),
/// letterboxed to the chosen shape.
#[cfg(test)]
pub(crate) fn place(aspect: Aspect, fw: u32, fh: u32, ww: u32, wh: u32) -> (f32, f32) {
    let wa = ww as f32 / wh.max(1) as f32;
    let own = fw as f32 / fh.max(1) as f32;
    let fa = match aspect {
        Aspect::Standard if own < 1.6 => 4.0 / 3.0,
        Aspect::Standard => own,
        Aspect::Wide => 16.0 / 9.0,
        Aspect::Stretch => wa,
    };
    if wa > fa { (fa / wa, 1.0) } else { (1.0, wa / fa) }
}

/// Direct window swapchain presentation is no longer used (front ends present
/// through [`crate::share`]); returns `false`.
pub(crate) fn present(_s: &EngineShared, _width: u32, _height: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_standard_frame_is_letterboxed_to_four_by_three_in_a_wide_window() {
        let (sx, sy) = place(Aspect::Standard, 640, 480, 1920, 1080);
        assert!((sx - 0.75).abs() < 1e-6 && sy == 1.0);
        assert_eq!(place(Aspect::Standard, 720, 480, 1920, 1080), (sx, sy));
        let (sx, sy) = place(Aspect::Standard, 640, 480, 1000, 1000);
        assert!(sx == 1.0 && (sy - 0.75).abs() < 1e-6);
    }

    #[test]
    fn a_high_definition_frame_keeps_its_own_shape() {
        assert_eq!(place(Aspect::Standard, 1280, 720, 1920, 1080), (1.0, 1.0));
        assert_eq!(place(Aspect::Wide, 640, 480, 1920, 1080), (1.0, 1.0));
        assert_eq!(place(Aspect::Stretch, 640, 480, 1234, 777), (1.0, 1.0));
    }

    #[test]
    fn frames_are_counted_over_at_least_a_second() {
        let mut st = PresentState::default();
        let frame = 16_666_667u64;
        let mut now = 5_000_000_000u64;
        st.count_frames(now, 100);
        for n in 1..=90u64 {
            now += frame;
            st.count_frames(now, 100 + n);
        }
        assert!((st.stats.fps - 60.0).abs() < 0.1, "fps {}", st.stats.fps);
        assert!((st.stats.avg_frame_ms - 16.667).abs() < 0.01);
        assert!((st.stats.last_frame_ms - 16.667).abs() < 0.01);
        st.count_frames(now + 2_100_000_000, 190);
        assert_eq!(st.stats.fps, 0.0);
    }

    #[test]
    fn an_overlay_image_must_carry_all_its_pixels() {
        let p = PresentShared::new(PresentSettings::new(Aspect::Standard, false, false));
        let px = [0u8; 4 * 6];
        assert!(p.set_overlay(Some(OverlayImage { width: 3, height: 2, rgba: &px })));
        assert!(!p.set_overlay(Some(OverlayImage { width: 3, height: 3, rgba: &px })));
        assert!(!p.set_overlay(Some(OverlayImage { width: 0, height: 2, rgba: &px })));
        assert!(p.set_overlay(None));
    }
}
