//! How long the console's drives take, so the kernel can make I/O complete
//! no sooner.
//!
//! This crate only computes; the kernel waits.
//!
//! Why it matters: at a PC's speed a load would run without its thread ever
//! waiting, so a title's lower-priority threads would not run until it is
//! done. Morrowind starts its loading screen's thread as a cell load begins
//! and froze leaving a building when the load finished first. Tiger Woods 06
//! and 07 crashed as they started, and NHL 2K6 and 2K7 stopped at a loading
//! screen. So a read that goes to a drive
//! always makes its thread wait, and the speed only says for how long.

use std::time::Duration;

use crate::namespace::DeviceKind;

/// A drive's speed: a fixed time per request plus a transfer rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceRate {
    /// Microseconds every request takes.
    pub request_us: u32,
    /// Kilobytes (1000 bytes) transferred per second; 0 for no transfer time.
    pub kb_per_s: u32,
}

impl DeviceRate {
    /// The time a request for `bytes` takes.
    #[must_use]
    pub fn cost(&self, bytes: u32) -> Duration {
        let transfer =
            if self.kb_per_s == 0 { 0 } else { u64::from(bytes) * 1000 / u64::from(self.kb_per_s) };
        Duration::from_micros(u64::from(self.request_us) + transfer)
    }
}

/// How closely I/O follows the console's drive speeds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimingMode {
    /// Synchronous reads take a quarter of the drives' time for a request
    /// and none for the transfer. Overlapped reads take the quarter-speed
    /// cost: they must land a little later than the call.
    Off,
    /// A quarter of the drives' time.
    Quarter,
    /// The drives' own time: the default, and what a few titles need.
    #[default]
    Console,
}

impl TimingMode {
    /// The mode a disc-speed choice names: `console` the drives' own time,
    /// `fast` none for synchronous reads (the reference's `devtime=2` and
    /// `devtime=0`, its "disc speed" setting), `quarter` a quarter of it.
    /// A title that needs the drives' own keeps it whatever is chosen
    /// ([`title_timing_mode`]).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "console" => Some(Self::Console),
            "quarter" => Some(Self::Quarter),
            "fast" => Some(Self::Off),
            _ => None,
        }
    }
}

/// The drives' speeds and what of them a synchronous read takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceTiming {
    /// A synchronous read the file system's cache does not hold takes the
    /// transfer's time as well as the request's. Overlapped reads always
    /// take both.
    pub sync_transfer: bool,
    /// The DVD drive.
    pub disc: DeviceRate,
    /// The hard disk.
    pub hard_disk: DeviceRate,
}

impl Default for DeviceTiming {
    fn default() -> Self {
        Self::for_mode(TimingMode::default())
    }
}

impl DeviceTiming {
    /// The DVD drive at 5x: 500 us a request, 6900 kB/s.
    pub const CONSOLE_DISC: DeviceRate = DeviceRate { request_us: 500, kb_per_s: 6900 };
    /// The hard disk: 200 us a request, 20000 kB/s.
    pub const CONSOLE_HARD_DISK: DeviceRate = DeviceRate { request_us: 200, kb_per_s: 20000 };

    /// The timing of a mode.
    #[must_use]
    pub const fn for_mode(mode: TimingMode) -> Self {
        match mode {
            TimingMode::Console => Self {
                sync_transfer: true,
                disc: Self::CONSOLE_DISC,
                hard_disk: Self::CONSOLE_HARD_DISK,
            },
            TimingMode::Off | TimingMode::Quarter => Self {
                sync_transfer: matches!(mode, TimingMode::Quarter),
                disc: DeviceRate { request_us: 125, kb_per_s: 27600 },
                hard_disk: DeviceRate { request_us: 50, kb_per_s: 80000 },
            },
        }
    }

    /// Replaces the rates from `disc_us,disc_kBps,hdd_us,hdd_kBps` (the
    /// reference's format); numbers missing or malformed from some point on
    /// leave the rest as they are.
    #[must_use]
    pub fn with_rates(mut self, spec: &str) -> Self {
        let slots = [
            &mut self.disc.request_us,
            &mut self.disc.kb_per_s,
            &mut self.hard_disk.request_us,
            &mut self.hard_disk.kb_per_s,
        ];
        for (slot, text) in slots.into_iter().zip(spec.split(',')) {
            match text.trim().parse() {
                Ok(v) => *slot = v,
                Err(_) => break,
            }
        }
        self
    }

    /// The drive's time for a transfer of `bytes` on a device of `kind`.
    ///
    /// An overlapped read always takes it: Total Immersion Racing polls its
    /// first video's read once right after issuing it and breaks if the data
    /// is already there. A synchronous read takes
    /// [`sync_cost`](Self::sync_cost).
    #[must_use]
    pub fn cost(&self, kind: DeviceKind, bytes: u32) -> Duration {
        match kind {
            DeviceKind::Disc => self.disc.cost(bytes),
            DeviceKind::HardDisk => self.hard_disk.cost(bytes),
        }
    }

    /// The time a synchronous read takes that the file's cached window does
    /// not hold ([`File::cache_fill`](crate::File::cache_fill) gives the byte
    /// count to charge). It is never zero: the thread has to wait for others
    /// to run (the module's documentation).
    #[must_use]
    pub fn sync_cost(&self, kind: DeviceKind, bytes: u32) -> Duration {
        self.cost(kind, if self.sync_transfer { bytes } else { 0 })
    }

    /// The line the reference logs when timing is set.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "console timing {}: disc {} us + {} kB/s, hard disk {} us + {} kB/s",
            if self.sync_transfer { "on" } else { "off" },
            self.disc.request_us,
            self.disc.kb_per_s,
            self.hard_disk.request_us,
            self.hard_disk.kb_per_s
        )
    }
}

/// The timing a title needs whatever the settings say, by its title ID and
/// certificate name; `None` for the rest.
///
/// KotOR II's T3-M4 scene on Peragus stays black at any faster disc. Prince
/// of Persia: Warrior Within's fall into the ship's hold calls through a freed
/// object now and then when its data comes in sooner; The Sands of Time and
/// The Two Thrones are on the same engine. NBA Live 07 runs out of its own
/// memory while it loads a game, and stops itself.
#[must_use]
pub fn title_timing_mode(title_id: u32, title_name: &str) -> Option<TimingMode> {
    const TITLES: [(u32, Option<&str>); 7] = [
        (0x4C41_0014, Some("kotor ii")),
        (0, Some("sith lords")),
        (0x5553_003B, Some("prince of persia")),
        (0x5553_001D, None),
        (0x5553_0058, None),
        (0x4541_00A1, Some("nba live 07")),
        // Tony Hawk's Project 8: at a faster disc the loading clip's reads
        // land on the loading picture before it is drawn.
        (0x4156_005E, Some("project 8")),
    ];
    let name = title_name.to_ascii_lowercase();
    TITLES
        .iter()
        .any(|&(id, part)| (id != 0 && id == title_id) || part.is_some_and(|p| name.contains(p)))
        .then_some(TimingMode::Console)
}

/// Extra disc seek delay in microseconds for titles whose non-contiguous disc
/// reads must wait for head movement (0 for all other titles).
///
/// Tony Hawk's Project 8 draws its loading picture into its second frame
/// buffer behind the first flip while opening the loading clip; a 50 ms seek
/// delay gives the GPU time to finish the second copy before header reads
/// overwrite the buffer.
#[must_use]
pub fn title_seek_us(title_id: u32, title_name: &str) -> u32 {
    if title_id == 0x4156_005E || title_name.to_ascii_lowercase().contains("project 8") {
        50_000
    } else {
        0
    }
}

/// A synchronous read this long is worth handing to an I/O worker with only
/// the calling thread waiting; shorter ones cost less in place.
pub const SYNC_LATER_MIN: u32 = 0x8000;

/// Page size of the file system's cache.
pub const FS_PAGE: u64 = 4096;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_the_console_timing_the_reference_logs() {
        assert_eq!(
            DeviceTiming::default().describe(),
            "console timing on: disc 500 us + 6900 kB/s, hard disk 200 us + 20000 kB/s"
        );
    }

    #[test]
    fn cost_is_request_time_plus_transfer_time() {
        let t = DeviceTiming::default();
        assert_eq!(t.cost(DeviceKind::Disc, 0), Duration::from_micros(500));
        assert_eq!(t.cost(DeviceKind::Disc, 6_900_000), Duration::from_micros(500 + 1_000_000));
        assert_eq!(t.cost(DeviceKind::HardDisk, 20_000), Duration::from_micros(200 + 1000));
        let rate = DeviceRate { request_us: 7, kb_per_s: 0 };
        assert_eq!(rate.cost(u32::MAX), Duration::from_micros(7));
    }

    #[test]
    fn a_quarter_of_the_time_is_a_quarter() {
        let (full, quarter) = (
            DeviceTiming::for_mode(TimingMode::Console),
            DeviceTiming::for_mode(TimingMode::Quarter),
        );
        for bytes in [0, 2048, 1 << 20] {
            for kind in [DeviceKind::Disc, DeviceKind::HardDisk] {
                let (f, q) =
                    (full.cost(kind, bytes).as_micros(), quarter.cost(kind, bytes).as_micros());
                assert!(q * 4 <= f && f <= q * 4 + 4, "{kind:?} {bytes}: {f} vs {q}");
            }
        }
        assert!(quarter.sync_transfer);
        assert!(!DeviceTiming::for_mode(TimingMode::Off).sync_transfer);
    }

    #[test]
    fn a_disc_speed_is_chosen_by_name() {
        assert_eq!(TimingMode::from_name("console"), Some(TimingMode::default()));
        assert_eq!(TimingMode::from_name(" Fast\n"), Some(TimingMode::Off));
        assert_eq!(TimingMode::from_name("quarter"), Some(TimingMode::Quarter));
        assert_eq!(TimingMode::from_name("warp"), None);
    }

    #[test]
    fn the_fast_speed_waits_for_the_request_however_long_the_read() {
        let (fast, quarter) =
            (DeviceTiming::for_mode(TimingMode::Off), DeviceTiming::for_mode(TimingMode::Quarter));
        for kind in [DeviceKind::Disc, DeviceKind::HardDisk] {
            let request = fast.sync_cost(kind, 2048);
            assert!(!request.is_zero());
            assert_eq!(fast.sync_cost(kind, 64 << 20), request);
            assert!(quarter.sync_cost(kind, 2048) > request);
            // Overlapped reads land later by their length too.
            assert_eq!(fast.cost(kind, 1 << 20), quarter.cost(kind, 1 << 20));
        }
    }

    #[test]
    fn rates_can_be_overridden_from_text() {
        let t = DeviceTiming::default().with_rates("1,2,3,4");
        assert_eq!((t.disc.request_us, t.disc.kb_per_s), (1, 2));
        assert_eq!((t.hard_disk.request_us, t.hard_disk.kb_per_s), (3, 4));
        let t = DeviceTiming::default().with_rates("9,x,3");
        assert_eq!((t.disc.request_us, t.disc.kb_per_s, t.hard_disk.request_us), (9, 6900, 200));
    }

    #[test]
    fn some_titles_need_the_drives_own_time() {
        assert_eq!(title_timing_mode(0x4C41_0014, ""), Some(TimingMode::Console));
        assert_eq!(
            title_timing_mode(1, "Prince of Persia: Warrior Within"),
            Some(TimingMode::Console)
        );
        assert_eq!(title_timing_mode(1, "STAR WARS KOTOR II"), Some(TimingMode::Console));
        assert_eq!(title_timing_mode(0x4541_00A1, ""), Some(TimingMode::Console));
        assert_eq!(title_timing_mode(1, "NBA LIVE 07"), Some(TimingMode::Console));
        assert_eq!(title_timing_mode(1, "NBA LIVE 06"), None);
        assert_eq!(title_timing_mode(0x4D53_0004, "Halo"), None);
        assert_eq!(title_timing_mode(0, ""), None);
    }
}
