//! The Xbox as forge-app's [`Console`]: `xb_core::Core` with a thin layer. The core runs by
//! itself; this hands it the controllers, takes its pictures and its sound, and maps the settings.

use std::path::Path;
use std::sync::{Arc, PoisonError, RwLock};

use forge_app::screen::{Screen, SharedBuffer, SharedPicture};
use forge_app::standalone::{Axis, Console, Input, PLAYERS, Pace, SoundFeed, Start};
use xb_core::{
    AudioSink, Core, CoreConfig, CoreState, CpuBackend, DrainSignal, PORTS, PadState, Settings,
    StreamSpec,
};

use crate::{ANALOG, ANISOTROPY, AXES, migrate, setting};

/// **Where the core's sound goes:** forge-app's [`SoundFeed`], once the app has opened a device.
/// Until then, and without a device, the sound goes nowhere and is taken at its own pace.
#[derive(Default)]
struct Feed {
    feed: RwLock<Option<SoundFeed>>,
    drained: RwLock<Option<DrainSignal>>,
    /// A stand-in that takes the sound at the console's pace while there is no device.
    nobody: xb_core::NullSink,
}

impl Feed {
    fn set(&self, feed: SoundFeed) {
        if let Some(drained) = self.drained.read().unwrap_or_else(PoisonError::into_inner).clone() {
            feed.on_drained(Arc::new(move || drained.notify()));
        }
        *self.feed.write().unwrap_or_else(PoisonError::into_inner) = Some(feed);
    }

    fn with<T>(
        &self,
        feed: impl FnOnce(&SoundFeed) -> T,
        nobody: impl FnOnce(&xb_core::NullSink) -> T,
    ) -> T {
        match &*self.feed.read().unwrap_or_else(PoisonError::into_inner) {
            Some(it) => feed(it),
            None => nobody(&self.nobody),
        }
    }
}

impl AudioSink for Feed {
    fn open(&self, spec: &StreamSpec, drained: DrainSignal) -> Result<usize, String> {
        *self.drained.write().unwrap_or_else(PoisonError::into_inner) = Some(drained.clone());
        self.nobody.open(spec, drained)?;
        Ok(self.with(SoundFeed::period, |_| 0))
    }

    fn push(&self, samples: &[i16]) {
        self.with(|feed| feed.push(samples), |nobody| nobody.push(samples));
    }

    fn queued_frames(&self) -> usize {
        self.with(SoundFeed::queued, xb_core::NullSink::queued_frames)
    }

    fn largest_period_frames(&self) -> usize {
        self.with(SoundFeed::period, xb_core::NullSink::largest_period_frames)
    }
}

/// Whether the pictures are shared with forge-app's OpenGL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sharing {
    /// Not known until there is a window.
    Unknown,
    On,
    Off,
}

/// A booted Xbox.
pub struct Game {
    /// `None` once it is turned off.
    core: Option<Core>,
    feed: Arc<Feed>,
    settings: Settings,
    pads: [PadState; PORTS],
    title: String,
    title_id: u32,
    sharing: Sharing,
    /// The shape of the last picture, width for height.
    shape: f64,
    /// Where pictures that are not shared are read into.
    pixels: Vec<u8>,
    /// Why the title ended, once it has.
    ended: Option<String>,
}

/// The core's settings from forge-app's values of the console's own.
fn core_settings(own: &[i32]) -> Settings {
    let at = |i: usize| own.get(i).copied().unwrap_or_default();
    Settings {
        render_scale: at(setting::RENDER_SCALE).clamp(1, 4) as u8,
        widescreen: at(setting::WIDESCREEN) != 0,
        fxaa: at(setting::FXAA) != 0,
        anisotropy: ANISOTROPY.get(at(setting::ANISOTROPY) as usize).copied().unwrap_or(0),
        fast_disc: at(setting::DISC_SPEED) != 0,
        cpu: match at(setting::CPU) {
            1 => CpuBackend::Kvm,
            2 => CpuBackend::Translator,
            _ => CpuBackend::Auto,
        },
        host_performance: at(setting::PERFORMANCE) != 0,
        ..Settings::default()
    }
}

/// What a player holds, as the Xbox's controller reports it.
fn pad(input: &Input) -> PadState {
    let mut pad = PadState {
        // The digital buttons come after the analog ones, in the order of their bits
        buttons: (input.buttons >> ANALOG) as u16,
        left_x: input.axes[0],
        left_y: input.axes[1],
        right_x: input.axes[2],
        right_y: input.axes[3],
        ..PadState::default()
    };
    pad.analog.copy_from_slice(&input.pressure[..ANALOG]);
    pad
}

impl Game {
    /// Boots the disc image at `path`.
    ///
    /// # Errors
    /// Why it cannot boot, in words for the player.
    pub fn open(path: &Path, start: &Start) -> Result<Box<dyn Console>, String> {
        // A disc image is opened as forge-app opens a game: one that the player picked on
        // Android through the picker's grant, read only.
        xb_formats::block::set_opener(forge_disc::opened::open);
        let feed = Arc::new(Feed::default());
        let settings = core_settings(start.settings());
        let config = CoreConfig {
            disc: path.to_owned(),
            hdd: start.folder("hdd")?,
            cache: start.folder("cache")?,
            settings: settings.clone(),
            audio: feed.clone(),
            // forge-app tells it which are plugged in (Console::plug)
            pads_connected: 1,
        };
        let core = Core::boot(config).map_err(|e| e.0)?;
        let waker = start.waker();
        core.set_frame_waker(Arc::new(move || waker.wake()));
        let info = core.info();
        let game = Self {
            title: info.title.clone(),
            title_id: info.title_id,
            core: Some(core),
            feed,
            settings,
            pads: [PadState::default(); PORTS],
            sharing: Sharing::Unknown,
            shape: 4.0 / 3.0,
            pixels: Vec::new(),
            ended: None,
        };
        if let Some(data_dir) = start.folder("hdd").ok().as_deref().and_then(Path::parent) {
            migrate::slots_once(data_dir, game.title_id, &forge_app::files::game_id(&game.data()));
        }
        Ok(Box::new(game))
    }

    fn core(&self) -> Result<&Core, String> {
        self.core.as_ref().ok_or_else(|| "the console is off".to_owned())
    }

    /// Whether pictures are shared with forge-app's OpenGL: found out once there is a window.
    fn shares(&mut self, screen: &Screen<'_>) -> bool {
        if self.sharing != Sharing::Unknown {
            return self.sharing == Sharing::On;
        }
        let Some(gl) = screen.sharing() else { return false };
        let Some(core) = &self.core else { return false };
        let same = core.gpu_uuids().is_some_and(|(device, driver)| gl.accepts(device, driver));
        self.sharing = if !same {
            log::info!(target: "video", "the renderer's GPU is not OpenGL's, so each picture goes through memory");
            Sharing::Off
        } else {
            match core.share_pictures(true) {
                Ok(()) => {
                    log::info!(target: "video", "the renderer's pictures are shared with OpenGL, with no copy");
                    Sharing::On
                }
                Err(why) => {
                    log::info!(target: "video", "the renderer's pictures cannot be shared ({why}), so each goes through memory");
                    Sharing::Off
                }
            }
        };
        self.sharing == Sharing::On
    }

    /// The new picture, shared. It says whether it could; when it cannot, sharing stops.
    fn present_shared(&mut self, screen: &mut Screen<'_>) -> Result<bool, String> {
        let shared = self.core()?.shared_picture()?;
        let given = (!shared.buffers.is_empty()).then(|| {
            let buffers = shared.buffers.into_iter().map(|b| SharedBuffer {
                id: b.id,
                memory: b.memory,
                allocation: b.allocation,
                size: b.size,
                dedicated: b.dedicated,
                ready: b.ready,
                released: b.released,
            });
            screen.share(buffers.collect())
        });
        let shown = match (given, shared.picture) {
            (Some(Err(why)), _) => Err(why),
            (_, Some(picture)) => {
                self.shape = self.shape_of(picture.size);
                screen.shared(SharedPicture {
                    id: picture.id,
                    size: picture.size,
                    offset: picture.offset,
                    stride: picture.stride,
                })
            }
            // The same as before
            (_, None) => Ok(()),
        };
        if let Err(why) = shown {
            log::warn!(target: "video", "the renderer's pictures are no longer shared: {why}");
            let _ = self.core()?.share_pictures(false);
            self.sharing = Sharing::Off;
            return Ok(false);
        }
        Ok(true)
    }

    /// The new picture through memory.
    fn present_pixels(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        let core = self.core.as_ref().ok_or("the console is off")?;
        if let Some((width, height)) = core.read_picture(&mut self.pixels)? {
            self.shape = self.shape_of((width, height));
            screen.pixels(width, height).copy_from_slice(&self.pixels);
        }
        Ok(())
    }

    /// The shape of a picture: 4:3 for standard definition, or 16:9 when the title draws
    /// anamorphic widescreen, and its own shape in high definition.
    fn shape_of(&self, (width, height): (u32, u32)) -> f64 {
        let own = f64::from(width) / f64::from(height.max(1));
        let wide = self.core.as_ref().and_then(Core::title_wide).unwrap_or(false);
        let scale = f64::from(self.settings.render_scale.max(1));
        if f64::from(height) / scale >= 720.0 {
            own
        } else if wide {
            16.0 / 9.0
        } else {
            4.0 / 3.0
        }
    }
}

impl Console for Game {
    fn data(&self) -> Vec<u8> {
        // A disc is told apart by its executable's title id, as the old slots were
        let mut data = b"xbe ".to_vec();
        data.extend(self.title_id.to_le_bytes());
        data
    }

    fn about(&self) -> (&'static str, String) {
        let about = self.core.as_ref().map(Core::about).unwrap_or_default();
        ("Xbox", about)
    }

    fn pace(&self) -> Pace {
        Pace::Own
    }

    fn run(&mut self, running: bool) {
        if let Some(core) = &self.core {
            core.set_running(running);
        }
    }

    fn turn_off(&mut self) {
        if let Some(core) = self.core.take() {
            core.shutdown();
        }
    }

    fn sound_feed(&mut self, feed: SoundFeed) {
        self.feed.set(feed);
    }

    fn title(&self) -> Option<String> {
        Some(self.title.clone()).filter(|title| !title.is_empty())
    }

    fn analog(&self) -> &'static [usize] {
        &[0, 1, 2, 3, 4, 5, 6, 7]
    }

    fn axes(&self) -> &'static [Axis] {
        &AXES
    }

    fn rumbles(&self) -> bool {
        true
    }

    fn motors(&self, player: usize) -> [f32; 2] {
        let Some(core) = &self.core else { return [0.0; 2] };
        let rumble = core.rumble(player);
        [rumble.left, rumble.right].map(|speed| f32::from(speed) / f32::from(u16::MAX))
    }

    fn plug(&mut self, player: usize, plugged: bool) {
        if let Some(core) = &self.core {
            core.set_pad_connected(player, plugged);
        }
    }

    fn step(&mut self, input: &[Input; PLAYERS]) -> Result<(), String> {
        if let Some(why) = &self.ended {
            return Err(why.clone());
        }
        for (pad, input) in self.pads.iter_mut().zip(input) {
            *pad = self::pad(input);
        }
        let state = self.core()?.step(&self.pads);
        let ended = match state {
            CoreState::Running => return Ok(()),
            CoreState::Exited => "the title went back to the dashboard".to_owned(),
            CoreState::Relaunched(path) => format!("the title only restarts, last into {path}"),
            CoreState::Fatal(why) => why,
        };
        self.ended = Some(ended.clone());
        Err(ended)
    }

    fn present(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        if self.shares(screen) && self.present_shared(screen)? {
            return Ok(());
        }
        self.present_pixels(screen)
    }

    fn square(&self) -> f64 {
        self.shape
    }

    fn sound(&self) -> &[i16] {
        &[]
    }

    fn sound_rate(&self) -> f64 {
        f64::from(xb_core::SAMPLE_RATE)
    }

    fn frame_rate(&self) -> f64 {
        60.0
    }

    fn set(&mut self, setting: usize, value: i32) {
        let mut own: Vec<i32> = Vec::new();
        let now = &self.settings;
        own.extend([
            i32::from(now.render_scale),
            i32::from(now.widescreen),
            i32::from(now.fxaa),
            ANISOTROPY.iter().position(|&a| a == now.anisotropy).unwrap_or(0) as i32,
            i32::from(now.fast_disc),
            match now.cpu {
                CpuBackend::Auto => 0,
                CpuBackend::Kvm => 1,
                CpuBackend::Translator => 2,
            },
            i32::from(now.host_performance),
        ]);
        if let Some(at) = own.get_mut(setting) {
            *at = value;
        }
        self.settings = core_settings(&own);
        if let Some(core) = &self.core {
            core.set_settings(self.settings.clone());
        }
    }

    fn save(&mut self) -> Result<Vec<u8>, String> {
        self.core()?.save_state()
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), String> {
        self.core()?.load_state(state, None)?;
        self.ended = None;
        Ok(())
    }

    fn save_into(&mut self, files: &Path) -> Result<(Vec<u8>, Vec<String>), String> {
        self.core()?.save_state_into(files)
    }

    fn load_from(&mut self, state: &[u8], files: Option<&Path>) -> Result<(), String> {
        self.core()?.load_state(state, files)?;
        self.ended = None;
        Ok(())
    }

    fn battery(&self) -> Option<&[u8]> {
        // The title's saved games are on the console's hard disk, in the data folder
        None
    }
}

impl Drop for Game {
    fn drop(&mut self) {
        self.turn_off();
    }
}
