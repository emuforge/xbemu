//! What the lab keeps of a session, and the published run made from it.
//!
//! A record stays on this machine and never stores local host file paths. A
//! published run ([`forge_lab::data::Run`]) is made from it field by field.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use forge_lab::batch::{self, tenths};
use forge_lab::data::{Host, Movie, Run};
use forge_lab::picture::Control;
use forge_lab::report::{Outcome, Stage, Who, signature, today};
use serde::{Deserialize, Serialize};
use xb_core::DiscInfo;

/// The build this lab is (`build.rs`).
pub const COMMIT: &str = env!("LAB_COMMIT");

/// Monotonic counter for unique atomic temporary filenames in `write`.
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// One session of one title.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    /// The title's id, in hexadecimal.
    pub id: String,
    /// The title's name.
    pub title: String,
    /// Its version and when it was made: one release of the title.
    pub release: String,
    /// The build that ran it.
    pub commit: String,
    /// The day it ran.
    pub date: String,
    /// The CPU backend that ran it.
    pub backend: String,
    /// Who drove it.
    pub method: Who,
    /// How it ended.
    pub outcome: Outcome,
    /// Why, in the emulator's words.
    pub why: String,
    /// How long the title ran, in seconds.
    pub seconds: f64,
    /// When the first picture came, in seconds.
    pub first_picture: Option<f64>,
    /// How many clearly different pictures were seen.
    pub scenes: u32,
    /// Whether input reaches the title, when that was measured.
    #[serde(default)]
    pub control: Option<Control>,
    /// True when directional input proved control (required for `in-game` vouching).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub directions: bool,
    /// Who vouches for the title having been in its game, or playable.
    #[serde(default)]
    pub vouched: Option<(Stage, Who)>,
    /// Movie credit for a `playable` run, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub movie: Option<Movie>,
    /// True when this record came from a human `play` session.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub person: bool,
    /// Frames with at least one button held during a human `play` session.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub held: u64,
    /// Stage reported by the player after a `play` session (`played`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reached: Option<Stage>,
    /// Peak MCPX APU audio amplitude seen across the run (`Some(0)` = silence).
    /// Local diagnostic telemetry only; never published in batches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_peak: Option<u16>,
    /// Total stereo audio sample frames pushed by the APU during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_frames: Option<u64>,
    /// Total framebuffer flips completed during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flips: Option<u64>,
    /// Total NV2A draw calls submitted during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<u64>,
    /// NV2A draw calls joined into multi-draw batches during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws_joined: Option<u64>,
    /// In-process `XLaunchNewImage` restarts observed during the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restarts: Option<u32>,
    /// Average guest CPU thread utilization as percent of one host core.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guest_cpu_pct: Option<f64>,
    /// Average flips per second over the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_fps: Option<f64>,
    /// Emulated/elapsed seconds of the last non-blank picture seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_picture: Option<f64>,
    /// True when the title showed a non-blank picture earlier and ended blank.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub went_black: bool,
    /// Trailing consecutive seconds where the picture did not change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_static_seconds: Option<f64>,
}

const fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

impl Record {
    /// The record of a session that has not run yet. It says that the
    /// process crashed: what is left if the session never writes its own.
    #[must_use]
    pub fn new(info: &DiscInfo, method: Who) -> Self {
        Self::with_commit(info, method, COMMIT)
    }

    /// Creates an initial record stamped with `commit`.
    #[must_use]
    pub fn with_commit(info: &DiscInfo, method: Who, commit: &str) -> Self {
        Self {
            id: format!("{:08x}", info.title_id),
            title: info.title.clone(),
            release: format!("{:x}-{:08x}", info.version, info.built),
            commit: commit.to_owned(),
            date: today(),
            backend: "unknown".to_owned(),
            method,
            outcome: Outcome::Crashed,
            why: String::new(),
            seconds: 0.0,
            first_picture: None,
            scenes: 0,
            control: None,
            directions: false,
            vouched: None,
            movie: None,
            person: method == Who::Person,
            held: 0,
            reached: None,
            audio_peak: None,
            audio_frames: None,
            flips: None,
            draws: None,
            draws_joined: None,
            restarts: None,
            guest_cpu_pct: None,
            avg_fps: None,
            last_picture: None,
            went_black: false,
            tail_static_seconds: None,
        }
    }

    /// The session's folder under `out`: the same for the same release.
    #[must_use]
    pub fn folder(&self, out: &Path) -> PathBuf {
        out.join(self.folder_name())
    }

    /// Folder basename (`<id>-<release>`).
    #[must_use]
    pub fn folder_name(&self) -> String {
        format!("{}-{}", self.id, self.release)
    }

    /// The name a record is kept under: an agent's or person's does not replace
    /// an unattended sweep's.
    #[must_use]
    pub const fn file(method: Who) -> &'static str {
        match method {
            Who::Unattended => "sweep.json",
            Who::Agent | Who::Person => "session.json",
        }
    }

    /// Reads a record.
    ///
    /// # Errors
    /// The file cannot be read or parsed as JSON.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Atomically writes the record into its session's folder via a sibling
    /// temp file and rename so a mid-write timeout kill never corrupts JSON.
    ///
    /// # Errors
    /// Serialization, temporary file write, or atomic rename failed.
    pub fn write(&self, folder: &Path) -> Result<(), String> {
        let name = Self::file(self.method);
        let path = folder.join(name);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = folder.join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("{}: {e}", path.display()));
        }
        Ok(())
    }

    /// How far the title got, by the evidence there is.
    #[must_use]
    pub fn stage(&self) -> Stage {
        if self.person {
            return self.reached.unwrap_or_else(|| {
                if self.first_picture.is_some() { Stage::Picture } else { Stage::Nothing }
            });
        }
        let proven = self.control.filter(Control::proven).is_some();
        match (self.first_picture, proven, self.vouched) {
            (None, ..) => Stage::Nothing,
            (_, false, _) => Stage::Picture,
            (_, true, None) => Stage::Responds,
            (_, true, Some((Stage::Playable, Who::Person))) => Stage::Playable,
            (_, true, Some((Stage::Playable, _))) if self.movie.is_some() => Stage::Playable,
            (_, true, Some((Stage::InGame, _))) => Stage::InGame,
            (_, true, Some(_)) => Stage::Responds,
        }
    }

    /// The run to publish, with this many pictures.
    #[must_use]
    pub fn run(&self, pictures: u8) -> Run {
        let stage = self.stage();
        let vouched = if self.person {
            (stage >= Stage::Responds).then_some(Who::Person)
        } else {
            self.vouched.filter(|(s, _)| *s == stage).map(|(_, who)| who)
        };
        Run {
            title: self.id.clone(),
            release: self.release.clone(),
            backend: self.backend.clone(),
            method: self.method,
            stage,
            outcome: self.outcome,
            reason: match self.outcome {
                Outcome::Fatal => signature(&self.why),
                // The others' text can name host files, or says nothing more.
                _ => String::new(),
            },
            seconds: tenths(self.seconds),
            first_picture: self.first_picture.map(tenths),
            scenes: self.scenes,
            control: self.control,
            vouched,
            movie: (stage == Stage::Playable).then(|| self.movie.clone()).flatten(),
            pictures,
        }
    }
}

/// Every record under `out`, with its folder, by title.
#[must_use]
pub fn all(out: &Path) -> Vec<(PathBuf, Record)> {
    let mut records = Vec::new();
    for folder in std::fs::read_dir(out).into_iter().flatten().flatten().map(|e| e.path()) {
        if !folder.is_dir() {
            continue;
        }
        for method in [Who::Unattended, Who::Agent] {
            let path = folder.join(Record::file(method));
            if path.is_file() {
                match Record::read(&path) {
                    Ok(record) => records.push((folder.clone(), record)),
                    Err(why) => eprintln!("left out: {why}"),
                }
            }
        }
    }
    records.sort_by(|(_, a), (_, b)| (&a.title, &a.id).cmp(&(&b.title, &b.id)));
    records
}

/// This host, with no more than says what kind of machine it is.
#[must_use]
pub fn host() -> Host {
    batch::host(&gpu_ids())
}

/// The PCI ids (`vendor:device`) of the graphics processors, where the host
/// says them.
fn gpu_ids() -> String {
    let mut ids = std::collections::BTreeSet::new();
    for card in std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
        let read = |file| std::fs::read_to_string(card.path().join("device").join(file)).ok();
        if let (Some(vendor), Some(device)) = (read("vendor"), read("device")) {
            let id = |text: &str| text.trim().trim_start_matches("0x").to_owned();
            ids.insert(format!("{}:{}", id(&vendor), id(&device)));
        }
    }
    if ids.is_empty() { "unknown".into() } else { ids.into_iter().collect::<Vec<_>>().join(" ") }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(method: Who) -> Record {
        let info = DiscInfo {
            title: "A Title".into(),
            title_id: 0x4D53_0004,
            version: 1,
            region: 1,
            built: 0x3C00_0000,
        };
        let mut r = Record::new(&info, method);
        r.first_picture = Some(1.0);
        r.outcome = Outcome::Running;
        r
    }

    #[test]
    fn a_published_run_names_no_file_of_the_host() {
        for outcome in Outcome::ALL {
            let mut r = record(Who::Unattended);
            r.outcome = outcome;
            r.why = "cannot read /home/someone/Games/A Title.cci".into();
            let text = serde_json::to_string(&r.run(0)).unwrap();
            assert!(!text.contains("someone") && !text.contains("Games"), "{text}");
        }
    }

    #[test]
    fn a_saved_record_contains_no_host_path_field() {
        let r = record(Who::Unattended);
        let text = serde_json::to_string(&r).unwrap();
        assert!(!text.contains("\"disc\""), "{text}");
    }

    #[test]
    fn a_vouched_stage_counts_only_with_the_measurement() {
        let mut r = record(Who::Agent);
        r.vouched = Some((Stage::InGame, Who::Agent));
        assert_eq!(r.run(0).stage, Stage::Picture);
        assert_eq!(r.run(0).vouched, None);
        r.control = Some(Control { noise: 0.0, left_right: 20.0, idle_input: 5.0 });
        assert_eq!(r.run(0).stage, Stage::InGame);
    }

    #[test]
    fn a_person_session_uses_reported_stage() {
        let mut r = record(Who::Person);
        r.held = 120;
        r.reached = Some(Stage::Playable);
        let run = r.run(0);
        assert_eq!(run.stage, Stage::Playable);
        assert_eq!(run.vouched, Some(Who::Person));
    }
}
