//! What the lab keeps of a session, and the published run made from it.
//!
//! A record stays on this machine: it names the disc image. A run
//! ([`forge_lab::data::Run`]) is made from it field by field.

use std::path::{Path, PathBuf};

use forge_lab::data::{Host, Run};
use forge_lab::picture::Control;
use forge_lab::report::{Outcome, Stage, Who, signature, today};
use serde::{Deserialize, Serialize};
use xb_core::DiscInfo;

/// The build this lab is (`build.rs`).
pub const COMMIT: &str = env!("LAB_COMMIT");

/// One session of one title.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    /// The disc image, as it was named to the lab.
    pub disc: PathBuf,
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
    pub control: Option<Control>,
    /// Who vouches for the title having been in its game, or playable.
    pub vouched: Option<(Stage, Who)>,
}

impl Record {
    /// The record of a session that has not run yet. It says that the
    /// process crashed: what is left if the session never writes its own.
    pub fn new(disc: &Path, info: &DiscInfo, method: Who) -> Self {
        Self {
            disc: disc.to_owned(),
            id: format!("{:08x}", info.title_id),
            title: info.title.clone(),
            release: format!("{:x}-{:08x}", info.version, info.built),
            commit: COMMIT.to_owned(),
            date: today(),
            backend: "unknown".to_owned(),
            method,
            outcome: Outcome::Crashed,
            why: String::new(),
            seconds: 0.0,
            first_picture: None,
            scenes: 0,
            control: None,
            vouched: None,
        }
    }

    /// The session's folder under `out`: the same for the same release.
    pub fn folder(&self, out: &Path) -> PathBuf {
        out.join(format!("{}-{}", self.id, self.release))
    }

    /// The name a record is kept under: an agent's does not replace an
    /// unattended run's.
    pub const fn file(method: Who) -> &'static str {
        match method {
            Who::Unattended => "sweep.json",
            Who::Agent | Who::Person => "session.json",
        }
    }

    /// Reads a record.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Writes the record into its session's folder.
    pub fn write(&self, folder: &Path) -> Result<(), String> {
        let path = folder.join(Self::file(self.method));
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// How far the title got, by the evidence there is.
    pub fn stage(&self) -> Stage {
        match (self.first_picture, self.control.filter(Control::proven), self.vouched) {
            (None, ..) => Stage::Nothing,
            (_, None, _) => Stage::Picture,
            (_, Some(_), None) => Stage::Responds,
            (_, Some(_), Some((stage, _))) => stage,
        }
    }

    /// The run to publish, with this many pictures.
    pub fn run(&self, pictures: u8) -> Run {
        let stage = self.stage();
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
            vouched: self.vouched.filter(|(s, _)| *s == stage).map(|(_, who)| who),
            // A live core plays no movies: a title is playable only when a person played it
            movie: None,
            pictures,
        }
    }
}

/// Rounded, as the rest is noise that makes every batch's file larger.
fn tenths(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

/// Every record under `out`, with its folder, by title.
pub fn all(out: &Path) -> Vec<(PathBuf, Record)> {
    let mut records = Vec::new();
    for folder in std::fs::read_dir(out).into_iter().flatten().flatten().map(|e| e.path()) {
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
pub fn host() -> Host {
    Host {
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        cpu: cpu_model(),
        gpu: gpu_ids(),
    }
}

/// The processor's model, where the host says it.
fn cpu_model() -> String {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = info.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split_once(':'));
    model.map_or_else(|| "unknown".into(), |(_, name)| name.trim().chars().take(80).collect())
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
        let mut r = Record::new(Path::new("/home/someone/Games/A Title.cci"), &info, method);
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
    fn a_vouched_stage_counts_only_with_the_measurement() {
        let mut r = record(Who::Agent);
        r.vouched = Some((Stage::InGame, Who::Agent));
        assert_eq!(r.run(0).stage, Stage::Picture);
        assert_eq!(r.run(0).vouched, None);
        r.control = Some(Control { noise: 0.0, left_right: 20.0, idle_input: 5.0 });
        assert_eq!(r.run(0).stage, Stage::InGame);
    }
}
