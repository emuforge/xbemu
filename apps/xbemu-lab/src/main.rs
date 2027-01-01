//! The xbemu compatibility lab: runs titles without a window, unattended
//! (`sweep`), interactively (`serve` and `ask`), or in the standalone app for
//! playtesting (`play` and `played`), and makes what is published of them
//! (`pack`). See `README.md`.
#![forbid(unsafe_code)]

#[cfg(unix)]
mod live;
mod picture;
mod profile;
mod record;
mod session;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use forge_lab::batch::{self, Found};
use forge_lab::data::{self, Movie};
use forge_lab::queue::{self, Ended};
use forge_lab::report::{Outcome, Stage, Who};
use forge_lab::route::Route;
use serde::Deserialize;

use record::Record;
use session::{Replay, Session};
use xb_core::CpuBackend;

const USAGE: &str = "usage:
  xbemu-lab identify IMAGE|FOLDER... [--count N]
      identify Xbox disc images (id, release, region, title, filename)
  xbemu-lab list IMAGE|FOLDER...
      list identified titles (id, release, name, path) for harness play
  xbemu-lab sweep IMAGE|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME]
      [--count N] [--cpu CPU] [--out DIR]
      run titles unattended, each in its own process; without --again, those
      this build has not run
  xbemu-lab summary [--out DIR]
      what the sweeps and sessions found, failures grouped by cause
  xbemu-lab play IMAGE --app APP [--state SLOT] [--control SOCKET] [--out DIR]
      launch IMAGE in APP with --play-record and keep the session record
  xbemu-lab played RUN STAGE [--out DIR]
      record how far a human play session got (nothing|picture|responds|in-game|playable)
  xbemu-lab serve IMAGE [--cpu CPU] [--out DIR]
      start a live session, paused between requests; prints folder and pid
  xbemu-lab ask SESSION 'COMMAND; COMMAND...'
      press BUTTONS [HOLD_MS [RUN_MS]] | wait [MS] | settle [MAX_MS [STILL_MS]] |
      save [NAME] | load [NAME] | mark [NAME] | prove [MS] | quit
  xbemu-lab profile IMAGE [--load NAME | --state FILE] [--warmup MS]
      [--seconds N] [--hold BUTTONS] [--cpu CPU] [--out DIR]
      run a headless profiling window and print JSON counters and per-thread CPU
  xbemu-lab replay IMAGE ROUTE [--times N] [--idle SECONDS] [--out DIR]
      follow a session's route.json from a new console, N times one after the
      other, and leave the title alone at its end
  xbemu-lab vouch FILE|SESSION --by agent|person [--out DIR]
      vouch for runs in a JSON file ({\"in-game\": [...], \"playable\": {...}})
      or a single live session folder
  xbemu-lab pack FOLDER --database DIR [--out DIR]
      write what is published of this build's runs to a new folder: a batch
      for results/ and its pictures, for a release; look at them first
  xbemu-lab --version

OUTCOME: running relaunched exited fatal boot-error crashed hung
CPU: auto (the default: translator on Linux x86-64, interpreter elsewhere) kvm translator
DIR is local/lab unless given. It has pictures, savestates and logs of yours,
and stays on this machine; only what pack writes is to be shared.";

/// How much longer than its running time a sweep's process may take.
const GRACE: Duration = Duration::from_secs(40);
/// The longest a sweep runs one title, in seconds.
const LONGEST: u64 = 3600;
/// App record written by `forge-app --play-record`.
const APP_RECORD: &str = "played.json";

/// The command line after the command's name.
struct Args {
    plain: Vec<String>,
    options: BTreeMap<String, String>,
}

impl Args {
    /// Reads `args`, whose options are among `known` and take a value each.
    fn read(args: &[String], known: &[&str]) -> Result<Self, String> {
        let (mut plain, mut options) = (Vec::new(), BTreeMap::new());
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            match arg.strip_prefix("--") {
                None => plain.push(arg.clone()),
                Some(name) if known.contains(&name) => {
                    let value = args.next().ok_or_else(|| format!("--{name} needs a value"))?;
                    options.insert(name.to_owned(), value.clone());
                }
                Some(name) => return Err(format!("unknown option --{name}")),
            }
        }
        Ok(Self { plain, options })
    }

    fn number(&self, name: &str, default: u64, most: u64) -> Result<u64, String> {
        let Some(text) = self.options.get(name) else { return Ok(default) };
        let number = text.parse().ok().filter(|n| (1..=most).contains(n));
        number.ok_or_else(|| format!("--{name} is a number from 1 to {most}"))
    }

    fn number_from_zero(&self, name: &str, default: u64, most: u64) -> Result<u64, String> {
        let Some(text) = self.options.get(name) else { return Ok(default) };
        let number = text.parse().ok().filter(|n| *n <= most);
        number.ok_or_else(|| format!("--{name} is a number from 0 to {most}"))
    }

    fn optional_count(&self) -> Result<Option<usize>, String> {
        if !self.options.contains_key("count") {
            return Ok(None);
        }
        let n = self.number("count", 1, 100_000)?;
        Ok(Some(usize::try_from(n).unwrap_or(usize::MAX)))
    }

    /// The CPU backend `--cpu` names, `auto` unless given.
    fn cpu(&self) -> Result<CpuBackend, String> {
        match self.options.get("cpu").map(String::as_str) {
            None | Some("auto") => Ok(CpuBackend::Auto),
            Some("kvm") => Ok(CpuBackend::Kvm),
            Some("translator") => Ok(CpuBackend::Translator),
            Some(other) => Err(format!("--cpu {other}: auto, kvm or translator")),
        }
    }

    fn out(&self) -> PathBuf {
        self.options.get("out").map_or_else(|| PathBuf::from("local/lab"), PathBuf::from)
    }

    fn one(&self) -> Result<&Path, String> {
        match &self.plain[..] {
            [one] => Ok(Path::new(one)),
            _ => Err("one path is needed".into()),
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let read = |known: &[&str]| Args::read(rest, known);
    let result = match command.as_str() {
        "identify" => read(&["count"]).and_then(|a| identify_cmd(&a)),
        "list" => read(&[]).and_then(|a| list_cmd(&a)),
        "sweep" => {
            read(&["jobs", "seconds", "again", "count", "cpu", "out"]).and_then(|a| sweep(&a))
        }
        "sweep-one" => read(&["seconds", "cpu", "out"]).and_then(|a| sweep_one(&a)),
        "replay" => read(&["times", "idle", "out"]).and_then(|a| replay(&a)),
        "replay-one" => read(&["idle", "out"]).and_then(|a| replay_one(&a)),
        "summary" => read(&["out"]).map(|a| summary(&a.out())),
        "play" => read(&["app", "state", "control", "out"]).and_then(|a| play_cmd(&a)),
        "played" => read(&["out"]).and_then(|a| played_cmd(&a)),
        "serve" => read(&["cpu", "out"]).and_then(|a| serve(&a)),
        "ask" => read(&[]).and_then(|a| ask(&a)),
        "profile" => read(&["load", "state", "warmup", "seconds", "hold", "cpu", "out"])
            .and_then(|a| run_profile_cmd(&a)),
        "vouch" => read(&["by", "out"]).and_then(|a| vouch(&a)),
        "pack" => read(&["database", "out"]).and_then(|a| pack(&a)),
        "--version" | "-V" => {
            println!("xbemu-lab {} ({})", env!("CARGO_PKG_VERSION"), record::COMMIT);
            Ok(())
        }
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command {other}; see xbemu-lab help")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("xbemu-lab: {why}");
            ExitCode::FAILURE
        }
    }
}

/// What a disc image holds. A title that must not be run is an error: every
/// way to run one comes through here.
fn disc_info(disc: &Path) -> Result<xb_core::DiscInfo, String> {
    let info = xb_core::disc_info(disc)?;
    if data::is_blocked("xbox", &format!("{:08x}", info.title_id)) {
        return Err("the lab does not run this title (forge's data::BLOCKED)".into());
    }
    Ok(info)
}

/// The disc images at `path`: itself, or those in the folder and below. Of
/// a split image, the first part.
fn images(path: &Path, found: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    if !path.is_dir() {
        std::fs::metadata(path).map_err(fail)?;
        found.insert(path.to_owned());
        return Ok(());
    }
    for entry in std::fs::read_dir(path).map_err(fail)? {
        let entry = entry.map_err(fail)?;
        let kind = entry.file_type().map_err(fail)?;
        let path = entry.path();
        if kind.is_dir() {
            images(&path, found)?;
        } else if is_image(&path) {
            found.insert(path);
        }
    }
    Ok(())
}

/// Whether a file found in a folder is an image to boot, by its name.
fn is_image(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    let Some((stem, kind)) = name.rsplit_once('.') else { return false };
    let later = stem.rsplit_once('.').and_then(|(_, part)| part.parse().ok()).unwrap_or(1) > 1;
    match kind {
        "cci" => !later,
        "iso" | "xiso" => true,
        _ => false,
    }
}

/// Collects sorted disc images from all positional arguments.
fn collect_images(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut found = BTreeSet::new();
    for path in paths {
        images(Path::new(path), &mut found)?;
    }
    if found.is_empty() {
        return Err("no disc images; name some, or folders of them".into());
    }
    Ok(found.into_iter().collect())
}

/// Evenly selects up to `count` items across `items` so samples span the library.
fn stratify_sample<T>(items: Vec<T>, count: Option<usize>) -> Vec<T> {
    let Some(n) = count else { return items };
    let len = items.len();
    if n >= len || n == 0 {
        return items;
    }
    let indices: BTreeSet<usize> = (0..n).map(|i| i * len / n).collect();
    items
        .into_iter()
        .enumerate()
        .filter_map(|(idx, item)| indices.contains(&idx).then_some(item))
        .collect()
}

fn identify_cmd(args: &Args) -> Result<(), String> {
    let paths = stratify_sample(collect_images(&args.plain)?, args.optional_count()?);
    let mut errors = 0usize;
    for disc in &paths {
        let file = disc.file_name().unwrap_or_default().to_string_lossy();
        match disc_info(disc) {
            Ok(info) => {
                let id = format!("{:08x}", info.title_id);
                let release = format!("{:x}-{:08x}", info.version, info.built);
                println!("{id}\t{release}\t{:08x}\t{}\t{file}", info.region, info.title);
            }
            Err(why) => {
                eprintln!("{file}: {why}");
                errors += 1;
            }
        }
    }
    if errors > 0 && errors == paths.len() {
        return Err(format!("failed to identify all {errors} image(s)"));
    }
    Ok(())
}

fn list_cmd(args: &Args) -> Result<(), String> {
    let paths = collect_images(&args.plain)?;
    let mut seen = BTreeSet::new();
    for disc in paths {
        let Ok(info) = disc_info(&disc) else { continue };
        let id = format!("{:08x}", info.title_id);
        let release = format!("{:x}-{:08x}", info.version, info.built);
        if !seen.insert((id.clone(), release.clone())) {
            continue;
        }
        let title = info.title.replace(['\t', '\n', '\r'], " ");
        println!("{id}\t{release}\t{title}\t{}", disc.display());
    }
    Ok(())
}

fn sweep(args: &Args) -> Result<(), String> {
    let jobs = args.number("jobs", 4, 256)? as usize;
    let seconds = args.number("seconds", 45, LONGEST)?;
    let count = args.optional_count()?;
    let cpu = args.options.get("cpu").cloned();
    args.cpu()?;
    let again = args.options.get("again").map(|name| {
        let outcome = Outcome::ALL.into_iter().find(|o| o.name() == name);
        outcome.ok_or_else(|| format!("{name} is no outcome; see xbemu-lab help"))
    });
    let again = again.transpose()?;
    let out = args.out();
    let paths = stratify_sample(collect_images(&args.plain)?, count);
    let (mut work, mut seen) = (Vec::new(), BTreeMap::new());
    for disc in paths {
        let info = match disc_info(&disc) {
            Ok(info) => info,
            Err(why) => {
                eprintln!("left out: {}: {why}", disc.display());
                continue;
            }
        };
        let record = Record::new(&info, Who::Unattended);
        let folder = record.folder(&out);
        if let Some(first) = seen.insert(folder.clone(), disc.clone()) {
            eprintln!("left out, the same release as {}: {}", first.display(), disc.display());
            seen.insert(folder, first);
            continue;
        }
        let before = Record::read(&folder.join(Record::file(Who::Unattended))).ok();
        let wanted = match again {
            Some(outcome) => before.is_some_and(|r| r.outcome == outcome),
            None => before.is_none_or(|r| r.commit != record.commit),
        };
        if wanted {
            work.push((disc, record, folder));
        }
    }
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let (total, done) = (work.len(), AtomicUsize::new(0));
    println!("{total} titles to run, {jobs} at a time, {seconds} s each");
    queue::each(work, jobs, |(disc, record, folder)| {
        let result = sweep_title(&program, &disc, record, &folder, seconds, cpu.as_deref());
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        match result {
            Ok(r) => {
                let audio = match r.audio_peak {
                    Some(0) => ", silent",
                    Some(_) => "",
                    None => "",
                };
                let black = if r.went_black { ", went-black" } else { "" };
                println!(
                    "[{n}/{total}] {}: {}, {}, {} scenes{audio}{black}",
                    r.title.escape_debug(),
                    r.stage().name(),
                    r.outcome.name(),
                    r.scenes
                );
            }
            Err(why) => eprintln!("[{n}/{total}] {}: {why}", folder.display()),
        }
    });
    summary(&out);
    Ok(())
}

/// Extracts a concise crash or fatal reason from a child subprocess's stderr
/// or session log when the process crashed or timed out.
fn extract_crash_reason(stderr_path: &Path, log_path: &Path) -> String {
    if let Ok(text) = std::fs::read_to_string(stderr_path) {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.contains("panicked at")
                || trimmed.starts_with("xbemu-lab:")
                || trimmed.starts_with("fatal:")
            {
                return trimmed.chars().take(240).collect();
            }
        }
        if let Some(first) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
            return first.chars().take(240).collect();
        }
    }
    if let Ok(text) = std::fs::read_to_string(log_path) {
        for line in text.lines().rev() {
            let trimmed = line.trim();
            if trimmed.contains(" ERROR ") || trimmed.contains("fatal:") {
                return trimmed.chars().take(240).collect();
            }
        }
    }
    String::new()
}

/// Runs one title in its own process and gives its record, which is the
/// process's own unless that failed.
fn sweep_title(
    program: &Path,
    disc: &Path,
    mut record: Record,
    folder: &Path,
    seconds: u64,
    cpu: Option<&str>,
) -> Result<Record, String> {
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    for old in std::fs::read_dir(folder).map_err(|e| e.to_string())?.flatten() {
        let name = old.file_name().to_string_lossy().into_owned();
        if name == "last.jpg" || (name.starts_with("scene") && name.ends_with(".jpg")) {
            let _ = std::fs::remove_file(old.path());
        }
    }
    record.write(folder)?;
    let stderr_path = folder.join("sweep.stderr");
    let errors = std::fs::File::create(&stderr_path).map_err(|e| e.to_string())?;
    let mut command = Command::new(program);
    command
        .arg("sweep-one")
        .arg(disc)
        .args(["--seconds", &seconds.to_string()])
        .args(cpu.map(|cpu| ["--cpu", cpu]).into_iter().flatten())
        .arg("--out")
        .arg(folder)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(errors);
    let ended = queue::supervise(&mut command, Duration::from_secs(seconds) + GRACE)
        .map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(folder.join("sweep-data"));
    record = Record::read(&folder.join(Record::file(Who::Unattended)))?;
    let outcome = match ended {
        Ended::Done => return Ok(record),
        Ended::Crashed => Outcome::Crashed,
        Ended::TimedOut => Outcome::Hung,
    };
    record.outcome = outcome;
    if record.why.is_empty() {
        let extracted = extract_crash_reason(&stderr_path, &folder.join("sweep.log"));
        if !extracted.is_empty() {
            record.why = extracted;
        } else if outcome == Outcome::Hung {
            record.why = format!("wall-clock timeout at {:.1}s", record.seconds);
        }
    }
    record.write(folder)?;
    Ok(record)
}

/// What `sweep` runs in a process of its own, with the session's folder as
/// `--out`.
fn sweep_one(args: &Args) -> Result<(), String> {
    let (disc, folder) = (args.one()?, args.out());
    let info = disc_info(disc)?;
    let record = Record::new(&info, Who::Unattended);
    match Session::boot(disc, record, &folder, "sweep-data", args.cpu()?) {
        Ok(mut session) => {
            session.sweep(Duration::from_secs(args.number("seconds", 45, LONGEST)?));
            // Before the machine stops, in case that fails.
            session.record().write(&folder)?;
            session.shutdown();
            Ok(())
        }
        Err(record) => record.write(&folder),
    }
}

/// What `forge-app --play-record` writes when a human play session ends.
#[derive(Debug, Deserialize)]
struct AppRecord {
    version: String,
    seconds: f64,
    first_picture: Option<f64>,
    held: u64,
    stopped: Option<String>,
}

fn play_cmd(args: &Args) -> Result<(), String> {
    let disc = args.one()?;
    let app = PathBuf::from(args.options.get("app").ok_or("--app is needed")?);
    let info = disc_info(disc)?;
    let mut record = Record::new(&info, Who::Person);
    let folder = record.folder(&args.out());
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let file = folder.join(APP_RECORD);
    if file.exists() {
        std::fs::remove_file(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    }
    println!("xbemu-lab: playing {} ({}) on {}", record.title, record.release, record.commit);
    let mut command = Command::new(&app);
    command.arg(disc).arg("--play-record").arg(&file);
    if let Some(state) = args.options.get("state") {
        command.args(["--state", state]);
    }
    if let Some(socket) = args.options.get("control") {
        command.arg(format!("--control={socket}"));
    }
    let status = command.status().map_err(|e| format!("{}: {e}", app.display()))?;
    apply_app_record(&mut record, &file, status.success(), record::COMMIT)?;
    record.write(&folder)?;
    let run = record.folder_name();
    let minutes = record.seconds / 60.0;
    let ended = match record.outcome {
        Outcome::Running => "it was still running when the app was closed".to_owned(),
        outcome if record.why.is_empty() => outcome.name().to_owned(),
        outcome => format!("{}: {}", outcome.name(), record.why),
    };
    let picture = if record.first_picture.is_some() { "a picture" } else { "no picture" };
    println!(
        "played {run}: {minutes:.1} minutes, {picture}, held something in {} frames; {ended}",
        record.held
    );
    println!("next: say how far it got (played): nothing, picture, responds, in-game or playable");
    Ok(())
}

fn apply_app_record(
    record: &mut Record,
    file: &Path,
    success: bool,
    lab_commit: &str,
) -> Result<(), String> {
    let Ok(text) = std::fs::read_to_string(file) else {
        record.outcome = Outcome::Crashed;
        record.why =
            if success { "the app wrote no record".into() } else { "the app failed".into() };
        return Ok(());
    };
    let app: AppRecord =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    if let Some(commit) = app.version.rsplit_once('(').map(|(_, c)| c.trim_end_matches(')'))
        && !lab_commit.starts_with(commit)
    {
        return Err(format!(
            "the app is of {commit}, and the lab of {lab_commit}: use the two of one build"
        ));
    }
    record.seconds = app.seconds.clamp(0.0, 86_400.0);
    record.first_picture = app.first_picture.map(|s| s.clamp(0.0, record.seconds));
    record.held = app.held;
    (record.outcome, record.why) = match app.stopped {
        Some(why) => (Outcome::Fatal, why),
        None => (Outcome::Running, String::new()),
    };
    Ok(())
}

fn played_cmd(args: &Args) -> Result<(), String> {
    let [run, stage_name] = &args.plain[..] else {
        return Err("played needs a run and a stage".into());
    };
    played_with_commit(run, stage_name, &args.out(), record::COMMIT)
}

fn played_with_commit(
    run: &str,
    stage_name: &str,
    out: &Path,
    lab_commit: &str,
) -> Result<(), String> {
    let stage = Stage::ALL.into_iter().find(|s| s.name() == stage_name).ok_or_else(|| {
        format!("{stage_name} is no stage: nothing, picture, responds, in-game or playable")
    })?;
    let folder = out.join(run);
    let mut record = Record::read(&folder.join(Record::file(Who::Person)))
        .map_err(|_| format!("{run}: no such run"))?;
    if !record.person {
        return Err(format!("{run} is not a person's session"));
    }
    if record.commit != lab_commit {
        return Err(format!("{run} was played on {}, and this lab is {lab_commit}", record.commit));
    }
    if stage >= Stage::Picture && record.first_picture.is_none() {
        return Err("the app saw no picture of more than one colour".into());
    }
    if stage >= Stage::Responds && record.held == 0 {
        return Err("no button was held while it ran".into());
    }
    record.reached = Some(stage);
    record.write(&folder)?;
    println!("{run}: {}, by a person, on {}", stage.name(), record.commit);
    Ok(())
}

/// Reads and checks a route.
fn read_route(path: &str) -> Result<Route, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let route: Route = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    route.validate().map_err(|e| format!("{path}: {e}")).map(|()| route)
}

/// The longest a route can take, with time to boot and stop.
fn route_limit(route: &Route, idle: u64) -> Duration {
    use forge_lab::route::Step;
    let steps = route.steps.iter().map(|step| match step {
        Step::Screen { within_ms, .. } => *within_ms + 3000,
        Step::Press { hold_ms, .. } => *hold_ms,
        Step::Wait { ms } => *ms,
    });
    Duration::from_millis(steps.sum()) + Duration::from_secs(idle) + GRACE
}

fn replay(args: &Args) -> Result<(), String> {
    let [disc, path] = &args.plain[..] else {
        return Err("an image and a route are needed".into());
    };
    let (times, idle) = (args.number("times", 1, 100)?, args.number("idle", 60, LONGEST)?);
    let route = read_route(path)?;
    let info = disc_info(Path::new(disc))?;
    let record = Record::new(&info, Who::Unattended);
    if (&record.id, &record.release) != (&route.id, &route.release) {
        return Err("the route is another release's".into());
    }
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let replays = record.folder(&args.out()).join("replays");
    let _ = std::fs::remove_dir_all(&replays);
    for n in 1..=times {
        let folder = replays.join(format!("{n:02}"));
        std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        let errors =
            std::fs::File::create(folder.join("replay.stderr")).map_err(|e| e.to_string())?;
        let mut command = Command::new(&program);
        command
            .args(["replay-one", disc, path, "--idle", &idle.to_string(), "--out"])
            .arg(&folder)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(errors);
        let ended =
            queue::supervise(&mut command, route_limit(&route, idle)).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(folder.join("replay-data"));
        let result = std::fs::read_to_string(folder.join("replay.json")).ok();
        println!("{n} {ended:?} {}", result.unwrap_or_else(|| "no result".into()));
    }
    Ok(())
}

/// What `replay` runs in a process of its own, with the run's folder as
/// `--out`.
fn replay_one(args: &Args) -> Result<(), String> {
    let [disc, path] = &args.plain[..] else {
        return Err("an image and a route are needed".into());
    };
    let (folder, route) = (args.out(), read_route(path)?);
    let info = disc_info(Path::new(disc))?;
    let write = |outcome: Outcome, why: &str, replay: Option<&Replay>| {
        let result = serde_json::json!({"outcome": outcome, "why": why, "replay": replay});
        std::fs::write(folder.join("replay.json"), result.to_string()).map_err(|e| e.to_string())
    };
    match Session::boot(
        Path::new(disc),
        Record::new(&info, Who::Unattended),
        &folder,
        "replay-data",
        CpuBackend::Auto,
    ) {
        Ok(mut session) => {
            let idle = Duration::from_secs(args.number("idle", 60, LONGEST)?);
            let replay = session.replay(&route, idle)?;
            let record = session.record();
            write(record.outcome, &record.why, Some(&replay))?;
            session.shutdown();
            Ok(())
        }
        Err(record) => write(record.outcome, &record.why, None),
    }
}

fn summary(out: &Path) {
    let records = record::all(out);
    let mut stages: BTreeMap<(Stage, &str), usize> = BTreeMap::new();
    let mut causes: BTreeMap<(&str, String), Vec<&str>> = BTreeMap::new();
    let (mut audible, mut silent, mut went_black) = (0usize, 0usize, 0usize);
    let mut fps_samples: Vec<f64> = Vec::new();
    for (_, r) in &records {
        *stages.entry((r.stage(), r.method.name())).or_default() += 1;
        if r.went_black {
            went_black += 1;
        }
        if let Some(peak) = r.audio_peak {
            if peak > 0 {
                audible += 1;
            } else {
                silent += 1;
            }
        }
        if r.outcome == Outcome::Running
            && let Some(fps) = r.avg_fps
        {
            fps_samples.push(fps);
        }
        if r.outcome != Outcome::Running {
            let why = match r.outcome {
                Outcome::Fatal | Outcome::BootError | Outcome::Crashed | Outcome::Hung => {
                    forge_lab::report::signature(&r.why)
                }
                Outcome::Relaunched => "did nothing but restart".to_owned(),
                _ => String::new(),
            };
            causes.entry((r.outcome.name(), why)).or_default().push(&r.title);
        } else if r.first_picture.is_none() {
            causes
                .entry((r.outcome.name(), "running without a picture".to_owned()))
                .or_default()
                .push(&r.title);
        }
    }
    println!("{} sessions in {}", records.len(), out.display());
    for ((stage, method), n) in stages.iter().rev() {
        println!("{n:5}  {} ({method})", stage.name());
    }
    if audible + silent > 0 {
        println!("audio: {audible} audible, {silent} silent");
    }
    if went_black > 0 {
        println!("went-black: {went_black}");
    }
    if !fps_samples.is_empty() {
        fps_samples.sort_by(f64::total_cmp);
        let median = fps_samples[fps_samples.len() / 2];
        println!("median avg_fps (running): {median:.1}");
    }
    let mut causes: Vec<_> = causes.into_iter().collect();
    causes.sort_by_key(|(_, titles)| std::cmp::Reverse(titles.len()));
    if !causes.is_empty() {
        println!("ended early or no picture, by cause:");
    }
    for ((outcome, why), titles) in causes {
        let some: Vec<String> =
            titles.iter().take(3).map(|t| t.escape_debug().to_string()).collect();
        println!("{:5}  {outcome} {why} ({})", titles.len(), some.join(", "));
    }
}

#[cfg(unix)]
fn serve(args: &Args) -> Result<(), String> {
    let disc = args.one()?;
    let info = disc_info(disc)?;
    let record = Record::new(&info, Who::Agent);
    let folder = record.folder(&args.out());
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    match Session::boot(disc, record, &folder, "data", args.cpu()?) {
        Ok(mut session) => {
            let served = live::serve(&mut session, &folder);
            session.shutdown();
            served
        }
        Err(record) => {
            record.write(&folder)?;
            Err(format!("the title did not boot: {}", record.why))
        }
    }
}

#[cfg(unix)]
fn ask(args: &Args) -> Result<(), String> {
    let [folder, commands] = &args.plain[..] else {
        return Err("a session's folder and its commands are needed".into());
    };
    println!("{}", live::ask(Path::new(folder), commands)?);
    Ok(())
}

#[cfg(not(unix))]
fn serve(_: &Args) -> Result<(), String> {
    Err("live sessions need a Unix host for now".into())
}

#[cfg(not(unix))]
fn ask(_: &Args) -> Result<(), String> {
    Err("live sessions need a Unix host for now".into())
}

fn run_profile_cmd(args: &Args) -> Result<(), String> {
    let disc = args.one()?;
    let info = disc_info(disc)?;
    let record = Record::new(&info, Who::Agent);
    let folder = record.folder(&args.out());
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;

    let state = profile::resolve_state(
        &folder,
        args.options.get("load").map(String::as_str),
        args.options.get("state").map(String::as_str),
    )?;
    let warmup = Duration::from_millis(args.number_from_zero("warmup", 1000, 120_000)?);
    let seconds = Duration::from_secs(args.number("seconds", 7, LONGEST)?);
    let hold_buttons: Vec<&str> = args
        .options
        .get("hold")
        .map(|s| s.split('+').filter(|p| !p.is_empty()).collect())
        .unwrap_or_default();
    let hold = session::pad_of(&hold_buttons)
        .ok_or_else(|| format!("unknown button in --hold {hold_buttons:?}"))?;

    let cfg = profile::ProfileConfig { state, warmup, seconds, hold };
    match Session::boot(disc, record, &folder, "data", args.cpu()?) {
        Ok(mut session) => {
            let report = profile::run_profile(&mut session, &cfg);
            session.shutdown();
            let report = report?;
            let json = serde_json::to_string(&report).map_err(|e| e.to_string())?;
            println!("{json}");
            Ok(())
        }
        Err(record) => Err(format!("the title did not boot: {}", record.why)),
    }
}

/// Batch JSON vouch payload used by `./harness vouch xbemu FILE --by ...`.
#[derive(Debug, Default, Deserialize)]
struct VouchFile {
    #[serde(rename = "in-game", default)]
    in_game: Vec<String>,
    #[serde(default)]
    playable: BTreeMap<String, Movie>,
}

fn vouch(args: &Args) -> Result<(), String> {
    let target = args.one()?;
    let who = match args.options.get("by").map(String::as_str) {
        Some("agent") => Who::Agent,
        Some("person") => Who::Person,
        _ => return Err("--by agent or --by person is needed".into()),
    };
    if target.is_dir() {
        return vouch_session_dir(target, who);
    }
    vouch_file(target, who, &args.out(), record::COMMIT)
}

fn vouch_session_dir(folder: &Path, who: Who) -> Result<(), String> {
    if folder.join("socket").exists() {
        return Err("end the session first (quit): it writes the same record".into());
    }
    let mut record = Record::read(&folder.join(Record::file(Who::Agent)))?;
    if !record.control.is_some_and(|c| c.proven()) {
        return Err("the session has no proof that input reaches the title (prove)".into());
    }
    record.vouched = Some((Stage::InGame, who));
    record.write(folder)?;
    println!("{}: {}", record.title.escape_debug(), record.stage().name());
    Ok(())
}

fn vouch_file(file: &Path, who: Who, out: &Path, lab_commit: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let payload: VouchFile =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut updated = 0usize;
    for run in payload.in_game {
        let folder = out.join(&run);
        let mut record = load_run_for_vouch(&folder)?;
        if record.commit != lab_commit {
            return Err(format!("{run}: record is of {}, lab is {lab_commit}", record.commit));
        }
        if !record.control.is_some_and(|c| c.proven()) {
            return Err(format!("{run}: no proven control measurement"));
        }
        record.vouched = Some((Stage::InGame, who));
        record.write(&folder)?;
        updated += 1;
    }
    for (run, movie) in payload.playable {
        let folder = out.join(&run);
        let mut record = load_run_for_vouch(&folder)?;
        if record.commit != lab_commit {
            return Err(format!("{run}: record is of {}, lab is {lab_commit}", record.commit));
        }
        if !record.control.is_some_and(|c| c.proven()) {
            return Err(format!("{run}: no proven control measurement"));
        }
        record.movie = Some(movie);
        record.vouched = Some((Stage::Playable, who));
        record.write(&folder)?;
        updated += 1;
    }
    println!("vouched {updated} run(s) by {}", who.name());
    Ok(())
}

fn load_run_for_vouch(folder: &Path) -> Result<Record, String> {
    if folder.join("socket").exists() {
        return Err(format!("{}: end the session first (quit)", folder.display()));
    }
    let session = folder.join(Record::file(Who::Agent));
    if session.is_file() {
        return Record::read(&session);
    }
    Record::read(&folder.join(Record::file(Who::Unattended)))
}

/// The pictures to publish of a sweep, as forge chooses them.
fn pictures(folder: &Path) -> Vec<PathBuf> {
    let all: Vec<PathBuf> = (0..)
        .map(|n| folder.join(format!("scene{n:02}.jpg")))
        .take_while(|path| path.is_file())
        .collect();
    all[data::chosen(all.len())].to_vec()
}

fn pack(args: &Args) -> Result<(), String> {
    let to = args.one()?;
    let db_dir = args
        .options
        .get("database")
        .ok_or("--database is needed: it says whose pictures are not shown")?;
    pack_with_commit(to, Path::new(db_dir), &args.out(), record::COMMIT)
}

fn pack_with_commit(to: &Path, db_dir: &Path, out: &Path, commit: &str) -> Result<(), String> {
    let db = data::load(db_dir).map_err(|wrong| wrong.join("\n"))?;
    if db.emulator.id != "xbemu" || db.emulator.system != "xbox" {
        return Err(format!(
            "database {} is for {} ({}), expected xbemu (xbox)",
            db_dir.display(),
            db.emulator.id,
            db.emulator.system
        ));
    }
    let hidden: BTreeSet<String> =
        db.titles.into_values().filter(|t| !t.pictures).map(|t| t.id).collect();
    let (mut found, mut other) = (Vec::new(), 0);
    for (folder, record) in record::all(out) {
        if record.commit != commit || data::is_blocked("xbox", &record.id) {
            other += 1;
            continue;
        }
        let shown = record.method == Who::Unattended && !hidden.contains(&record.id);
        let pictures = if shown { pictures(&folder) } else { Vec::new() };
        found.push(Found { run: record.run(0), pictures });
    }
    let (emulator, repository) = ("xbemu", "emuforge/xbemu-compatibility");
    let batch = batch::write(to, emulator, repository, commit, record::host(), found)?;
    println!(
        "{}: {} runs, {} MB of pictures; {other} records of other builds left out",
        to.join(&batch.id).display(),
        batch.runs.len(),
        batch.media.as_ref().map_or(0, |media| media.bytes >> 20)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_lab::picture::Control;
    use xb_core::DiscInfo;

    fn sample_info() -> DiscInfo {
        DiscInfo {
            title: "Sample Title".into(),
            title_id: 0x4D53_0004,
            version: 1,
            region: 1,
            built: 0x3C00_0000,
        }
    }

    #[test]
    fn a_folder_gives_its_images_and_only_the_first_part_of_a_split_one() {
        for name in ["a.cci", "a.1.CCI", "Mr. X.cci", "a.iso", "a.xiso"] {
            assert!(is_image(Path::new(name)), "{name}");
        }
        for name in ["a.2.cci", "default.xbe", "cci", "a.tbn"] {
            assert!(!is_image(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn a_sweep_with_many_pictures_gives_the_first_the_last_and_some_between() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-pictures-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in 0..20 {
            std::fs::write(dir.join(format!("scene{n:02}.jpg")), "").unwrap();
        }
        let chosen = pictures(&dir);
        assert_eq!(chosen.len(), data::SHOWN);
        assert!(chosen[0].ends_with("scene10.jpg") && chosen[1].ends_with("scene11.jpg"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unknown_option_or_a_number_out_of_range_is_refused() {
        let args = |list: &[&str]| {
            Args::read(&list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(), &["jobs"])
        };
        assert!(args(&["--job", "1"]).is_err() && args(&["--jobs"]).is_err());
        assert_eq!(args(&["x", "--jobs", "3"]).unwrap().number("jobs", 1, 9), Ok(3));
        assert!(args(&["--jobs", "0"]).unwrap().number("jobs", 1, 9).is_err());
    }

    #[test]
    fn stratified_sampling_spans_the_list_evenly() {
        let items: Vec<usize> = (0..100).collect();
        let sample = stratify_sample(items, Some(5));
        assert_eq!(sample, vec![0, 20, 40, 60, 80]);
    }

    #[test]
    fn crash_reason_prefers_panic_line_then_log_error() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-crash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stderr = dir.join("sweep.stderr");
        let log = dir.join("sweep.log");
        std::fs::write(&stderr, "note\nthread 'main' panicked at foo.rs:42: boom\n").unwrap();
        std::fs::write(&log, "[ 1.000] ERROR core: fatal: bad\n").unwrap();
        assert!(extract_crash_reason(&stderr, &log).contains("panicked at foo.rs:42"));

        std::fs::write(&stderr, "").unwrap();
        assert!(extract_crash_reason(&stderr, &log).contains("fatal: bad"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_vouch_updates_in_game_and_refuses_missing_proof() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-vouch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let commit = "0123456789ab";
        let mut r = Record::with_commit(&sample_info(), Who::Agent, commit);
        r.first_picture = Some(1.5);
        r.outcome = Outcome::Running;
        let run_dir = r.folder(&dir);
        std::fs::create_dir_all(&run_dir).unwrap();
        r.write(&run_dir).unwrap();

        let vouch_json = dir.join("vouch.json");
        std::fs::write(&vouch_json, format!(r#"{{"in-game": ["{}"]}}"#, r.folder_name())).unwrap();
        assert!(vouch_file(&vouch_json, Who::Agent, &dir, commit).is_err());

        r.control = Some(Control { noise: 0.0, left_right: 20.0, idle_input: 5.0 });
        r.write(&run_dir).unwrap();
        vouch_file(&vouch_json, Who::Agent, &dir, commit).unwrap();

        let after = Record::read(&run_dir.join(Record::file(Who::Agent))).unwrap();
        assert_eq!(after.stage(), Stage::InGame);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn played_validates_evidence_against_app_record() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-played-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let commit = "0123456789ab";
        let mut r = Record::with_commit(&sample_info(), Who::Person, commit);
        let run_dir = r.folder(&dir);
        std::fs::create_dir_all(&run_dir).unwrap();
        let app_rec = run_dir.join(APP_RECORD);
        std::fs::write(
            &app_rec,
            r#"{"version":"xbemu 0.1.7 (0123456789ab)","seconds":42.0,"first_picture":2.0,"held":15,"stopped":null}"#,
        )
        .unwrap();
        apply_app_record(&mut r, &app_rec, true, commit).unwrap();
        r.write(&run_dir).unwrap();

        played_with_commit(&r.folder_name(), "in-game", &dir, commit).unwrap();
        let after = Record::read(&run_dir.join(Record::file(Who::Person))).unwrap();
        assert_eq!(after.stage(), Stage::InGame);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_refuses_dirty_commits_and_wrong_database_system() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = dir.join("db");
        let out = dir.join("lab");
        let to = dir.join("batch");
        std::fs::create_dir_all(db.join("results")).unwrap();
        std::fs::write(
            db.join("emulator.json"),
            r#"{"schema":1,"id":"dcemu","system":"dreamcast","system_name":"Dreamcast","about":"x","source":"emuforge/dcemu","docs":"/dcemu/","media":"/dcemu-compatibility/"}"#,
        )
        .unwrap();
        std::fs::write(db.join("titles.json"), "[]").unwrap();

        let err = pack_with_commit(&to, &db, &out, "0123456789ab").unwrap_err();
        assert!(err.contains("expected xbemu (xbox)"), "{err}");

        std::fs::write(
            db.join("emulator.json"),
            r#"{"schema":1,"id":"xbemu","system":"xbox","system_name":"Xbox","about":"x","source":"emuforge/xbemu","docs":"/xbemu/","media":"/xbemu-compatibility/"}"#,
        )
        .unwrap();
        let mut r = Record::with_commit(&sample_info(), Who::Unattended, "0123456789ab-dirty");
        r.outcome = Outcome::Running;
        r.first_picture = Some(1.0);
        let run_dir = r.folder(&out);
        std::fs::create_dir_all(&run_dir).unwrap();
        r.write(&run_dir).unwrap();

        let err = pack_with_commit(&to, &db, &out, "0123456789ab-dirty").unwrap_err();
        assert!(err.contains("local changes"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
