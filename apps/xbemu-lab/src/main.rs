//! The xbemu compatibility lab: runs titles without a window, unattended
//! (`sweep`) or driven by an agent or a person (`serve` and `ask`), and
//! makes what is published of them (`pack`). See `README.md`.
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
use forge_lab::data;
use forge_lab::queue::{self, Ended};
use forge_lab::report::{Outcome, Stage, Who};
use forge_lab::route::Route;

use record::Record;
use session::{Replay, Session};
use xb_core::CpuBackend;

const USAGE: &str = "usage:
  xbemu-lab sweep IMAGE|FOLDER... [--jobs N] [--seconds N] [--again OUTCOME] [--cpu CPU] [--out DIR]
      run titles unattended, each in its own process; without --again, those
      this build has not run
  xbemu-lab summary [--out DIR]
      what the sweeps and sessions found, failures grouped by cause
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
  xbemu-lab vouch SESSION --by agent|person
      say that a live session was seen to reach the game, after a proof
  xbemu-lab pack FOLDER [--database DIR] [--out DIR]
      write what is published of this build's runs to a new folder: a batch
      for results/ and its pictures, for a release; look at them first

OUTCOME: running relaunched exited fatal boot-error crashed hung
CPU: auto (the default: translator on Linux x86-64, interpreter elsewhere) kvm translator
DIR is local/lab unless given. It has pictures, savestates and file names of
yours, and stays on this machine; only what pack writes is to be shared.";

/// How much longer than its running time a sweep's process may take.
const GRACE: Duration = Duration::from_secs(40);
/// The longest a sweep runs one title, in seconds.
const LONGEST: u64 = 3600;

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
        "sweep" => read(&["jobs", "seconds", "again", "cpu", "out"]).and_then(|a| sweep(&a)),
        "sweep-one" => read(&["seconds", "cpu", "out"]).and_then(|a| sweep_one(&a)),
        "replay" => read(&["times", "idle", "out"]).and_then(|a| replay(&a)),
        "replay-one" => read(&["idle", "out"]).and_then(|a| replay_one(&a)),
        "summary" => read(&["out"]).map(|a| summary(&a.out())),
        "serve" => read(&["cpu", "out"]).and_then(|a| serve(&a)),
        "ask" => read(&[]).and_then(|a| ask(&a)),
        "profile" => read(&["load", "state", "warmup", "seconds", "hold", "cpu", "out"])
            .and_then(|a| run_profile_cmd(&a)),
        "vouch" => read(&["by"]).and_then(|a| vouch(&a)),
        "pack" => read(&["database", "out"]).and_then(|a| pack(&a)),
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

fn sweep(args: &Args) -> Result<(), String> {
    let jobs = args.number("jobs", 4, 256)? as usize;
    let seconds = args.number("seconds", 45, LONGEST)?;
    let cpu = args.options.get("cpu").cloned();
    args.cpu()?;
    let again = args.options.get("again").map(|name| {
        let outcome = Outcome::ALL.into_iter().find(|o| o.name() == name);
        outcome.ok_or_else(|| format!("{name} is no outcome; see xbemu-lab help"))
    });
    let again = again.transpose()?;
    let out = args.out();
    let mut paths = BTreeSet::new();
    for path in &args.plain {
        images(Path::new(path), &mut paths)?;
    }
    if paths.is_empty() {
        return Err("no disc images; name some, or folders of them".into());
    }
    let (mut work, mut seen) = (Vec::new(), BTreeMap::new());
    for disc in paths {
        let info = match disc_info(&disc) {
            Ok(info) => info,
            Err(why) => {
                eprintln!("left out: {}: {why}", disc.display());
                continue;
            }
        };
        let record = Record::new(&disc, &info, Who::Unattended);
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
            work.push((record, folder));
        }
    }
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    let (total, done) = (work.len(), AtomicUsize::new(0));
    println!("{total} titles to run, {jobs} at a time, {seconds} s each");
    queue::each(work, jobs, |(record, folder)| {
        let result = sweep_title(&program, record, &folder, seconds, cpu.as_deref());
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        match result {
            Ok(r) => println!(
                "[{n}/{total}] {}: {}, {}, {} scenes",
                r.title.escape_debug(),
                r.stage().name(),
                r.outcome.name(),
                r.scenes
            ),
            Err(why) => eprintln!("[{n}/{total}] {}: {why}", folder.display()),
        }
    });
    summary(&out);
    Ok(())
}

/// Runs one title in its own process and gives its record, which is the
/// process's own unless that failed.
fn sweep_title(
    program: &Path,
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
    let errors = std::fs::File::create(folder.join("sweep.stderr")).map_err(|e| e.to_string())?;
    let mut command = Command::new(program);
    command
        .arg("sweep-one")
        .arg(&record.disc)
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
    record.write(folder)?;
    Ok(record)
}

/// What `sweep` runs in a process of its own, with the session's folder as
/// `--out`.
fn sweep_one(args: &Args) -> Result<(), String> {
    let (disc, folder) = (args.one()?, args.out());
    let info = disc_info(disc)?;
    let record = Record::new(disc, &info, Who::Unattended);
    match Session::boot(record, &folder, "sweep-data", args.cpu()?) {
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
    let record = Record::new(Path::new(disc), &info, Who::Unattended);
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
        Record::new(Path::new(disc), &info, Who::Unattended),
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
    for (_, r) in &records {
        *stages.entry((r.stage(), r.method.name())).or_default() += 1;
        if r.outcome != Outcome::Running {
            let why = match r.outcome {
                Outcome::Fatal | Outcome::BootError => forge_lab::report::signature(&r.why),
                Outcome::Relaunched => "did nothing but restart".to_owned(),
                _ => String::new(),
            };
            causes.entry((r.outcome.name(), why)).or_default().push(&r.title);
        }
    }
    println!("{} sessions in {}", records.len(), out.display());
    for ((stage, method), n) in stages.iter().rev() {
        println!("{n:5}  {} ({method})", stage.name());
    }
    let mut causes: Vec<_> = causes.into_iter().collect();
    causes.sort_by_key(|(_, titles)| std::cmp::Reverse(titles.len()));
    if !causes.is_empty() {
        println!("ended early, by cause:");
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
    let record = Record::new(disc, &info, Who::Agent);
    let folder = record.folder(&args.out());
    std::fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    match Session::boot(record, &folder, "data", args.cpu()?) {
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
    let record = Record::new(disc, &info, Who::Agent);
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
    match Session::boot(record, &folder, "data", args.cpu()?) {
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

fn vouch(args: &Args) -> Result<(), String> {
    let folder = args.one()?;
    let who = match args.options.get("by").map(String::as_str) {
        Some("agent") => Who::Agent,
        Some("person") => Who::Person,
        _ => return Err("--by agent or --by person is needed".into()),
    };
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
    // The titles whose pictures are not shown.
    let hidden: BTreeSet<String> = match args.options.get("database") {
        Some(dir) => {
            let db = data::load(Path::new(dir)).map_err(|wrong| wrong.join("\n"))?;
            db.titles.into_values().filter(|t| !t.pictures).map(|t| t.id).collect()
        }
        None => return Err("--database is needed: it says whose pictures are not shown".into()),
    };
    let (mut found, mut other) = (Vec::new(), 0);
    for (folder, record) in record::all(&args.out()) {
        if record.commit != record::COMMIT || data::is_blocked("xbox", &record.id) {
            other += 1;
            continue;
        }
        let shown = record.method == Who::Unattended && !hidden.contains(&record.id);
        let pictures = if shown { pictures(&folder) } else { Vec::new() };
        // Their number is set when the batch is written
        found.push(Found { run: record.run(0), pictures });
    }
    let (emulator, repository) = ("xbemu", "emuforge/xbemu-compatibility");
    let batch = batch::write(to, emulator, repository, record::COMMIT, record::host(), found)?;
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
}
