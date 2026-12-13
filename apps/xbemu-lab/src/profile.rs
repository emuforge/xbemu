//! Headless profiling and Linux `/proc/self/task` per-thread CPU accounting.
//!
//! Works without `perf` permissions and compiles on every platform (per-thread
//! `/proc` breakdown is populated on Linux and `None` elsewhere).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;
use xb_core::PadState;

use crate::session::Session;

/// Linux `/proc/*/stat` `utime`/`stime` tick rate (`USER_HZ`, fixed at 100 Hz
/// by the Linux kernel ABI).
#[cfg(target_os = "linux")]
const PROC_TICKS_PER_SEC: f64 = 100.0;

/// Options for one `xbemu-lab profile` capture.
pub struct ProfileConfig {
    /// Optional savestate file to load before warmup, plus optional `files/`
    /// cache store directory.
    pub state: Option<(PathBuf, Option<PathBuf>)>,
    /// Unmeasured warmup time before sampling begins.
    pub warmup: Duration,
    /// Measured sampling window.
    pub seconds: Duration,
    /// Controller input held throughout warmup and sampling.
    pub hold: PadState,
}

/// CPU time attributed to one thread name (`comm`) over the sampling window.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ThreadCpu {
    /// OS thread name (`comm`), aggregated across workers sharing a name.
    pub comm: String,
    /// User + kernel CPU time consumed during the window, in milliseconds.
    pub cpu_ms: f64,
    /// Percentage of one host CPU core (`100.0` = one full core).
    pub cpu_pct: f64,
}

/// Process-wide and per-thread CPU breakdown from `/proc/self/task`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProcReport {
    /// Measured wall duration, in seconds.
    pub elapsed_s: f64,
    /// Total process CPU time across all threads, in milliseconds.
    pub total_cpu_ms: f64,
    /// Total process CPU utilization as percentage of one host core.
    pub total_cpu_pct: f64,
    /// Per-thread-name breakdown, sorted from hottest to coldest.
    pub threads: Vec<ThreadCpu>,
}

/// Machine-readable result printed by `xbemu-lab profile`.
#[derive(Clone, Debug, Serialize)]
pub struct ProfileReport {
    /// Title name from the XBE certificate.
    pub title: String,
    /// Hex title ID (`8` lowercase hex digits).
    pub id: String,
    /// Short git commit hash of this build.
    pub commit: String,
    /// Active CPU backend name.
    pub cpu_backend: String,
    /// Session outcome after the window (`running`, `fatal`, `exited`, ...).
    pub outcome: String,
    /// Optional failure/exit detail.
    pub why: String,
    /// Actual measured wall duration, in seconds.
    pub seconds: f64,
    /// Frames flipped by the title during the window.
    pub flips: u64,
    /// Average flips per second over the window.
    pub flips_per_s: f64,
    /// In-process `XLaunchNewImage` restarts during the window.
    pub restarts: u32,
    /// Host CPU time used by the `guest-cpu` thread, in milliseconds.
    pub guest_cpu_ms: f64,
    /// `guest-cpu` thread utilization as percentage of one host core.
    pub guest_cpu_pct: f64,
    /// `guest-cpu` milliseconds per flipped frame, if at least one frame flipped.
    pub cpu_ms_per_frame: Option<f64>,
    /// Per-thread CPU breakdown on Linux (`/proc/self/task`).
    pub proc: Option<ProcReport>,
}

/// Resolves `--load NAME` or `--state PATH` into `(state_file, optional_files_store)`.
///
/// Automatically locates a sibling `files/` directory next to the `.state` file
/// (used by both `forge-app` savestate slots and `xbemu-lab` sessions).
///
/// # Errors
/// Both `--load` and `--state` were passed, or the target state file does not exist.
pub fn resolve_state(
    folder: &Path,
    load: Option<&str>,
    state: Option<&str>,
) -> Result<Option<(PathBuf, Option<PathBuf>)>, String> {
    let path = match (load, state) {
        (Some(_), Some(_)) => return Err("pass either --load or --state, not both".into()),
        (Some(name), None) => folder.join(format!("{name}.state")),
        (None, Some(path)) => PathBuf::from(path),
        (None, None) => return Ok(None),
    };
    if !path.is_file() {
        return Err(format!("savestate not found: {}", path.display()));
    }
    let store = path.parent().map(|dir| dir.join("files")).filter(|dir| dir.is_dir());
    Ok(Some((path, store)))
}

/// Runs a headless profiling capture on `session`.
///
/// # Errors
/// Loading the requested savestate failed.
pub fn run_profile(session: &mut Session, cfg: &ProfileConfig) -> Result<ProfileReport, String> {
    if let Some((path, store)) = &cfg.state {
        session.load_state_file(path, store.as_deref())?;
    }
    if !cfg.warmup.is_zero() {
        session.run_window(cfg.warmup, cfg.hold);
    }

    let before_counters = session.counters();
    let before_proc = sample_self_threads();
    let t0 = Instant::now();
    session.run_window(cfg.seconds, cfg.hold);
    let elapsed = t0.elapsed();
    let after_proc = sample_self_threads();
    let after_counters = session.counters();

    let elapsed_s = elapsed.as_secs_f64().max(1e-9);
    let flips = after_counters.flips.saturating_sub(before_counters.flips);
    let guest_cpu_ns = after_counters.guest_cpu_ns.saturating_sub(before_counters.guest_cpu_ns);
    let restarts = after_counters.restarts.saturating_sub(before_counters.restarts);
    let guest_cpu_ms = guest_cpu_ns as f64 / 1e6;
    let guest_cpu_pct = (guest_cpu_ns as f64 / 1e9 / elapsed_s) * 100.0;
    let flips_per_s = flips as f64 / elapsed_s;
    let cpu_ms_per_frame = (flips > 0).then(|| round2(guest_cpu_ms / flips as f64));
    let proc = match (before_proc, after_proc) {
        (Some(b), Some(a)) => Some(diff_proc_threads(&b, &a, elapsed_s)),
        _ => None,
    };

    let record = session.record();
    Ok(ProfileReport {
        title: record.title.clone(),
        id: record.id.clone(),
        commit: record.commit.clone(),
        cpu_backend: record.backend.clone(),
        outcome: record.outcome.name().to_owned(),
        why: record.why.clone(),
        seconds: round3(elapsed_s),
        flips,
        flips_per_s: round2(flips_per_s),
        restarts,
        guest_cpu_ms: round2(guest_cpu_ms),
        guest_cpu_pct: round2(guest_cpu_pct),
        cpu_ms_per_frame,
        proc,
    })
}

/// Parses one `/proc/<pid>/task/<tid>/stat` line into `(comm, utime, stime)`.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_stat_line(text: &str) -> Option<(String, u64, u64)> {
    let lparen = text.find('(')?;
    let rparen = text.rfind(')')?;
    if rparen <= lparen {
        return None;
    }
    let comm = text[lparen + 1..rparen].to_owned();
    let rest: Vec<&str> = text.get(rparen + 2..)?.split_whitespace().collect();
    let utime: u64 = rest.get(11)?.parse().ok()?;
    let stime: u64 = rest.get(12)?.parse().ok()?;
    Some((comm, utime, stime))
}

#[cfg(target_os = "linux")]
fn sample_self_threads() -> Option<BTreeMap<u32, (String, u64)>> {
    let mut out = BTreeMap::new();
    let entries = std::fs::read_dir("/proc/self/task").ok()?;
    for entry in entries.flatten() {
        let Ok(tid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let path = entry.path();
        let Ok(stat) = std::fs::read_to_string(path.join("stat")) else {
            continue;
        };
        let Some((stat_comm, utime, stime)) = parse_proc_stat_line(&stat) else {
            continue;
        };
        let comm = std::fs::read_to_string(path.join("comm"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or(stat_comm);
        out.insert(tid, (comm, utime.saturating_add(stime)));
    }
    Some(out)
}

#[cfg(not(target_os = "linux"))]
fn sample_self_threads() -> Option<BTreeMap<u32, (String, u64)>> {
    None
}

#[cfg(any(target_os = "linux", test))]
fn diff_proc_threads(
    before: &BTreeMap<u32, (String, u64)>,
    after: &BTreeMap<u32, (String, u64)>,
    elapsed_s: f64,
) -> ProcReport {
    #[cfg(not(target_os = "linux"))]
    const PROC_TICKS_PER_SEC: f64 = 100.0;

    let elapsed_s = elapsed_s.max(1e-9);
    let mut by_comm: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_ticks: u64 = 0;
    for (tid, (comm, ticks_after)) in after {
        let ticks_before = before.get(tid).map_or(0, |(_, t)| *t);
        let delta = ticks_after.saturating_sub(ticks_before);
        total_ticks = total_ticks.saturating_add(delta);
        *by_comm.entry(comm.clone()).or_default() += delta;
    }

    let mut threads: Vec<ThreadCpu> = by_comm
        .into_iter()
        .map(|(comm, ticks)| {
            let cpu_s = ticks as f64 / PROC_TICKS_PER_SEC;
            ThreadCpu {
                comm,
                cpu_ms: round2(cpu_s * 1000.0),
                cpu_pct: round2((cpu_s / elapsed_s) * 100.0),
            }
        })
        .collect();
    threads.sort_by(|a, b| {
        b.cpu_ms
            .partial_cmp(&a.cpu_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.comm.cmp(&b.comm))
    });

    let total_s = total_ticks as f64 / PROC_TICKS_PER_SEC;
    ProcReport {
        elapsed_s: round3(elapsed_s),
        total_cpu_ms: round2(total_s * 1000.0),
        total_cpu_pct: round2((total_s / elapsed_s) * 100.0),
        threads,
    }
}

#[cfg(not(any(target_os = "linux", test)))]
fn diff_proc_threads(
    _before: &BTreeMap<u32, (String, u64)>,
    _after: &BTreeMap<u32, (String, u64)>,
    elapsed_s: f64,
) -> ProcReport {
    ProcReport {
        elapsed_s: round3(elapsed_s),
        total_cpu_ms: 0.0,
        total_cpu_pct: 0.0,
        threads: Vec::new(),
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_stat_parser_handles_spaces_and_parentheses_in_comm() {
        let line =
            "99 (hle.render (vk)) S 1 99 99 0 -1 4194304 1 0 0 0 120 30 0 0 20 0 4 0 500 0 0";
        assert_eq!(parse_proc_stat_line(line), Some(("hle.render (vk)".into(), 120, 30)));
        assert_eq!(parse_proc_stat_line("malformed line"), None);
    }

    #[test]
    fn proc_thread_diff_aggregates_workers_and_sorts_hottest_first() {
        let before = BTreeMap::from([
            (1, ("guest-cpu".into(), 100)),
            (2, ("pipe-worker".into(), 10)),
            (3, ("pipe-worker".into(), 20)),
        ]);
        let after = BTreeMap::from([
            (1, ("guest-cpu".into(), 300)),
            (2, ("pipe-worker".into(), 60)),
            (3, ("pipe-worker".into(), 70)),
            (4, ("hle-pb".into(), 40)),
        ]);
        let report = diff_proc_threads(&before, &after, 4.0);
        assert_eq!(report.total_cpu_pct, 85.0);
        assert_eq!(report.threads[0].comm, "guest-cpu");
        assert_eq!(report.threads[0].cpu_pct, 50.0);
        assert_eq!(report.threads[1].comm, "pipe-worker");
        assert_eq!(report.threads[1].cpu_pct, 25.0);
        assert_eq!(report.threads[2].comm, "hle-pb");
        assert_eq!(report.threads[2].cpu_pct, 10.0);
    }

    #[test]
    fn resolve_state_discovers_sibling_files_store_and_rejects_ambiguous_flags() {
        let dir = std::env::temp_dir().join(format!("xbemu-lab-prof-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("files")).unwrap();
        let slot = dir.join("slot0.state");
        std::fs::write(&slot, b"stub").unwrap();

        assert!(resolve_state(&dir, Some("slot0"), Some(slot.to_str().unwrap())).is_err());
        let (path, store) =
            resolve_state(&dir, None, Some(slot.to_str().unwrap())).unwrap().unwrap();
        assert_eq!(path, slot);
        assert_eq!(store, Some(dir.join("files")));

        let (loaded, store2) = resolve_state(&dir, Some("slot0"), None).unwrap().unwrap();
        assert_eq!(loaded, slot);
        assert_eq!(store2, Some(dir.join("files")));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
