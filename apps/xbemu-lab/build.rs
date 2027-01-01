//! Records the commit the lab is built from (`LAB_COMMIT`): 12 digits, with
//! `-dirty` when the sources differ from it. Reports name the build they
//! are about, and only one that can be built again is worth reporting.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    String::from_utf8(out.stdout).ok().map(|s| s.trim().to_owned())
}

fn main() {
    // Commits and checkouts, and everything the emulator is built from.
    for git_path in ["HEAD", "index", "logs/HEAD"] {
        if let Some(path) = git(&["rev-parse", "--path-format=absolute", "--git-path", git_path]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(sym) = git(&["symbolic-ref", "-q", "HEAD"])
        && let Some(ref_path) = git(&["rev-parse", "--path-format=absolute", "--git-path", &sym])
    {
        println!("cargo:rerun-if-changed={ref_path}");
    }
    let sources = ["apps", "crates", "Cargo.toml", "Cargo.lock"];
    for source in sources {
        println!("cargo:rerun-if-changed=../../{source}");
    }
    let Some(commit) = git(&["rev-parse", "--short=12", "HEAD"]) else {
        println!("cargo:rustc-env=LAB_COMMIT=000000000000-dirty");
        return;
    };
    let changes: Vec<String> = sources.iter().map(|s| format!(":/{s}")).collect();
    let mut status = vec!["status", "--porcelain", "--"];
    status.extend(changes.iter().map(String::as_str));
    let clean = git(&status).is_some_and(|s| s.is_empty());
    println!("cargo:rustc-env=LAB_COMMIT={commit}{}", if clean { "" } else { "-dirty" });
}
