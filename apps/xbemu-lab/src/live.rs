//! A live session: commands over a Unix socket in the session's folder,
//! which only this machine's user can reach. The title is paused between
//! requests.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::{Duration, Instant};

use forge_lab::command::{self, Command};
use forge_lab::route::Route;
use serde_json::{Value, json};

use crate::session::Session;

/// The socket's name in the session's folder.
const SOCKET: &str = "socket";
/// The process-ID file beside the socket, for profiling tools.
const PID_FILE: &str = "pid";
/// A session nobody talks to for this long ends.
const IDLE: Duration = Duration::from_secs(15 * 60);
/// A session ends after this long whatever happens.
const LONGEST: Duration = Duration::from_secs(2 * 60 * 60);
/// The longest request, in bytes.
const REQUEST: u64 = 4096;
/// How long a client may take to send its request.
const PATIENCE: Duration = Duration::from_secs(5);

/// Serves requests until one is `quit`, the title ends or nobody asks for
/// anything. The record is written after each.
///
/// # Errors
/// The socket could not be made (its path may be too long: about 100 bytes
/// is the most), or another session has it.
pub fn serve(session: &mut Session, folder: &Path) -> Result<(), String> {
    let path = folder.join(SOCKET);
    if UnixStream::connect(&path).is_ok() {
        return Err("a session of this title is already running".into());
    }
    let _ = std::fs::remove_file(&path);
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    let listener = UnixListener::bind(&path).map_err(fail)?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).map_err(fail)?;
    listener.set_nonblocking(true).map_err(fail)?;
    let pid_path = folder.join(PID_FILE);
    let pid = std::process::id();
    let _ = std::fs::write(&pid_path, format!("{pid}\n"));
    session.pause(true);
    println!("{}", json!({"session": folder, "pid": pid, "commit": session.record.commit}));
    let (start, mut asked) = (Instant::now(), Instant::now());
    while session.running() && asked.elapsed() < IDLE && start.elapsed() < LONGEST {
        let Ok((stream, _)) = listener.accept() else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        let quit = answer(session, folder, &stream).unwrap_or(false);
        asked = Instant::now();
        if quit {
            break;
        }
    }
    let _ = std::fs::remove_file(&pid_path);
    let _ = std::fs::remove_file(&path);
    Ok(())
}

/// Reads and answers one request; whether it was to quit.
fn answer(session: &mut Session, folder: &Path, stream: &UnixStream) -> std::io::Result<bool> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(PATIENCE))?;
    stream.set_write_timeout(Some(PATIENCE))?;
    let mut line = String::new();
    BufReader::new(stream.take(REQUEST)).read_line(&mut line)?;
    let commands = match command::parse(&line) {
        Ok(commands) => commands,
        Err(why) => return reply(stream, &json!({"error": why})).map(|()| false),
    };
    session.pause(false);
    let (mut results, mut quit) = (Vec::new(), false);
    for command in &commands {
        let result = session.execute(command);
        // What follows a command that failed was not meant for what is
        // there now.
        let stop = result.get("error").is_some() || !session.running();
        results.push(result);
        quit = *command == Command::Quit;
        if stop || quit {
            break;
        }
    }
    let view = session.view();
    session.pause(true);
    let route = session.route();
    let counters = session.counters();
    let record = session.record();
    let saved = record.write(folder).and_then(|()| save_route(route.as_ref(), folder));
    let state = json!({
        "results": results,
        "view": view,
        "outcome": record.outcome,
        "why": record.why,
        "stage": record.stage(),
        "route": route.map(|r| r.screens().map(str::to_owned).collect::<Vec<_>>()),
        "seconds": record.seconds,
        "counters": {
            "flips": counters.flips,
            "guest_cpu_ns": counters.guest_cpu_ns,
            "restarts": counters.restarts,
        },
        "error": saved.err(),
    });
    reply(stream, &state).map(|()| quit)
}

/// Writes the route recorded so far beside the record.
fn save_route(route: Option<&Route>, folder: &Path) -> Result<(), String> {
    let Some(route) = route else { return Ok(()) };
    let text = serde_json::to_string(route).map_err(|e| e.to_string())?;
    std::fs::write(folder.join("route.json"), text + "\n").map_err(|e| e.to_string())
}

fn reply(mut stream: &UnixStream, value: &Value) -> std::io::Result<()> {
    writeln!(stream, "{value}")
}

/// Sends a request to the session in `folder`; its answer.
///
/// # Errors
/// There is no such session, or it did not answer.
pub fn ask(folder: &Path, commands: &str) -> Result<String, String> {
    let fail = |e: std::io::Error| format!("no answer from a session in {}: {e}", folder.display());
    let mut stream = UnixStream::connect(folder.join(SOCKET)).map_err(fail)?;
    writeln!(stream, "{}", commands.replace('\n', ";")).map_err(fail)?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer).map_err(fail)?;
    Ok(answer.trim_end().to_owned())
}
