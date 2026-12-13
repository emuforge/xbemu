#!/usr/bin/env python3
"""Xbox-specific profiling and A/B benchmarking CLI for xbemu.

Builds on `../forge/tools/live_profile.py` and `apps/xbemu-lab`:

    tools/profile.py run IMAGE [--load NAME | --state FILE] [--seconds 7]
        [--warmup 1000] [--hold BUTTONS] [--cpu auto] [--out local/prof]
        [--lab PATH] [--perf | --no-perf] [--freq 250] [--perf-out FILE]
        [--out-json FILE]

    tools/profile.py ab --old OLD_LAB --new NEW_LAB
        (--cases local/profile-cases.json | --image IMAGE [--load NAME | --state FILE])
        [--rounds 3] [--seconds 7] [--warmup 1000] [--hold BUTTONS]
        [--cpu auto] [--out local/prof] [--no-perf] [--out-json FILE]

    tools/profile.py attach (--pid PID | --pid-file PATH | --control SOCKET)
        [--seconds 7] [--freq 250] [--no-perf] [--log FILE]
        [--perf-out FILE] [--out-json FILE]

    tools/profile.py report PERF_DATA [--top 15] [--annotate SYMBOL] [--out-json FILE]

Keep all local manifests, game paths, checkpoints, and raw perf captures in a
git-ignored `local/` directory and never commit them.
"""

import argparse
import json
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

XBOX_THREADS = ("guest-cpu", "hle-pb", "hle.render", "hle.timeline", "apu.frame")


def _load_live_profile(forge_tools=None):
    candidates = []
    if forge_tools:
        candidates.append(Path(forge_tools))
    repo_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            repo_root.parent / "forge" / "tools",
            repo_root / ".." / "forge" / "tools",
        ]
    )
    for folder in candidates:
        if (folder / "live_profile.py").is_file():
            sys.path.insert(0, str(folder.resolve()))
            import live_profile  # type: ignore[import-not-found]

            return live_profile
    raise RuntimeError(
        "could not locate ../forge/tools/live_profile.py; pass --forge-tools DIR "
        "or check out emuforge/forge beside xbemu"
    )


def default_lab_binary():
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "target" / "release" / "xbemu-lab"


def alternating_schedule(rounds):
    """Returns an alternating sequence of `('old'|'new', round_idx)` pairs.

    Even rounds run old then new; odd rounds run new then old, cancelling
    monotonic thermal or boost drift across rounds.
    """
    plan = []
    for idx in range(rounds):
        order = ("old", "new") if idx % 2 == 0 else ("new", "old")
        for label in order:
            plan.append((label, idx))
    return plan


def load_cases_manifest(path):
    """Loads a local JSON list of profiling cases (`[{name, image, ...}]`)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected a non-empty JSON array of cases")
    cases = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict) or "image" not in item:
            raise ValueError(f"{path}[{idx}]: each entry must be an object with 'image'")
        cases.append(
            {
                "name": str(item.get("name") or Path(item["image"]).stem),
                "image": str(item["image"]),
                "load": item.get("load"),
                "state": item.get("state"),
                "hold": item.get("hold"),
                "warmup": item.get("warmup"),
                "seconds": item.get("seconds"),
                "cpu": item.get("cpu"),
                "out": item.get("out"),
            }
        )
    return cases


def build_lab_profile_cmd(lab_bin, case, defaults):
    """Builds the `xbemu-lab profile` argv for a single profiling case."""
    cmd = [str(lab_bin), "profile", str(case["image"])]
    load_name = case.get("load") if case.get("load") is not None else defaults.get("load")
    state_file = case.get("state") if case.get("state") is not None else defaults.get("state")
    if load_name:
        cmd += ["--load", str(load_name)]
    if state_file:
        cmd += ["--state", str(state_file)]
    warmup = case.get("warmup") if case.get("warmup") is not None else defaults.get("warmup")
    if warmup is not None:
        cmd += ["--warmup", str(int(warmup))]
    seconds = case.get("seconds") if case.get("seconds") is not None else defaults.get("seconds")
    if seconds is not None:
        cmd += ["--seconds", str(int(round(float(seconds))))]
    hold = case.get("hold") if case.get("hold") is not None else defaults.get("hold")
    if hold:
        cmd += ["--hold", str(hold)]
    cpu = case.get("cpu") if case.get("cpu") is not None else defaults.get("cpu")
    if cpu:
        cmd += ["--cpu", str(cpu)]
    out_dir = case.get("out") if case.get("out") is not None else defaults.get("out")
    if out_dir:
        cmd += ["--out", str(out_dir)]
    return cmd


def build_ask_command(load_name, hold, warmup_ms, run_ms):
    """Builds a semicolon-separated `xbemu-lab ask` script for live `serve`+`perf` runs."""
    parts = []
    if load_name:
        parts.append(f"load {load_name}")
    total_ms = int(warmup_ms) + int(run_ms)
    if hold:
        parts.append(f"press {hold} {total_ms} 100")
    else:
        parts.append(f"wait {total_ms}")
    return "; ".join(parts)


def run_lab_profile(lab_bin, case, defaults):
    """Runs `xbemu-lab profile` (works everywhere without perf permissions)."""
    cmd = build_lab_profile_cmd(lab_bin, case, defaults)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"xbemu-lab profile failed (exit {res.returncode}): {err}")
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("xbemu-lab profile produced no JSON output")
    return json.loads(lines[-1])


def run_serve_with_perf(
    live_profile,
    lab_bin,
    case,
    defaults,
    freq=250,
    perf_out=None,
    top=15,
):
    """Runs `xbemu-lab serve` + `ask` + `perf` cleanly with guaranteed shutdown."""
    ok, why = live_profile.check_perf_available()
    if not ok:
        raise RuntimeError(why)

    out_dir = case.get("out") or defaults.get("out") or "local/prof"
    cpu = case.get("cpu") or defaults.get("cpu") or "auto"
    load_name = case.get("load") if case.get("load") is not None else defaults.get("load")
    state_file = case.get("state") if case.get("state") is not None else defaults.get("state")
    if state_file and not load_name:
        raise RuntimeError(
            "--state with --perf is not supported directly in serve mode; "
            "pass --no-perf to use `xbemu-lab profile --state`, or save a named checkpoint via `serve`/`ask`"
        )
    warmup_ms = int(case.get("warmup") if case.get("warmup") is not None else defaults.get("warmup", 1000))
    seconds = float(case.get("seconds") if case.get("seconds") is not None else defaults.get("seconds", 7))
    hold = case.get("hold") if case.get("hold") is not None else defaults.get("hold")

    serve_cmd = [str(lab_bin), "serve", str(case["image"]), "--cpu", str(cpu), "--out", str(out_dir)]
    proc = subprocess.Popen(
        serve_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    session_dir = None
    try:
        assert proc.stdout is not None
        handshake_line = proc.stdout.readline()
        if not handshake_line:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"xbemu-lab serve exited before handshake: {stderr.strip()}")
        handshake = json.loads(handshake_line)
        session_dir = Path(handshake["session"])
        pid = int(handshake.get("pid") or proc.pid)

        # Drive the title asynchronously while sampling the steady-state window.
        ask_script = build_ask_command(load_name, hold, warmup_ms, int((seconds + 1.0) * 1000))
        ask_error = []

        def _drive():
            res = subprocess.run(
                [str(lab_bin), "ask", str(session_dir), ask_script],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                ask_error.append((res.stderr or res.stdout).strip())

        driver = threading.Thread(target=_drive, daemon=True)
        driver.start()
        if warmup_ms > 0:
            time.sleep(warmup_ms / 1000.0)

        log_path = session_dir / "agent.log"
        result = live_profile.attach_and_sample(
            pid=pid,
            seconds=seconds,
            freq=freq,
            use_perf=True,
            threads=XBOX_THREADS,
            log_path=log_path if log_path.is_file() else None,
            perf_out=perf_out,
            top=top,
        )
        driver.join(timeout=seconds + 10.0)
        if ask_error:
            result["ask_error"] = ask_error[0]
        result["session"] = str(session_dir)
        result["commit"] = handshake.get("commit", "")
        return result
    finally:
        if session_dir is not None and proc.poll() is None:
            subprocess.run(
                [str(lab_bin), "ask", str(session_dir), "quit"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def query_control_socket(sock_path):
    """Connects to a `forge-app --control` Unix socket, returning `(peer_pid, info_dict)`."""
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("--control Unix sockets are only supported on Unix hosts")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(3.0)
        sock.connect(str(sock_path))
        peer_pid = None
        if hasattr(socket, "SO_PEERCRED"):
            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            peer_pid = struct.unpack("3i", creds)[0]
        sock.sendall(b'{"id":1,"call":"info"}\n')
        data = b""
        while b"\n" not in data:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
        info = {}
        for line in data.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == 1:
                info = msg
                break
        return peer_pid, info


def format_run_summary(live_profile, result):
    lines = []
    if "title" in result:
        lines.append(
            f"Title: {result['title']} ({result.get('id', '')}) | "
            f"backend={result.get('cpu_backend', '?')} | outcome={result.get('outcome', '?')}"
        )
    if "flips_per_s" in result:
        ms_f = result.get("cpu_ms_per_frame")
        ms_s = f", guest_cpu={ms_f:.2f} ms/frame" if ms_f is not None else ""
        lines.append(
            f"Window ({result.get('seconds', 0):.2f}s): "
            f"{result.get('flips', 0)} flips ({result.get('flips_per_s', 0):.1f}/s), "
            f"guest-cpu={result.get('guest_cpu_pct', 0):.1f}%{ms_s}"
        )
    body = live_profile.format_capture(result)
    if body:
        lines.append(body)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Profile and A/B benchmark xbemu.")
    parser.add_argument("--forge-tools", type=Path, help="Path to forge/tools if not at ../forge/tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Profile one disc image or checkpoint headlessly")
    p_run.add_argument("image", type=Path)
    p_run.add_argument("--load", help="Saved checkpoint name in the session folder (e.g. gameplay)")
    p_run.add_argument("--state", type=Path, help="Explicit .state file (e.g. standalone slot0.state)")
    p_run.add_argument("--warmup", type=int, default=1000, help="Warmup duration in ms (default: 1000)")
    p_run.add_argument("--seconds", type=float, default=7.0, help="Sampling duration in seconds (default: 7)")
    p_run.add_argument("--hold", help="Buttons to hold joined by + (e.g. rt)")
    p_run.add_argument("--cpu", default="auto", choices=("auto", "kvm", "translator"))
    p_run.add_argument("--out", type=Path, default=Path("local/prof"))
    p_run.add_argument("--lab", type=Path, default=default_lab_binary(), help="Path to xbemu-lab binary")
    perf_grp = p_run.add_mutually_exclusive_group()
    perf_grp.add_argument("--perf", action="store_true", help="Sample with perf + /proc via serve/ask")
    perf_grp.add_argument("--no-perf", action="store_true", help="Use xbemu-lab profile (/proc + counters only)")
    p_run.add_argument("--freq", type=int, default=250)
    p_run.add_argument("--perf-out", type=Path)
    p_run.add_argument("--top", type=int, default=15)
    p_run.add_argument("--out-json", type=Path)

    p_ab = sub.add_parser("ab", help="Alternating A/B benchmark across two xbemu-lab builds")
    p_ab.add_argument("--old", type=Path, required=True, help="Baseline xbemu-lab binary")
    p_ab.add_argument("--new", type=Path, required=True, help="Candidate xbemu-lab binary")
    src_grp = p_ab.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--cases", type=Path, help="Local JSON manifest of cases (keep in local/)")
    src_grp.add_argument("--image", type=Path, help="Single disc image to compare")
    p_ab.add_argument("--load", help="Default checkpoint name")
    p_ab.add_argument("--state", type=Path, help="Default .state file")
    p_ab.add_argument("--hold", help="Default buttons to hold")
    p_ab.add_argument("--warmup", type=int, default=1000)
    p_ab.add_argument("--seconds", type=float, default=7.0)
    p_ab.add_argument("--rounds", type=int, default=3, help="Alternating rounds per case (default: 3)")
    p_ab.add_argument("--cpu", default="auto", choices=("auto", "kvm", "translator"))
    p_ab.add_argument("--out", type=Path, default=Path("local/prof"))
    p_ab.add_argument("--perf", action="store_true", help="Also record perf samples on each round")
    p_ab.add_argument("--freq", type=int, default=250)
    p_ab.add_argument("--out-json", type=Path)

    p_att = sub.add_parser("attach", help="Attach to a running xbemu window or --control socket")
    tgt = p_att.add_mutually_exclusive_group(required=True)
    tgt.add_argument("--pid", type=int)
    tgt.add_argument("--pid-file", type=Path)
    tgt.add_argument("--control", type=Path, help="forge-app --control Unix socket")
    p_att.add_argument("--seconds", type=float, default=7.0)
    p_att.add_argument("--freq", type=int, default=250)
    p_att.add_argument("--no-perf", action="store_true")
    p_att.add_argument("--log", type=Path)
    p_att.add_argument("--perf-out", type=Path)
    p_att.add_argument("--top", type=int, default=15)
    p_att.add_argument("--out-json", type=Path)

    p_rep = sub.add_parser("report", help="Summarize an existing perf.data file for Xbox threads")
    p_rep.add_argument("perf_data", type=Path)
    p_rep.add_argument("--top", type=int, default=15)
    p_rep.add_argument("--annotate")
    p_rep.add_argument("--out-json", type=Path)

    args = parser.parse_args(argv)
    try:
        live_profile = _load_live_profile(args.forge_tools)
        if args.cmd == "run":
            case = {
                "name": args.image.stem,
                "image": str(args.image),
                "load": args.load,
                "state": str(args.state) if args.state else None,
                "warmup": args.warmup,
                "seconds": args.seconds,
                "hold": args.hold,
                "cpu": args.cpu,
                "out": str(args.out),
            }
            if args.perf:
                res = run_serve_with_perf(
                    live_profile,
                    args.lab,
                    case,
                    {},
                    freq=args.freq,
                    perf_out=args.perf_out,
                    top=args.top,
                )
            else:
                res = run_lab_profile(args.lab, case, {})
            if args.out_json:
                args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(format_run_summary(live_profile, res))
        elif args.cmd == "ab":
            defaults = {
                "load": args.load,
                "state": str(args.state) if args.state else None,
                "hold": args.hold,
                "warmup": args.warmup,
                "seconds": args.seconds,
                "cpu": args.cpu,
                "out": str(args.out),
            }
            cases = (
                load_cases_manifest(args.cases)
                if args.cases
                else [{"name": args.image.stem, "image": str(args.image)}]
            )
            all_results = {}
            for case in cases:
                runs = {"old": [], "new": []}
                for label, r_idx in alternating_schedule(args.rounds):
                    binary = args.old if label == "old" else args.new
                    print(f"[{case['name']}] round {r_idx + 1}/{args.rounds} ({label})...", file=sys.stderr)
                    if args.perf:
                        sample = run_serve_with_perf(
                            live_profile, binary, case, defaults, freq=args.freq
                        )
                    else:
                        sample = run_lab_profile(binary, case, defaults)
                    runs[label].append(sample)
                comp = live_profile.compare_ab(runs["old"], runs["new"])
                all_results[case["name"]] = {"comparison": comp, "old": runs["old"], "new": runs["new"]}
                print(f"\n=== {case['name']} ===")
                print(live_profile.format_ab_table(comp))
            if args.out_json:
                args.out_json.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        elif args.cmd == "attach":
            control_info = None
            pid = args.pid
            if args.pid_file is not None:
                pid = int(args.pid_file.read_text(encoding="ascii").strip())
            elif args.control is not None:
                pid, control_info = query_control_socket(args.control)
                if pid is None:
                    raise RuntimeError("could not obtain peer PID from --control socket (Linux SO_PEERCRED required)")
            res = live_profile.attach_and_sample(
                pid=pid,
                seconds=args.seconds,
                freq=args.freq,
                use_perf=not args.no_perf,
                threads=XBOX_THREADS,
                log_path=args.log,
                perf_out=args.perf_out,
                top=args.top,
            )
            if control_info is not None:
                res["control_info"] = control_info
            if args.out_json:
                args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(format_run_summary(live_profile, res))
        elif args.cmd == "report":
            summary = live_profile.summarize_perf(args.perf_data, threads=XBOX_THREADS, top=args.top)
            res = {"perf": summary}
            if args.annotate:
                res["annotate"] = live_profile.annotate_perf_symbol(args.perf_data, args.annotate)
            if args.out_json:
                args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(live_profile.format_capture(res))
            if args.annotate:
                print(f"\nAnnotate ({args.annotate}):")
                for line in res["annotate"]:
                    print(line)
    except Exception as exc:
        print(f"profile.py: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
