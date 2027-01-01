#!/usr/bin/env python3
"""Cluster xbemu-lab sweep results by telemetry signature and diff against a baseline.

Reads an `xbemu-lab sweep` output directory (`<id>-<release>/sweep.json` entries),
groups failing and anomalous titles into actionable buckets, optionally compares
against a baseline sweep directory (`--compare`), prints a concise Markdown
summary to stdout, and optionally writes structured JSON via `--out`.

Uses only the Python 3 standard library. Run with `python3 -B` to avoid leaving
`__pycache__` inside the repository.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EARLY_BLACK_CUTOFF_SECS = 15.0
HIGH_CPU_PCT = 90.0


def normalize_signature(why: str) -> str:
    """Collapse hex addresses and numbers so identical failure causes group together."""
    text = why.strip()
    if not text:
        return "(no reason)"
    text = re.sub(r"0x[0-9a-fA-F]+", "0xX", text)
    text = re.sub(r"\b[0-9a-fA-F]{8}\b", "HEX8", text)
    text = re.sub(r"\b\d+\.\d+s\b", "Ns", text)
    text = re.sub(r"\s+", " ", text)
    return text[:140]


def load_sweep_entries(sweep_dir: Path) -> list[dict[str, Any]]:
    """Load all per-release `sweep.json` records from an `xbemu-lab sweep` directory."""
    if not sweep_dir.exists():
        raise FileNotFoundError(f"sweep directory not found: {sweep_dir}")

    entries: list[dict[str, Any]] = []
    for child in sorted(sweep_dir.iterdir()):
        if not child.is_dir():
            continue
        sweep_file = child / "sweep.json"
        if not sweep_file.is_file():
            continue
        raw = json.loads(sweep_file.read_text(encoding="utf-8"))
        entries.append(normalize_entry(raw, child.name))
    return entries


def normalize_entry(raw: dict[str, Any], dir_name: str) -> dict[str, Any]:
    """Normalize optional telemetry fields to predictable Python types."""
    return {
        "dir": dir_name,
        "id": str(raw.get("id") or ""),
        "release": str(raw.get("release") or ""),
        "title": str(raw.get("title") or dir_name),
        "commit": str(raw.get("commit") or ""),
        "backend": str(raw.get("backend") or ""),
        "outcome": str(raw.get("outcome") or ""),
        "why": str(raw.get("why") or ""),
        "seconds": float(raw.get("seconds") or 0.0),
        "first_picture": raw.get("first_picture"),
        "last_picture": raw.get("last_picture"),
        "scenes": int(raw.get("scenes") or 0),
        "went_black": bool(raw.get("went_black")),
        "tail_static_seconds": raw.get("tail_static_seconds"),
        "audio_peak": raw.get("audio_peak"),
        "audio_frames": raw.get("audio_frames"),
        "flips": raw.get("flips"),
        "draws": raw.get("draws"),
        "draws_joined": raw.get("draws_joined"),
        "restarts": int(raw.get("restarts") or 0),
        "guest_cpu_pct": raw.get("guest_cpu_pct"),
        "avg_fps": raw.get("avg_fps"),
    }


def has_picture(entry: dict[str, Any]) -> bool:
    return entry["outcome"] == "running" and entry["first_picture"] is not None


def is_early_went_black(entry: dict[str, Any]) -> bool:
    lp = entry["last_picture"]
    return (
        has_picture(entry)
        and entry["went_black"]
        and isinstance(lp, (int, float))
        and float(lp) < EARLY_BLACK_CUTOFF_SECS
    )


def classify_no_picture(entry: dict[str, Any]) -> str:
    """Assign a running no-picture entry to a telemetry bucket."""
    flips = int(entry["flips"] or 0)
    draws = int(entry["draws"] or 0)
    if flips == 0 and draws == 0:
        return "zero_flips_zero_draws"
    if draws == 0:
        return "flips_nonzero_zero_draws"
    return "rendered_black_draws_nonzero"


def classify_went_black(entry: dict[str, Any]) -> str:
    """Separate early-stall went-black titles from normal late fades."""
    lp = entry["last_picture"]
    if isinstance(lp, (int, float)) and float(lp) < EARLY_BLACK_CUTOFF_SECS:
        return "early_went_black_lt_15s"
    return "late_fade_or_transition_ge_15s"


def compact_record(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "dir": entry["dir"],
        "id": entry["id"],
        "title": entry["title"],
        "outcome": entry["outcome"],
        "why": entry["why"],
        "seconds": round(entry["seconds"], 1),
        "first_picture": entry["first_picture"],
        "last_picture": entry["last_picture"],
        "scenes": entry["scenes"],
        "went_black": entry["went_black"],
        "audio_peak": entry["audio_peak"],
        "flips": entry["flips"],
        "draws": entry["draws"],
        "draws_joined": entry["draws_joined"],
        "guest_cpu_pct": entry["guest_cpu_pct"],
        "avg_fps": entry["avg_fps"],
    }


def summarize_sweep(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute top-level metrics and telemetry buckets for a single sweep."""
    total = len(entries)
    running = [e for e in entries if e["outcome"] == "running"]
    non_running = [e for e in entries if e["outcome"] != "running"]
    picture = [e for e in running if e["first_picture"] is not None]
    nothing = [e for e in running if e["first_picture"] is None]
    went_black = [e for e in picture if e["went_black"]]
    early_black = [e for e in went_black if is_early_went_black(e)]
    with_audio = [e for e in running if isinstance(e["audio_peak"], int)]
    audible = [e for e in with_audio if int(e["audio_peak"]) > 0]
    silent = [e for e in with_audio if int(e["audio_peak"]) == 0]
    high_cpu = [
        e
        for e in running
        if isinstance(e["guest_cpu_pct"], (int, float))
        and float(e["guest_cpu_pct"]) >= HIGH_CPU_PCT
    ]

    fps_vals = [float(e["avg_fps"]) for e in running if isinstance(e["avg_fps"], (int, float))]
    fps_median = round(statistics.median(fps_vals), 1) if fps_vals else None
    fps_mean = round(statistics.mean(fps_vals), 1) if fps_vals else None
    fps_min = round(min(fps_vals), 1) if fps_vals else None

    total_draws = sum(int(e["draws"] or 0) for e in running)
    total_joined = sum(int(e["draws_joined"] or 0) for e in running)
    join_pct = round(100.0 * total_joined / total_draws, 2) if total_draws else 0.0

    outcome_counts = Counter(e["outcome"] for e in non_running)
    commits = Counter(e["commit"] for e in entries if e["commit"])
    backends = Counter(e["backend"] for e in entries if e["backend"])

    non_running_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in non_running:
        key = f"{e['outcome']}: {normalize_signature(e['why'])}"
        non_running_buckets[key].append(compact_record(e))

    no_picture_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in nothing:
        no_picture_buckets[classify_no_picture(e)].append(compact_record(e))

    went_black_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in went_black:
        went_black_buckets[classify_went_black(e)].append(compact_record(e))

    def pct(n: int, d: int) -> float:
        return round((100.0 * n / d), 2) if d else 0.0

    return {
        "metadata": {
            "commits": dict(commits.most_common(3)),
            "backends": dict(backends.most_common(3)),
        },
        "summary": {
            "total_releases": total,
            "picture": len(picture),
            "picture_pct": pct(len(picture), total),
            "nothing": len(nothing),
            "nothing_pct": pct(len(nothing), total),
            "non_running": len(non_running),
            "non_running_by_outcome": dict(sorted(outcome_counts.items())),
            "went_black": len(went_black),
            "early_went_black": len(early_black),
            "audible": len(audible),
            "silent": len(silent),
            "high_cpu_ge_90": len(high_cpu),
            "draw_join_pct": join_pct,
            "avg_fps_median": fps_median,
            "avg_fps_mean": fps_mean,
            "avg_fps_min": fps_min,
        },
        "non_running_buckets": dict(
            sorted(non_running_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ),
        "no_picture_buckets": dict(sorted(no_picture_buckets.items())),
        "went_black_buckets": dict(sorted(went_black_buckets.items())),
        "silent_titles": [compact_record(e) for e in silent],
        "high_cpu_titles": [compact_record(e) for e in high_cpu],
    }


def compare_sweeps(
    current: list[dict[str, Any]], baseline: list[dict[str, Any]]
) -> dict[str, Any]:
    """Diff current sweep entries against a baseline sweep keyed by release dir."""
    cur_map = {e["dir"]: e for e in current}
    base_map = {e["dir"]: e for e in baseline}
    common = sorted(set(cur_map) & set(base_map))

    fixed_picture: list[dict[str, Any]] = []
    regressed_picture: list[dict[str, Any]] = []
    early_black_fixed: list[dict[str, Any]] = []
    early_black_regressed: list[dict[str, Any]] = []
    audio_fixed: list[dict[str, Any]] = []
    audio_regressed: list[dict[str, Any]] = []

    for key in common:
        b = base_map[key]
        c = cur_map[key]
        b_pic = has_picture(b)
        c_pic = has_picture(c)

        if not b_pic and c_pic:
            fixed_picture.append(
                {
                    "dir": key,
                    "title": c["title"],
                    "baseline_outcome": b["outcome"],
                    "baseline_why": b["why"],
                    "scenes": c["scenes"],
                    "audio_peak": c["audio_peak"],
                }
            )
        elif b_pic and not c_pic:
            regressed_picture.append(
                {
                    "dir": key,
                    "title": c["title"],
                    "baseline_scenes": b["scenes"],
                    "current_outcome": c["outcome"],
                    "current_why": c["why"],
                }
            )

        b_eb = is_early_went_black(b)
        c_eb = is_early_went_black(c)
        if b_eb and not c_eb and c_pic:
            early_black_fixed.append({"dir": key, "title": c["title"]})
        elif b_pic and not b_eb and c_eb:
            early_black_regressed.append(
                {
                    "dir": key,
                    "title": c["title"],
                    "baseline_lp": b["last_picture"],
                    "current_lp": c["last_picture"],
                }
            )

        b_peak = b["audio_peak"]
        c_peak = c["audio_peak"]
        if isinstance(b_peak, int) and isinstance(c_peak, int):
            if b_peak == 0 and c_peak > 0:
                audio_fixed.append({"dir": key, "title": c["title"], "audio_peak": c_peak})
            elif b_peak > 0 and c_peak == 0:
                audio_regressed.append({"dir": key, "title": c["title"], "baseline_peak": b_peak})

    return {
        "common_releases": len(common),
        "only_in_current": len(set(cur_map) - set(base_map)),
        "only_in_baseline": len(set(base_map) - set(cur_map)),
        "fixed_picture": fixed_picture,
        "regressed_picture": regressed_picture,
        "early_black_fixed": early_black_fixed,
        "early_black_regressed": early_black_regressed,
        "audio_fixed": audio_fixed,
        "audio_regressed": audio_regressed,
    }


def render_markdown(report: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    """Format sweep summary and optional baseline diff as concise Markdown."""
    s = report["summary"]
    meta = report["metadata"]
    lines = [
        "# xbemu Sweep Buckets",
        "",
        f"- **Commits:** `{meta['commits']}` | **Backends:** `{meta['backends']}`",
        f"- **Total releases:** {s['total_releases']}",
        f"- **Picture (running):** {s['picture']} ({s['picture_pct']}%)",
        f"- **Running, no picture:** {s['nothing']} ({s['nothing_pct']}%)",
        f"- **Ended early (non-running):** {s['non_running']} (`{s['non_running_by_outcome']}`)",
        f"- **Audio (running):** {s['audible']} audible, {s['silent']} silent",
        f"- **Went black:** {s['went_black']} ({s['early_went_black']} early < {EARLY_BLACK_CUTOFF_SECS:.0f}s)",
        f"- **Guest CPU >= {HIGH_CPU_PCT:.0f}%:** {s['high_cpu_ge_90']} | **Draw join rate:** {s['draw_join_pct']}%",
        f"- **FPS (running):** median {s['avg_fps_median']}, mean {s['avg_fps_mean']}, min {s['avg_fps_min']}",
    ]

    if report["non_running_buckets"]:
        lines.extend(["", "## Non-Running Buckets", ""])
        for bucket, items in list(report["non_running_buckets"].items())[:20]:
            sample = ", ".join(item["title"] for item in items[:4])
            lines.append(f"- **{len(items)}** `{bucket}` ({sample})")

    if report["no_picture_buckets"]:
        lines.extend(["", "## Running Without Picture", ""])
        for bucket, items in report["no_picture_buckets"].items():
            sample = ", ".join(item["title"] for item in items[:4])
            lines.append(f"- **{len(items)}** `{bucket}` ({sample})")

    if report["went_black_buckets"]:
        lines.extend(["", "## Went Black", ""])
        for bucket, items in report["went_black_buckets"].items():
            sample = ", ".join(item["title"] for item in items[:4])
            lines.append(f"- **{len(items)}** `{bucket}` ({sample})")

    if diff is not None:
        lines.extend(
            [
                "",
                "## Baseline Comparison",
                "",
                f"- **Common releases:** {diff['common_releases']} (+{diff['only_in_current']} new, -{diff['only_in_baseline']} missing)",
                f"- **Picture:** +{len(diff['fixed_picture'])} fixed, -{len(diff['regressed_picture'])} regressed",
                f"- **Early went-black:** +{len(diff['early_black_fixed'])} fixed, -{len(diff['early_black_regressed'])} regressed",
                f"- **Audio:** +{len(diff['audio_fixed'])} fixed, -{len(diff['audio_regressed'])} regressed",
            ]
        )
        for item in diff["regressed_picture"][:15]:
            lines.append(
                f"  - REGRESSED picture: `{item['dir']}` {item['title']} -> {item['current_outcome']} ({item['current_why']})"
            )
        for item in diff["audio_regressed"][:15]:
            lines.append(
                f"  - REGRESSED audio: `{item['dir']}` {item['title']} (was peak {item['baseline_peak']})"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cluster xbemu-lab sweep results by telemetry signature and diff against a baseline."
    )
    parser.add_argument("sweep_dir", type=Path, help="Path to xbemu-lab sweep output directory")
    parser.add_argument(
        "--compare", type=Path, default=None, help="Baseline sweep directory to diff against"
    )
    parser.add_argument("--out", type=Path, default=None, help="Write structured JSON buckets here")
    args = parser.parse_args(argv)

    entries = load_sweep_entries(args.sweep_dir)
    report = summarize_sweep(entries)
    diff = None
    if args.compare is not None:
        baseline = load_sweep_entries(args.compare)
        diff = compare_sweeps(entries, baseline)
        report["comparison"] = diff

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(render_markdown(report, diff))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
