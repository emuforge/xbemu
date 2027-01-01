"""Unit tests for tools/bucket_sweep.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bucket_sweep


def write_entry(root: Path, folder: str, data: dict) -> None:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "sweep.json").write_text(json.dumps(data), encoding="utf-8")


class BucketSweepTests(unittest.TestCase):
    def test_summarize_and_compare_detect_picture_and_audio_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cur = Path(tmp) / "cur"

            write_entry(
                base,
                "41560001-1-00000001",
                {
                    "id": "41560001",
                    "release": "1-00000001",
                    "title": "Game A",
                    "commit": "aaaaaaaaaaaa",
                    "backend": "x64",
                    "outcome": "running",
                    "why": "",
                    "seconds": 45.0,
                    "first_picture": 2.0,
                    "last_picture": 44.5,
                    "scenes": 5,
                    "went_black": False,
                    "audio_peak": 12000,
                    "flips": 2700,
                    "draws": 1000,
                    "draws_joined": 50,
                    "guest_cpu_pct": 25.0,
                    "avg_fps": 60.0,
                },
            )
            write_entry(
                base,
                "41560002-1-00000002",
                {
                    "id": "41560002",
                    "release": "1-00000002",
                    "title": "Game B",
                    "commit": "aaaaaaaaaaaa",
                    "backend": "x64",
                    "outcome": "crashed",
                    "why": "panicked at foo.rs:10: addr 0x12345678",
                    "seconds": 4.2,
                    "first_picture": None,
                    "scenes": 0,
                },
            )

            write_entry(
                cur,
                "41560001-1-00000001",
                {
                    "id": "41560001",
                    "release": "1-00000001",
                    "title": "Game A",
                    "commit": "bbbbbbbbbbbb",
                    "backend": "x64",
                    "outcome": "running",
                    "why": "",
                    "seconds": 45.0,
                    "first_picture": 2.0,
                    "last_picture": 44.5,
                    "scenes": 5,
                    "went_black": False,
                    "audio_peak": 0,
                    "flips": 2700,
                    "draws": 1000,
                    "draws_joined": 200,
                    "guest_cpu_pct": 95.0,
                    "avg_fps": 60.0,
                },
            )
            write_entry(
                cur,
                "41560002-1-00000002",
                {
                    "id": "41560002",
                    "release": "1-00000002",
                    "title": "Game B",
                    "commit": "bbbbbbbbbbbb",
                    "backend": "x64",
                    "outcome": "running",
                    "why": "",
                    "seconds": 45.0,
                    "first_picture": 3.0,
                    "last_picture": 44.0,
                    "scenes": 4,
                    "went_black": False,
                    "audio_peak": 8000,
                    "flips": 1350,
                    "draws": 500,
                    "draws_joined": 100,
                    "guest_cpu_pct": 30.0,
                    "avg_fps": 30.0,
                },
            )

            base_entries = bucket_sweep.load_sweep_entries(base)
            cur_entries = bucket_sweep.load_sweep_entries(cur)
            summary = bucket_sweep.summarize_sweep(cur_entries)
            diff = bucket_sweep.compare_sweeps(cur_entries, base_entries)

            self.assertEqual(summary["summary"]["picture"], 2)
            self.assertEqual(summary["summary"]["audible"], 1)
            self.assertEqual(summary["summary"]["silent"], 1)
            self.assertEqual(summary["summary"]["high_cpu_ge_90"], 1)
            self.assertEqual(summary["summary"]["draw_join_pct"], 20.0)
            self.assertEqual(len(diff["fixed_picture"]), 1)
            self.assertEqual(len(diff["regressed_picture"]), 0)
            self.assertEqual(len(diff["audio_regressed"]), 1)


if __name__ == "__main__":
    unittest.main()
