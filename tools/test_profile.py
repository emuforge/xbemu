"""Unit tests for tools/profile.py."""

import json
import tempfile
import unittest
from pathlib import Path

import profile as xb_profile


class TestXbemuProfile(unittest.TestCase):
    def test_alternating_schedule_cancels_drift(self):
        self.assertEqual(
            xb_profile.alternating_schedule(3),
            [
                ("old", 0),
                ("new", 0),
                ("new", 1),
                ("old", 1),
                ("old", 2),
                ("new", 2),
            ],
        )

    def test_load_cases_manifest_validates_and_normalizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "cases.json"
            manifest.write_text(
                json.dumps(
                    [
                        {"image": "/tmp/sample.cci", "load": "gameplay", "hold": "rt"},
                        {"name": "custom", "image": "/tmp/other.iso", "seconds": 10},
                    ]
                ),
                encoding="utf-8",
            )
            cases = xb_profile.load_cases_manifest(manifest)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0]["name"], "sample")
            self.assertEqual(cases[0]["load"], "gameplay")
            self.assertEqual(cases[0]["hold"], "rt")
            self.assertEqual(cases[1]["name"], "custom")
            self.assertEqual(cases[1]["seconds"], 10)

            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps([{"name": "missing-image"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                xb_profile.load_cases_manifest(bad)

    def test_build_lab_profile_cmd_merges_case_and_defaults(self):
        cmd = xb_profile.build_lab_profile_cmd(
            Path("/bin/xbemu-lab"),
            {"image": "/tmp/game.cci", "hold": "rt"},
            {"load": "gameplay", "warmup": 1500, "seconds": 8, "cpu": "translator", "out": "local/prof"},
        )
        self.assertEqual(
            cmd,
            [
                "/bin/xbemu-lab",
                "profile",
                "/tmp/game.cci",
                "--load",
                "gameplay",
                "--warmup",
                "1500",
                "--seconds",
                "8",
                "--hold",
                "rt",
                "--cpu",
                "translator",
                "--out",
                "local/prof",
            ],
        )

    def test_build_ask_command_formats_load_and_hold(self):
        self.assertEqual(
            xb_profile.build_ask_command("gameplay", "rt", 1000, 7000),
            "load gameplay; press rt 8000 100",
        )
        self.assertEqual(
            xb_profile.build_ask_command(None, None, 500, 5000),
            "wait 5500",
        )

    def test_can_import_shared_live_profile(self):
        forge_tools = Path(__file__).resolve().parents[2] / "forge" / "tools" / "live_profile.py"
        if not forge_tools.is_file():
            self.skipTest("sibling ../forge checkout not present")
        mod = xb_profile._load_live_profile()
        self.assertTrue(hasattr(mod, "compare_ab"))
        self.assertTrue(hasattr(mod, "attach_and_sample"))


if __name__ == "__main__":
    unittest.main()
