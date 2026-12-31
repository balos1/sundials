# -----------------------------------------------------------------
# SUNDIALS Copyright Start
# Copyright (c) 2025-2026, Lawrence Livermore National Security,
# University of Maryland Baltimore County, and the SUNDIALS contributors.
# All rights reserved.
#
# See the top-level LICENSE and NOTICE files for details.
#
# SPDX-License-Identifier: BSD-3-Clause
# SUNDIALS Copyright End
# -----------------------------------------------------------------

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from benchmarks.performance import compare
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from benchmarks.performance import compare

RUNNER = Path(__file__).with_name("compare.py")


def observations(ratios):
    return [
        {
            "order": "BA" if index % 2 else "AB",
            "baseline": {"seconds": 1.0, "check": "ok"},
            "candidate": {"seconds": ratio, "check": "ok"},
        }
        for index, ratio in enumerate(ratios)
    ]


class CompareTests(unittest.TestCase):
    def test_gate_is_inclusive_and_distinguishes_fail_from_inconclusive(self):
        for ratios, expected in (
            ([1.01] * 30, "pass"),
            ([1.02] * 30, "fail"),
            ([0.98] * 18 + [1.04] * 12, "inconclusive"),
        ):
            with self.subTest(expected=expected):
                report = compare.analyze(observations(ratios), 12, 1000)
                self.assertEqual(report["status"], expected)
                self.assertEqual(report["ci_ratio"], [min(ratios), max(ratios)])
                if expected == "inconclusive":
                    self.assertLess(report["median_ratio"], report["ratio_limit"])

    def test_bootstrap_preserves_pairs_and_seed(self):
        pairs = observations([0.99] * 30)
        for index, pair in enumerate(pairs):
            pair["baseline"]["seconds"] = 2.0**index
            pair["candidate"]["seconds"] *= 2.0**index
        report = compare.analyze(pairs, 87, 1000)
        self.assertEqual(report["ci_ratio"], [0.99, 0.99])

        varied = observations([1 + index / 1000 for index in range(30)])
        report = compare.analyze(varied, 87, 1000)
        self.assertEqual(report, compare.analyze(varied, 87, 1000))
        self.assertGreater(report["ci_ratio"][1], report["ci_ratio"][0])

    def test_invalid_pairs(self):
        with self.assertRaisesRegex(ValueError, "30 complete pairs"):
            compare.analyze(observations([1.0] * 29), 0, 1000)
        with self.assertRaisesRegex(ValueError, "even number"):
            compare.analyze(observations([1.0] * 31), 0, 1000)
        for measurement, message in (
            (None, "missing candidate"),
            ({"seconds": 1.0}, "check mismatch"),
            ({"seconds": 1.0, "check": "other"}, "check mismatch"),
            ({"seconds": 0}, "finite and positive"),
            ({"seconds": -1}, "finite and positive"),
            ({"seconds": float("nan")}, "finite and positive"),
            ({"seconds": float("inf")}, "finite and positive"),
        ):
            with self.subTest(measurement=measurement):
                pairs = observations([1.0] * 30)
                pairs[0]["candidate"] = measurement
                with self.assertRaisesRegex(ValueError, message):
                    compare.analyze(pairs, 0, 1000)

        pairs = observations([1.0] * 30)
        pairs[1]["order"] = "AB"
        with self.assertRaisesRegex(ValueError, "expected execution order BA"):
            compare.analyze(pairs, 0, 1000)

        pairs = observations([1.0] * 30)
        pairs[1]["baseline"]["check"] = pairs[1]["candidate"]["check"] = "changed"
        with self.assertRaisesRegex(ValueError, "check token changed between pairs"):
            compare.analyze(pairs, 0, 1000)

    def test_actual_invocation_order(self):
        with patch.object(compare, "measure") as measure:
            list(compare.collect_pairs(["baseline"], ["candidate"], 3))
        self.assertEqual(
            [call.args[0][0] for call in measure.call_args_list],
            ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate"],
        )

    def test_shell_free_parsing(self):
        self.assertEqual(compare.command_argv("prog 'a b' ';'"), ["prog", "a b", ";"])
        self.assertEqual(compare.command_argv('["prog", "a b"]'), ["prog", "a b"])
        for value in ("", "[]", '["prog", 1]', "prog 'unclosed"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                compare.command_argv(value)

    def test_bad_command_output(self):
        for code, message in (
            ("print('seconds=1'); raise SystemExit(7)", "exit status 7"),
            ("print('seconds=1'); print('debug')", "expected Google Benchmark JSON or one line"),
            ("print('seconds=NaN')", "finite and positive"),
            ("print('seconds=0')", "finite and positive"),
        ):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, message):
                compare.measure([sys.executable, "-c", code])

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(RUNNER), *args], capture_output=True, text=True, check=False
        )

    def test_live_cli_pass_and_archive_roundtrip(self):
        cmd = shlex.join([sys.executable, "-c", "print('seconds=1.0 check=ok')"])
        result = self.run_cli("--baseline", cmd, "--candidate", cmd, "--reps", "1000")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["pair_count"], 30)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "report.json"
            archive.write_text(result.stdout, encoding="utf-8")
            replayed = self.run_cli("--archive", str(archive), "--reps", "1000")
            self.assertEqual(replayed.returncode, 0, replayed.stderr)
            self.assertEqual(json.loads(replayed.stdout)["status"], "pass")

    def test_archive_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "report.json"
            for ratios, status, exit_code in (
                ([1.02] * 30, "fail", 1),
                ([0.98] * 18 + [1.04] * 12, "inconclusive", 3),
            ):
                with self.subTest(status=status):
                    archive.write_text(
                        json.dumps({"pairs": observations(ratios)}), encoding="utf-8"
                    )
                    result = self.run_cli("--archive", str(archive))
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    self.assertEqual(json.loads(result.stdout)["status"], status)

    def test_short_live_run_is_rejected_before_invocation(self):
        for bad_pairs in ("29", "31"):
            with self.subTest(pairs=bad_pairs):
                result = self.run_cli(
                    "--baseline",
                    "nonexistent-a",
                    "--candidate",
                    "nonexistent-b",
                    "--pairs",
                    bad_pairs,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("30", result.stderr)

    def test_gbench_json_units_and_check_label(self):
        for unit, raw, expected_s in (
            ("ns", 250.0, 2.5e-7),
            ("us", 12.5, 1.25e-5),
            ("ms", 3.0, 3e-3),
            ("s", 0.5, 0.5),
        ):
            with self.subTest(unit=unit):
                payload = json.dumps(
                    {
                        "benchmarks": [
                            {
                                "name": "BM_Test/64",
                                "run_type": "iteration",
                                "real_time": raw,
                                "time_unit": unit,
                                "label": "check=42:1.25",
                            }
                        ]
                    }
                )
                parsed = compare.parse_gbench_json(payload)
                self.assertAlmostEqual(parsed["seconds"], expected_s)
                self.assertEqual(parsed["check"], "42:1.25")

        bad_payloads = (
            ("{}", "benchmarks"),
            (json.dumps({"benchmarks": []}), "got 0"),
            (json.dumps({"benchmarks": [{}, {}]}), "got 2"),
            (
                json.dumps(
                    {
                        "benchmarks": [
                            {"real_time": 1.0, "time_unit": "ps"}
                        ]
                    }
                ),
                "time_unit",
            ),
            (
                json.dumps(
                    {
                        "benchmarks": [
                            {"error_occurred": True, "error_message": "boom"}
                        ]
                    }
                ),
                "boom",
            ),
        )
        for text, msg in bad_payloads:
            with self.subTest(text=text), self.assertRaisesRegex((TypeError, ValueError), msg):
                compare.parse_gbench_json(text)

    def test_measure_supports_gbench_json_cli(self):
        payload = json.dumps(
            {
                "benchmarks": [
                    {
                        "name": "BM_Demo/64",
                        "run_type": "iteration",
                        "real_time": 2.0,
                        "time_unit": "ms",
                        "label": "check=ok",
                    }
                ]
            }
        )
        code = f"print({payload!r})"
        res = compare.measure([sys.executable, "-c", code])
        self.assertAlmostEqual(res["seconds"], 2e-3)
        self.assertEqual(res["check"], "ok")

    def test_measure_raises_not_found_for_unmatched_gbench_filter(self):
        with self.assertRaises(compare.BenchmarkNotFoundError):
            compare.measure(
                [
                    sys.executable,
                    "-c",
                    "print('Failed to match any benchmarks against regex: ^BM_Missing$')",
                ]
            )
        with self.assertRaises(compare.BenchmarkNotFoundError):
            compare.parse_gbench_json(json.dumps({"benchmarks": []}))

    def test_measure_example_wall_time_regex_and_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = compare.measure_example(
                [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; Path('out.txt').write_text('x'); print('steps = 42  err = 1.25e-5')",
                ],
                check_regex=r"steps\s*=\s*(\d+)",
                cwd=tmp,
            )
            self.assertGreater(res["seconds"], 0.0)
            self.assertEqual(res["check"], "42")
            self.assertTrue((Path(tmp) / "out.txt").is_file())

        res_time = compare.measure_example(
            [
                sys.executable,
                "-c",
                "print('elapsed: 0.25 s\\nstatus: ok run')",
            ],
            time_regex=r"elapsed:\s*([0-9.eE+-]+)",
            check_regex=r"status:\s*(.+)",
        )
        self.assertAlmostEqual(res_time["seconds"], 0.25)
        self.assertEqual(res_time["check"], "ok_run")

        res_multi = compare.measure_example(
            [sys.executable, "-c", "print('nst = 10  nfe = 20')"],
            check_regex=r"nst\s*=\s*(\d+)\s+nfe\s*=\s*(\d+)",
        )
        self.assertEqual(res_multi["check"], "10:20")

        res_no_group = compare.measure_example(
            [sys.executable, "-c", "print('DONE OK')"],
            check_regex=r"DONE OK",
        )
        self.assertEqual(res_no_group["check"], "DONE_OK")

        with self.assertRaisesRegex(ValueError, "exit status 3"):
            compare.measure_example([sys.executable, "-c", "raise SystemExit(3)"])
        with self.assertRaisesRegex(ValueError, "time regex"):
            compare.measure_example(
                [sys.executable, "-c", "print('no time')"],
                time_regex=r"elapsed=([0-9.]+)",
            )
        with self.assertRaisesRegex(ValueError, "check regex"):
            compare.measure_example(
                [sys.executable, "-c", "print('no check')"],
                check_regex=r"nst=(\d+)",
            )

    def test_cli_example_mode_roundtrip(self):
        cmd = shlex.join([sys.executable, "-c", "print('elapsed=0.5 nst=7')"])
        result = self.run_cli(
            "--baseline",
            cmd,
            "--candidate",
            cmd,
            "--example-mode",
            "--time-regex",
            r"elapsed=([0-9.]+)",
            "--check-regex",
            r"nst=(\d+)",
            "--reps",
            "1000",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["pairs"][0]["baseline"]["seconds"], 0.5)
        self.assertEqual(report["pairs"][0]["baseline"]["check"], "7")


if __name__ == "__main__":
    unittest.main()
