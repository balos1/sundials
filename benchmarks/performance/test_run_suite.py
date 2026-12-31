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

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from benchmarks.performance import run_suite
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from benchmarks.performance import run_suite

RUNNER = Path(__file__).with_name("run_suite.py")


def make_mock_legacy(path, seconds_per_call=1e-4, check="ok"):
    script = (
        f"#!{sys.executable}\nprint('seconds={seconds_per_call:.12g} check={check}')\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def make_mock_gbench(path, real_time=5.0, time_unit="us", check="ok"):
    payload = json.dumps(
        {
            "benchmarks": [
                {
                    "name": "BM_Mock/64",
                    "run_type": "iteration",
                    "real_time": real_time,
                    "time_unit": time_unit,
                    "label": f"check={check}",
                }
            ]
        }
    )
    script = f"#!{sys.executable}\nprint({payload!r})\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class RunSuiteTests(unittest.TestCase):
    def test_default_manifest_expands_all_profiles(self):
        manifest = run_suite.load_manifest()
        self.assertIn("executables", manifest)
        for profile in manifest["profiles"]:
            cases = run_suite.expand_cases(manifest, profile)
            self.assertGreater(len(cases), 0)
            for case in cases:
                self.assertIn("id", case)
                self.assertIn("exe", case)
                self.assertIn("intree_path", case)
                self.assertIn(case["kind"], ("gbench", "legacy", "example"))
                if case["kind"] == "gbench":
                    self.assertIn("filter", case)
                elif case["kind"] == "legacy":
                    self.assertIn("args", case)
                elif "args" in case:
                    self.assertIsInstance(case["args"], list)

    def test_discovery_and_command_building(self):
        entry = {
            "id": "demo",
            "exe": "mock_bench",
            "intree_path": "benchmarks/mock_bench",
            "kind": "gbench",
            "filter": "^BM_Demo/64$",
        }
        mpi_entry = {**entry, "mpi": True}
        with tempfile.TemporaryDirectory() as tmp:
            intree = Path(tmp) / "intree"
            standalone = Path(tmp) / "standalone"
            make_mock_gbench(intree / entry["intree_path"])
            make_mock_gbench(standalone / entry["exe"])
            self.assertEqual(
                run_suite.discover_executable(intree, entry), intree / entry["intree_path"]
            )
            self.assertEqual(
                run_suite.discover_executable(standalone, entry), standalone / entry["exe"]
            )
            smoke_argv = run_suite.build_command(standalone / "mock_bench", entry, mode="smoke")
            self.assertIn("--benchmark_min_time=1x", smoke_argv)
            self.assertIn("--benchmark_format=json", smoke_argv)
            mpi_argv = run_suite.build_command(standalone / "mock_bench", mpi_entry, mode="smoke")
            self.assertNotIn("--benchmark_min_time=1x", mpi_argv)
            self.assertEqual(mpi_argv[:3], ["mpiexec", "-n", "2"])
            mpi4_entry = {**mpi_entry, "mpi_ranks": 4}
            mpi4_argv = run_suite.build_command(
                standalone / "mock_bench", mpi4_entry, mode="smoke", mpi_ranks=2
            )
            self.assertEqual(mpi4_argv[:3], ["mpiexec", "-n", "4"])

    def test_compare_cli_gbench(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            cand_dir = root / "cand"
            make_mock_gbench(base_dir / "mock_bench", real_time=10.0, time_unit="us", check="chk")
            make_mock_gbench(cand_dir / "mock_bench", real_time=10.0, time_unit="us", check="chk")

            manifest = {
                "executables": {
                    "mock_bench": {"intree_path": "benchmarks/mock_bench", "kind": "gbench"}
                },
                "profiles": {
                    "tiny": {
                        "cases": [
                            {"id": "mock_case", "exe": "mock_bench", "filter": "^BM_Mock/64$"},
                            {"id": "missing_case", "exe": "absent_bench", "filter": "^BM_None$"},
                        ]
                    }
                },
            }
            manifest_path = root / "suites.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            out_json = root / "cmp.json"
            out_md = root / "cmp.md"
            res = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "compare",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "tiny",
                    "--baseline-dir",
                    str(base_dir),
                    "--candidate-dir",
                    str(cand_dir),
                    "--pairs",
                    "30",
                    "--reps",
                    "1000",
                    "--output-json",
                    str(out_json),
                    "--output-md",
                    str(out_md),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertIn("mock_case", out_md.read_text(encoding="utf-8"))
            self.assertIn("skipped", out_md.read_text(encoding="utf-8"))

    def test_smoke_mode_handles_legacy_and_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = root / "build"
            make_mock_legacy(build_dir / "mock_legacy")
            manifest_path = root / "suites.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "executables": {"mock_legacy": {"kind": "legacy"}},
                        "profiles": {
                            "s": {
                                "cases": [
                                    {"id": "ok", "exe": "mock_legacy", "args": []},
                                    {"id": "skip", "exe": "nope", "args": []},
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "smoke",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "s",
                    "--build-dir",
                    str(build_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                env={**os.environ},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("PASS ok", res.stdout)
            self.assertIn("SKIP skip", res.stdout)

    def test_smoke_optional_unmatched_filter_skips_but_required_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = root / "build"
            empty = build_dir / "empty_bench"
            empty.parent.mkdir(parents=True, exist_ok=True)
            empty.write_text(
                f"#!{sys.executable}\n"
                "print('Failed to match any benchmarks against regex: ^BM_None$')\n",
                encoding="utf-8",
            )
            empty.chmod(empty.stat().st_mode | stat.S_IEXEC)
            manifest_path = root / "suites.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "executables": {"empty_bench": {"kind": "gbench"}},
                        "profiles": {
                            "opt": {
                                "cases": [
                                    {
                                        "id": "opt_miss",
                                        "exe": "empty_bench",
                                        "filter": "^BM_None$",
                                        "optional": True,
                                    }
                                ]
                            },
                            "req": {
                                "cases": [
                                    {
                                        "id": "req_miss",
                                        "exe": "empty_bench",
                                        "filter": "^BM_None$",
                                    }
                                ]
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            res_opt = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "smoke",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "opt",
                    "--build-dir",
                    str(build_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_opt.returncode, 0, res_opt.stderr)
            self.assertIn("SKIP opt_miss (benchmark not compiled)", res_opt.stdout)

            res_req = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "smoke",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "req",
                    "--build-dir",
                    str(build_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_req.returncode, 1)
            self.assertIn("FAIL req_miss", res_req.stderr)

    def test_example_mode_isolates_cwd_and_supports_regexes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_dir = root / "build"
            work_dir = root / "cwd"
            work_dir.mkdir(parents=True)
            ex = build_dir / "mock_example"
            ex.parent.mkdir(parents=True, exist_ok=True)
            ex.write_text(
                f"#!{sys.executable}\n"
                "from pathlib import Path\n"
                "Path('ysol0.txt').write_text('artifact')\n"
                "print('time = 0.125\\nnst = 99')\n",
                encoding="utf-8",
            )
            ex.chmod(ex.stat().st_mode | stat.S_IEXEC)
            manifest_path = root / "suites.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "executables": {"mock_example": {"kind": "example"}},
                        "profiles": {
                            "ex": {
                                "cases": [
                                    {
                                        "id": "ex_case",
                                        "exe": "mock_example",
                                        "args": [],
                                        "time_regex": r"time\s*=\s*([0-9.]+)",
                                        "check_regex": r"nst\s*=\s*(\d+)",
                                    },
                                    {
                                        "id": "ex_skip",
                                        "exe": "missing_example",
                                        "args": [],
                                    },
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            out_smoke = root / "smoke.json"
            res_smoke = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "smoke",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "ex",
                    "--build-dir",
                    str(build_dir),
                    "--output-json",
                    str(out_smoke),
                ],
                cwd=work_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_smoke.returncode, 0, res_smoke.stderr)
            self.assertFalse((work_dir / "ysol0.txt").exists())
            self.assertFalse((build_dir / "ysol0.txt").exists())
            smoke_data = json.loads(out_smoke.read_text(encoding="utf-8"))
            self.assertEqual(smoke_data["results"][0]["status"], "pass")
            self.assertAlmostEqual(smoke_data["results"][0]["seconds"], 0.125)
            self.assertEqual(smoke_data["results"][0]["check"], "99")
            self.assertEqual(smoke_data["results"][1]["status"], "skipped")

            out_cmp = root / "cmp.json"
            res_cmp = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "--mode",
                    "compare",
                    "--manifest",
                    str(manifest_path),
                    "--profile",
                    "ex",
                    "--baseline-dir",
                    str(build_dir),
                    "--candidate-dir",
                    str(build_dir),
                    "--pairs",
                    "30",
                    "--reps",
                    "1000",
                    "--output-json",
                    str(out_cmp),
                ],
                cwd=work_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cmp.returncode, 0, res_cmp.stderr)
            self.assertFalse((work_dir / "ysol0.txt").exists())
            cmp_data = json.loads(out_cmp.read_text(encoding="utf-8"))
            self.assertEqual(cmp_data["results"][0]["status"], "pass")
            self.assertEqual(cmp_data["results"][0]["pairs"][0]["baseline"]["check"], "99")


if __name__ == "__main__":
    unittest.main()
