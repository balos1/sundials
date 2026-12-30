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
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from benchmarks.performance import build_metrics
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from benchmarks.performance import build_metrics

RUNNER = Path(__file__).with_name("build_metrics.py")


class BuildMetricsTests(unittest.TestCase):
    def test_rss_normalization(self):
        self.assertAlmostEqual(build_metrics.rss_to_mib(1024 * 1024 * 10, platform="darwin"), 10.0)
        self.assertAlmostEqual(build_metrics.rss_to_mib(1024 * 10, platform="linux"), 10.0)
        with self.assertRaises(ValueError):
            build_metrics.rss_to_mib(-1, platform="linux")

    def test_artifact_discovery_and_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lib = root / "src" / "libsundials_nvecserial.so"
            lib.parent.mkdir(parents=True)
            lib.write_bytes(b"abcd")
            unrelated = root / "src" / "libsundials_nvecserial_extra.so"
            unrelated.write_bytes(b"xyz")
            obj_dir = root / "src" / "CMakeFiles" / "sundials_nvecserial_obj_shared.dir"
            obj_dir.mkdir(parents=True)
            (obj_dir / "a.o").write_bytes(b"123")

            found = build_metrics.find_target_artifacts(root, "sundials_nvecserial_shared")
            self.assertEqual(found, [lib])

            build_metrics.clean_target_outputs(root, "sundials_nvecserial_shared")
            self.assertFalse(lib.exists())
            self.assertFalse(obj_dir.exists())
            self.assertTrue(unrelated.exists())

    def test_compare_thresholds_and_markdown(self):
        base = {
            "targets": {
                "sundials_nvecserial_shared": {
                    "seconds": 1.0,
                    "size_bytes": 1024,
                    "peak_rss_mib": 100.0,
                }
            }
        }
        cand = {
            "targets": {
                "sundials_nvecserial_shared": {
                    "seconds": 1.5,
                    "size_bytes": 2048,
                    "peak_rss_mib": 120.0,
                }
            }
        }
        ok = build_metrics.compare_reports(base, cand, max_time_ratio=2.0, max_size_ratio=2.5)
        self.assertEqual(ok["status"], "pass")
        md = build_metrics.format_markdown(ok)
        self.assertIn("sundials_nvecserial_shared", md)
        self.assertIn("1.50x", md)

        fail = build_metrics.compare_reports(base, cand, max_time_ratio=1.2, max_size_ratio=1.5)
        self.assertEqual(fail["status"], "fail")
        self.assertEqual(len(fail["violations"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "base.json"
            cp = Path(tmp) / "cand.json"
            mp = Path(tmp) / "summary.md"
            bp.write_text(json.dumps(base), encoding="utf-8")
            cp.write_text(json.dumps(cand), encoding="utf-8")
            res = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "compare",
                    "--baseline",
                    str(bp),
                    "--candidate",
                    str(cp),
                    "--max-time-ratio",
                    "1.2",
                    "--output-md",
                    str(mp),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertTrue(mp.is_file())


if __name__ == "__main__":
    unittest.main()
