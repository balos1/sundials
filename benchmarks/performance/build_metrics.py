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
"""Measure and compare CMake target compile time, peak RSS, and binary size."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_WRAPPER_SCRIPT = (
    "import json, resource, subprocess, sys, time\n"
    "cmd = json.loads(sys.argv[1])\n"
    "t0 = time.perf_counter()\n"
    "res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, "
    "text=True, errors='replace')\n"
    "dt = time.perf_counter() - t0\n"
    "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
    "print(json.dumps({'rc': res.returncode, 'seconds': dt, 'ru_maxrss': rss, "
    "'output_tail': res.stdout[-2000:]}))\n"
)


def rss_to_mib(ru_maxrss, platform=None):
    """Convert resource.getrusage().ru_maxrss to MiB across OS conventions."""
    plat = platform if platform is not None else sys.platform
    if ru_maxrss < 0:
        raise ValueError("ru_maxrss must be non-negative")
    if plat == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def target_stem(target):
    """Strip _shared/_static suffix when locating library artifact files."""
    for suffix in ("_shared", "_static"):
        if target.endswith(suffix):
            return target[: -len(suffix)]
    return target


def find_target_artifacts(build_dir, target):
    """Locate built library or executable artifacts belonging to target."""
    root = Path(build_dir)
    if not root.is_dir():
        return []
    stem = target_stem(target)
    if target.endswith("_shared"):
        patterns = (
            f"lib{stem}.so*",
            f"lib{stem}.dylib",
            f"lib{stem}.*.dylib",
            f"{stem}.dll",
        )
    elif target.endswith("_static"):
        patterns = (f"lib{stem}.a", f"{stem}.lib")
    else:
        patterns = (
            target,
            f"{target}.exe",
            f"lib{stem}.so*",
            f"lib{stem}.dylib",
            f"lib{stem}.*.dylib",
            f"lib{stem}.a",
        )
    found = []
    seen = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        if "CMakeFiles" in path.parts:
            continue
        if any(path.match(pat) for pat in patterns) and path not in seen:
            # Avoid matching unrelated libraries with the same prefix (e.g.
            # libsundials_nvecserial.so vs libsundials_nvecserial_foo.so).
            name = path.name
            if (
                name == target
                or name == f"{target}.exe"
                or name == f"lib{stem}.a"
                or name == f"{stem}.lib"
                or name == f"lib{stem}.dylib"
                or (name.startswith(f"lib{stem}.") and name.endswith(".dylib"))
                or name == f"lib{stem}.so"
                or (
                    name.startswith(f"lib{stem}.so.")
                    and name[len(f"lib{stem}.so.") :][:1].isdigit()
                )
                or name == f"{stem}.dll"
            ):
                seen.add(path)
                found.append(path)
    return sorted(found)


def clean_target_outputs(build_dir, target):
    """Remove a target's object directories and built artifacts for a clean rebuild."""
    root = Path(build_dir)
    candidates = [target]
    if target.endswith("_shared"):
        candidates.append(target[: -len("_shared")] + "_obj_shared")
    elif target.endswith("_static"):
        candidates.append(target[: -len("_static")] + "_obj_static")
    else:
        candidates.extend([f"{target}_obj_shared", f"{target}_obj_static"])

    for name in candidates:
        for obj_dir in root.rglob(f"{name}.dir"):
            if obj_dir.is_dir() and "CMakeFiles" in obj_dir.parts:
                shutil.rmtree(obj_dir)
    for artifact in find_target_artifacts(root, target):
        try:
            artifact.unlink()
        except OSError:
            pass


def measure_target(build_dir, target, jobs=1, clean=False):
    """Build one CMake target in an isolated subprocess to capture its peak RSS."""
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    if clean:
        clean_target_outputs(build_dir, target)
    cmake_cmd = ["cmake", "--build", str(build_dir), "-j", str(jobs), "--target", target]
    if os.name == "nt":
        # Windows lacks resource.getrusage; fall back to wall time only.
        t0 = time.perf_counter()
        res = subprocess.run(
            cmake_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"build failed for {target}: {res.stdout[-2000:]}")
        peak_rss_mib = None
    else:
        proc = subprocess.run(
            [sys.executable, "-c", _WRAPPER_SCRIPT, json.dumps(cmake_cmd)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"wrapper failed for {target}: {proc.stderr.strip()}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        if payload["rc"] != 0:
            raise RuntimeError(f"build failed for {target}: {payload['output_tail']}")
        dt = float(payload["seconds"])
        peak_rss_mib = rss_to_mib(payload["ru_maxrss"])

    artifacts = find_target_artifacts(build_dir, target)
    size_bytes = sum(path.stat().st_size for path in artifacts)
    return {
        "target": target,
        "seconds": dt,
        "peak_rss_mib": peak_rss_mib,
        "size_bytes": size_bytes,
        "artifacts": [str(path.relative_to(build_dir)) for path in artifacts],
    }


def compare_reports(
    baseline, candidate, max_time_ratio=None, max_size_ratio=None, max_rss_ratio=None
):
    """Compare baseline and candidate build-metric JSON payloads."""
    if not isinstance(baseline, dict) or not isinstance(baseline.get("targets"), dict):
        raise TypeError("baseline report must contain a targets object")
    if not isinstance(candidate, dict) or not isinstance(candidate.get("targets"), dict):
        raise TypeError("candidate report must contain a targets object")

    common = sorted(set(baseline["targets"]) & set(candidate["targets"]))
    if not common:
        raise ValueError("no common targets between baseline and candidate reports")

    rows = []
    violations = []
    for name in common:
        b = baseline["targets"][name]
        c = candidate["targets"][name]
        time_ratio = c["seconds"] / b["seconds"] if b["seconds"] > 0 else None
        size_ratio = c["size_bytes"] / b["size_bytes"] if b["size_bytes"] > 0 else None
        b_rss = b.get("peak_rss_mib")
        c_rss = c.get("peak_rss_mib")
        rss_ratio = c_rss / b_rss if b_rss and c_rss is not None and b_rss > 0 else None

        status = "ok"
        if max_time_ratio is not None and time_ratio is not None and time_ratio > max_time_ratio:
            status = "fail"
            violations.append(
                f"{name}: time ratio {time_ratio:.3f} > max_time_ratio {max_time_ratio:.3f}"
            )
        if max_size_ratio is not None and size_ratio is not None and size_ratio > max_size_ratio:
            status = "fail"
            violations.append(
                f"{name}: size ratio {size_ratio:.3f} > max_size_ratio {max_size_ratio:.3f}"
            )
        if max_rss_ratio is not None and rss_ratio is not None and rss_ratio > max_rss_ratio:
            status = "fail"
            violations.append(
                f"{name}: peak RSS ratio {rss_ratio:.3f} > max_rss_ratio {max_rss_ratio:.3f}"
            )

        rows.append(
            {
                "target": name,
                "baseline_seconds": b["seconds"],
                "candidate_seconds": c["seconds"],
                "time_ratio": time_ratio,
                "baseline_size_bytes": b["size_bytes"],
                "candidate_size_bytes": c["size_bytes"],
                "size_ratio": size_ratio,
                "baseline_rss_mib": b_rss,
                "candidate_rss_mib": c_rss,
                "rss_ratio": rss_ratio,
                "status": status,
            }
        )
    return {"status": "fail" if violations else "pass", "violations": violations, "rows": rows}


def format_markdown(comparison):
    """Render a build-metrics comparison report as a Markdown table."""
    lines = [
        "| Target | Base (s) | Cand (s) | Time ratio | Base (KiB) | Cand (KiB) | Size ratio | Peak RSS ratio | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in comparison["rows"]:
        tr = f"{row['time_ratio']:.2f}x" if row["time_ratio"] is not None else "n/a"
        sr = f"{row['size_ratio']:.2f}x" if row["size_ratio"] is not None else "n/a"
        rr = f"{row['rss_ratio']:.2f}x" if row["rss_ratio"] is not None else "n/a"
        lines.append(
            f"| `{row['target']}` | {row['baseline_seconds']:.2f} | "
            f"{row['candidate_seconds']:.2f} | {tr} | "
            f"{row['baseline_size_bytes'] / 1024.0:.1f} | "
            f"{row['candidate_size_bytes'] / 1024.0:.1f} | {sr} | {rr} | {row['status']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit codes: 0 pass, 1 threshold violation, 2 invalid input or build failure.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    meas = sub.add_parser("measure", help="measure target build time, peak RSS, and size")
    meas.add_argument("--build-dir", required=True, help="configured CMake build directory")
    meas.add_argument("--targets", nargs="+", required=True, help="CMake target names")
    meas.add_argument("--jobs", type=int, default=1, help="parallel build jobs (default: 1)")
    meas.add_argument(
        "--clean-targets",
        action="store_true",
        help="delete each target's objects and outputs before timing its build",
    )
    meas.add_argument("--output", default=None, help="optional path to write JSON report")

    cmp_p = sub.add_parser("compare", help="compare two build_metrics JSON reports")
    cmp_p.add_argument("--baseline", required=True, help="baseline JSON report")
    cmp_p.add_argument("--candidate", required=True, help="candidate JSON report")
    cmp_p.add_argument("--max-time-ratio", type=float, default=None)
    cmp_p.add_argument("--max-size-ratio", type=float, default=None)
    cmp_p.add_argument("--max-rss-ratio", type=float, default=None)
    cmp_p.add_argument("--output-md", default=None, help="optional Markdown summary path")

    args = parser.parse_args(argv)
    try:
        if args.command == "measure":
            build_dir = Path(args.build_dir)
            if not build_dir.is_dir():
                raise ValueError(f"build directory not found: {build_dir}")
            results = {}
            for target in args.targets:
                results[target] = measure_target(
                    build_dir, target, jobs=args.jobs, clean=args.clean_targets
                )
            report = {
                "build_dir": str(build_dir),
                "platform": sys.platform,
                "jobs": args.jobs,
                "targets": results,
            }
            text = json.dumps(report, indent=2)
            if args.output:
                Path(args.output).write_text(text + "\n", encoding="utf-8")
            print(text)
            return 0

        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        comparison = compare_reports(
            baseline,
            candidate,
            max_time_ratio=args.max_time_ratio,
            max_size_ratio=args.max_size_ratio,
            max_rss_ratio=args.max_rss_ratio,
        )
        if args.output_md:
            Path(args.output_md).write_text(format_markdown(comparison), encoding="utf-8")
        print(json.dumps(comparison, indent=2))
        return 1 if comparison["status"] == "fail" else 0
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
