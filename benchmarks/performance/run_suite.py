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
"""Run, compare, and archive SUNDIALS Google Benchmark and legacy suites."""

import argparse
import json
import os
import platform
import re
import shlex
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import compare, signals
else:
    import compare
    import signals

DEFAULT_MANIFEST = Path(__file__).with_name("suites.json")


def load_manifest(path=None):
    """Load and validate the declarative benchmark suite manifest."""
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise TypeError("manifest must be a JSON object with a 'profiles' mapping")
    return data


def resolve_case(manifest, case):
    """Merge executable metadata from the manifest's 'executables' map into case."""
    exes = manifest.get("executables", {})
    exe_meta = exes.get(case["exe"], {})
    merged = {**exe_meta, **case}
    merged.setdefault("kind", "gbench" if "filter" in merged else "legacy")
    return merged


def discover_executable(build_dir, entry):
    """Locate a benchmark binary in either an in-tree or standalone build directory."""
    root = Path(build_dir)
    name = entry["exe"]
    rel = entry.get("intree_path")
    candidates = []
    if rel:
        candidates.append(root / rel)
        candidates.append(root / f"{rel}.exe")
    candidates.extend(
        [
            root / name,
            root / f"{name}.exe",
            root / "Release" / name,
            root / "Release" / f"{name}.exe",
        ]
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def build_command(
    exe_path,
    entry,
    mode="compare",
    min_time=None,
    mpiexec="mpiexec",
    mpi_ranks=2,
    mpi_args=None,
):
    """Construct the shell-free argv list for a Google Benchmark or legacy case."""
    if entry.get("kind") == "gbench":
        argv = [
            str(exe_path),
            f"--benchmark_filter={entry['filter']}",
            "--benchmark_format=json",
        ]
        # MPI benchmarks pin ->Iterations(...) so all ranks execute identically.
        if not entry.get("mpi"):
            if mode == "smoke":
                argv.append("--benchmark_min_time=1x")
            elif min_time:
                argv.append(f"--benchmark_min_time={min_time}")
    else:
        argv = [str(exe_path), *(str(a) for a in entry.get("args", ()))]
    if entry.get("mpi"):
        extra = list(mpi_args) if mpi_args else []
        ranks = entry.get("mpi_ranks", mpi_ranks)
        argv = [mpiexec, *extra, "-n", str(ranks), *argv]
    return argv


def expand_cases(manifest, profile_name, filter_regex=None):
    """Resolve a named profile (supporting 'include' composition) into case dicts."""
    profiles = manifest["profiles"]
    if profile_name not in profiles:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {sorted(profiles)}")

    seen = set()
    collected = []

    def _visit(name):
        if name in seen:
            return
        seen.add(name)
        prof = profiles[name]
        for inc in prof.get("include", []):
            _visit(inc)
        for case in prof.get("cases", []):
            collected.append(resolve_case(manifest, case))

    _visit(profile_name)
    if filter_regex:
        pat = re.compile(filter_regex)
        collected = [c for c in collected if pat.search(c["id"]) or pat.search(c["exe"])]
    return collected


def collect_metadata():
    """Capture lightweight system metadata for archived JSON reports."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }


def format_compare_markdown(results):
    """Render a suite comparison report as a Markdown summary table."""
    lines = ["| Case | Median ratio | 95% CI | Status |", "|---|---:|---:|---|"]
    for item in results:
        if item["status"] == "skipped":
            lines.append(f"| `{item['id']}` | - | - | skipped ({item.get('reason', '')}) |")
            continue
        ci = item["ci_ratio"]
        lines.append(
            f"| `{item['id']}` | {item['median_ratio']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | {item['status']} |"
        )
    return "\n".join(lines) + "\n"


def run_smoke(args, manifest):
    cases = expand_cases(manifest, args.profile, args.filter)
    mpi_args = shlex.split(args.mpi_args) if args.mpi_args else []
    results = []
    failed = 0
    for case in cases:
        exe = discover_executable(args.build_dir, case)
        if exe is None:
            results.append({"id": case["id"], "status": "skipped", "reason": "binary not built"})
            continue
        argv = build_command(
            exe,
            case,
            mode="smoke",
            mpiexec=args.mpiexec,
            mpi_ranks=args.mpi_ranks,
            mpi_args=mpi_args,
        )
        try:
            if case.get("kind") == "example":
                with tempfile.TemporaryDirectory() as tmp:
                    meas = compare.measure_example(
                        argv,
                        time_regex=case.get("time_regex"),
                        check_regex=case.get("check_regex"),
                        cwd=tmp,
                    )
            else:
                meas = compare.measure(argv)
            results.append(
                {
                    "id": case["id"],
                    "status": "pass",
                    "seconds": meas["seconds"],
                    "check": meas["check"],
                    "argv": argv,
                }
            )
        except compare.BenchmarkNotFoundError:
            if case.get("optional"):
                results.append(
                    {"id": case["id"], "status": "skipped", "reason": "benchmark not compiled"}
                )
                continue
            failed += 1
            results.append(
                {
                    "id": case["id"],
                    "status": "fail",
                    "error": "benchmark filter matched no benchmarks",
                    "argv": argv,
                }
            )
        except (OSError, ValueError) as exc:
            failed += 1
            results.append({"id": case["id"], "status": "fail", "error": str(exc), "argv": argv})

    report = {
        "mode": "smoke",
        "profile": args.profile,
        "build_dir": str(args.build_dir),
        "metadata": collect_metadata(),
        "results": results,
    }
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for item in results:
        if item["status"] == "pass":
            print(f"PASS {item['id']} ({item['seconds']:.3e}s)")
        elif item["status"] == "skipped":
            print(f"SKIP {item['id']} ({item['reason']})")
        else:
            print(f"FAIL {item['id']}: {item['error']}", file=sys.stderr)
    return 1 if failed else 0


def run_compare(args, manifest):
    cases = expand_cases(manifest, args.profile, args.filter)
    mpi_args = shlex.split(args.mpi_args) if args.mpi_args else []
    results = []
    exit_code = 0
    for case in cases:
        b_exe = discover_executable(args.baseline_dir, case)
        c_exe = discover_executable(args.candidate_dir, case)
        if b_exe is None or c_exe is None:
            results.append(
                {"id": case["id"], "status": "skipped", "reason": "binary missing on one side"}
            )
            continue
        b_argv = build_command(
            b_exe,
            case,
            mode="compare",
            min_time=args.min_time,
            mpiexec=args.mpiexec,
            mpi_ranks=args.mpi_ranks,
            mpi_args=mpi_args,
        )
        c_argv = build_command(
            c_exe,
            case,
            mode="compare",
            min_time=args.min_time,
            mpiexec=args.mpiexec,
            mpi_ranks=args.mpi_ranks,
            mpi_args=mpi_args,
        )
        try:
            if case.get("kind") == "example":
                with tempfile.TemporaryDirectory() as tmp:
                    pairs = list(
                        compare.collect_pairs(
                            b_argv,
                            c_argv,
                            args.pairs,
                            measure_fn=lambda cmd, _cwd=tmp, _case=case: compare.measure_example(
                                cmd,
                                time_regex=_case.get("time_regex"),
                                check_regex=_case.get("check_regex"),
                                cwd=_cwd,
                            ),
                        )
                    )
            else:
                pairs = list(compare.collect_pairs(b_argv, c_argv, args.pairs))
        except ValueError as exc:
            if case.get("optional") and isinstance(exc.__cause__, compare.BenchmarkNotFoundError):
                results.append(
                    {"id": case["id"], "status": "skipped", "reason": "benchmark not compiled"}
                )
                continue
            raise
        analysis = compare.analyze(pairs, seed=args.seed, reps=args.reps)
        analysis["id"] = case["id"]
        analysis["source"] = {"baseline_argv": b_argv, "candidate_argv": c_argv}
        results.append(analysis)
        if analysis["status"] == "fail":
            exit_code = 1
        elif analysis["status"] == "inconclusive" and exit_code == 0:
            exit_code = 3

    report = {
        "mode": "compare",
        "profile": args.profile,
        "baseline_dir": str(args.baseline_dir),
        "candidate_dir": str(args.candidate_dir),
        "metadata": collect_metadata(),
        "results": results,
    }
    md = format_compare_markdown(results)
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.output_md:
        Path(args.output_md).write_text(md, encoding="utf-8")
    print(md, end="")
    return exit_code


def run_signals(args, manifest):
    cases = expand_cases(manifest, args.profile, args.filter)
    mpi_args = shlex.split(args.mpi_args) if args.mpi_args else []
    results = []
    triggered = 0
    for case in cases:
        b_exe = discover_executable(args.baseline_dir, case)
        c_exe = discover_executable(args.candidate_dir, case)
        if b_exe is None or c_exe is None:
            results.append(
                {"id": case["id"], "status": "skipped", "reason": "binary missing on one side"}
            )
            continue
        b_argv = build_command(
            b_exe,
            case,
            mode="signals",
            min_time=args.min_time,
            mpiexec=args.mpiexec,
            mpi_ranks=args.mpi_ranks,
            mpi_args=mpi_args,
        )
        c_argv = build_command(
            c_exe,
            case,
            mode="signals",
            min_time=args.min_time,
            mpiexec=args.mpiexec,
            mpi_ranks=args.mpi_ranks,
            mpi_args=mpi_args,
        )
        try:
            if case.get("kind") == "example":
                with tempfile.TemporaryDirectory() as tmp:
                    b_ins = signals.measure_instructions(b_argv, cwd=tmp)
                    c_ins = signals.measure_instructions(c_argv, cwd=tmp)
            else:
                b_ins = signals.measure_instructions(b_argv)
                c_ins = signals.measure_instructions(c_argv)
        except compare.BenchmarkNotFoundError:
            if case.get("optional"):
                results.append(
                    {"id": case["id"], "status": "skipped", "reason": "benchmark not compiled"}
                )
                continue
            raise
        trig = 100 * c_ins > 101 * b_ins
        if trig:
            triggered += 1
        results.append(
            {
                "id": case["id"],
                "baseline_instructions": b_ins,
                "candidate_instructions": c_ins,
                "ratio": c_ins / b_ins,
                "status": "trigger_timing" if trig else "no_trigger",
            }
        )
    report = {
        "mode": "signals",
        "profile": args.profile,
        "metadata": collect_metadata(),
        "results": results,
    }
    text = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if triggered else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit codes: 0 pass, 1 fail/trigger, 2 invalid, 3 inconclusive.",
    )
    parser.add_argument("--mode", required=True, choices=("smoke", "compare", "signals"))
    parser.add_argument("--manifest", default=None, help="path to suites.json manifest")
    parser.add_argument("--profile", default="smoke", help="suite profile name")
    parser.add_argument("--filter", default=None, help="regex filter on case id or executable")
    parser.add_argument("--build-dir", default=None, help="build directory for --mode smoke")
    parser.add_argument("--baseline-dir", default=None, help="baseline build directory")
    parser.add_argument("--candidate-dir", default=None, help="candidate build directory")
    parser.add_argument("--pairs", type=int, default=compare.MIN_PAIRS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument(
        "--min-time",
        default=None,
        help="optional --benchmark_min_time value passed to non-MPI Google Benchmark cases",
    )
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--mpi-ranks", type=int, default=2)
    parser.add_argument("--mpi-args", default="")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
        if args.mode == "smoke":
            if not args.build_dir:
                raise ValueError("--build-dir is required for --mode smoke")
            return run_smoke(args, manifest)
        if not args.baseline_dir or not args.candidate_dir:
            raise ValueError("--baseline-dir and --candidate-dir are required")
        if args.mode == "compare":
            if args.pairs < compare.MIN_PAIRS or args.pairs % 2 != 0:
                raise ValueError(f"--pairs must be an even integer >= {compare.MIN_PAIRS}")
            return run_compare(args, manifest)
        return run_signals(args, manifest)
    except (OSError, re.error, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
