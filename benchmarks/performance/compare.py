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
"""Gate a candidate on the 95% paired bootstrap CI of its median slowdown."""

import argparse
import json
import math
import random
import re
import shlex
import subprocess
import sys
import time

MIN_PAIRS = 30
MIN_REPS = 1000
MAX_RATIO = 1.01
TIMING = re.compile(r"seconds=(\S+)(?:[ \t]+check=(\S+))?")
TIME_UNITS = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}


class BenchmarkNotFoundError(ValueError):
    """Raised when a Google Benchmark filter matches zero compiled benchmarks."""


def command_argv(value):
    try:
        argv = json.loads(value) if value.lstrip().startswith("[") else shlex.split(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(arg, str) and "\0" not in arg for arg in argv)
        or not argv[0]
    ):
        raise argparse.ArgumentTypeError("expected a nonempty command argv")
    return argv


def positive_seconds(value):
    if type(value) not in (int, float):
        raise ValueError("seconds must be numeric")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("seconds must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("seconds must be finite and positive")
    return value


def parse_gbench_json(text):
    """Extract one iteration timing and optional check label from Google Benchmark JSON."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid Google Benchmark JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
        raise TypeError("expected Google Benchmark JSON with a 'benchmarks' array")
    benches = data["benchmarks"]
    if len(benches) == 0:
        raise BenchmarkNotFoundError("expected exactly 1 benchmark entry, got 0")
    if len(benches) != 1 or not isinstance(benches[0], dict):
        raise ValueError(f"expected exactly 1 benchmark entry, got {len(benches)}")
    entry = benches[0]
    if entry.get("error_occurred"):
        raise ValueError(f"benchmark error: {entry.get('error_message', 'unknown error')}")
    if entry.get("run_type", "iteration") != "iteration":
        raise ValueError(f"expected iteration run_type, got {entry.get('run_type')!r}")
    unit = entry.get("time_unit")
    if unit not in TIME_UNITS:
        raise ValueError(f"unsupported Google Benchmark time_unit: {unit!r}")
    seconds = positive_seconds(entry.get("real_time")) * TIME_UNITS[unit]
    raw_label = entry.get("label")
    check = None
    if isinstance(raw_label, str) and raw_label:
        check = raw_label.removeprefix("check=")
    return {"seconds": seconds, "check": check}


def measure(argv):
    result = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"exit status {result.returncode}: {result.stderr.strip()}")
    stripped = result.stdout.lstrip()
    if stripped.startswith("{"):
        return parse_gbench_json(stripped)
    if "Failed to match any benchmarks against regex:" in result.stdout or (
        "Failed to match any benchmarks against regex:" in result.stderr
    ):
        raise BenchmarkNotFoundError(result.stdout.strip() or result.stderr.strip())
    lines = result.stdout.splitlines()
    match = TIMING.fullmatch(lines[0]) if len(lines) == 1 else None
    if match is None:
        raise ValueError(
            "expected Google Benchmark JSON or one line: seconds=<value> [check=<token>]"
        )
    return {"seconds": positive_seconds(float(match[1])), "check": match[2]}


def _normalize_check_token(match):
    if match.groups():
        parts = [re.sub(r"\s+", "_", g.strip()) for g in match.groups() if g is not None]
        token = ":".join(p for p in parts if p)
    else:
        token = re.sub(r"\s+", "_", match.group(0).strip())
    if not token:
        raise ValueError("check regex matched an empty token")
    return token


def measure_example(argv, time_regex=None, check_regex=None, cwd=None):
    """Run an example or legacy app, timing wall-clock runtime or parsing stdout."""
    start = time.perf_counter()
    result = subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
        check=False,
    )
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        raise ValueError(f"exit status {result.returncode}: {result.stderr.strip()}")
    if time_regex is not None:
        t_match = re.search(time_regex, result.stdout)
        if t_match is None:
            raise ValueError(f"time regex {time_regex!r} did not match stdout")
        raw_time = t_match.group(1) if t_match.groups() else t_match.group(0)
        seconds = positive_seconds(float(raw_time))
    else:
        seconds = positive_seconds(elapsed)
    check = None
    if check_regex is not None:
        c_match = re.search(check_regex, result.stdout)
        if c_match is None:
            raise ValueError(f"check regex {check_regex!r} did not match stdout")
        check = _normalize_check_token(c_match)
    return {"seconds": seconds, "check": check}


def pair_order(index):
    # Alternate which build runs first so a change in machine load over time
    # does not always favor the same build.
    return "AB" if index % 2 == 0 else "BA"


def collect_pairs(baseline, candidate, count, measure_fn=None):
    fn = measure if measure_fn is None else measure_fn
    commands = {"A": ("baseline", baseline), "B": ("candidate", candidate)}
    for index in range(count):
        order = pair_order(index)
        pair = {"order": order}
        for side in order:
            name, argv = commands[side]
            try:
                pair[name] = fn(argv)
            except (OSError, TypeError, ValueError) as exc:
                raise ValueError(f"pair {index + 1}, {name}: {exc}") from exc
        yield pair


def validate_pair(pair, index):
    if not isinstance(pair, dict) or pair.get("order") != pair_order(index):
        raise ValueError(f"expected execution order {pair_order(index)}")
    entry = {"pair": index + 1, "order": pair["order"]}
    for name in ("baseline", "candidate"):
        measurement = pair.get(name)
        if not isinstance(measurement, dict):
            raise TypeError(f"missing {name} measurement or invalid measurement object")
        check = measurement.get("check")
        if check is not None and (
            not isinstance(check, str) or re.fullmatch(r"\S+", check) is None
        ):
            raise ValueError(f"invalid {name} check token")
        entry[name] = {"seconds": positive_seconds(measurement.get("seconds")), "check": check}
    baseline, candidate = entry["baseline"], entry["candidate"]
    if baseline["check"] != candidate["check"]:
        raise ValueError(f"check mismatch: {baseline['check']!r} != {candidate['check']!r}")
    ratio = candidate["seconds"] / baseline["seconds"]
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("candidate/baseline ratio must be finite and positive")
    entry["ratio"] = ratio
    return entry


def quantile(sorted_values, probability):
    position = probability * (len(sorted_values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    a, b = sorted_values[lower], sorted_values[upper]
    return a + (b - a) * (position - lower)


def analyze(pairs, seed, reps):
    if reps < MIN_REPS:
        raise ValueError(f"the gate requires at least {MIN_REPS} bootstrap replicates")
    entries = []
    for index, pair in enumerate(pairs):
        try:
            entry = validate_pair(pair, index)
            if entries and entry["baseline"]["check"] != entries[0]["baseline"]["check"]:
                raise ValueError("check token changed between pairs")
            entries.append(entry)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pair {index + 1}: {exc}") from exc
    if len(entries) < MIN_PAIRS:
        raise ValueError(f"the gate requires at least {MIN_PAIRS} complete pairs")
    if len(entries) % 2 != 0:
        raise ValueError("the gate requires an even number of AB/BA pairs")

    # Resample AB and BA pairs separately so every bootstrap replicate keeps
    # exact AB/BA execution-order balance; never resample sides separately.
    ratios = [entry["ratio"] for entry in entries]
    ab_ratios = [entry["ratio"] for entry in entries if entry["order"] == "AB"]
    ba_ratios = [entry["ratio"] for entry in entries if entry["order"] == "BA"]
    rng = random.Random(seed)
    medians = sorted(
        quantile(
            sorted(
                rng.choices(ab_ratios, k=len(ab_ratios)) + rng.choices(ba_ratios, k=len(ba_ratios))
            ),
            0.5,
        )
        for _ in range(reps)
    )
    lower, upper = quantile(medians, 0.025), quantile(medians, 0.975)
    if upper <= MAX_RATIO:
        status = "pass"
    elif lower > MAX_RATIO:
        status = "fail"
    else:
        status = "inconclusive"
    return {
        "status": status,
        "pair_count": len(entries),
        "pairs": entries,
        "seed": seed,
        "reps": reps,
        "ratio_limit": MAX_RATIO,
        "median_ratio": quantile(sorted(ratios), 0.5),
        "ci_method": "AB/BA-stratified paired bootstrap percentile (linear interpolation)",
        "ci_level": 0.95,
        "ci_ratio": [lower, upper],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit codes: 0 pass, 1 fail, 2 invalid input or run, 3 inconclusive.",
    )
    parser.add_argument("--baseline", type=command_argv, help="A: quoted command or JSON argv")
    parser.add_argument("--candidate", type=command_argv, help="B: quoted command or JSON argv")
    parser.add_argument("--archive", help="reanalyze the pairs from a prior JSON report")
    parser.add_argument(
        "--pairs", type=int, help=f"live pair count (default and minimum: {MIN_PAIRS})"
    )
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    parser.add_argument(
        "--reps",
        type=int,
        default=10000,
        help=f"bootstrap replicates (default: 10000, minimum: {MIN_REPS})",
    )
    parser.add_argument(
        "--example-mode",
        action="store_true",
        help="measure wall-clock runtime (or --time-regex) of example executables",
    )
    parser.add_argument(
        "--time-regex",
        default=None,
        help="optional regex extracting elapsed seconds from example stdout (implies --example-mode)",
    )
    parser.add_argument(
        "--check-regex",
        default=None,
        help="optional regex extracting a check token from example stdout (implies --example-mode)",
    )
    args = parser.parse_args(argv)
    if args.archive is not None:
        if any(arg is not None for arg in (args.baseline, args.candidate, args.pairs)):
            parser.error("--archive cannot be combined with --baseline, --candidate, or --pairs")
    elif args.baseline is None or args.candidate is None:
        parser.error("provide both --baseline and --candidate, or use --archive")
    elif args.pairs is not None and (args.pairs < MIN_PAIRS or args.pairs % 2 != 0):
        parser.error(f"the gate requires an even number of pairs (>= {MIN_PAIRS})")

    try:
        if args.archive is not None:
            with open(args.archive, encoding="utf-8") as stream:
                archive = json.load(stream)
            if not isinstance(archive, dict) or not isinstance(archive.get("pairs"), list):
                raise ValueError("expected an archived JSON object with a pairs array")
            pairs = archive["pairs"]
            source = {"archive": args.archive}
        else:
            if args.example_mode or args.time_regex is not None or args.check_regex is not None:

                def _measure_fn(cmd):
                    return measure_example(
                        cmd, time_regex=args.time_regex, check_regex=args.check_regex
                    )

            else:
                _measure_fn = None
            pairs = collect_pairs(
                args.baseline, args.candidate, args.pairs or MIN_PAIRS, measure_fn=_measure_fn
            )
            source = {"baseline_argv": args.baseline, "candidate_argv": args.candidate}
        report = analyze(pairs, args.seed, args.reps)
    except (OSError, TypeError, ValueError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2

    report["source"] = source
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"pass": 0, "fail": 1, "inconclusive": 3}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
