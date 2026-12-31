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
"""Screen for ISA changes, instruction growth, or GPU ptxas spills."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .compare import command_argv
else:
    from compare import command_argv

ISA_TOOLS = {"cuda": ("cuobjdump", "--dump-sass"), "amdgpu": ("llvm-objdump", "-d", "-z", "-r")}
ISA_INSTRUCTION = {
    "cuda": re.compile(r"^/\*[0-9a-fA-F]+\*/\s*\{?\s*(?:@!?\w+\s+)?[A-Z]\w*[^;]*;"),
    "amdgpu": re.compile(r"^[a-zA-Z]\w*.*?\s*//\s*[0-9a-fA-F]+:\s+[0-9a-fA-F]{8}\b"),
}
OBJDUMP_HEADER = re.compile(r".+:\s+file format (\S+)")
DIAGNOSTIC = re.compile(
    r"^(?:cuobjdump\b|llvm-objdump\b|(?:fatal|error|warning)\s*:)", re.IGNORECASE
)
PERF_EVENT = "instructions:u"
PERF_HYBRID_EVENT = re.compile(
    r"^[A-Za-z0-9_.-]+/instructions/(?:u|.*u.*)$|^[A-Za-z0-9_.-]+/instructions:u$"
)
PERF_SEPARATOR = ";"

PTXAS_COMPILE = re.compile(r"Compiling entry function '([^']+)'(?: for '([^']+)')?")
PTXAS_PROPS = re.compile(r"Function properties for (\S+)")
PTXAS_STACK_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
PTXAS_REGS = re.compile(r"Used\s+(\d+)\s+registers")
PTXAS_LMEM = re.compile(r"(\d+)\s+bytes lmem")
PTXAS_SMEM = re.compile(r"(\d+)\s+bytes smem")


def parse_isa(text, backend):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # Keep layout, labels, encodings, and operands. Only strip the input filename.
    if backend == "amdgpu" and lines and (header := OBJDUMP_HEADER.fullmatch(lines[0])):
        lines[0] = f"file format {header[1]}"
    if "\0" in text or "\x1b" in text or any(DIAGNOSTIC.match(line) for line in lines):
        raise ValueError(f"invalid {backend} disassembly (diagnostic or non-text output)")
    if not any(ISA_INSTRUCTION[backend].match(line) for line in lines):
        raise ValueError(f"no {backend} instructions found in disassembly")
    return lines


def read_isa(path, backend, prepared):
    if prepared:
        return parse_isa(Path(path).read_text(encoding="utf-8"), backend)

    tool = ISA_TOOLS[backend]
    result = subprocess.run(
        [*tool, os.path.abspath(path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode or result.stderr.strip():
        raise ValueError(f"{tool[0]} (exit {result.returncode}): {result.stderr.strip()}")
    return parse_isa(result.stdout, backend)


def parse_perf(text):
    rows = [
        line.split(PERF_SEPARATOR)
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows or any(len(row) < 5 for row in rows):
        raise ValueError(f"expected perf stat rows for {PERF_EVENT}")

    seen_events = set()
    total = 0
    for row in rows:
        count, unit, event, runtime, running = (field.strip() for field in row[:5])
        if unit:
            raise ValueError(f"expected an unambiguous perf stat count for {PERF_EVENT}")
        if event != PERF_EVENT and not PERF_HYBRID_EVENT.fullmatch(event):
            raise ValueError(f"expected an unambiguous perf stat count for {PERF_EVENT}")
        if event in seen_events:
            raise ValueError(f"duplicate perf stat event row: {event!r}")
        seen_events.add(event)
        if not re.fullmatch(r"[0-9]+", count):
            raise ValueError(f"{PERF_EVENT} count unavailable: {count!r}")
        val = int(count)
        # On hybrid CPUs an unused PMU (e.g. E-core when pinned to P-core) may
        # legitimately report 0 instructions with 0 runtime; only enforce
        # 100% scheduling on active PMUs and require a positive total.
        if val > 0 or len(rows) == 1:
            if val <= 0:
                raise ValueError(f"{PERF_EVENT} count not positive: {count!r}")
            if (
                not re.fullmatch(r"[0-9]+", runtime)
                or int(runtime) <= 0
                or not re.fullmatch(r"100(?:\.0+)?", running)
            ):
                raise ValueError(f"{PERF_EVENT} not fully scheduled (perf reports {running!r}%)")
        total += val

    if len(rows) > 1 and PERF_EVENT in seen_events:
        raise ValueError(f"expected either one {PERF_EVENT} row or distinct PMU-qualified rows")
    if total <= 0:
        raise ValueError(f"{PERF_EVENT} total count not positive: {total}")
    return total


def measure_instructions(argv, cwd=None):
    if sys.platform != "linux":
        raise ValueError("retired-instruction measurement requires Linux perf stat")
    # Benchmark stdout/stderr must not be mistaken for the counter record.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stats:
        fd = stats.fileno()
        result = subprocess.run(
            [
                "perf",
                "stat",
                "-x",
                PERF_SEPARATOR,
                "--no-big-num",
                "-e",
                PERF_EVENT,
                "--log-fd",
                str(fd),
                "--",
                *argv,
            ],
            pass_fds=(fd,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "LC_ALL": "C"},
            cwd=cwd,
            check=False,
        )
        if result.returncode:
            raise ValueError(f"perf stat (exit {result.returncode}): {result.stderr.strip()}")
        stats.seek(0)
        return parse_perf(stats.read())


def parse_ptxas(text, kernel_regex=None):
    """Parse nvcc --ptxas-options=-v output into per-kernel resource metrics."""
    compiled = re.compile(kernel_regex) if kernel_regex else None
    kernels = {}
    current = None
    for line in text.splitlines():
        m_compile = PTXAS_COMPILE.search(line)
        if m_compile:
            name = m_compile.group(1)
            arch = m_compile.group(2)
            key = f"{name}@{arch}" if arch else name
            entry = kernels.setdefault(
                key,
                {
                    "kernel": name,
                    "arch": arch,
                    "registers": None,
                    "stack_frame": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "lmem_bytes": 0,
                    "smem_bytes": 0,
                },
            )
            current = entry
            continue
        m_props = PTXAS_PROPS.search(line)
        if m_props:
            name = m_props.group(1)
            # Match the most recent entry with this kernel name (or create one).
            matched = None
            if current is not None and current["kernel"] == name:
                matched = current
            else:
                for entry in reversed(list(kernels.values())):
                    if entry["kernel"] == name:
                        matched = entry
                        break
            if matched is None:
                matched = {
                    "kernel": name,
                    "arch": None,
                    "registers": None,
                    "stack_frame": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "lmem_bytes": 0,
                    "smem_bytes": 0,
                }
                kernels[name] = matched
            current = matched
            continue
        if current is None:
            continue
        m_spill = PTXAS_STACK_SPILL.search(line)
        if m_spill:
            current["stack_frame"] = max(current["stack_frame"], int(m_spill.group(1)))
            current["spill_stores"] = max(current["spill_stores"], int(m_spill.group(2)))
            current["spill_loads"] = max(current["spill_loads"], int(m_spill.group(3)))
        m_regs = PTXAS_REGS.search(line)
        if m_regs:
            regs = int(m_regs.group(1))
            if current["registers"] is None or regs > current["registers"]:
                current["registers"] = regs
        m_lmem = PTXAS_LMEM.search(line)
        if m_lmem:
            current["lmem_bytes"] = max(current["lmem_bytes"], int(m_lmem.group(1)))
        m_smem = PTXAS_SMEM.search(line)
        if m_smem:
            current["smem_bytes"] = max(current["smem_bytes"], int(m_smem.group(1)))

    selected = {
        key: info
        for key, info in kernels.items()
        if compiled is None or compiled.search(info["kernel"])
    }
    if not selected:
        raise ValueError("no matching ptxas kernel entries found")
    return selected


def check_ptxas(kernels, max_lmem=None, max_spill=None, baseline=None):
    """Return a list of threshold or baseline-regression violations."""
    violations = []
    for key, info in sorted(kernels.items()):
        spills = info["spill_stores"] + info["spill_loads"]
        if max_lmem is not None and info["lmem_bytes"] > max_lmem:
            violations.append(
                f"{key}: lmem_bytes={info['lmem_bytes']} exceeds max_lmem={max_lmem}"
            )
        if max_spill is not None and (
            info["spill_stores"] > max_spill or info["spill_loads"] > max_spill
        ):
            violations.append(
                f"{key}: spills=({info['spill_stores']} store, {info['spill_loads']} load) "
                f"exceed max_spill={max_spill}"
            )
        if baseline is not None and key in baseline:
            base = baseline[key]
            base_spills = base["spill_stores"] + base["spill_loads"]
            if spills > base_spills:
                violations.append(f"{key}: total spills grew from {base_spills} to {spills}")
            if info["lmem_bytes"] > base["lmem_bytes"]:
                violations.append(
                    f"{key}: lmem_bytes grew from {base['lmem_bytes']} to {info['lmem_bytes']}"
                )
    return violations


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Exit codes: 0 no timing trigger, 1 trigger/violation, 2 invalid.",
    )
    modes = parser.add_subparsers(dest="signal", required=True)
    isa = modes.add_parser(
        "isa",
        help="compare GPU disassembly",
        description="Compare CUDA binaries or already-extracted AMDGPU code objects.",
        epilog=(
            "For --prepared, capture successful stdout from 'cuobjdump --dump-sass FILE' "
            "or 'llvm-objdump -d -z -r FILE' (use the same tool version and target for both)."
        ),
    )
    isa.add_argument("backend", choices=ISA_TOOLS)
    isa.add_argument("baseline")
    isa.add_argument("candidate")
    isa.add_argument("--prepared", action="store_true", help="inputs are disassembly text files")
    cpu = modes.add_parser(
        "cpu",
        help="compare Linux perf retired user-space instructions",
        description=(
            "Measure whole-process user-space instructions (including startup and inherited "
            "tasks, not just the kernel under test). An increase >1% triggers dedicated timing."
        ),
    )
    for side in ("baseline", "candidate"):
        cpu.add_argument(
            f"--{side}", required=True, type=command_argv, help="quoted command or JSON argv"
        )
    ptxas = modes.add_parser(
        "ptxas", help="parse nvcc --ptxas-options=-v output and check local-memory/spill limits"
    )
    ptxas.add_argument("log_file", help="path to captured nvcc --ptxas-options=-v log")
    ptxas.add_argument("--kernel", default=None, help="regex filter on mangled/demangled name")
    ptxas.add_argument(
        "--max-lmem",
        type=int,
        nargs="?",
        const=0,
        default=None,
        help="maximum allowed lmem bytes per kernel (default 0 when flag is passed)",
    )
    ptxas.add_argument(
        "--max-spill",
        type=int,
        nargs="?",
        const=0,
        default=None,
        help="maximum allowed spill store/load bytes per kernel (default 0 when flag is passed)",
    )
    ptxas.add_argument(
        "--baseline", default=None, help="optional baseline ptxas log to compare spills against"
    )
    args = parser.parse_args(argv)

    if args.signal == "ptxas":
        if (args.max_lmem is not None and args.max_lmem < 0) or (
            args.max_spill is not None and args.max_spill < 0
        ):
            print(f"{parser.prog}: thresholds must be non-negative", file=sys.stderr)
            return 2
        try:
            text = Path(args.log_file).read_text(encoding="utf-8", errors="replace")
            kernels = parse_ptxas(text, args.kernel)
            baseline = None
            if args.baseline is not None:
                base_text = Path(args.baseline).read_text(encoding="utf-8", errors="replace")
                baseline = parse_ptxas(base_text, args.kernel)
        except (OSError, re.error, ValueError) as exc:
            print(f"{parser.prog}: invalid ptxas input: {exc}", file=sys.stderr)
            return 2

        violations = check_ptxas(kernels, args.max_lmem, args.max_spill, baseline)
        report = {
            "signal": "ptxas",
            "status": "trigger_timing" if violations else "no_trigger",
            "kernel_count": len(kernels),
            "violations": violations,
            "kernels": kernels,
        }
        print(json.dumps(report, indent=2))
        return 1 if violations else 0

    values = {}
    for side in ("baseline", "candidate"):
        try:
            source = getattr(args, side)
            if args.signal == "isa":
                values[side] = read_isa(source, args.backend, args.prepared)
            else:
                values[side] = measure_instructions(source)
        except (OSError, ValueError) as exc:
            print(f"{parser.prog}: invalid {side}: {exc}", file=sys.stderr)
            return 2

    report = {"signal": args.signal}
    if args.signal == "isa":
        trigger = values["candidate"] != values["baseline"]
        report.update(backend=args.backend, status="trigger_timing" if trigger else "no_change")
    else:
        trigger = 100 * values["candidate"] > 101 * values["baseline"]
        report.update(
            event=PERF_EVENT,
            scope="whole-process user-space instructions, including inherited tasks",
            baseline_instructions=values["baseline"],
            candidate_instructions=values["candidate"],
            status="trigger_timing" if trigger else "no_trigger",
        )
    print(json.dumps(report, indent=2))
    return int(trigger)


if __name__ == "__main__":
    sys.exit(main())
