"""Measure steady-state search throughput in forward and reverse method order."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from recheck_report import records

METHODS = ("center", "snap", "ranked", "zoom")


def measure(args, method, rows):
    # Keep identical work in the queue before and after the timed window.
    pad = 2 * args.workers
    with tempfile.TemporaryFile() as f:
        for row in rows[-pad:] + rows + rows[:pad]:
            f.write((json.dumps(row) + "\n").encode())
        f.seek(0)
        command = [
            args.exe,
            args.model,
            args.cache,
            "--workers",
            str(args.workers),
            "--precision-test",
            method,
            "--budget",
            str(args.budget),
        ]
        with subprocess.Popen(command, stdin=f, stdout=subprocess.PIPE) as proc:
            timings = []
            for _ in proc.stdout:
                timings.append(time.perf_counter())
            if proc.wait() != 0 or len(timings) != len(rows) + 2 * pad:
                raise RuntimeError(f"Bad run for {method}")
    elapsed = timings[-pad - 1] - timings[pad - 1]
    return {
        "method": method,
        "seconds": elapsed,
        "searches": len(rows),
        "per_second": len(rows) / elapsed,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "cache", "sample"):
        p.add_argument(arg, type=Path)
    p.add_argument("--exe", type=Path, default=Path("target/release/examples/recheck"))
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--methods", nargs="+", default=METHODS)
    args = p.parse_args()
    rows = list(records(args.sample))
    if len(rows) < 2 * args.workers:
        raise ValueError("Not enough positions to warm up")
    for method in (*args.methods, *reversed(args.methods)):
        print(json.dumps(measure(args, method, rows * 2)), flush=True)


if __name__ == "__main__":
    main()
