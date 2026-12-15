"""Generate and score color-swapped opening probes for the target_probe example."""

import argparse
import json
import math
import random
import statistics
import sys

MODES = (
    "both", "policy", "value", "new_root", "new_inner", "old_root", "old_inner",
    "old_sampler", "old_prior",
)
WIDTHS = {18: 16, 28: 32, 38: 64}


def configurations():
    for width, plies in WIDTHS.items():
        for i in range(8):
            for seat in ("B", "W"):
                for mode in MODES:
                    yield dict(width=width, plies=plies, seat=seat, mode=mode,
                               seed=19012000 + width * 100 + i)


def key(row):
    return row["mode"], row["width"], row["seed"], row["seat"]


def summarize(lines):
    expected = {key(row): row for row in configurations()}
    results = {}
    for line in lines:
        row = json.loads(line)
        k = key(row["config"])
        if k in results or expected.get(k) != row["config"]:
            raise ValueError(f"duplicate or unexpected configuration {k}")
        scores = row["scores"]
        if len(scores) != 3 or not all(-1 <= x <= 1 for x in scores):
            raise ValueError(f"invalid scores {k}")
        if len(row["trace"]) != expected[k]["plies"]:
            raise ValueError(f"short opening {k}, inspect for terminal position")
        results[k] = scores
    if missing := expected.keys() - results.keys():
        raise ValueError(f"missing {len(missing)} games, including {next(iter(missing))}")

    def estimate(values):
        half = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
        return f"{statistics.mean(values):+.3f} ±{half:.3f}"

    print("width mode            old    new    judge           paired change vs both")
    for size in [None, *WIDTHS]:
        pairs = sorted({(w, seed) for _, w, seed, _ in expected if size in (None, w)})
        for mode in MODES:
            paired = [
                [statistics.mean(results[mode, w, seed, seat][j] for seat in "BW")
                 for w, seed in pairs]
                for j in range(3)
            ]
            if mode == "both":
                reference = paired[2]
            delta = [a - b for a, b in zip(paired[2], reference, strict=True)]
            print(f"{size or 'all':>5} {mode:12} {statistics.mean(paired[0]):+.3f} "
                  f"{statistics.mean(paired[1]):+.3f} {estimate(paired[2])}   {estimate(delta)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="emit input JSONL instead of scoring stdin")
    if parser.parse_args().generate:
        rows = list(configurations())
        random.Random(461).shuffle(rows)
        for row in rows:
            print(json.dumps(row))
    else:
        summarize(sys.stdin)
