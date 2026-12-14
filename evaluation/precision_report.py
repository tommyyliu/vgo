"""Check the fixed-cell comparison and report paired differences by game."""

import argparse
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from recheck_report import interval, records

MODES = ("center", "snap", "ranked", "zoom")


def cell(p):
    return tuple(int(v * 128) for v in p or ())


def compare(rows, candidate, base):
    pairs = [(r[candidate], r[base]) for r in rows]
    diff = np.array([np.subtract(a["checks"], b["checks"]).mean() for a, b in pairs])
    moves = sum(a["action"] != b["action"] for a, b in pairs)
    same = sum(
        a["action"] != b["action"] and cell(a["action"]) == cell(b["action"])
        for a, b in pairs
    )
    edits = sum(
        x != y for a, b in pairs for x, y in zip(a["points"], b["points"], strict=True)
    )
    print(
        f"{candidate} vs {base}   {edits} revised, {moves} changed moves ({same} within cell), {interval(diff)}, >.02 {sum(diff > 0.02)} / <-.02 {sum(diff < -0.02)}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--targets", type=Path)
    args = p.parse_args()
    inputs = {r["game"]: r for r in records(args.source)}
    results = {r["game"]: r for r in records(args.trial)}
    assert inputs.keys() == results.keys()
    if args.train:
        assert inputs.keys().isdisjoint(r["game"] for r in records(args.train))
    buckets = {}
    assert len({r["budget"] for r in results.values()}) == 1
    for game, row in results.items():
        src = inputs[game]
        assert src["ply"] == row["ply"]
        units = 1 / float(src["radius"])
        for key in (
            "all",
            src["model"][:8],
            "small" if units < 18.5 else "large" if units > 37.5 else "mixed",
        ):
            buckets.setdefault(key, []).append(row)
        cells = list(map(cell, row["center"]["points"]))
        assert len(set(cells)) == len(cells)
        for name in MODES:
            m = row[name]
            assert cells == list(map(cell, m["points"]))
            assert m["action"] in m["points"]
            assert len(m["checks"]) == 2 and np.isfinite(m["checks"]).all()
        for a, b in combinations(MODES, 2):
            if row[a]["action"] == row[b]["action"]:
                assert row[a]["checks"] == row[b]["checks"]
    for key, rows in buckets.items():
        count = sum(p is not None for r in rows for p in r["center"]["points"])
        print(key, len(rows), count, "placement slots")
        for a, b in combinations(MODES, 2):
            compare(rows, b, a)
    if args.targets:
        counts = np.zeros((len(MODES), 3), dtype=int)
        n = 0
        for src in records(args.targets):
            r = results[src["game"]]
            assert r["ply"] == src["ply"]
            n += 1
            q = tuple(map(float, src["vertex"]))

            def hit(p, q=q, tolerance=1e-4 * float(src["radius"])):
                return p is not None and math.dist(p, q) < tolerance

            for i, name in enumerate(MODES):
                m = r[name]
                counts[i] += [
                    cell(q) in map(cell, m["points"]),
                    any(map(hit, m["points"])),
                    hit(m["action"]),
                ]
        print(
            n,
            "selected targets, cell / retained / chosen",
            dict(zip(MODES, counts.tolist())),
        )


if __name__ == "__main__":
    main()
