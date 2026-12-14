"""Verify shortlist changes and report paired estimates of mover utility."""

import argparse
import math
from pathlib import Path

import numpy as np
from precision_report import cell
from recheck_report import interval, records


def compare(rows, name, base):
    swaps = []
    added = []
    changes = []
    for r in rows:
        c, b = r[name], r[base]
        before = list(map(cell, b["points"]))
        after = list(map(cell, c["points"]))
        assert len(after) == len(before)
        # Two source cells can land on the same exact boundary point.
        # Audit duplicates explicitly, keeping them in the paired estimate.
        for points in (c["points"], b["points"]):
            assert len(set(map(cell, points))) == len({tuple(q or ()) for q in points})
        assert (None in c["points"]) == (None in b["points"])
        assert c["action"] in c["points"] and b["action"] in b["points"]
        if base == "ranked":
            # Coalescing a boundary alias can free another search slot.
            left, right = dict.fromkeys(before), dict.fromkeys(after)
            n = min(16, len(left) - 1)
            assert [i for i in left if i][:n] == [i for i in right if i][:n]
            assert [i for i in left if i in right] == [i for i in right if i in left]
            for xy in c["points"]:
                if cell(xy) in before:
                    assert xy == b["points"][before.index(cell(xy))]
        swaps.append(len(set(after) - set(before)))
        added.append(cell(c["action"]) not in before)
        if "checks" in c:
            if c["action"] == b["action"]:
                assert c["checks"] == b["checks"]
            changes.append(np.subtract(c["checks"], b["checks"]).mean())
    if changes:
        d = np.array(changes)
        assert np.isfinite(d).all()
        print(
            f"{name} vs {base} swaps {np.mean(swaps):.2f} new cells played {sum(added)} utility {interval(d)} >.02 {sum(d > 0.02)} / <-.02 {sum(d < -0.02)}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("boards", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--exclude", type=Path, nargs="+")
    args = p.parse_args()
    source = {r["game"]: r for r in records(args.boards)}
    results = {r["game"]: r for r in records(args.results)}
    assert source.keys() == results.keys()
    for path in args.exclude or []:
        assert source.keys().isdisjoint(r["game"] for r in records(path))
    rows = list(results.values())
    assert len({r["budget"] for r in rows}) == 1
    groups = {}
    for g, s in source.items():
        r = results[g]
        assert s["ply"] == r["ply"]
        u = 1 / float(s["radius"])
        for key in (
            "all",
            s["model"][:8],
            "small" if u < 18.5 else "large" if u > 37.5 else "mixed",
        ):
            groups.setdefault(key, []).append(r)
    modes = [k for k, v in rows[0].items() if isinstance(v, dict)]
    for name in modes:
        aliases = [
            r["game"]
            for r in rows
            if len(set(map(cell, r[name]["points"]))) < len(r[name]["points"])
        ]
        if aliases:
            print(name, "duplicate destinations", aliases)
    if "vertex" in next(iter(source.values())):
        for name in modes:
            count = 0
            for game, s in source.items():
                target = tuple(map(float, s["vertex"]))
                count += any(
                    q is not None and math.dist(q, target) < 1e-4 * float(s["radius"])
                    for q in results[game][name]["points"]
                )
            print(name, count, len(rows))
    for key, group in groups.items():
        if len(group) == len(rows) and key != "all":
            continue
        print(key, len(group))
        if "gain256" in modes and "checks" in group[0]["gain256"]:
            for other in ("gain", "gain512"):
                if other in modes:
                    compare(group, "gain256", other)
        for name in modes:
            if name not in ["ranked", "snap"]:
                for base in ("ranked", "snap"):
                    compare(group, name, base)


if __name__ == "__main__":
    main()
