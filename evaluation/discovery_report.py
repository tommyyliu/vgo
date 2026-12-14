"""Paired comparisons after screening alternative move sets."""

import argparse
from pathlib import Path

import numpy as np
from recheck_report import interval, records

ARMS = ("original", "fresh", "diverse", "local", "vertices")


def key(point):
    return tuple(point or [])


def compare(row, baseline):
    """Validate a root against a separate recheck run before scoring challengers."""
    assert row["ply"] == baseline["ply"] and row["budget"] == baseline["budget"]
    incumbent = row["incumbent"]
    previous = baseline["candidates"]
    finalist = previous[baseline["finalist"]]
    assert incumbent["point"] == finalist["point"]
    assert np.allclose(incumbent["checks"], finalist["checks"], atol=1e-6)
    original = [a["point"] for a in previous if a["n"]]
    assert original == row["arms"]["original"]["points"]
    result = {}
    for name in ARMS:
        a = row["arms"][name]
        points, winner = a["points"], a["winner"]
        assert (
            len(set(map(key, points)))
            == len(points)
            == len(a["first"])
            == len(a["second"])
            == 32
        )
        short = sorted(range(32), key=lambda i: -a["first"][i])[:4]
        assert sorted(short) == [i for i, q in enumerate(a["second"]) if q is not None]
        assert winner == max(sorted(short), key=a["second"].__getitem__)
        switched = a["decision"] > incumbent["decision"]
        diff = np.subtract(a["checks"], incumbent["checks"])
        native = winner < a["native"]
        gap = diff.mean()
        if points[winner] == incumbent["point"]:
            assert not switched and gap == 0
        projected = a.get("projected")
        result[name] = {
            "switched": switched,
            "raw": gap,
            "gain": gap if switched else 0.0,
            "new": points[winner] not in original,
            "native": native,
            "count": a["native"],
            "novel_moves": sum(p not in original for p in points),
            "projection": np.subtract(a["checks"], projected["checks"]).mean()
            if projected
            else np.nan,
            "same_cell": bool(projected and projected["same_cell"]),
            "both": (diff > 0.02).all(),
        }
    return result


def report(rows):
    data = {}
    for name in ARMS:
        values = [r[name] for r in rows]
        data[name] = np.rec.fromrecords(
            [tuple(r.values()) for r in values], names=list(values[0])
        )
    print(len(rows), "paired games. Positive favours challenger, mover utility.")
    for name, arm in data.items():
        win, loss = (arm.gain > 0.02).sum(), (arm.gain < -0.02).sum()
        print(
            f"{name:9} switched {arm.switched.sum():3} better/close/worse {win}/{len(arm) - win - loss}/{loss}"
            f" vs incumbent {interval(arm.gain)} vs original {interval(arm.gain - data['original'].gain)}"
        )
        print(
            f"          before switch rule {interval(arm.raw)}, mean novel moves {arm.novel_moves.mean():.1f},"
            f" mean native slots {arm['count'].mean():.1f}, native winners {arm.native.sum()}"
        )
        new = arm.new & arm.native
        print(
            f"          novel native winners {new.sum()}, better {((arm.raw > 0.02) & new).sum()},"
            f" better on both draws {np.sum(arm.both & new)}, accepted and better {np.sum((arm.gain > 0.02) & new)}"
        )
        have = np.isfinite(arm.projection)
        if have.any():
            delta = arm.projection[have]
            print(
                f"          precise minus projected {interval(delta)} over {len(delta)},"
                f" {arm.same_cell.sum()} same cell, better/worse {(delta > 0.02).sum()}/{(delta < -0.02).sum()}"
            )
    print("Diverse minus fresh", interval(data["diverse"].gain - data["fresh"].gain))
    discoveries = [arm.new & arm.native & arm.both for arm in data.values()]
    any_new = np.logical_or.reduce(discoveries)
    accepted = np.logical_or.reduce(
        [
            mask & arm.switched
            for mask, arm in zip(discoveries, data.values(), strict=True)
        ]
    )
    print(
        f"Novel proposal better by >0.02 on both draws in any arm {any_new.sum()},"
        f" accepted in at least one arm {accepted.sum()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument(
        "baseline", type=Path, help="Unmodified 3000-simulation recheck output"
    )
    parser.add_argument("discovery", type=Path)
    args = parser.parse_args()
    sample = {r["game"]: r for r in records(args.sample)}
    baseline = {r["game"]: r for r in records(args.baseline) if r["game"] in sample}
    rows = []
    for r in records(args.discovery):
        s = sample.pop(r["game"])
        assert s["ply"] == r["ply"]
        rows.append(compare(r, baseline[r["game"]]))
    if sample:
        raise ValueError(f"Missing {len(sample)} games")
    report(rows)


if __name__ == "__main__":
    main()
