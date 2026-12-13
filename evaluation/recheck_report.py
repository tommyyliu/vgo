"""Compare teacher rankings against paired, fresh forced-move searches."""

import argparse
import json
from pathlib import Path

import numpy as np


def records(path):
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["game"] in seen:
                raise ValueError(f"Repeated game in {path}")
            seen.add(row["game"])
            yield row


def interval(values):
    """Paired normal interval across games, one position per game."""
    mean = values.mean()
    if len(values) == 1:
        return f"{mean:+.5f}"
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return f"{mean:+.5f} [{mean - half:+.5f}, {mean + half:+.5f}]"


def reserve_choice(result, reserve):
    assert result["ply"] == reserve["ply"] and result["budget"] == reserve["budget"]
    c = reserve["candidates"]
    assert sum(a["n"] for a in c) == 2400
    assert sum(a["n"] == 465 for a in c) == 2
    assert [a["point"] for a in c] == [a["point"] for a in result["candidates"]]
    finalist = c[reserve["finalist"]]
    outside = c[reserve["outside"]]
    assert finalist["n"] == 465 and outside["n"] < 465
    return outside if outside["decider"] > finalist["decider"] else finalist


def compare(source, result, reserve=None):
    assert source["ply"] == result["ply"]
    c = result["candidates"]
    target = c[result["target"]]
    finalist = c[result["finalist"]]
    outside = c[result["outside"]]
    assert len({a["cell"] for a in c}) == len(c)
    assert sum(a["n"] for a in c) == 3000
    assert sum(a["n"] == 596 for a in c) == 2
    assert finalist["n"] == 596 and 0 < outside["n"] < 596
    assert target["pi"] == max(a["pi"] for a in c)
    assert abs(sum(a["pi"] for a in c) - 1) < 1e-8
    assert abs(sum(a["prior"] for a in c) - 1) < 1e-8
    units = 1 / float(source["radius"])
    diff = np.subtract(outside["checks"], finalist["checks"])
    # Use one seed to decide whether to switch and only the other to score.
    # Average both directions before computing uncertainty by game.
    cross = 0.5 * np.where(diff > 0, diff[::-1], 0).sum()
    row = {
        "band": 18 if units <= 18.5 else 38 if units > 37.5 else 28,
        "late": source["ply"] >= source["cap"] / 2,
        "match": source["original"] == target["cell"],
        "play_match": source["original_play"] == c[result["played"]]["cell"],
        "visits": target["n"],
        "peak": target["pi"],
        "q": outside["q"] - finalist["q"],
        "gap": diff.mean(),
        "drift_outside": np.mean(outside["checks"]) - outside["q"],
        "drift_finalist": np.mean(finalist["checks"]) - finalist["q"],
        "both_win": min(diff) > 0,
        "both_lose": max(diff) < 0,
        "cross": cross - (diff.mean() if target == outside else 0.0),
        # Absolute value close to 1 can make the ranking almost immaterial.
        "close": abs(finalist["q"]) < 0.8,
        "span": np.ptp([a["q"] for a in c if a["n"]]),
    }
    alternatives = {k: c[result[k]] for k in ("finalist", "mild", "strong", "played")}
    alternatives["first_two"] = finalist if target["n"] <= 55 else target
    if reserve:
        alternatives["reserve"] = reserve_choice(result, reserve)
    for method, alternative in alternatives.items():
        row[method] = np.subtract(alternative["checks"], target["checks"]).mean()
        row[method + "_changed"] = alternative["cell"] != target["cell"]
        if not row[method + "_changed"]:
            assert np.allclose(alternative["checks"], target["checks"], atol=1e-6)
    return row


def report(data, tolerance=0.02):
    d = np.rec.fromrecords([tuple(r.values()) for r in data], names=list(data[0]))
    disputed = d.visits < 596
    print(
        f"{len(d)} games, {d.match.sum()} target and {d.play_match.sum()} played cells reproduced"
    )
    print(
        "Outside minus finalist, mover utility. Material win / tie / loss uses",
        tolerance,
    )
    groups = [
        ("outside preferred", disputed),
        ("finalist preferred", ~disputed),
        ("first two rounds", d.visits <= 55),
        ("last two cuts", disputed & (d.visits > 55)),
        *((f"{n} visits", d.visits == n) for n in (18, 55, 130, 280)),
        ("peak >= 99%", disputed & (d.peak >= 0.99)),
        ("unsaturated", disputed & d.close),
        ("saturated", disputed & ~d.close),
        ("Q range < .05", disputed & (d.span < 0.05)),
        ("early", disputed & ~d.late),
        ("late", disputed & d.late),
        *((f"band {b}", disputed & (d.band == b)) for b in (18, 28, 38)),
        ("reproduced", disputed & d.match & d.play_match),
    ]
    for name, mask in groups:
        x = d[mask]
        if not len(x):
            continue
        win, loss = (x.gap > tolerance).sum(), (x.gap < -tolerance).sum()
        print(
            f"{name:20} {len(x):4} initial {x.q.mean():+.5f} fresh {interval(x.gap)} "
            f"material {win}/{len(x) - win - loss}/{loss} "
            f"both + {x.both_win.sum()} both - {x.both_lose.sum()}"
        )
    for name, mask in groups[2:4]:
        x = d[mask]
        if len(x):
            print(
                f"{name} mean peak {x.peak.mean():.3f}, "
                f"mean revisions outside {x.drift_outside.mean():+.5f} "
                f"finalist {x.drift_finalist.mean():+.5f}"
            )
    print("Alternative minus current target favourite over all games")
    for method in ("finalist", "mild", "strong", "played", "first_two", "reserve"):
        if method not in d.dtype.names:
            continue
        print(
            f"{method:10} changed {d[method + '_changed'].sum():4} {interval(d[method])}"
        )
    print(
        "Choose between outside and finalist with one fresh seed and score with the other"
    )
    for name, mask in [
        ("all", np.ones(len(d), bool)),
        ("disputed", disputed),
        ("control", ~disputed),
    ]:
        if mask.any():
            print(f"{name:10} {interval(d.cross[mask])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--reserve", type=Path, help="Limit comparison to these additional runs"
    )
    args = parser.parse_args()
    sample = {r["game"]: r for r in records(args.sample)}
    results = {r["game"]: r for r in records(args.output)}
    if results.keys() != sample.keys():
        raise ValueError("Sample and search outputs cover different games")
    if args.reserve:
        data = [
            compare(sample[r["game"]], results.pop(r["game"]), r)
            for r in records(args.reserve)
        ]
    else:
        data = [compare(sample[k], r) for k, r in results.items()]
    report(data)


if __name__ == "__main__":
    main()
