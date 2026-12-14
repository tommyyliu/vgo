"""Score vertex continuations as paired outcomes, one row per original game."""

import argparse
from pathlib import Path

import numpy as np
from recheck_report import interval, records


def compare(source, root, play):
    assert source["ply"] == root["ply"] == play["ply"]
    a = root["arms"]["vertices"]
    assert a["decision"] > root["incumbent"]["decision"] and a["winner"] < a["native"]
    assert list(map(float, source["vertex"])) == a["points"][a["winner"]]
    assert list(map(float, source["projected"])) == a["projected"]["point"]
    v = play["vertex"]
    units = 1 / float(source["radius"])
    result = {
        "board": 18 if units <= 18.5 else 38 if units >= 37.5 else 28,
        "budget": play["budget"],
        "game": play["game"],
        "nudge": np.mean(a["checks"]) - np.mean(play["nudge"]["checks"])
        if "nudge" in play
        else np.nan,
        "same": a["projected"]["same_cell"],
    }
    for name in ("vertex", "incumbent", "projected"):
        move = play[name]
        assert move["plies"] + source["ply"] <= source["cap"]
        assert not move["capped"] or move["plies"] + source["ply"] == source["cap"]
        result[name + "_win"] = (move["utility"] + 1) / 2
        result[name + "_cap"] = move["capped"]
        if name == "vertex":
            continue
        other = root["incumbent"] if name == "incumbent" else a["projected"]
        result[name + "_pred"] = np.mean(a["checks"]) - np.mean(other["checks"])
        for field in ("immediate", "margin", "captures", "self_captures"):
            result[name + "_" + field] = v[field] - move[field]
    return result


def report(rows):
    d = np.rec.fromrecords([tuple(r.values()) for r in rows], names=list(rows[0]))
    assert len(set(d.budget)) == 1
    print(f"{len(d)} trios, {d.budget[0]} simulations per continuation move")
    for name in ("vertex", "incumbent", "projected"):
        print(
            name, "win points", sum(d[name + "_win"]), "hit cap", sum(d[name + "_cap"])
        )
    for name in ("incumbent", "projected"):
        gap = d.vertex_win - d[name + "_win"]
        print(
            f"Vertex minus {name}: paired game points {interval(gap)}, "
            f"better/equal/worse {sum(gap > 0)}/{sum(gap == 0)}/{sum(gap < 0)}, "
            f"search utility difference {interval(d[name + '_pred'])}"
        )
        print(
            f"  immediate area gap {interval(d[name + '_immediate'])}, final area gap {interval(d[name + '_margin'])}"
        )
        print(
            "  different first captures",
            sum(d[name + "_captures"] != 0),
            "different self-captures",
            sum(d[name + "_self_captures"] != 0),
        )
        for band in np.unique(d.board):
            mask = d.board == band
            print(f"  board band {band} (n={sum(mask)})", interval(gap[mask]))
    have = np.isfinite(d.nudge)
    if have.any():
        print(
            f"Vertex minus tiny shift on {sum(have)} positions", interval(d.nudge[have])
        )
    print("Projections in same cell", d.same.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pairs", "discovery", "outcomes"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    sources = {s["game"]: s for s in records(args.pairs)}
    roots = {r["game"]: r for r in records(args.discovery)}
    data = [
        compare(sources.pop(r["game"]), roots[r["game"]], r)
        for r in records(args.outcomes)
    ]
    if sources:
        raise ValueError(f"Missing {len(sources)} games")
    report(data)


if __name__ == "__main__":
    main()
