"""Extract all accepted new legal vertices without filtering on scoring results."""

import argparse
import json
from pathlib import Path

from recheck_report import records


def encode(point):
    # Preserve f64 positions across serde_json parsing.
    return None if point is None else [str(x) for x in point]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("discovery", type=Path)
    args = parser.parse_args()
    inputs = {x["game"]: x for x in records(args.sample)}
    for r in records(args.discovery):
        x = inputs.pop(r["game"])
        assert r["ply"] == x["ply"]
        a = r["arms"]["vertices"]
        i = a["winner"]
        point = a["points"][i]
        if i >= a["native"] or point in r["arms"]["original"]["points"]:
            continue
        if a["decision"] <= r["incumbent"]["decision"]:
            continue
        x.update(
            vertex=encode(point),
            projected=encode(a["projected"]["point"]),
            incumbent=encode(r["incumbent"]["point"]),
        )
        print(json.dumps(x))
    if inputs:
        raise ValueError("Incomplete discovery output")


if __name__ == "__main__":
    main()
