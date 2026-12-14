"""Fit the frozen policy's small within-cell correction from independent replay games."""

import argparse
from pathlib import Path

import numpy as np
from recheck_report import records


def fit(rows):
    # Remove the common value of the cell, including the whole-board advantage.
    # Equivalent to fitting all pairwise differences within each patch with
    # each patch contributing equal total weight.
    gram = np.zeros((24, 24))
    cross = np.zeros(24)
    groups = moves = 0
    for row in sorted(rows, key=lambda r: r["game"]):
        for c in row["cells"]:
            actions = c["moves"]
            if len(actions) < 2:
                continue
            assert len({tuple(int(t * 128) for t in m["xy"]) for m in actions}) == 1
            x = np.array([m["x"] for m in actions])
            y = np.array([m["q"] for m in actions])
            x -= x.mean(0)
            y -= y.mean()
            gram += x.T @ x / len(actions)
            cross += x.T @ y / len(actions)
            groups += 1
            moves += len(actions)
    if not groups:
        raise ValueError("No comparisons")
    # Penalty on mean within-patch squared error, fixed before validation.
    weights = np.linalg.solve(gram + groups * 1e-4 * np.eye(24), cross)
    assert np.isfinite(weights).all()
    print(f"{groups} cells, {moves} actions")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    weights = fit(records(args.labels))
    args.output.write_text("[\n" + "".join(f"    {v:.12e},\n" for v in weights) + "]\n")


if __name__ == "__main__":
    main()
