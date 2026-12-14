"""Learn to predict two-move value gaps on one checkpoint and score on another."""

import argparse
from pathlib import Path

import numpy as np
from recheck_report import interval, records


def dataset(sample, output):
    sources = {s["game"]: s for s in records(sample)}
    rows = []
    for r in records(output):
        s = sources.pop(r["game"])
        assert r["ply"] == s["ply"] and r["budget"] == 640
        moves = r["candidates"]
        a, b = moves[r["outside"]], moves[r["finalist"]]
        assert a["n"] in (18, 55, 130, 280) and b["n"] == 596
        preferred = r["target"] == r["outside"]
        features = [
            a["q"] - b["q"],
            np.log(a["prior"] / b["prior"]),
            np.log(a["pi"] / b["pi"]),
            np.ptp([m["q"] for m in moves if m["n"]]),
            b["q"],
            abs(b["q"]),
            *(a["n"] == n for n in (18, 55, 130, 280)),
            s["ply"] / s["cap"],
            float(s["radius"]),
            preferred,
        ]
        # Only the response uses fresh search. All predictors are known at the root.
        gap = np.subtract(a["checks"], b["checks"]).mean()
        rows.append((r["game"], a["n"], gap, features))
    if sources:
        raise ValueError(f"Missing {len(sources)} results")
    games, n, y, x = map(np.asarray, zip(*rows, strict=True))
    return games, n, y, x


def predictions(train, visits, x):
    _, n, y, features = train
    errors = y - features[:, 0]
    correction = {k: errors[n == k].mean() for k in np.unique(n)}
    center = features.mean(0)
    scale = np.maximum(features.std(0), 1e-8)
    z = (features - center) / scale
    beta = np.linalg.solve(
        z.T @ z + len(y) * 0.01 * np.eye(z.shape[1]), z.T @ (y - y.mean())
    )
    return {
        "raw": x[:, 0],
        "by visits": x[:, 0] + np.array([correction[k] for k in visits]),
        "ridge": y.mean() + ((x - center) / scale) @ beta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train_sample", "train_output", "test_sample", "test_output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    train = dataset(args.train_sample, args.train_output)
    games, n, y, x = dataset(args.test_sample, args.test_output)
    if np.intersect1d(train[0], games).size:
        raise ValueError("Training and evaluation games overlap")
    target = x[:, -1].astype(bool)
    print(
        f"Fit {len(train[0])}, evaluate {len(games)}. Positive utility favours the challenger."
    )
    print("Original favourite minus finalist", interval(y * target))
    for name, estimate in predictions(train, n, x).items():
        choose = estimate > 0
        rmse = np.sqrt(np.mean((estimate - y) ** 2))
        print(
            f"{name:10} RMSE {rmse:.5f}, chose challenger {sum(choose)}, "
            f"switches {sum(choose != target)}, vs finalist {interval(y * choose)}, "
            f"vs original {interval(y * choose - y * target)}"
        )
        mse_delta = (estimate - y) ** 2 - (x[:, 0] - y) ** 2
        print("           paired change in squared error vs raw", interval(mse_delta))


if __name__ == "__main__":
    main()
