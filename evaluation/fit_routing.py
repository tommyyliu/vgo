"""Fit a small within-board scorer and screen pruning losses before running search."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from recheck_report import interval, records

DIM = 48
WIDTH = 32


def encode(pairs, output):
    seen = set()
    with tempfile.TemporaryFile() as tmp:
        for inputs, labels in pairs:
            rows = {r["game"]: r for r in records(labels)}
            for row in records(inputs):
                game = row["game"]
                assert game not in seen
                seen.add(game)
                lab = rows.pop(game)
                assert lab["ply"] == row["ply"] and lab["budget"] == 16
                row["cells"] = lab["cells"]
                tmp.write((json.dumps(row) + "\n").encode())
            assert not rows
        tmp.seek(0)
        with output.open("wb") as f:
            subprocess.run(
                ["target/release/examples/routing_features"],
                stdin=tmp,
                stdout=f,
                check=True,
            )
    print(len(seen), "positions")


def centered(a, group, weight):
    n = np.bincount(group, weights=weight)
    if a.ndim == 1:
        return a - (np.bincount(group, weights=a * weight) / n)[group]
    return np.array([centered(v, group, weight) for v in a.T]).T


def linear(x, y, game, w):
    a = centered(x, game, w)
    b = centered(y, game, w)
    gram = a.T @ (a * w[:, None])
    return np.linalg.solve(gram + np.eye(a.shape[1]) * w.sum() * 0.0001, a.T @ (w * b))


def fit(x, y, game, cell, w):
    import torch
    from torch import nn

    torch.manual_seed(20261213)
    torch.set_num_threads(2)
    net = nn.Sequential(
        nn.Linear(DIM, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1, bias=False)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    # Each batch includes complete games. Mean removal lets each board have
    # its own value offset. Give comparisons within a cell an extra loss term.
    offsets = np.searchsorted(game, np.arange(0, game[-1] + 1, 32))
    batches = []
    for idx in np.split(np.arange(len(y)), offsets[1:]):
        ids = []
        for group in (game, cell):
            gi = torch.from_numpy(group[idx] - group[idx[0]])
            ids.append(
                (
                    gi,
                    torch.bincount(
                        gi, weights=torch.tensor(w[idx], dtype=torch.float32)
                    ),
                )
            )
        batches.append(
            (torch.Tensor(x[idx]), torch.Tensor(y[idx]), torch.Tensor(w[idx]), ids)
        )
    for epoch in range(24):
        if epoch == 18:
            opt.param_groups[0]["lr"] = 0.0006
        for i in torch.randperm(len(batches)):
            xb, yb, wb, ids = batches[i]
            err = net(xb).flatten() - yb
            loss = 0.0
            for gi, denom in ids:
                mean = torch.zeros_like(denom).index_add_(0, gi, err * wb) / denom
                loss = loss + (wb * (err - mean[gi]).square()).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return [p.detach().numpy().astype(float) for p in net.parameters()]


def compare(data, scores):
    # Use each cell's old ranked representative to isolate cell selection.
    g, k, j, old, _ns, y = data[:, :6].T
    base = np.flatnonzero(j == 0)
    chosen = base + old[base].astype(int)
    grouped = np.split(chosen, np.flatnonzero(np.diff(g[chosen])) + 1)
    grouped = [i for i in grouped if len(i) >= 32]
    assert len(grouped) > 0
    for method, v in scores.items():
        retain = []
        for ids in grouped:
            # Protect the first half and keep the highest-scoring remaining 16.
            extra = ids[16:][np.argsort(-v[ids[16:]], kind="stable")[:16]]
            top = np.r_[ids[:16], extra]
            retain.append(
                [
                    y[top].max() - y[ids[:32]].max(),
                    y[top].mean() - y[ids[:32]].mean(),
                    y[top].max() >= y[ids].max(),
                    (k[top] >= 32).sum(),
                ]
            )
        best, avg, captured, changes = np.array(retain).T
        ends = np.r_[base[1:], len(j)]
        local = []
        for indices in np.split(np.arange(len(j)), np.flatnonzero(np.diff(g)) + 1):
            select = base[
                np.searchsorted(base, indices[0]) : np.searchsorted(
                    base, indices[-1] + 1
                )
            ][:8]
            differences = []
            for a in select:
                end = ends[np.searchsorted(base, a)]
                alts = slice(a, end)
                b = a + np.argmax(v[alts])
                if v[b] - v[a] <= 0.005:
                    b = a
                differences.append(y[b] - y[a + int(old[a])])
            local.append(np.mean(differences))
        print(
            f"{method} retained best {captured.mean():.3f}, replacements {changes.mean():.1f}, best Q delta {interval(best)}, mean {interval(avg)}, top-eight local {interval(np.array(local))}"
        )


def upside(y, game, cell):
    """Excess utility above the board's 90th percentile of ordinary moves."""
    base = np.r_[True, np.diff(cell) != 0]
    groups = np.split(y[base], np.flatnonzero(np.diff(game[base])) + 1)
    cutoff = np.array([np.quantile(row, 0.90) for row in groups])
    return np.maximum(0, y - cutoff[game]) * 10


def train(path, output):
    d = np.fromfile(path, dtype="<f8").reshape(-1, DIM + 6)
    assert np.isfinite(d).all()
    x = d[:, 6:]
    game = d[:, 0].astype(int)
    cell = np.cumsum(d[:, 2] == 0) - 1
    y = d[:, 5]
    w = 1.0 / np.bincount(cell)[cell]
    n = np.searchsorted(game, game[-1] + 1 - 256)
    assert n > 0
    print("fit", game[n], "positions", cell[n], "cells", n, "moves")
    mean = x[:n].mean(0)
    std = x[:n].std(0).clip(0.01)
    z = (x - mean) / std
    scores = {"policy": x[n:, 44], "snap gain": x[n:, 47]}
    for name, cols in [("radial", np.r_[:24, 44]), ("linear", np.r_[:DIM])]:
        coef = linear(z[:n, cols], y[:n], game[:n], w[:n])
        scores[name] = z[n:, cols] @ coef
    for name, target in [
        ("network", y[:n]),
        ("upside", upside(y[:n], game[:n], cell[:n])),
    ]:
        a, b, c = fit(z[:n], target, game[:n], cell[:n], w[:n])
        a /= std
        b -= a @ mean
        scores[name] = np.maximum(0, x[n:] @ a.T + b) @ c[0]
        # Fold output weights into the hidden layer using ReLU homogeneity.
        weights = np.column_stack([a, b]) * abs(c.T)
        weights = np.column_stack([weights, np.sign(c.T)])
        assert np.allclose(
            np.maximum(0, x[n:] @ weights[:, :DIM].T + weights[:, DIM])
            @ weights[:, -1],
            scores[name],
        )
        (output / f"{name}.in").write_text(
            "[\n"
            + "".join(
                "    [" + ", ".join(f"{v:.9e}" for v in row) + "],\n" for row in weights
            )
            + "]\n"
        )
    compare(d[n:], scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument(
        "--encode", action="append", nargs=2, type=Path, metavar=("BOARDS", "LABELS")
    )
    p.add_argument("--fit", type=Path)
    args = p.parse_args()
    if args.encode:
        encode(args.encode, args.features)
    if args.fit:
        train(args.features, args.fit)


if __name__ == "__main__":
    main()
