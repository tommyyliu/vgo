"""Fit the exact-placement policy on completed-Q targets in a replay window."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vgo_training.window import window_from_games


def read_groups(paths):
    rows = []
    games = set()
    roots = flips = changed = 0
    for dataset in paths:
        path = dataset.with_name("exact.jsonl")
        if not path.exists():  # legacy replay
            continue
        game = int(path.parent.name.removeprefix("game-"))
        if game in games:
            raise ValueError(f"duplicate game {game}")
        games.add(game)
        manifest = json.loads(dataset.with_name("manifest.json").read_text())
        seen = set()
        with path.open() as f:
            for raw in f:
                row = json.loads(raw)
                if (row["schema"] != "vo.siblings.v1" or row["game"] != game
                        or row["ply"] in seen):
                    raise ValueError(f"bad identity in {path}")
                seen.add(row["ply"])
                roots += 1
                moves = row["moves"]
                if (not 0 <= row["played"] < len(moves)
                        or abs(sum(m["pi"] for m in moves) - 1) > 1e-5):
                    raise ValueError(f"bad policy in {path}")
                groups = defaultdict(list)
                for m in moves:
                    if not 0 <= m["pi"] <= 1:
                        raise ValueError("invalid target")
                    groups[m["cell"]].append(m)
                for group in groups.values():
                    if len(group) == 1:
                        continue
                    if len({tuple(m["point"]) for m in group}) != len(group):
                        raise ValueError("duplicate exact point")
                    x = np.array([m["x"] for m in group], dtype=np.float64)
                    if x.shape != (len(group), 16) or not np.isfinite(x).all():
                        raise ValueError("invalid features")
                    scores = x @ row["weights"]
                    expected = np.exp(np.maximum(scores - scores.max(), -np.log(4)))
                    prior = np.array([m["prior"] for m in group])
                    if prior.sum() > 1e-15 and not np.allclose(
                            prior/prior.sum(), expected/expected.sum(), atol=1e-6):
                        raise ValueError(f"training and search disagree on priors in {path}")
                    changed += int(np.ptp(expected) > 1e-5)
                    flips += int(np.ptp(x[:, 9]) > 0)
                    # A zero-mass family has no conditional training signal.
                    if sum(m["pi"] for m in group) > 0:
                        rows.append((game, x - x[0], [m["pi"] for m in group]))
        if len(seen) != manifest["samples"] - manifest["tail_samples"]:
            raise ValueError(f"incomplete sidecar {path}")
    summary = dict(games=len(games), roots=roots, groups=len(rows),
                   new_safe_count_changed=flips, nonuniform_priors=changed)
    return rows, summary


def arrays(rows):
    x = torch.from_numpy(np.concatenate([r[1] for r in rows]))
    y = torch.from_numpy(np.concatenate([r[2] for r in rows]).astype(np.float64))
    family = torch.from_numpy(np.repeat(np.arange(len(rows)), [len(r[2]) for r in rows]))
    return x, y, family


def loss(data, weights, *, deploy):
    x, y, family = data
    logits = x[:, :len(weights)] @ weights
    top = torch.zeros(int(family[-1]) + 1, dtype=x.dtype)
    top.scatter_reduce_(0, family, logits.detach(), reduce="amax", include_self=False)
    logits = logits - top[family]
    if deploy:
        logits = logits.clamp_min(-np.log(4))
    normalizer = torch.zeros_like(top).index_add_(0, family, logits.exp()).log()
    return (y @ (normalizer[family] - logits)) / y.sum()


def fit(train, valid, width):
    weights = torch.zeros(width, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=35, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        objective = loss(train, weights, deploy=False) + 0.002 * weights.square().sum()
        objective.backward()
        return objective

    optimizer.step(closure)
    w = weights.detach().clamp(-3, 3)
    return w, float(loss(valid, w, deploy=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--tail-keep", type=float, default=0.25)
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths, count = window_from_games(args.games, args.window, args.tail_keep)
    rows, summary = read_groups(paths)
    train_rows = [r for r in rows if r[0] % 10]
    valid_rows = [r for r in rows if not r[0] % 10]
    if not train_rows or not valid_rows:
        raise ValueError("need exact comparisons in both game splits")
    train, valid = arrays(train_rows), arrays(valid_rows)
    if not (train[1].sum() > 0 and valid[1].sum() > 0):
        raise ValueError("no conditional mass")
    zero = torch.zeros(16, dtype=torch.float64)
    geometry, geom_ce = fit(train, valid, 8)
    graph, graph_ce = fit(train, valid, 16)
    neutral_ce = float(loss(valid, zero, deploy=True))
    options = [(neutral_ce, "uniform", zero),
               (geom_ce, "geometry", torch.cat((geometry, zero[8:]))),
               (graph_ce, "geometry_links", graph)]
    if not np.isfinite([o[0] for o in options]).all():
        raise ValueError("nonfinite loss")
    _, selected, weights = min(options, key=lambda o: o[0])
    summary.update(window=count, train_mass=float(train[1].sum()), valid_mass=float(valid[1].sum()),
                   validation_ce={name: ce for ce, name, _ in options}, selected=selected,
                   weights=weights.float().tolist())
    print(json.dumps(summary, allow_nan=False), flush=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(summary["weights"], allow_nan=False) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
