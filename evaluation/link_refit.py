"""Matched warm refits from compact-safe on a fixed sample of a replay window.

Run with PYTHONPATH=training. The window is a learner report with dataset paths.
The parent is a compact-safe checkpoint, shared across all arms and seeds.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from vgo_training.learner import LearnerConfig, LearnerUpdate, PersistentLearner, ReplayCache


def split_stem(ckpt: dict) -> None:
    """Initialize both kinds of line from the merged filter, including Adam state.

    This is approximate at pixels where the two line types overlap. The new
    layout sets two bits there, while the merged input sets only one.
    """
    stem = "stem.0.weight"
    weight = ckpt["state_dict"][stem]

    def fork(tensor):
        return torch.cat((tensor, tensor[:, 7:9]), dim=1)

    ckpt["state_dict"][stem] = fork(weight)
    entries = 0
    for state in ckpt["optimizer_state_dict"]["state"].values():
        keys = [k for k, v in state.items() if torch.is_tensor(v) and v.shape == weight.shape]
        if keys:
            entries += 1
            for key in keys:
                state[key] = fork(state[key])
    if entries != 1:
        raise ValueError("cannot uniquely locate the stem in Adam state")
    ckpt["channels"] = 11


def adapt_parent(parent: Path, output: Path, arm: str) -> None:
    """Explicitly transfer the merged weights to a new layout for this experiment."""
    ckpt = torch.load(parent, map_location="cpu", weights_only=False)
    if (ckpt["raster_kind"], ckpt["channels"]) != ("compact-safe", 9):
        raise ValueError("expected a compact-safe checkpoint")
    if arm == "split":
        split_stem(ckpt)
    elif arm != "permanent":
        raise ValueError(f"unknown adaptation {arm}")
    # Permanent-only changes which lines are drawn. The stem and Adam state
    # already have the correct shape and the same ordering by side.
    ckpt.update(raster_kind="compact-" + arm, parent_checkpoint=str(parent),
                parent_checkpoint_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    torch.save(ckpt, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("window", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("safe", "split", "permanent"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[941, 942])
    parser.add_argument("--games", type=int, default=1700)
    args = parser.parse_args()
    recipe = json.loads(args.window.read_text())
    pool = recipe["datasets"]
    indices = sorted(random.Random(7141).sample(range(len(pool)), args.games))
    datasets = tuple(Path(pool[i]) for i in indices)
    args.out.mkdir(parents=True, exist_ok=True)
    initial = args.parent.resolve()
    if args.arm != "safe":
        initial = args.out / f"{args.arm}-parent.pt"
        adapt_parent(args.parent.resolve(), initial, args.arm)
    cache = ReplayCache(spill_directory=args.out / ("cache-" + args.arm))
    for seed in args.seeds:
        cfg = LearnerConfig(**dict(recipe["training_config"], epochs=1, seed=seed,
                                  raster_kind="compact-" + args.arm))
        out = args.out / f"{args.arm}-{seed}.pt"
        print(out, flush=True)
        learner = PersistentLearner(defaults=cfg, replay_cache=cache, log=print)
        try:
            report = learner.update(LearnerUpdate(datasets=datasets, output=out,
                                                  initial_checkpoint=initial, config=cfg))
        finally:
            learner.close()
        print(json.dumps({k: report[k] for k in ("optimizer_restored", "samples",
                                                "validation_samples", "final_validation")}), flush=True)


if __name__ == "__main__":
    main()
