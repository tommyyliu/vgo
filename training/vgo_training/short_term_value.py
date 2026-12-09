"""Short-term value targets: where the game's own searches say it is heading.

The value head learns from the game's outcome, one label per game that
arrives up to ~300 plies after the position it supervises. On 1/38, search
sides with the eventual loser at some point in 67% of games, so most positions
carry a label that was wrong for them. KataGo adds auxiliary heads trained on
an exponentially weighted average of the search's own future root values,
over horizons of about 6, 16 and 50 turns: biased toward what search believed,
but far less noisy, and the shared trunk learns from both.

For a horizon h, with lambda = 1 - 1/h, the target at ply t is the TD(lambda)
return over the recorded root values v from that ply on, with the outcome z
standing in after the last ply:

    T(t) = (1 - lambda) * v(t) + lambda * T(t + 1),    T(plies) = z

so the weights (1 - lambda) * lambda^k on v(t + k) sum to one with z's share,
lambda^(plies - t). A short horizon is mostly the search's view of this
position and the next few; a long one leans on the outcome near the end. The
root value at ply t is the search from the position the sample at ply t holds,
so v(t) is that sample's own search.

Root values are from Black's view, as games.jsonl records them, and so is the
outcome (`black_utility`). The targets are turned to the mover's view, which
is Black at even plies, like every other target here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HORIZONS = (6, 16, 50)


def horizon_returns(root_values: np.ndarray, outcome: float, horizons=HORIZONS) -> np.ndarray:
    """`[plies, len(horizons)]` of T(t) per horizon, all from Black's view."""
    root_values = np.asarray(root_values, dtype=np.float64)
    if root_values.ndim != 1:
        raise ValueError("root values must be one per ply")
    plies = root_values.shape[0]
    out = np.empty((plies, len(horizons)), dtype=np.float64)
    for column, horizon in enumerate(horizons):
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, not {horizon}")
        decay = 1.0 - 1.0 / horizon
        following = float(outcome)
        for ply in range(plies - 1, -1, -1):
            following = (1.0 - decay) * root_values[ply] + decay * following
            out[ply, column] = following
    return out


def shard_short_term_values(path: Path, plies: np.ndarray, horizons=HORIZONS) -> "np.ndarray | None":
    """Per-sample targets from a shard's games.jsonl, mover-relative; None without one.

    Rows of games that recorded no root values -- runs before the field
    existed -- are NaN, which the loss masks. `first_sample` and `sample_count`
    join samples to their game, as for ownership.
    """
    sidecar = path.parent / "games.jsonl"
    if not sidecar.exists():
        return None
    rows = [json.loads(line) for line in sidecar.read_text().splitlines() if line.strip()]
    samples = len(plies)
    out = np.full((samples, len(horizons)), np.nan, dtype=np.float32)
    found = False
    for row in rows:
        values = row.get("root_values")
        start, count = int(row["first_sample"]), int(row["sample_count"])
        if not values or count <= 0 or start + count > samples:
            continue
        if len(values) != int(row["plies"]):
            raise ValueError(
                f"{sidecar}: game {row['game']} has {len(values)} root values for {row['plies']} plies"
            )
        returns = horizon_returns(np.asarray(values), float(row["black_utility"]), horizons)
        game_plies = plies[start : start + count].astype(np.int64)
        if game_plies.min() < 0 or game_plies.max() >= len(values):
            raise ValueError(f"{sidecar}: game {row['game']} has a sample outside its plies")
        mover = np.where(game_plies % 2 == 0, 1.0, -1.0)
        out[start : start + count] = (returns[game_plies] * mover[:, None]).astype(np.float32)
        found = True
    return out if found else None
