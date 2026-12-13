"""Sample one non-opening full search per game for the recheck example."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from vgo_training.dataset import HEADER_V8, _v4_record_dtype


def sample(directory, digest, rng):
    meta = json.loads((directory / "manifest.json").read_text())
    if meta.get("behavior_models") or meta["behavior_model_sha256"] != digest:
        return None
    game = json.loads((directory / "games.jsonl").read_text())
    data = (directory / "dataset.vgo").read_bytes()
    _, version, n, channels, h, w, policy, mc, ms = HEADER_V8.unpack_from(data)
    assert (version, channels, h, w, policy) == (9, 9, 128, 128, 16385)
    rows = np.frombuffer(
        data, _v4_record_dtype(policy, version, mc, ms), n, HEADER_V8.size
    )
    visits = rows["cells"]["visits"]
    full = np.asarray(game["search_budgets"])[rows["ply"]] == 3000
    valid = np.flatnonzero(
        full
        & (rows["ply"] >= 4)
        & ((visits > 0).sum(1) == 32)
        & ((visits == 596).sum(1) == 2)
    )
    if not len(valid):
        return None
    row = rows[rng.choice(valid)]
    cells = row["cells"][: row["touched"]]
    best = cells[cells["policy"].argmax()]
    # Decimal strings preserve the exact f64 geometry through serde_json.
    return {
        "game": int(row["game"]),
        "seed": int(row["seed"]),
        "ply": int(row["ply"]),
        "cap": game["maximum_plies"],
        "radius": str(row["radius"]),
        "komi": str(row["komi"]),
        "turn": int(row["to_move"]),
        "passes": int(row["consecutive_passes"]),
        "stones": [
            [str(x), str(y), int(c)] for x, y, c in row["stones"][: row["stone_count"]]
        ],
        "original": int(best["index"]),
        "original_play": int(row["selected_action"]),
        "original_visits": int(best["visits"]),
        "model": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    rng = np.random.default_rng(20261213)
    games = sorted(args.generation.glob("game-*/manifest.json"))
    rng.shuffle(games)
    for path in games:
        result = sample(path.parent, digest, rng)
        if result:
            print(json.dumps(result))


if __name__ == "__main__":
    main()
