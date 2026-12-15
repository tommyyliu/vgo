"""Widen a checkpoint to a raster kind that appends planes to its own.

    widen-checkpoint.py PARENT.pt OUTPUT.pt RASTER_KIND

Only the stem's first convolution reads the input planes, so a model trained on
`compact-radius` (7 planes) becomes one for `compact-safe` (9) or
`compact-links` (11) by giving that convolution zero weights for the added
planes. The widened model computes exactly what its parent computes, and
training then learns what the new planes are worth. Adam's moments for that
weight are widened with zeros too, so the optimizer state restores.

Refuses unless the new kind keeps the parent's planes as its first ones.
"""

import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vgo_training.dataset import RASTER_CHANNELS  # noqa: E402

# Kinds whose first seven planes are compact-radius's, in order.
EXTENDS_COMPACT_RADIUS = {"compact-safe", "compact-permanent", "compact-links", "compact-split", "compact-connected"}
STEM = "stem.0.weight"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parent_path, output_path, kind = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
    checkpoint = torch.load(parent_path, map_location="cpu", weights_only=False)
    parent_kind = checkpoint.get("raster_kind")
    old = int(checkpoint["channels"])
    new = RASTER_CHANNELS[kind]
    if parent_kind != "compact-radius" or kind not in EXTENDS_COMPACT_RADIUS or new <= old:
        raise SystemExit(f"cannot widen {parent_kind!r} ({old} planes) to {kind!r} ({new})")

    state = checkpoint["state_dict"]
    weight = state[STEM]
    if weight.shape[1] != old:
        raise SystemExit(f"{STEM} reads {weight.shape[1]} planes, checkpoint says {old}")
    pad = lambda t: torch.cat([t, t.new_zeros(t.shape[0], new - old, *t.shape[2:])], dim=1)  # noqa: E731
    state[STEM] = pad(weight)

    # Adam keys its state by parameter index; find the stem's entry by shape.
    # Exactly one parameter reads the input planes, so exactly one entry has
    # that shape, and failing to find one means the layout is not understood.
    optimizer = checkpoint.get("optimizer_state_dict")
    if optimizer is not None:
        matched = 0
        for entry in optimizer["state"].values():
            moments = [k for k, v in entry.items() if torch.is_tensor(v) and v.shape == weight.shape]
            if moments:
                matched += 1
                for key in moments:
                    entry[key] = pad(entry[key])
        if matched != 1:
            raise SystemExit(f"expected one optimizer entry shaped like {STEM}, found {matched}")

    checkpoint["channels"] = new
    checkpoint["raster_kind"] = kind
    checkpoint["parent_checkpoint"] = str(parent_path)
    checkpoint["parent_checkpoint_sha256"] = sha256(parent_path)
    checkpoint["widened_from"] = {"raster_kind": parent_kind, "channels": old}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    print(f"{output_path}: {parent_kind} -> {kind}, {STEM} {tuple(weight.shape)} -> {tuple(state[STEM].shape)}")


if __name__ == "__main__":
    main()
