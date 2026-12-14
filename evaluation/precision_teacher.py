"""Audit noisy search targets and retain the exact options beside the original boards."""

import argparse
from pathlib import Path

import numpy as np
from recheck_report import interval, records

SIDE = 128
PASS = SIDE * SIDE
# Each row is keyed to the immutable game and ply. Keep the policy address
# independent of the point. A reflection can put a boundary point on the
# opposite side of the convention used when binning floating point actions.
CHILD = np.dtype(
    [
        ("game", "<u8"),
        ("ply", "<u4"),
        ("cell", "<u2"),
        ("rank", "<u2"),
        ("cut", "?"),
        ("prior", "<f8"),
        ("visits", "<u4"),
        ("q", "<f8"),
        ("pi", "<f8"),
        ("played", "?"),
        ("target", "?"),
        ("start", "<u8"),
        ("count", "<u2"),
        ("choice", "<u2"),
    ]
)
OPTION = np.dtype([("x", "<f8"), ("y", "<f8"), ("aliases", "u1")])


def transform(children, options, symmetry):
    """Transform from the canonical record each time, including unused alternatives."""
    c = children.copy()
    o = options.copy()
    live = c["cell"] != PASS
    x, y = c["cell"][live] % SIDE, c["cell"][live] // SIDE
    if not 0 <= symmetry < 8:
        raise ValueError("invalid symmetry")
    # Same order as vgo_training.supervision.apply_dihedral.
    for _ in range(symmetry % 4):
        x, y = y, SIDE - 1 - x
        o["x"], o["y"] = o["y"].copy(), 1 - o["x"]
    if symmetry >= 4:
        x = SIDE - 1 - x
        o["x"] = 1 - o["x"]
    c["cell"][live] = x + y * SIDE
    return c, o


def factor(children):
    """Retain zero-mass entries but give them no conditional supervision."""
    keys = np.empty(
        len(children), dtype=[("game", "<u8"), ("ply", "<u4"), ("cell", "<u2")]
    )
    for k in keys.dtype.names:
        keys[k] = children[k]
    regions, index = np.unique(keys, return_inverse=True)
    index = index.reshape(-1)
    pi = children["pi"]
    assert np.isfinite(pi).all() and (pi >= 0).all()
    mass = np.bincount(index, weights=pi)
    conditional = np.divide(
        pi, mass[index], out=np.zeros_like(pi), where=mass[index] > 0
    )
    np.testing.assert_allclose(
        np.bincount(index, weights=conditional), mass > 0, atol=1e-14
    )
    np.testing.assert_allclose(mass[index] * conditional, pi, rtol=1e-14, atol=0)
    return {
        "regions": regions,
        "region_index": index,
        "mass": mass,
        "conditional": conditional,
    }


def pack(rows, output, method="gain256"):
    children = []
    options = []
    for r in rows:
        m = r[method]
        for i, c in enumerate(m["candidates"]):
            start = len(options)
            choice = 0
            if c["point"] is not None:
                for xy, n in c["options"]:
                    options.append((*map(float, xy), n))
                choice = [v[0] for v in c["options"]].index(c["point"])
                assert len(options) - start <= 9
            children.append(
                (
                    r["game"],
                    r["ply"],
                    c["cell"],
                    c.get("rank", 0),
                    c.get("cut", False),
                    c["prior"],
                    c["visits"],
                    c["q"],
                    c["pi"],
                    i == m["played"],
                    i == m["target"],
                    start,
                    len(options) - start,
                    choice,
                )
            )
    packed = {
        "children": np.array(children, dtype=CHILD),
        "options": np.array(options, dtype=OPTION),
    }
    packed.update(factor(packed["children"]))
    with output.open("wb") as f:
        np.savez_compressed(f, **packed)
    with np.load(output, allow_pickle=False) as loaded:
        for key, array in packed.items():
            np.testing.assert_array_equal(array, loaded[key])
    children, options = packed["children"], packed["options"]
    live = children["cell"] != PASS
    selected = (children["start"] + children["choice"])[live]
    import torch
    from vgo_training.supervision import apply_dihedral

    ids = torch.arange(PASS + 1).reshape(1, -1)
    board = torch.zeros(1, 1, SIDE, SIDE)
    mismatches = []
    for sym in range(8):
        c, o = transform(children, options, sym)
        _, permutation, _ = apply_dihedral(board, ids, ids, sym, SIDE, SIDE)
        np.testing.assert_array_equal(
            permutation.numpy()[0, c["cell"]], children["cell"]
        )
        # Rebuild the region index after each transform. Group order can change.
        transformed = factor(c)
        np.testing.assert_allclose(
            transformed["conditional"], packed["conditional"], atol=1e-14
        )
        actual = (o["x"][selected] * SIDE).astype(int) + (
            o["y"][selected] * SIDE
        ).astype(int) * SIDE
        mismatches.append(np.count_nonzero(c["cell"][live] != actual))
        inverse = [0, 3, 2, 1, 4, 5, 6, 7][sym]
        back, points = transform(c, o, inverse)
        np.testing.assert_array_equal(back, children)
        for axis in ("x", "y"):
            np.testing.assert_allclose(points[axis], options[axis], atol=2e-16, rtol=0)
        np.testing.assert_array_equal(points["aliases"], options["aliases"])
    assert mismatches[0] == 0
    print(
        len(children),
        "entries",
        len(options),
        "options",
        output.stat().st_size,
        "bytes. Rebin discrepancies",
        mismatches,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("boards", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    inputs = {r["game"]: r for r in records(args.boards)}
    rows = sorted(records(args.targets), key=lambda r: r["game"])
    assert inputs.keys() == {r["game"] for r in rows}
    for r in rows:
        assert r["schema"] == "vo.precision.v1"
        assert all(r[k] == inputs[r["game"]][k] for k in ["model", "seed", "ply"])
        for name in ("ranked", "gain256"):
            m = r[name]
            children = m["candidates"]
            assert sum(c["visits"] for c in children) == r["budget"]
            assert abs(sum(c["pi"] for c in children) - 1) < 1e-8
            assert abs(sum(c["prior"] for c in children) - 1) < 1e-8
            assert sum(c["cell"] == PASS for c in children) == 1
            assert children[m["target"]]["pi"] == max(c["pi"] for c in children)
            assert children[m["played"]]["visits"] > 0
            for c in children:
                if c["point"] is None:
                    assert c["cell"] == PASS
                    continue
                assert c["point"] in [q for q, _ in c["options"]]
                assert all(
                    int(float(x) * SIDE) + int(float(y) * SIDE) * SIDE == c["cell"]
                    for (x, y), _ in c["options"]
                )
                assert sum(n for _, n in c["options"]) <= 9
            if name == "gain256":
                assert len({tuple(c["point"] or ()) for c in children}) == len(children)
    for name in ("ranked", "gain256"):
        methods = [r[name] for r in rows]
        exact = np.array([np.mean(m["checks"]) for m in methods])
        grid = np.array([np.mean(m["decoded_checks"]) for m in methods])
        reference = np.array([np.mean(r["ranked"]["checks"]) for r in rows])
        targets = [m["candidates"][m["target"]] for m in methods]

        def shifted(c):
            return c["point"] is not None and c["point"] != c["options"][0][0]

        print(
            name,
            len(rows),
            "exact vs ranked",
            interval(exact - reference),
            "decoded vs ranked",
            interval(grid - reference),
            "loss from decoding",
            interval(exact - grid),
        )
        print(
            "shifted",
            sum(map(shifted, targets)),
            "mass",
            np.mean(
                [sum(c["pi"] for c in m["candidates"] if shifted(c)) for m in methods]
            ),
            "past 32",
            sum(c.get("rank", 0) > 32 for c in targets),
        )
    if args.pack:
        pack(rows, args.pack)


if __name__ == "__main__":
    main()
