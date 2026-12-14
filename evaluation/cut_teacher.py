"""Audit exact child identities and what a cell-only target would combine."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from precision_teacher import PASS, pack
from recheck_report import interval, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    control = {r["game"]: r for r in records(args.control)}
    rows = sorted(records(args.results), key=lambda r: r["game"])
    assert control.keys() == {r["game"] for r in rows}
    counts = Counter()
    gaps = []
    for r in rows:
        base = control[r["game"]]
        assert r["schema"] == "vo.cuts.v1"
        assert all(r[k] == base[k] for k in ("seed", "model", "ply", "budget"))
        m = r["cuts"]
        moves = m["candidates"]
        assert abs(sum(c["pi"] for c in moves) - 1) < 1e-8
        assert abs(sum(c["prior"] for c in moves) - 1) < 1e-8
        assert sum(c["visits"] for c in moves) == r["budget"]
        assert sum(c["cell"] == PASS for c in moves) == 1
        assert len({tuple(c["point"] or ()) for c in moves}) == len(moves)
        assert all(
            c["point"] is None or c["options"][0][0] == c["point"] for c in moves
        )
        target = moves[m["target"]]
        played = moves[m["played"]]
        assert target["pi"] == max(c["pi"] for c in moves)
        assert played["visits"] > 0
        freq = Counter(c["cell"] for c in moves)
        merged = Counter()
        for c in moves:
            merged[c["cell"]] += c["pi"]
        counts["different winning cell"] += (
            merged.most_common(1)[0][0] != target["cell"]
        )
        counts["moves"] += len(moves)
        counts["cuts"] += sum(c["cut"] for c in moves)
        counts["preferred cut"] += target["cut"]
        counts["played cut"] += played["cut"]
        counts["games with shared cells"] += len(freq) < len(moves)
        counts["extra points"] += len(moves) - len(freq)
        counts["preferred cell shared"] += freq[target["cell"]] > 1
        counts["played cell shared"] += freq[played["cell"]] > 1
        gains = base["gain256"]
        if target["point"] == gains["candidates"][gains["target"]]["point"]:
            assert np.allclose(m["checks"], gains["checks"], atol=1e-6)
        gaps.append(np.subtract(m["checks"], gains["checks"]).mean())
    print(len(rows), dict(counts), "cuts vs gain256", interval(np.array(gaps)))
    pack(rows, args.output, "cuts")


if __name__ == "__main__":
    main()
