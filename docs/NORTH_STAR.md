# Voronoi Go RL

## Layer 0 — Essence

**Build the strongest Vo bot possible.**

## Layer 1 — Roles

| Spec | Job |
|---|---|
| [World](layer1/world.md) | Rules, exact geometry, terminal outcomes |
| [Interface](layer1/interface.md) | Tensor encoding and legal move decoding |
| [Planner](layer1/planner.md) | Test-time compute → moves and targets |
| [Intuition](layer1/intuition.md) | Priors, values, ownership, ONNX export |
| [Loop](layer1/loop.md) | Self-play generation, training, caching |
| [Measurement](layer1/measurement.md) | Agents, game ledger, BT ratings, scheduling |
| [Observability](layer1/observability.md) | Run event stream and 4 diagnostic views |

## Layer 2 — Current Headline Config

`compact-safe` (`9×128×128`) · light DDRNet (`4.46M`, `1` norm/block, no attn) · Gumbel-`32` + ranked root/replies (`E19`) + winning 2nd pass (`E20`) · mixed boards (`50:38`, `25:18`, `25:18–38`) · pass-capped warm start (`1 ep`, `12.5%` turnover, `≤8` passes) · value thinned (`16/game`, `w=1/16`).

- `bot-v1.1` vs `v1.0` (800 playouts): `180–20` (`1/18`), `164–36` (`1/28`), `152–48` (`1/38`).
- `bot-v2.0` vs `v1.1` (800 playouts): `33–7` (`1/24`).

## Layer 3 — Empirical Deltas

**Helped**
- Value thinning (`16/game, w=1/16`): `172–28` (~`+315 Elo`, pairs `73–1`), val MSE `0.99 → 0.58`.
- Widening coeff `> 2`: ~`+240 Elo`.
- `compact-safe` (+2 safe links): val MSE `−0.073` (`0.692 → 0.623`, sign `70% → 75%`), `+0.14–0.57 ms`.
- Gumbel root vs plain PUCT (`1/38`): `100%` (8), `98%` (32), `94%` (200), `76%` (800); (`1/18`): `79%` (8), `73%` (32), ~even at 200+.
- Ranked replies (vs root-only): `+0.598 ±0.187` opening utility, erasing u38's `4–32` deficit (`16–20` matched-time).
- Winning 2nd pass (`E20`): shortened `119/432` games by `3,120` plies, caught `10` lost wins, `−6.94%` sims.
- Ownership loss (`1.5`): removing lost `88–112` (`p=0.017`).

**Reversed**
- Warm-starting: lost `41–7` at ~12 passes/sample; won `31–9` (`1/38`) once capped at `≤8` passes + thinned value.

**Didn't help (tested regime)**
- `1/38`-only: `2–198` / `9–191` on `1/18` (`1/38` plateaued ~u218).
- `600k` vs `200k` (1 ep): `202–198` (`1/38`), `195–205` (`1/18`); 3 ep on `200k` lost `82–118`.
- Bigger nets (3×) & `256²`: `128` beat `256` `30–18` equal time; `~61 Elo/doubling` of sims (`1×5070 Ti, ~1k` sims).
- Link splits: `compact-links` MSE `−0.0005`; `compact-split` CE `−0.0065`, top-32 `+0.14 pp`, TRT `−8.9%`; `compact-permanent` MSE `−0.0035` (`−0.0053` on unchanged boards).
- `padded`/`masked`: warm fine-tunes favored `radius` (`masked` `256²` `2.9×` slower); confounded by parent distance.
- Short-term TD(λ): `w=0.25` `225–175` (`1/38`), `196–204` (`1/18`); `w=0.0625` null.
- AdamW WD `0.05`: flat. Muon: overtaken by Adam by u24.
- Plain PUCT at 8 sims loses to raw policy (`57%`/`94%`); tighter sampling worsened it (`75%`/`82%`); FPU flat.
- Greedy zoom (`+0.0037`), `gain256` (`78–66` at 200 sims), pass tiebreaks (`16–16, −5.22 pts`).
- Tree reuse: `24–24` / `23–25` (`9–12` visits/hit at `1k` sims).
- `PixelShuffle` (`+0.073` KL), depthwise/inv/grouped blocks, GN-via-pooling, `tanh+MSE`.
- Systems: 3 lanes on full net (`18.5k` vs `18.6k`, hung at `256`), batch 64 (`16.8k` vs `18.8k`), fixed-batch TRT `±1%`, lower actor priority, hard resig (`0/10,580`), single resig threshold (`17.8%` wrong on `1/38`).

**Known pitfalls**
- Gumbel early-elimination amplification: `210/992` early-dropped moves (`18/55` visits) flipped `+0.0478 → −0.0222` on equal re-search (`k=55` shrinkage recovered `+0.0047`).
- `5.7%` big-board positions enter 4-ply cycles; no history input.
- Loss, single-move probes, warm-start distance, and single-board Elo have all misled.

## Layer 4 — Speed & Plumbing *(semantics-preserving)*

- Incremental caches: `StoneRun` prefix diff, nearest-stone fold (`E15`), EDT row reuse (`E17`), cached `settled` (`E16`; `O1` open), `GridAnchor` (`E18`).
- Serving: packed ONNX (`152 KB` vs `1792 KB` at `256²`, ~2× faster), TRT fp16, batch `32`, 2–3 lanes, pinned host memory, CUDA blocking sync, deck queue.
- Training I/O: `vgo-pack-shard` + prepared-shard disk cache (`515 s → 5 s`).

## Open Frontier

- **On current stack:** early-elimination shrinkage in student refits; aligned exact-action conditional learning; `settled`-plane ablation; repetition rule / history; specialist (`1/38`) vs generalist & higher-compute scaling.
- **Parked alternatives:** closed-loop co-learning / active allocation / Reanalyze; looped internal search; continuous geometry-native models (sculpting `L(S)`, not just `V(L)` cuts).
