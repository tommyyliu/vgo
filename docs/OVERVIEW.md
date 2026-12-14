# System overview

Start here. This is the map: what the system does, how the pieces fit, and why
the load-bearing decisions are what they are. Each section ends with where to
read more.

The game and its mathematics are in [`spec/`](../spec/RULES.md), including
[`the core algorithms`](../spec/ALGORITHMS.md). Results are in [`FINDINGS.md`](FINDINGS.md), and the work list is on the
[dashboard](../dashboard/README.md).

---

## 1. What this is

An AlphaZero-style reinforcement learning system for **Voronoi Go**, a
continuous-action variant of Go. A stone is placed at any real coordinate, not
on a grid intersection; territory is decided by Voronoi cells. The rules are in
[`spec/FORMAL.md`](../spec/FORMAL.md), with a JavaScript implementation
in [`js-app/`](../js-app/README.md) that serves as the behavioural oracle.

Continuous placement is the fact that drives most design decisions below. There
is no finite action set, so:

- the board must be **rendered to a raster** for a convolutional model (§4);
- the policy cannot be a softmax over legal moves, so it is a **spatial map plus
  a coarse-to-fine sampler** (§5);
- move proposals come from **progressive widening**, not enumeration (§5).

## 2. The loop

```
  vgo-generate-continuous  --one game per directory-->  games/gen-N-<sha>/
          ^  (holds the incumbent model throughout)           |
          |                                                   v
   new generator on the  <--  export_onnx  <--  train-once.py (from scratch,
   exported model                                on the newest window)
                                                              |
                                          every few updates:  v
                                     vgo-arena vs sampled earlier models
                                     -> anchor.jsonl -> evaluation/ratings.py
```

[`training/loop/bulk-loop.sh`](../training/loop/bulk-loop.sh) runs it, and its header is the
design document. In short:

- **Generation never stops.** One generator writes each finished game as its
  own directory. When a new model is exported, a new generator starts on it and
  the old one drains the games it holds, so the GPU never idles on a
  shard-completion tail.
- **Training is from scratch, not incremental.** When `turnover` of the
  `window` (default 15% of 150k samples) is new, a fresh model trains for
  `epochs` (8) on the newest window and is adopted without a gate. A
  warm-started incremental chain lost 41-7 (+307 Elo) to a from-scratch model
  on the same corpus; retraining breaks the chain, so a bad round only affects
  the games it produces.
- **Rating is a graph, not a gate.** Every `anchor_every` updates the new model
  plays short matches against a few sampled earlier models. `evaluation/ratings.py`
  fits everything at once (Bradley-Terry), anchored at `sl-w64b16 = 0`.
- **Decided games get cheaper search.** A game that looks decided plays on at a
  lower budget, without root noise, and returns to full search if the trailing
  side recovers, so every game still reaches a real result. How far behind counts
  depends on board and stage, from a schedule rebuilt before each generator
  (`training/loop/tail-calibration.py`). Nothing starts in the first quarter of a
  game, and a new run plays at full search until there is evidence. One in four
  tail plies trains; the rest stay on disk.
- **Boards are mixed.** Generation draws 50% at radius 1/38, 25% at 1/18, and
  25% uniformly between them, with komi set per board (a fixed number of points,
  as in Go). The loop's own rating runs at 1/18, and
  [`evaluation/bigboard-curve.sh`](../evaluation/bigboard-curve.sh) re-rates
  checkpoints at 1/38.

To run any of it, see [`RUNNING.md`](RUNNING.md).

## 3. Language split

**Rust owns everything in the hot loop**: rules, search, rasterization, native
inference, arenas, game serialization. **Python owns training and export
only.** They meet at two file formats: the game dataset (`dataset.vgo` plus a
`manifest.json`) and the ONNX graph.

The split exists because self-play throughput is the binding constraint on
learning speed, and the per-move work (legality, Voronoi geometry, scoring) is
branch-heavy exact computation that does not vectorize.

Read [`SELFPLAY_ARCHITECTURE.md`](reference/SELFPLAY.md) for the ownership
boundaries and [`ADR 0001`](history/ADR_0001_NATIVE_SIMULATOR.md) for why the simulator
is native.

## 4. Board representation

A `Position` is rendered to a `[C, H, W]` tensor by `vgo-raster`, sampling the
centre of every pixel. The layouts that remain:

| kind | planes | used by |
|---|---|---|
| `compact-radius` | 7: current/opponent stones, voronoi ridge, settled, komi, previous pass, radius | every model: the loop, arena, client |
| `semantic` | 12 engineered channels | shard tooling, legality masks, tests |

(`compact`, the first five planes, remains as the internal building block.)

The radius plane exists because board size *is* the radius (the board is always
the unit square). An empty board renders identically at every radius without
it.

Game datasets store positions, not pixels, and are rasterized at load time by
`vgo-render-shard`. See [`POSITION_SHARDS.md`](reference/POSITION_SHARDS.md) for why, and
[`RASTER_REPRESENTATION.md`](reference/RASTER_REPRESENTATION.md) for the channel semantics.

The `settled` plane is about two thirds of raster cost. It is computed by a distance
transform ([`history/SETTLED_REGION_PROBLEM.md`](history/SETTLED_REGION_PROBLEM.md)).

## 5. Search and the policy target

The [adaptive precision design](ADAPTIVE_PRECISION.md) and [first measurements](../evaluation/PRECISION.md) describe opt-in experiments with more than one possible placement in each policy cell.

MCTS with progressive widening. The policy head emits a **spatial map over a
128x128 grid** plus one pass logit. Candidate moves are drawn coarse-to-fine:
a coarse cell (16x16 pooling) is picked from the map, then a fine draw picks a
point within it. Uniform mass (10%) is mixed into the root's proposal so the
loop can try moves its policy does not already favour.

This replaced a random-candidate sampler that could not train: with candidates
drawn independently of the board, the policy target carried no board-dependent
signal. See [`POLICY_REDESIGN.md`](history/POLICY_REDESIGN.md).

The widening coefficient matters more than any model-side lever: raising it
from 2 was worth about +240 Elo. The loop generates at 6.0 and rates at 4.0.

For play, a **Gumbel root** (`--search-options gumbel=16`, `searchWithOptions` in
the browser) replaces PUCT at the root. Plain search at 8 simulations loses to its own
raw policy; Gumbel beats plain at equal simulations on 1/38 at every budget measured,
8 to 800, and on 1/18 up to 32. See FINDINGS.

## 6. The model

DDRNet-inspired dual-resolution convolutional net in
[`training/vgo_training/model.py`](../training/vgo_training/model.py), and the only
architecture left. The loop trains `width=64, blocks=16`, one attention block in
each context stage, GroupNorm with 8 groups: about 8.2M parameters.

**Shape.** A stem downsamples by 4. A *detail* branch stays at that resolution
and carries placement geometry; a *context* branch steps down twice more and
carries global information. Two bilateral fusions exchange between them.

**Heads.** Policy (spatial map + pass), value, and ownership. Each exists twice:
a plain set reading raw trunk features, and a `_normed` set reading
batch-normalized features. The normalized set carries most of the training loss;
the plain set is what inference and the exported graph use. Without a norm in
front of *some* head, nothing penalizes weight magnitude, and trunk weights
inflate until activations overflow fp16.

**Value is categorical.** Two logits, P(mover wins) and P(mover loses), are
collapsed by `value_utility` to the [-1, 1] scalar the search consumes. A tanh
scalar with MSE was abandoned: its `(1 - v^2)` gradient factor vanished exactly
on confidently wrong positions.

**Ownership is auxiliary**, weighted 1.5 in the loop. It is training-only and
never enters the exported graph.

**Optimizer: Adam.** Muon led early in A/Bs and was overtaken by update 24 in the
loop. Bigger nets are a dead end at this compute: one doubling of simulations is
worth about 61 Elo, which is the exchange rate to judge capacity results by.

Exact shapes and the per-stage budget are in
[`MODEL_ARCHITECTURE.md`](reference/MODEL_ARCHITECTURE.md).

## 7. Serving

Models are exported with a **packed input**: binary planes as bits, constant
planes as one scalar each, the rest fp16, expanded inside the graph. At 256x256
that stages 152 KB per position instead of 1792 KB, which doubled measured
throughput (1.72k -> 3.7k positions/s) with bit-identical outputs.

Rust loads the graph through ONNX Runtime's TensorRT provider (fp16) and serves
it behind a batching broker. Two inference slots overlap host staging with GPU
execution, and each keeps a full batch on deck to start the moment it finishes.
`--maximum-batch 32 --leaf-batch 4` is the known-good combination. The loop uses 3
slots for its lighter net at 128. On the full net 3 gain nothing over whole games
and they hang at 256, so use 2 there. At 4 the inference threads livelock, and
batch 64 is slower.

The generator asks CUDA to block rather than spin while waiting on the GPU,
which frees two cores that were otherwise pinned at 100%.

The protocol and evaluator interface are in
[`INFERENCE_PROTOCOL.md`](reference/INFERENCE_PROTOCOL.md).

## 8. Decisions worth knowing, with evidence

**Two GroupNorms per residual block, 8 groups.** The groups are statistically
interchangeable (spread across group means 1.24x against 3.35x within), and
LayerNorm trains equivalently. Grouping is kept for throughput: 1 group is ~43%
slower on TensorRT, and 4-96 groups are within 0.4% of each other at width 96. Other widths
can hit a slow path: see [Inference speed](reference/MODEL_ARCHITECTURE.md#inference-speed).

**One norm per block is a known, unadopted win**: +11% inference and -10%
training wall time, with no activation growth (peak validation activation
1.04x). Its strength was never measured in an arena.

**Ownership: BCE, not MSE.** MSE has no finite per-cell optimum against +/-1
targets and drove 16.6% of cells past +/-1.

**Few large arena matches, not many small ones.** Cost per game falls ~3.3x as a
match grows, because concurrency is capped by game count and a small match never
fills an inference batch.

**Training telemetry is not evidence of strength.** `best_epoch` and validation
levels are not comparable across rounds. Judge by play.

## 9. Where to read next

- **Running it:** [`RUNNING.md`](RUNNING.md).
- **Changing the loop:** the header of [`training/loop/bulk-loop.sh`](../training/loop/bulk-loop.sh),
  then [`SELFPLAY_ARCHITECTURE.md`](reference/SELFPLAY.md).
- **Changing the model:** §6, then [`MODEL_ARCHITECTURE.md`](reference/MODEL_ARCHITECTURE.md)
  and `model.py`.
- **Changing the representation:** §4, then
  [`RASTER_REPRESENTATION.md`](reference/RASTER_REPRESENTATION.md) and
  [`POSITION_SHARDS.md`](reference/POSITION_SHARDS.md).
- **Geometry performance research** (locality bounds, support certificates,
  iteration lab): [`history/`](history/README.md).
- **History:** commit messages carry the reasoning for individual changes, and
  everything removed in the 2026-09-23 prune is on `archive/pre-prune`.
