# Which placements should search compare?

13 December 2026 · [Interactive geometry guide](../dashboard/reports/geometric-suggestions.html) · [Adaptive precision](../docs/ADAPTIVE_PRECISION.md) · [Routing study](ROUTING.md)

**Decision.** Teach one scorer to compare exact placements. Use the engine to find close alternatives with different consequences, including different ways to make the same cut. Keep a random comparison group. Search assigns the probabilities. There is no new reward for connections or cuts.

## What the graph experiments tell us

The `vertex-slots` study at `51639da` records the identities of enemy and friendly links a placement removes and the friendly stones the new cell touches. All are measured before captures. On the 244 large boards in its 440-board census, a median 23 observed effects per board broke no enemy link and were unreachable by any 128-grid placement. A median 20 differed from some available grid move just in the friendly neighbors in this signature. These are separate medians. A rare effect can be immaterial. The full enumerator is useful offline as a way to stress the proposal distribution.

The arena tested narrower sources. At 800 simulations on large boards, choosing one representative per missing enemy cut set plus defensive witnesses scored 50–46 and 49–47 against ranked with two representative rules. Eight cut slots on top of gain256 scored 61–35 against gain256, while the sharper filter scored 48–48. Neither experiment tests a learned scorer for general graph effects.

### When search already preferred a finer placement

On the 320 update 30 roots from the [teacher comparison](ROUTING.md), gain256's top target differed from its ordinary same-cell placement on 204. Compare exact stone identities, then classify by the first difference in the table. For equal adjacency, compare the engine's cuttable, secure and permanent labels on all links. The last column sums the paired utility differences from two fresh 640-simulation checks and divides by **all 320** roots.

| First difference | Shifted roots | Contribution to mean utility gap |
|---|---:|---:|
| Enemy links removed | 37 | +0.06708 |
| Friendly links removed | 1 | −0.00001 |
| New stone's friendly neighbors | 16 | +0.01495 |
| Link classification with identical neighbors and removals | 15 | +0.00655 |
| None of these | 135 | +0.00380 |
| Total | 204 | +0.09237 |

Of the 16 neighbor changes, 10 made the **same nonempty enemy cut set** either way. Those ten contributed +0.01471. This suggests testing which side of a cut the new stone connects to. Only six involved no cut. Of the 15 classification changes, 12 flipped whether a link to the new stone was cuttable. In eight the preferred placement made the link safer and in four it made it cuttable. These are small selected groups. A row can include later differences and other changes to the position. The shares describe where the gap occurred, without attributing causality.

### A separate screen without selecting the winner

Use all 150,488 alternatives to the ordinary placement on the 2,544 update 32–33 label boards. Restrict to groups in which neither the ordinary placement nor the compared alternatives cut an enemy link. Match within game, cell and distance from the ordinary placement, rounded to eight decimals in stone radii. For each group compare the mean absolute utility difference from ordinary for changed alternatives and controls that preserve both adjacency and link classification. Average groups within game, then weight games equally. Intervals are approximate paired 95% intervals across games.

| Change | Games | Changed | Control | Paired difference |
|---|---:|---:|---:|---:|
| Same adjacency, some link classification changes | 1,078 | 0.0784 | 0.0464 | +0.0320 [0.0250, 0.0390] |
| Subset where a new friendly link flips between cuttable and safe | 875 | 0.0882 | 0.0494 | +0.0388 [0.0300, 0.0476] |
| Friendly neighbors change, same links removed | 317 | 0.0391 | 0.0370 | +0.0021 [−0.0026, 0.0069] |
| Friendly links removed differ | 272 | 0.0384 | 0.0356 | +0.0028 [−0.0014, 0.0071] |

These 16-simulation estimates measure sensitivity and include search noise. A bigger absolute gap gives no preferred direction. Different rows have different controls. The screens reuse development data and the evaluating network can have the same blind spots as the teacher. Reserve fresh games and checkpoints for the decision.

## How to close the learning loop

1. **Collect comparisons before pruning.** Reanalyse existing continuous boards with the frozen model. Sample regions before seeing the winner. Keep the ordinary action, near alternatives from snapping or subdivision, and exact witnesses. Use the full graph calculation offline to enrich pairs that differ in cuttability, in the attachments of the same cut, or in which enemy links break. Include ordinary random pairs. Give both options search budget on a subset of roots. Log the proposal pool, selection probabilities and discarded options separately. An excluded move has no search label.
2. **Keep the exact search distribution.** The [current writer](../crates/vgo-selfplay/src/generation.rs) sums completed-Q mass by pixel. Retain that marginal and attach a versioned record keyed by game and ply, with board identity, model and proposer versions, exact coordinates, proposal source and scale, destination, mask, target, visits, value and played child. Keep pass separate. Merge physically identical aliases, keeping one deterministic address. Preserve different placements even if their graph signatures match. Publish and expire records with their games. Old replay still teaches cells. Only reanalysis can supply missing comparisons.
3. **Train a small shared scorer first.** Freeze the trunk. Score exact offsets, relative nearby stones and wall distances in stone radii, plus local trunk features. Compare geometry alone with per-link changes on identical pools. Pool over neighbors independently of stone ordering. Test sampling and model inputs separately. For a cell with mass T, train on its normalized child targets with weight T alongside the existing cell loss. Zero-mass and singleton cells provide no relative signal. Of 320 combined roots only 55 shared cells had over 1% target mass. Track effective comparison weight by board size. Round-trip coordinates and policy addresses separately under all eight symmetries.
4. **Teach which regions deserve a slot.** A conditional scorer cannot rescue a region that never enters the pool. Compare the frozen gain256 shortlist with a learned adjustment to the cell logit using evidence from forced comparisons across regions. Include legal exact candidates in otherwise masked cells. Split region mass across its unique alternatives before sampling, so adding copies buys no extra priority. Test the scorer on identical searched sets first, then measure losses from pruning to 32. Reserve exploration for alternatives the learned policy would drop.
5. **Return the model to self-play behind a flag.** Batch the shortlist at full-search roots, export the scorer with the checkpoint, and check Rust inference against the learner. Keep the existing path for old checkpoints and cheap turns. Run a small generation, replay, update, export and reload cycle. Verify that changing a sibling target changes the next model's relative prior, and that disabled behavior is unchanged. Monitor comparison coverage, model version mismatches, replay size, CPU time, inference batches, training throughput and games per hour.
6. **Decide when to spend on a match.** Compare ordinary snapping, gain256, gain256 with eight cuts and the learned alternatives. Measure held-out target loss, retention of verified moves after pruning, and fresh paired search utility at matched time by board size. Compare graph-guided sampling with random sampling at equal label cost. Require evidence of improved decisions at comparable throughput before a full refit and multi-seed, color-swapped, equal-time arena. Keep the production loop stopped during the offline test.

## Overnight pilot

The user requested an overnight RL run after the offline screen. The implementation is on `experiment/overnight-precision` at `e8bcf2a`. The local worktree is `artifacts/precision-routing-2026-12-13/integration`. The old mixed run remains stopped. The new run starts from copies of update 36 and the most recent 265,417 retained samples. It targets updates 37–39 with a nine-hour service limit.

* Full non-tail roots use gain256, up to eight cut witnesses and up to three extra same-cell comparisons in the existing 32 slots. The first comparison takes an available nearby alternative. The others favor differences in friendly safe-link counts or surviving enemy edges. Fast and tail turns retain their previous search. The ordinary replay keeps the marginal policy. A per-game `exact.jsonl` records the exact actions, completed-Q target, played index, visits, features of competing moves and behavior weights.
* The global learner keeps the 200k window, 50k turnover, one warm epoch and compact-safe raster. A separate regularized linear scorer fits the conditional loss after each export. It compares uniform, eight radial features, and eight radial plus eight graph features on a fixed tenth of games. Selection loss is a development metric. The new generator loads the chosen weights with its checkpoint. The initial distribution within each group is uniform. Learned odds are capped at 4 to 1. The scorer has no trunk embedding or learned cross-region allocation yet.
* Two 22-game tests at 128 simulations produced 2,736 roots. Search used nonuniform priors on 4,488 groups after reload. The reader reproduced those priors and rejected a copy with deliberately incorrect weights. A small global warm start and ONNX export passed independently. The first three overnight games yielded 23 full non-tail roots and 71 comparison groups. All 23 had 3,000 visits, correct destination addresses and a visited played child.
* Update 38 is scheduled to play update 36 with ordinary Gumbel-32 on both sides, six color-swapped pairs per size at 800 simulations on 18, 28 and 38. This screens for transfer to the global network. It cannot measure the combined search system or establish a strength improvement.

Run `python3 artifacts/overnight-precision-2026-12-13/status.py` from the main checkout. The same directory holds `launch.sh`, the test logs and `run/` with lifecycle events, per-update fit metrics, checkpoints and arena records. The user service is `vgo-overnight-precision.service`.

## Overnight results

14 December 2026. All three updates exported and the service stopped at 06:07 Pacific after about seven hours. The run recorded 4,232 completed games with 139,377 full non-tail roots. Update 39 was exported after the last self-play batch and has no games. The run wrote about 1.10 GB of exact-action records.

**Keep update 36 as the baseline.** With ordinary Gumbel-32 at 800 simulations for both seats, update 38 scored 1–11, 2–10 and 1–11 on widths 18, 28 and 38 respectively. All 36 games completed with zero reported failures. Six color-swapped pairs per width give a strong warning about transfer to ordinary play. This comparison did not exercise the conditional policy or refined placement at inference. Update 39 remains unrated.

The conditional policy selected graph features on every fit. The table reports cell-mass-weighted conditional cross-entropy on the development split. Each row compares models on the same examples. The windows overlap and change between rows. The targets include the generating model's priors, so lower loss alone cannot establish strength.

| Fit | Uniform | Geometry | Geometry + links |
|---|---:|---:|---:|
| 37 | 0.6966 | 0.6961 | 0.6644 |
| 38 | 0.6986 | 0.6979 | 0.6762 |
| 39 | 0.6999 | 0.6986 | 0.6800 |

### Can ordinary search execute the target?

Sample one full non-tail root uniformly per completed game using the game number plus 47 as the seed. Read the cell with highest marginal target probability from replay. Within it, take the exact child with highest completed-Q target. Keep that cell fixed and compare two ways of resolving its coordinates. Count a mismatch whenever the set of enemy links removed before captures differs from the preferred child's set.

| Generating checkpoint | Games | Pass or masked | Ordinary mismatches | Ranked mismatches | Ordinary mismatches fixed by ranked |
|---|---:|---:|---:|---:|---:|
| 36 | 1,354 | 5 | 124 | 18 | 107 |
| 37 | 1,345 | 5 | 250 | 28 | 222 |
| 38 | 1,533 | 5 | 431 | 26 | 406 |

On update 38, ordinary placement removed fewer enemy links in 414 of its 431 mismatches. Ranked snapping recovered the preferred coordinates within 0.0001 stone radii in 404 of those 431. This measures executability on self-play boards. The arena games used different positions. A separate concern is that the large-board share of self-play plies in the reduced-budget tail rose from 28.1% to 50.9% between the first and last generations.

Local analysis scripts in `artifacts/overnight-precision-2026-12-13/` are `morning.py`, `decoder-input.py`, `decoder.rs` and `rank_decode.rs`.

## Ranked snapping rematch

14 December 2026. Update 38 played update 36 at 800 simulations per seat with `gumbel=32,gumbel-refine=ranked` for both. Repeat the six color-swapped pairs per size with the overnight seeds 500038–500043 and the same komi, caps and search settings. Scores are wins and losses for update 38.

| Board width | Ordinary | Ranked | Ranked pairs swept / split / lost |
|---|---:|---:|---:|
| 18 | 1–11 | 3–9 | 0 / 3 / 3 |
| 28 | 2–10 | 1–11 | 0 / 1 / 5 |
| 38 | 1–11 | 0–12 | 0 / 0 / 6 |
| **Total** | **4–32** | **4–32** | **0 / 4 / 14** |

All three processes exited cleanly. The 36 SGFs agreed with the arena totals. Replaying the games reproduced every placement with ranked snapping. Of 2,931 placements by update 38, 674 differed from ordinary placement in that cell. For update 36 it was 818 of 2,900.

**Verdict.** Ranked snapping alone did not close the gap. The rematch tests relative strength under a shared decoder. It cannot measure the benefit of snapping to either model individually or resolve the effect of the full self-play search with routing, cut candidates and learned within-cell priors. Retain update 36 and compare the two networks' candidate recall and value calibration on common positions before another training run.

The local `artifacts/overnight-precision-2026-12-13/ranked-rematch/` directory holds `run.sh`, the arena and model hashes, per-board JSON, logs, SGFs, `check.py` and replay counts in `placements.txt`. The run used `e8bcf2a`.

The [follow-up diagnosis](LEARNING_TARGETS.md) isolates the opening regression to the policy below the root and includes an [interactive review of 16 targets](../dashboard/reports/learning-targets.html).

## Local reproduction

The audit used the combined `precision-integration` worktree at `4f2a338`. Under `artifacts/precision-routing-2026-12-13/graph-check/`, `input.py` joins the saved routing labels and teacher pairs. `split.rs` uses the census signature and checks matching link endpoints before comparing kinds. Pipe the input through the compiled `split` to produce `extended.txt`. Strip the first column to produce `table.txt`. Run `report.py` and `split.py` with the training Python. The census input is `artifacts/vertex-slots-2026-12-13/effects3.jsonl`. The per-link direction check is in `teacher.rs` and `teacher-flips.txt`. No new training or games were run.
