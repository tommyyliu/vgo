# Why update 38 lost with ranked snapping

14 December 2026 · [Review 16 learning targets](../dashboard/reports/learning-targets.html) · [Overnight experiment and matches](GRAPH_PRECISION.md#overnight-results)

**Keep update 36 as the baseline.** Update 38 learned to favor cells where a small adjustment makes a cut. The ranked rematch made that adjustment only at the root. [Using ranked snapping for replies too](#ranked-snapping-below-the-root) removed the large opening deficit on fresh seeds. Update 38 then scored [16–20 under a shared clock](#matched-time-arena).

## Swap one part of search at a time

Against a fixed update 36, keep 38's value estimates everywhere and its policy at the root. Use 36 to propose and weight moves at all deeper nodes, for both players within the candidate's tree. The mean opening evaluation recovers by **+0.591 ±0.176**. Reverse the experiment and put only 38's deeper policy into 36. The resulting player falls well behind. Both networks and a third frozen checkpoint agree on the direction.

| Candidate | Root policy | Reply sampler | Reply priors | Value | Opening utility from 34 |
|---|---:|---:|---:|---:|---:|
| both | 38 | 38 | 38 | 38 | −0.494 ±0.146 |
| old_inner | 38 | 36 | 36 | 38 | +0.098 ±0.126 |
| new_inner | 36 | 38 | 38 | 36 | −0.635 ±0.084 |
| old_sampler | 38 | 36 | 38 | 38 | −0.214 ±0.110 |
| old_prior | 38 | 38 | 36 | 38 | −0.440 ±0.112 |
| new_root | 38 | 36 | 36 | 36 | +0.030 ±0.111 |
| old_root | 36 | 38 | 38 | 38 | −0.619 ±0.087 |
| value | 36 | 36 | 36 | 38 | +0.032 ±0.110 |
| policy | 38 | 38 | 38 | 36 | −0.657 ±0.111 |

The swap of just the sampler gained +0.280 ±0.139 relative to 38. Swapping only the priors gained +0.054 ±0.174. The two roles interact, so these effects need not add up. The benefit of swapping both was +0.550, +0.466 and +0.758 on widths 18, 28 and 38.

Each row used eight new seeds per width, both colors per seed, for 432 openings total. Each side used ranked Gumbel-32 with 800 simulations, coarse pool 16, widening coefficient 4, no added root noise and komi 28 / width². We stopped after 16, 32 or 64 plies respectively and scored the board from the candidate's perspective on a −1 to +1 scale. We averaged the two colors first. The ± figures are 1.96 standard errors over 24 pairs, paired by seed for differences. All configurations finished at their intended horizon. These are exploratory static estimates. The three models share training history. The probe uses leaf batches of four versus one in the arena. It measures neither wins nor time efficiency. A mixed evaluator can need two network calls per leaf.

## Does a better cell need a different point?

The sign of the policy comparison depends on how we place the stone. Take each model's highest-logit legal cell **before search**. Force the ordinary point or the ranked snap in that same cell. For each distinct point, average two fresh 320-simulation PUCT continuations with matched seeds from update 34. Utility is from the mover's perspective. We sampled one board per game, 256 each from earlier and precision validation. Both policies chose pass on one board, leaving 511 paired placements.

| Placement | Mean advantage of 38 over 36 | Earlier | Precision |
|---|---:|---:|---:|
| Ordinary center or legal projection | −0.0552 ±0.0174 | −0.0562 | −0.0543 |
| Ranked snap | +0.0245 ±0.0171 | +0.0392 | +0.0097 |
| Paired change | +0.0797 ±0.0204 | +0.0954 | +0.0639 |

Ranked snapping changed which enemy links were cut at **88 of 511** first choices from 38, compared with **6 of 511** from 36. We compared the Voronoi adjacencies of existing enemy stones before captures. On those 88 boards it improved 38's estimate by more than 0.02 in 83 cases, stayed within 0.02 in five and lost by more than 0.02 in zero. Those boards account for 97% of the total estimated gain from snapping 38's first choices. The effect is concentrated in precise cuts.

We also compared the teacher's actual coordinates with the ordinary point in the same cell. For the favorite, use the highest-probability exact move inside the highest-mass cell. A pass and a cell without an ordinary representative were excluded. For the played move all 256 had a comparison. Changes count distances above 1e−12 in board coordinates. The last three columns use only changed placements and a ±0.02 band.

| Precision move | Comparable | Changed | Mean gain across comparable boards | Better | Close | Worse |
|---|---:|---:|---:|---:|---:|---:|
| Target favorite | 254 | 175 | +0.0998 ±0.0325 | 70 | 97 | 8 |
| Played | 256 | 111 | +0.0853 ±0.0277 | 62 | 46 | 3 |

The favorite's advantage over the **ranked** point averaged just +0.0116 ±0.0086 across the same 254 boards. These are selected moves. They tell us little about the cost of exploring weak alternatives or which other cells lost a search slot. The two samples overlap. The ± figures here are 1.96 standard errors across games. All rechecks share training ancestry with the players.

Local files in `artifacts/learning-targets-2026-12-14/` include `shift.py`, `shift-input.jsonl`, `shift-result.jsonl`, `shift_stats.py` and `shift_cuts.py`. The last uses the overnight `decoder` to compare cut sets.

## Ranked snapping below the root

We repeated the opening test with one search change. At each non-root node, after drawing a new cell and checking for duplicates, run the same ranked snap used at the root. Assert that the point stays in the sampled cell. Keep the logits, sampling rule, pass, prior calculation and simulation count fixed. The new coordinate can change everything downstream. This does not require the teacher's routing, extra cut proposals or sibling scorer.

First keep the opposing player fixed at 36 with ordinary replies. Change only the candidate's tree, including its simulations of the other player's replies. Use the same 24 seed pairs as the policy swaps, for 192 openings across four conditions. Both sides always use ranked snapping at the root.

| Candidate | Ordinary replies | Ranked replies | Paired change |
|---|---:|---:|---:|
| 36 | 0.000 | +0.194 ±0.121 | +0.194 ±0.121 |
| 38 | −0.494 ±0.146 | +0.383 ±0.141 | +0.877 ±0.184 |

The extra benefit for 38 was +0.683 ±0.176. Update 34 estimated a positive change on each width and both players' own evaluations agreed on the direction. The 36 control with ordinary replies plays identical games with seats reversed, so its paired score cancels exactly.

Then give **both players the same search**. Add 1,000,000 to each seed and compare 38 directly against 36 on 24 fresh color-swapped pairs per condition, 96 openings total. Keep ranked roots, 800 simulations and the same horizons. Values are opening evaluations from 34 for update 38. The ± figures are 1.96 standard errors over pairs.

| Width | Ordinary replies | Ranked replies | Paired change |
|---|---:|---:|---:|
| 18 | −0.488 ±0.209 | −0.107 ±0.306 | +0.381 ±0.441 |
| 28 | −0.610 ±0.148 | +0.108 ±0.145 | +0.719 ±0.192 |
| 38 | −0.376 ±0.268 | +0.317 ±0.231 | +0.693 ±0.273 |
| All | −0.491 ±0.124 | +0.106 ±0.149 | +0.598 ±0.187 |

The paired change was positive on 21 of 24 seeds. The estimated final gap includes zero. This supports a mismatch between the policy and how search plays replies. It leaves open whether 38 wins full games, how much the extra geometry costs and whether a different training run would learn a more robust policy.

The probes ran in a scratch copy of `aff87f2`. Local `inner.py` and `head-repro.py` in `artifacts/learning-targets-2026-12-14/` each modify a clean copy for one experiment. They insert `Patch::choose(Refinement::Ranked)` in `widen_coarse_fine` when expanding a new non-root placement, enabled on candidate turns only or on both sides respectively. The `inner` and `head` JSONL inputs and results pair with `inner_stats.py` and `head_stats.py`.

## Why the training objective deserves attention

The [precision teacher](GRAPH_PRECISION.md#overnight-pilot) can route to a region, generate an exact cut and compare multiple points inside a cell. The global policy learns their **sum** relative to other searched cells. It can give high probability to a cell because one very specific off-center move works there. The separate within-cell scorer needs multiple alternatives to express which one works.

[Inside search](../crates/vgo-search/src/mcts/node.rs), that same global map serves two more jobs. The [sampler](../crates/vgo-search/src/coarse_fine.rs) softmaxes the maximum legal logit in each 16 × 16 block, then samples a legal cell within the block. It draws with replacement. The move uses the center or a legal projection. The search then normalizes the logits of distinct children and pass to allocate exploration. Ranked snapping at the root leaves this path unchanged.

Applying those two sampling stages to the held-out boards gives a concrete prediction about reply coverage. On the 1,510 earlier width-38 positions, the average probability of the most likely draw grew from 7.2% to 13.6%. The expected number of distinct placement cells in 16 draws fell from 14.45 to 13.25. The chance of needing a projection rose from 28.9% to 39.5%. On 1,115 precision width-38 boards, distinct cells fell from 14.64 to 13.20. We computed this as the sum of 1 − (1 − p)¹⁶ across cells. This uses saved roots as a proxy for interior boards. On earlier width-18 boards coverage actually rose from 13.52 to 13.71, yet the playing deficit remained. Simple concentration alone looks insufficient.

### A second problem with the labels

On one saved root from each of 256 precision games, take the most likely exact move in the cell with the highest total target. In **85 of 256** cases it received just 18 visits (70 cases) or 55 visits (15 cases) of 3,000. Its average exact target share in those 85 was 84.3%. Force that move and the move that search actually played, then give both two fresh 320-simulation PUCT searches from update 34 with matched seeds. The favorite led by more than 0.02 utility in 12, trailed in 30 and was within 0.02 in 43. Its mean advantage was −0.0252 ±0.0177. The other 171 averaged +0.0010.

In [position 1](../dashboard/reports/learning-targets.html#1), White's D got over 99.95% after 18 visits. B was played after 596 visits. The original Q values favored D, −0.087 versus −0.283. The rechecks favored B, −0.135 versus −0.431. The completed-Q bonus rescales each visited mean using the same multiplier, set by the *most* visited move. Here it is (50 + 596) × 0.1 = 64.6 across the Q range. This can amplify an early lucky estimate. [Prior work](RECHECK.md) found the same failure mode on ordinary data, so its presence alone cannot explain the regression.

The page is deliberately selective. Positions 1–6 show early eliminations including two counterexamples, 7–12 compare moves in the same cell, and 13–16 show network disagreements. Use **Hide answers**, **Focus**, and **After** to compare links and captures. Letters stay fixed when answers are revealed. The input layers show the original board. Game outcomes belong to the sequence actually played.

For analysis in a Vo reader, **Download SGF** opens the board before the decision. **With variations** adds the candidate moves as one-ply branches with your selection first. **Move history** replays the game up to the decision. The ZIP includes all three files per position and lists the exact branches in letter order. The files preserve the full replay coordinates. Fifteen positions retained every stone in placement order. For position 5 an earlier shard supplied the captured black stone at move 59. Replaying the histories with the client's rules reproduced all 182 available snapshots through the decisions.

## Input and prediction checks

Sample up to five 3,000-simulation roots from ply 4 onward per eligible game using the global learner's validation split and excluding mixed behavior models. The earlier set spans updates 31–36 and the precision set spans 36–38. The conditional scorer used a different split. All 5,324 boards agreed exactly between the learner's packed states and independent Rust rasterization from the saved coordinates for bits, dense plane and constants. Outcome signs matched the mover. All 2,130 precision roots reproduced the saved policy support, cell sums within 1e−6, and played cell. Only 0.19% of target mass was in cells masked by the ordinary grid. These checks leave open whether the input preserves enough local geometry.

| Validation set | Update | Value MSE | Cell cross-entropy | Top target in legal top 32 |
|---|---:|---:|---:|---:|
| Earlier, 3,194 boards / 639 games | 36 | 0.7039 | 2.8715 | 53.4% |
| | 37 | 0.7074 | 2.8837 | 53.2% |
| | 38 | 0.7011 | 2.9080 | 52.9% |
| | 39 | 0.7031 | 2.9382 | 52.5% |
| Precision, 2,130 boards / 427 games | 36 | 0.6336 | 2.9592 | 46.3% |
| | 37 | 0.6287 | 2.6019 | 58.3% |
| | 38 | 0.6301 | 2.4996 | 59.2% |
| | 39 | 0.6159 | 2.4664 | 58.6% |

Compare checkpoints within each set. The two cohorts have different teachers and board distributions. Cross-entropy normalizes over searched cells. Top 32 uses the full legal grid and pass. Repeating FP32 evaluation of 36 and 38 with the learner's ridge quantization changed cross-entropy by at most 0.0001 to the displayed precision. On 5,868 pre-move boards from the ranked rematch, value MSE was 0.2495 and 0.2479 respectively.

The precision targets were sharper. Mean entropy was 0.379 nats versus 0.577 earlier. Subtracting target entropy from cross-entropy gives the KL divergence on the searched cells. From 36 to 38, this fell from 2.580 to 2.121 on precision boards and rose from 2.295 to 2.331 on earlier boards. Some precision labels came from 38 itself. Restricting to the **654 precision positions generated by 36**, KL still fell by 0.227 ±0.082 and top-32 recall rose from 54.6% to 60.1% (+5.5 ±3.1 percentage points, errors clustered by 131 games, local script `shift_kl.py`). The model learned the new labels. Comparing intrinsic difficulty would require the two teachers to label the same positions at matched budgets and matched student refits.

A single-move test even favored 38. On 256 games from each set, one board per game, we forced the choices from fresh 400-simulation ranked searches and used the same two update-34 rechecks. Update 38 gained +0.0272 [0.0120, 0.0425] overall, +0.0542 on earlier boards and +0.0002 on precision boards. Sequences against the fixed opponent exposed the weakness that this test missed.

## Position 1 and the meaning of a safe link

In [position 1](../dashboard/reports/learning-targets.html#1), White's three-stone cluster has **one permanent link**. The short horizontal edge has a settled stretch. The diagonal to the low stone survives any one placement but has no settled stretch. The third edge can be cut immediately. The [engine](../crates/vgo-core/src/connectivity.rs) distinguishes all three. The [packed input](../crates/vgo-raster/src/packed.rs) combines the first two in one binary plane for each player. The page originally did the same. It now distinguishes them in board view and shows the actual merged planes in input view.

The page's cut SGF is a constructed line. After White B, Black at (0.378410963514252, 0.6865382682137147) takes the third edge and makes the diagonal cuttable. White I then allows Black at (0.5035338467218702, 0.6217779945257811) to separate the lower two stones from the upper pair. Both White C and White H instead prevent that second placement. Replay confirmed the split without captures and the two refused follow-ups. Playing I on the original turn is a different decision.

The merged feature included 7,965 one-move links among 369,750 marked links (2.15%), with at least one on 3,317 of 5,324 boards. Their share of marked links was similar on the earlier and precision sets (2.15% and 2.17%). Reconstructing the mover plane matched it pixel for pixel in position 1. Removing only the diagonal changed 45 pixels. Update 38's top legal cell stayed G, C stayed fifth, and D's cell went from rank 23 to 24. This artificial input perturbation says little about what a model trained on separate features could learn. A useful controlled refit would preserve the existing plane and add one bit per side for permanent links, testing policy as well as value.

E, B, F and G give the same immediate labeled graph with no captures. C and H both make the diagonal permanent. I adds a permanent link to the lower stone while leaving the diagonal vulnerable. We forced each exact choice and ran 16 fresh 800-simulation PUCT searches per checkpoint with matched seeds. The table gives mean White utility. These checkpoints share training history and their estimates cannot settle the correct play.

| Checkpoint | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 34 | −0.512 | −0.139 | −0.221 | −0.549 | −0.140 | −0.156 | −0.148 | −0.269 | −0.428 |
| 36 | −0.486 | −0.179 | −0.224 | −0.508 | −0.182 | −0.196 | −0.190 | −0.246 | −0.312 |
| 38 | −0.643 | −0.234 | −0.307 | −0.655 | −0.211 | −0.286 | −0.262 | −0.356 | −0.424 |

All three rank D last on average. The original search actually played B. Investigate early elimination in the training labels independently of the link representation. The local diagnostics are in `artifacts/learning-targets-2026-12-14/` under `check-links.rs`, `condition.py`, `nine.py` and `test-links.cjs`.

## First-visit snapping

The arena now accepts `gumbel=32,gumbel-refine=ranked,rank-replies`. The [selection code](../crates/vgo-search/src/mcts/node.rs) ranks a reply just before the first rules check. It stores the resulting coordinate for repeat descents, including those in the same leaf batch. [E19](../spec/LEMMAS.md#e19-delaying-ranked-placement-until-the-first-visit) gives the conditions under which this preserves search decisions. The option defaults to off.

We compared the original root-only build, a scratch build snapping each distinct interior proposal, and the first-visit build. Each ran two sets of 12 games, in forward then reverse order, with updates 38 and 36, 12 threads, TensorRT batch limit 32 and zero broker delay. The table gives simulations per wall second across both repeats.

| Workload | Root only | Every proposal | First visit |
|---|---:|---:|---:|
| Width 38, first 16 plies, 400 simulations, leaf batch 8 | 25,430 | 25,747 | 25,506 |
| Width 18, up to 64 plies, 160 simulations, leaf batch 4 | 13,113 | 12,781 | 12,822 |

Every-proposal and first-visit SGFs matched byte for byte in both workloads. The change from root only was +0.3% and −2.2% respectively. Root-only play followed different lines and used 1,410 moves on the smaller board versus 1,360 with ranked replies. This measures total arena throughput. Neither workload establishes a speed advantage for delaying the snap. In a scratch test, replacing the stored snap by the original point made the targeted selection test fail.

## Matched-time arena

Repeat the overnight seeds 500038–500043 with both colors per seed and six pairs per board width. Both sides use ranked roots and replies, Gumbel-32, coarse pool 16, widening 4 and a 321-candidate ceiling. Allow 400 ms per move, up to 800 simulations. A pending batch may overrun the clock. Run 12 games concurrently, leaf batch 8, TensorRT batch limit 32, zero broker delay. The earlier [ranked rematch](GRAPH_PRECISION.md#ranked-snapping-rematch) used 800 fixed simulations, leaf batch 1 and ranked roots only. The comparison between matches confounds the decoder, batching and the simulation budget. The clock can stop sequential halving early.

| Width | 38 wins–losses | Pairs swept / split / lost | Mean simulations 38 / 36 |
|---|---:|---:|---:|
| 18 | 4–8 | 0 / 4 / 2 | 618 / 620 |
| 28 | 6–6 | 1 / 4 / 1 | 548 / 547 |
| 38 | 6–6 | 2 / 2 / 2 | 487 / 487 |
| All | 16–20 | 3 / 10 / 5 | 522 / 522 |

The mean times were 403.7 and 402.9 ms per move for 38 and 36. All 36 SGFs agreed with arena results, with zero failures or truncations. Eighteen games reached the usual ply cap. Three had random stops. The score of 44.4% has a rough interval of ±15.6 percentage points using 1.96 standard errors over 18 pairs. It leaves the ordering unresolved. Retain 36 as the reference and use ranked replies for the next precision training experiment.

Local runs are under `artifacts/ranked-replies-2026-12-14/`. The directory contains the baseline, eager and first-visit arena binaries, `arena.sh`, `match.sh`, model checksums, logs, JSON summaries and SGFs. Run `python3 artifacts/ranked-replies-2026-12-14/check.py` to check the three matches and summarize by pair.

## RL continuation

On 14 December at 23:14 Pacific we started a separate copy of the overnight run from update 39 with 422,206 retained samples. The integration branch `experiment/ranked-replies` at `3f7f34d` combines the exact teacher with `VGO_RANK_REPLIES=1`. Full non-tail roots retain routing, cut witnesses and learned within-cell comparisons. Fast and tail roots use ranked snapping. All three search ranked replies. The input layout, network, loss and 3,000 / 800 / 400 simulation budgets are unchanged.

The 15-game smoke run produced 238 full targets. The learner accepted all 874 groups with alternatives, including 807 with nonuniform priors. The actual service targets updates 40–43 with one warm epoch per 50,000 new samples on a 200,000-sample window. At 43 it schedules one rating round against 36 on all three board sizes with ranked roots and replies at 800 fixed simulations. The service has a 14-hour limit.

The first five completed games contained 71 full roots. All had 3,000 visits, matching destination cells, visited played actions and the expected update 39 weights. The learner accepted all 243 groups of alternatives, 227 with nonuniform priors.

Run `python3 artifacts/ranked-replies-2026-12-14/status.py` for progress. The directory also holds `launch.sh`, `validate.py`, `run/run.log`, `run/events.jsonl` and `run/generate.log`. The systemd user unit is `vgo-ranked-replies.service`.

## Reproducing the openings

The [probe](../crates/vgo-selfplay/examples/target_probe.rs) runs in the main checkout. It takes old, new and judge ONNX files followed by a TensorRT cache directory. The run used the overnight copies of 36 and 38 and update 34 from the earlier mixed run. The [driver](target_openings.py) validates the configuration set and reports paired estimates. Changing the batch order can introduce numerical variation.

```bash
source scripts/env/ort.sh
cargo build --release -p vgo-selfplay --example target_probe
models=artifacts/overnight-precision-2026-12-13/run/models
judge=artifacts/mixed-rl-2026-12-06/run/models/update-000034.onnx
cache=artifacts/precision-routing-2026-12-13/integration/artifacts/onnx-cache
python3 evaluation/target_openings.py --generate | timeout 900 target/release/examples/target_probe \
  "$models/update-000036.onnx" "$models/update-000038.onnx" "$judge" "$cache" \
  --workers 64 --simulations 800 > openings.jsonl
python3 evaluation/target_openings.py < openings.jsonl
```

Local data under `artifacts/learning-targets-2026-12-14/` include `all-open.jsonl`, `final.log`, the one-move inputs and outputs, `sample.py`, `eval.py`, `stats.py`, `sampling.py`, `details.py`, the page generator and browser smoke test. The opening results were gathered in three batches. One launcher ended before its subprocess finished. All 144 records from that batch were recovered and validated alongside the other 288.
