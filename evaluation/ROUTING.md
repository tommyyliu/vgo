# Which cells deserve precise placements?

13 December 2026. Follow-up to the [ranked snapping pilot](PRECISION.md). The long-term plan is in [adaptive precision](../docs/ADAPTIVE_PRECISION.md).

## Search design

Keep the original policy and the 32-move Gumbel search. Consider a larger set of cells before the first simulation. Refine each via the previous within-cell ranker, keep the first half of placement slots in policy order, then fill the rest using a second score. Ties retain policy order. Restore the original order, scores and priors on retained actions, renormalizing the priors over the new set. Keep pass eligible exactly when it made the original cut and retain the fallback pass. The wider proposal set never receives extra simulations.

The simplest score is **gain**. Compute the previous ranker's predicted difference between the refined action and the original representative in the same cell. Use zero when the original survives. This prioritizes cells the policy may have undervalued because it learned from less precise moves. Compare two learned alternatives using the ranker's 24 gap features, directional information from relative stone and wall distributions, board scale and occupancy, policy logits, displacement and gain. Dot products encode relative direction independent of orientation. Both small networks have a single 32-unit ReLU layer.

* **Mean** estimates differences in utility within each board, with extra weight on differences within a cell.
* **Upside** uses the same loss after replacing utility with ten times the positive excess above the board's 90th percentile of ordinary candidate values. A single excellent move can matter more than the average of a group.

Fit on 2,288 games from updates 32 and 33. This gave 146,377 cells and 281,711 placements. Reanalyse each top-64 position with 16 PUCT simulations per placement and common seeds. Include alternate snaps in each cell and the first subdivisions plus the earlier zoom choice among the first eight. Keep the last 256 games from update 33 for model selection. In these 256, the top 32 retained the best short-search ranked placement 67.6% of the time. Gain retained it 70.3%, a fitted linear model on radial features 65.6%, a linear model on all features 66.8%, mean 68.8% and upside 73.0%. Mean raised average shortlist quality most. Short-search maxima are noisy.

## Independent search comparisons

Use the original frozen checkpoint per game, one eligible full-search board per game. Use the matched seeds, two independent 640-simulation verification searches per distinct decision and mover utility from [the earlier screen](PRECISION.md). The estimates can share the generating network's biases. Intervals are approximate paired 95% intervals across games.

Screen on 256 update 35 games outside the earlier precision and discovery samples. Confirm separately on the remaining 488 plus 512 update 31 games. Search uses 200 simulations with leaf batch 4, widening 6 and zero Gumbel noise. The target coverage column uses the earlier 231 selected discoveries, separate from the position samples. A hit means a final retained action within 0.0001 stone radii.

| Method | Targets hit | Screen vs ranked | Confirmation vs ranked | Confirmation vs snap | Mean slots replaced |
|---|---:|---:|---:|---:|---:|
| Ranked | 72 | reference | reference | | 0 |
| Gain 64 | 94 | +0.00990 | +0.01197 [0.00640, 0.01755] | +0.01198 | 3.58 |
| Mean 64 | 86 | +0.00241 | +0.00962 [0.00443, 0.01481] | +0.00963 | 8.20 |
| Upside 64 | 92 | +0.01009 | +0.01453 [0.00873, 0.02032] | +0.01453 | 8.83 |

The first fit on update 32 alone was a development pass. The numbers above use a single final fit on both generations. Gain uses the 24 earlier coefficients and no new weights. Its lower CPU cost and similar quality motivated the width comparison.

## Shortlist width, speed and transfer

The next 384 update 31 games isolate shortlist size. Columns report coverage **after** the 32-slot cut. Before pruning, ranked snapping retained 98, 119, 145 and 167 of the earlier 231 targets at widths 64, 128, 256 and 512. The separate vertex study's 145 at 256 is the pre-pruning number.

| Width | Targets retained | Replacements | Mean vs ranked, 200 simulations | Median CPU µs for one-simulation root | Searches/s |
|---|---:|---:|---:|---:|---:|
| Ranked 32 | 72 | 0 | reference | 80 | 184.9 |
| Gain 64 | 94 | 3.73 | +0.00832 [−0.00135, 0.01800] | 95 | 189.0 |
| Gain 128 | 109 | 8.08 | +0.01886 [0.00532, 0.03240] | 126 | 185.2 |
| Gain 256 | 127 | 11.70 | +0.03683 [0.01860, 0.05506] | 183 | 185.9 |
| Gain 512 | 144 | 13.77 | +0.03691 [0.01811, 0.05571] | 291 | 184.7 |

CPU uses the update 35 screen with one worker and frozen network output. Warm each variant, then time three one-simulation roots per position in each order. Mean and upside both took about 121 µs. Batched 200-simulation throughput uses the [previous protocol](PRECISION.md). The 64-cell sweep had its own ranked baseline of 189.5 searches/s, mean 191.8 and upside 190.0. The additional CPU time was largely hidden on this GPU setup. Throughput measurements preceded the exact-alias guard. The CPU measurements include it.

Select 256 because doubling it added CPU time with little change in mean utility. Confirm separately at 800 simulations with widening 4 and leaf batch 4 on the remaining 396 update 31 games and first 384 update 30 games. Gain 256 beat ranked by +0.04523 [0.03413, 0.05634], simple snap by +0.04414 [0.03190, 0.05637] and gain 64 by +0.02937 [0.02012, 0.03861]. It chose a previously excluded cell on 168 of 780 turns. Against ranked the mean was +0.01282 on small, +0.01824 on mixed and +0.07541 on large boards.

**Boundary case.** Adjacent grid centers can project to exactly the same point on a shared closed edge. This occurred in two of the 2,544 label boards and one of the 1,000 confirmation boards. Keep the first in sorted order and refill the freed slot in the routed modes. The original controls remain unchanged. The initial 200 results above include duplicates. After the fix, rechecked all 780 transfer shortlists and reran the one changed game (33000345). The aggregate remained the same to five decimals.

## Paired play against the previous ranker

A single pilot on update 36 repeated the [first pilot's settings](PRECISION.md) and used new seed bases 9700000 + 1000U. Both seats used 200 simulations with Gumbel-32. This comparison isolates gain256 against ranked.

| Width | W–L | Pairs swept / split / lost | ms per move, gain256 / ranked |
|---|---:|---:|---:|
| 18 | 28–20 | 7 / 14 / 3 | 154.50 / 154.63 |
| 28 | 24–24 | 5 / 14 / 5 | 178.14 / 177.95 |
| 38 | 26–22 | 6 / 14 / 4 | 201.45 / 201.46 |

**78–66, 54.2% [46.7%, 61.6%]** using the 72 paired seeds as observations. All processes exited cleanly and the 144 distinct game records agree with the totals. Sixty-two games reached the cap and five ended by random stop. The pilot is inconclusive. The same-network verification gains do not establish playing strength. Do not chain this rate with the previous 90–54 against ordinary decoding.

## What reaches the learner

The next 320 update 30 boards use 3,000 simulations, widening 6, leaf batch 4 and noisy Gumbel-32 as in self-play. Evaluate the **top completed-Q target** using paired fresh 640-simulation checks. The sampled action is separate. For gain256 they differed on 146 boards. Of the 320 top targets, 163 came from beyond the original 32 and 204 differed from the ordinary representative. Those shifted placements received 62.9% of policy mass on average across the 320 positions.

* Exact gain256 targets gained +0.03595 [0.01668, 0.05522] over exact ranked targets.
* Replacing each gain256 target with its ordinary representative lost 0.09237 [0.06379, 0.12096] on average. Decoding the ranked targets that way lost 0.03055 [0.01206, 0.04904].
* With the board, cell and the **same frozen ranker**, a separate decoder reconstructed all 10,239 non-pass gain256 children exactly. The stored cell can be sufficient when both sides share a deterministic decoder. The loss above describes a decoder mismatch.
* The experimental sidecar keeps the exact alternatives, their alias counts, the chosen index, visits, priors, policy, utility, played and target flags, alongside the original game and ply. The 10,559 child entries and 18,655 alternatives took 457,392 compressed bytes. They round-tripped, and the address permutations matched the learner for all eight symmetries. Rebinning transformed floating-point coordinates directly disagreed on up to seven addresses per transform. Store the policy address and transform it separately.

No production shard or training setting changed. The sidecar is for reanalysis. Single-cell snap alternatives have no zoom path, and this experiment does not train a recursive policy.

## Reconcile with the exact-cut experiments

The separate `vertex-slots` branch at `51639da` starts from snapshot `a516b2f` of this routing work. Its study in `evaluation/VERTICES.md` adds cut witnesses. The combined evaluation lives on the local `precision-integration` branch. No new arena was needed for these checks.

* Running its `cut_audit` on the 204 shifted top targets above found 33 where the precise move broke more enemy links than the ordinary representative. They contributed 0.06372 of the 0.09237 mean loss, about 69%. Among the 144 with matching link and capture **counts**, the mean gap was still +0.03998. Equal counts can mean different stones and this is a search estimate. The mechanism is concentrated in cuts but the evidence does not establish that cuts explain everything.
* Read back the large-board SGFs and compare each placement to what its cell and the same ranked decoder would produce. In the 200-simulation pilot 6,650 of 6,650 gain256 placements matched exactly. In the other branch's 800-simulation `g256c8800` games, the candidate with eight cut slots matched 12,002 of 13,165 exactly. Of the 1,163 misses, 521 also missed at 0.0001 stone radii, including four masked cells. The gain256 opponent matched all 13,205. Sharp cuts had 240 exact misses and 37 misses at tolerance out of 13,342. Only non-pass moves count.
* The saved 48 colour-swapped pairs per method on the large board at 800 simulations give 61–35 for cuts on top of gain256 and 48–48 for sharp cuts on top of gain256. The score difference by common seed is +13.5 percentage points [2.3, 24.7]. Against ranked on another set of seeds it was −3.1 [−14.6, 8.3]. These are exploratory contrasts against common opponents, not direct head-to-head games. Keep the methods and seeds separate.

On the combined branch, give the same 320 noisy roots eight cut slots on top of gain256. Added cuts took 2,247 slots and 34.2% of target mass, led the target on 106 turns and were played on 63. The top target gained +0.02552 [0.01196, 0.03908] over gain256 under the same fresh checks. Distinct actions shared a cell on 120 boards. The preferred cell was shared on 37 and the played cell on 30. Summing target probabilities by cell changed the winning cell on three boards.

The combined exporter groups exact actions by game, ply and destination. It records cell mass and conditional probability for each action. Keep zero-mass cells in the mask with zero conditional weight. The 10,559 child entries reduced to 10,380 addresses, including 175 shared cells. Reconstructing the exact distribution as cell mass times conditional probability had maximum absolute error 2.8 × 10⁻¹⁷. All eight address permutations matched the training code. The compressed cut sidecar took 522,648 bytes. Of the shared cells, 55 carried more than 1% mass. This sample diagnoses the representation problem. It is small for fitting the conditional policy, and a cell with only one offered action gives no discrimination signal.

## Decision and reproduction

Keep the default search and production replay unchanged. Keep gain256 as a control and use exact candidates for the next learning test. Preserve the global policy, generate competing placements in the same cells independent of the winner and supervise their relative probabilities. Reanalyse enough independent positions to test the conditional learner on fresh games. Compare with the frozen decoder and cut slots before commissioning another full train and match sequence.

From the repository root, source `scripts/env/ort.sh`, set `PYTHONPATH=training`, and build `cargo build --release -p vgo-selfplay --example recheck --example routing_features --bin vgo-arena`. Use `evaluation/recheck_sample.py` on each generating checkpoint as in [precision](PRECISION.md). Use separate output files per checkpoint. In the commands below `EX` is the release recheck path, `MODEL` its matching ONNX file, `CACHE` the TensorRT cache and `PY` the training Python. Use a fresh output directory for fits.

```bash
"$EX" "$MODEL" "$CACHE" --routing-labels --budget 16 < boards.jsonl > labels.jsonl
"$PY" evaluation/fit_routing.py data.bin --encode input32.jsonl labels32.jsonl \
    --encode input33.jsonl labels33.jsonl --fit .
"$EX" "$MODEL" "$CACHE" --precision-test routes --budget 200 < boards.jsonl > results.jsonl
"$PY" evaluation/routing_report.py boards.jsonl results.jsonl --exclude input32.jsonl input33.jsonl
"$EX" "$MODEL" "$CACHE" --precision-test teacher --budget 3000 < teacher30.jsonl > teacher.jsonl
"$PY" evaluation/precision_teacher.py teacher30.jsonl teacher.jsonl --pack teacher.npz
# Additional commands on precision-integration
"$EX" "$MODEL" "$CACHE" --precision-test cut-teacher --budget 3000 < teacher30.jsonl > cut.jsonl
"$PY" evaluation/cut_teacher.py teacher.jsonl cut.jsonl cut.npz
```

Use `shortlists` with budget 1 on discovery pairs for coverage, `widths` with 200 for the width sweep, `transfer` with 800 for the higher budget and `cpu` with one worker for frozen timing. Run `evaluation/precision_speed.py` with `--methods ranked gain128 gain256 gain512` on an idle machine. The local directory `artifacts/precision-routing-2026-12-13` includes the plan, split files, exact arena command, seed-pair checks, saved games, cross-branch audits and sidecars. The original mixed run is stopped.
