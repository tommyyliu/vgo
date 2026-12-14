# How much placement precision reaches play?

13 December 2026. First experiments for the [adaptive precision design](../docs/ADAPTIVE_PRECISION.md). All modes are opt-in. The whole-board network and the production run are unchanged.

## Capacity before and after search

An earlier [discovery experiment](DISCOVERY.md) found 231 switches to new legal intersections. A separate blind scan of all 128 × 128 cell centers used the existing snapper. For rejected queries, allowing displacement up to 1.5 cells per axis raised coverage from 27 to 230 of those 231 points, and from 8,709 to 32,772 of 32,901 total intersections. The distinct placement count grew 13.6%. A dense 8 × 8 local scan also reached 241 of 247 selected local targets within 0.02 stone radii. These are capacity checks before policy ranking. The targets were selected for an earlier experiment and proximity can hide differences in game consequences.

The experiment here keeps the usual Gumbel top 32, pass handling, prior mass and search budget. Each selected placement gets one slot. A patch starts with the original legal representative, probes the eight adjacent grid centers and keeps distinct snapped results landing in that same destination cell. The following options are available.

* **Snap** chooses the result with the most aliases, breaking ties by larger displacement from the original.
* **Ranked** scores these alternatives with a trained linear model and keeps the original unless predicted utility improves by more than 0.005.
* **Zoom** also probes four quadrant centers at each of up to three subdivisions. Descend around the best query, keeping its unsnapped address. Stop if the score spread is below 0.0025 or no query lands in the cell. The best result across all levels competes with the original at the same threshold.

Of the 92 selected intersections in the overlapping update 36 games, only 39 destination cells made the unnoised top 32. The original representatives hit 8 targets. All three variants hit 32. The final played moves hit 2, 20, 21 and 22 respectively, using a tolerance of 0.0001 stone radii. This is a diagnostic of where proposals disappear. The 53 absent cells cost more coverage than the seven remaining misses within nominated cells. The previous discovery study used a different search budget, noise and selection procedure. Its selected moves are not ground truth.

## Fit and paired recheck

Use one non-opening full-search position per eligible single-model game. Reanalyse 1,275 update 34 games with the update 34 network. For each placement among the first eight unnoised entries, compare the original, neighbour projections, first quadrants and a sampled finer query per viable quadrant. Evaluate each by 24 PUCT simulations after forcing the move, sharing the seed within each position. This produced 90,417 placements in 10,114 cells with alternatives.

Fit 24 coefficients by ridge regression on within-cell differences. Subtract each cell's mean features and mover utilities and give each cell equal weight, with a 0.0001 penalty. Features are the three nearest stone gaps for each side and two nearest wall gaps, expressed in stone radii at three scales. This small ranker lacks directional and strategic context. Old replay supplies the exact boards. Its original policy targets cannot supervise these distinctions.

Evaluate on the last 256 of 1,256 shuffled eligible update 35 games and all 184 eligible update 36 games. Each uses its generating checkpoint. The update 36 boards have been used in earlier diagnostics. Verify game separation and identical ordered cells for all methods. Use 200 simulations, no root noise, Gumbel-32, leaf batch 4, widening 6, coarse pool 16 and maximum candidates 321. For each distinct choice average two fresh 640-simulation PUCT checks with common seeds across methods, using the exact outcome on termination. Report mover utility on [−1, 1] with approximate paired 95% intervals across games. These estimates share the network's biases.

| Variant | Revised of 14,078 placements | Changed moves of 440 | Mean vs original | Update 35 / 36 | Small / mixed / large |
|---|---:|---:|---:|---:|---:|
| Snap | 4,223 | 253 | +0.03477 [0.02161, 0.04793] | +0.03460 / +0.03500 | +0.01979 / +0.05376 / +0.03303 |
| Ranked | 2,291 | 195 | +0.03529 [0.02209, 0.04848] | +0.03611 / +0.03413 | +0.01706 / +0.05390 / +0.03551 |
| Zoom | 10,794 | 357 | +0.03894 [0.02339, 0.05450] | +0.04490 / +0.03066 | +0.01367 / +0.04862 / +0.04767 |

Ranked versus snap gave +0.00052 [−0.00227, +0.00330]. Zoom versus ranked gave +0.00366 [−0.00575, +0.01307]. Neither increment is resolved. Of 195 move changes for ranked, 46 stayed within the original winning cell. A shift of one proposal can change the winner across cells.

## Cost and choice of pilot

CPU time is the mean per root on the 440 saved sets of original placements, with the legal index already built. Use a single pinned core and four sweeps in each order. Whole search uses TensorRT FP16, 32 workers and maximum batch 32. Run all methods in forward then reverse order on the update 35 sample, counting 512 completions per run after 64 warmups, with 64 more queued. Include the ordinary projection in the baseline. Small means board width below 18.5 radii, large above 37.5, and mixed lies between.

| Method | Additional CPU µs per root, small / mixed / large | Searches/s |
|---|---:|---:|
| Original | 0 / 0 / 0 | 187.4 |
| Snap | 25.1 / 21.0 / 26.3 | 187.1 |
| Ranked | 29.4 / 26.7 / 36.3 | 188.6 |
| Zoom | 71.3 / 74.7 / 108.0 | 187.6 |

These short throughput runs are within 1% of each other. CPU work still matters for smaller batches and future deeper refinement. Select ranked for one pilot because it retained the same targets with fewer changes and a lower CPU cost than zoom. The simpler snap rule remains a competitive control.

## One paired pilot

Both seats use update 36 compact-safe at 128 × 128 with the recheck search settings. Candidate uses `--search-options gumbel=32,gumbel-refine=ranked` and opponent uses `--opponent-search-options gumbel=32`. Disable reuse. Play 24 colour-swapped seed pairs at each width with 32 workers and maximum batch 32. For width U use radius 1/U, komi 28/U², cap ceil(70 × (U/18)²), seed base 8800000 + 1000U and the mixed run's random stop after four passes with probability 0.25. This is a 200-simulation pilot. The usual rating round uses 800 simulations and different batching and widening.

| Width | W–L | Candidate as Black / White, wins of 24 | Pairs swept / split / lost | Mean ms per move, ranked / original | Games per hour |
|---|---:|---:|---:|---:|---:|
| 18 | 26–22 | 17 / 9 | 6 / 14 / 4 | 152.41 / 151.27 | 9,570 |
| 28 | 29–19 | 15 / 14 | 10 / 9 / 5 | 169.60 / 169.44 | 3,331 |
| 38 | 35–13 | 15 / 20 | 11 / 13 / 0 | 194.55 / 195.13 | 1,553 |

**90–54, 62.5%** with an approximate 95% interval of **54.8–70.2%**. Average the two results per seed and use the standard error across 72 pairs. All three processes exited successfully. All 144 SGFs have distinct move sequences, and the saved results agree with the match totals. Under arena scoring, 61 games reached the cap (37–24), 11 ended by random stop (10–1), and 72 ended naturally (43–29). Those groups depend on the play itself. Keep every game in the primary comparison. Games/hour is observed batch rate over each short match including the last partial batch.

**Decision.** Keep ranked as the opt-in reference. This warrants further precision work, with the strongest evidence on the large board. The comparison measures the combination of expanded snapping and ranking. It leaves the separate contribution of learning unresolved. One training fit and one network at this budget are insufficient for adoption. Hold the next expensive refit and match until a conditional representation beats both simple snapping and this ranker on fresh games at comparable cost. First test whether scoring more regions before selecting 32 restores missed proposals. Preserve original actions in the comparison. Then evaluate relative coordinates with direction and global context, with subdivision restricted to uncertain cases.

## Follow-up on shortlist size

After the pilot, score the 512 highest ranked actions without noise on all 231 earlier discovery targets, 139 from update 35 and 92 from update 36. Preserve the original order and pass. For each cutoff, count targets whose exact destination cell occurs, then measure proximity to the actual placements independently. A point near a boundary can match from the next cell. The 32-action results reproduce the earlier ranks and hits on the overlapping 92 games.

| Shortlist | Destination present | Original hit | Among snap proposals | Snap selects | Ranked selects | Zoom selects |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 91 | 12 | 91 | 74 | 72 | 71 |
| 64 | 125 | 16 | 125 | 104 | 98 | 95 |
| 128 | 150 | 18 | 149 | 124 | 119 | 116 |
| 256 | 182 | 23 | 181 | 154 | 145 | 141 |
| 512 | 207 | 26 | 206 | 178 | 167 | 162 |

The rightmost columns count hits retained as a cell's representative before simulations. Extra cells in this probe receive no additional search. The controls favoured by this target set may be biased toward contacts. A practical next step is to shortlist 64, choose 32, and measure how much of the 34 extra opportunities survives, along with fresh utility and elapsed time on unselected positions. Keeping 32 slots limits the simulation count. It still costs CPU to score the extra regions.

## Reproducing the screen

From the project root use the mixed run and its inference cache. Use a fresh output directory for each repeat. Keep the original labels to reproduce the frozen coefficients exactly. Reanalysis can vary with inference batching.

```bash
set -eo pipefail
source scripts/env/ort.sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1
py=training/.venv/bin/python
root=artifacts/mixed-rl-2026-12-06
cache=$root/source-safe/artifacts/onnx-cache
exe=target/release/examples/recheck
out=$(mktemp -d)
cargo build --release -p vgo-selfplay --example recheck --bin vgo-arena
for u in 34 35 36; do
  model=$root/run/models/update-0000$u.onnx
  game_dirs=("$root"/run/games/gen-00000$((u-31))-12130047-????????)
  "$py" evaluation/recheck_sample.py "${game_dirs[0]}" "$model" > "$out/$u.jsonl"
  if [ "$u" = 34 ]; then
    "$exe" "$model" "$cache" --precision-labels --budget 24 < "$out/34.jsonl" > "$out/labels.jsonl"
    "$py" evaluation/fit_precision.py "$out/labels.jsonl" "$out/precision_weights.in"
    # To evaluate a fresh fit, copy the file to crates/vgo-search/src/ and rebuild.
    continue
  fi
  # Optional shortlist diagnostic on previously selected discovery targets
  "$exe" "$model" "$cache" --precision-test coverage \
    < "artifacts/candidate-discovery-2026-12-13/pairs$u.jsonl" > "$out/recall$u.jsonl"
  tail -256 "$out/$u.jsonl" > "$out/valid$u.jsonl"
  "$exe" "$model" "$cache" --precision-test all --budget 200 < "$out/valid$u.jsonl" > "$out/test$u.jsonl"
done
cat "$out"/valid{35,36}.jsonl > "$out/valid.jsonl"
cat "$out"/test{35,36}.jsonl > "$out/test.jsonl"
"$py" evaluation/precision_report.py "$out/valid.jsonl" "$out/test.jsonl" --train "$out/34.jsonl" \
    --targets artifacts/candidate-discovery-2026-12-13/pairs36.jsonl
"$py" evaluation/precision_speed.py "$root/run/models/update-000035.onnx" "$cache" "$out/valid35.jsonl"
```

The optional targets files come from the discovery study. In recall outputs each field records the first one-based rank that hits, with absent fields for misses through 512. Count ranks at or below each cutoff. Local evidence in `artifacts/precision-2026-12-13/` includes the plan, labels, paired checks, timings, CPU harness, pilot command, match records, SGFs and pair analysis. The earlier coverage scans are in `artifacts/snap-coverage-2026-12-13/` and `artifacts/zoom-probe-2026-12-13/`.
