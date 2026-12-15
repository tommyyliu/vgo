# Separate connection planes

14 December 2026 · [Interactive geometry guide](../dashboard/reports/geometric-suggestions.html) · [Position 1 and its cut](LEARNING_TARGETS.md#position-1-and-the-meaning-of-a-safe-link)

**Verdict.** Keep `compact-safe` as the default. Splitting permanent and one-move protection slightly improved policy fit in both seeds. We saw little change in top-32 target recall on saved roots, no clear value gain on common boards, and about 9% lower batch-32 TensorRT throughput. The experiment measured prediction and speed. Playing strength remains open.

## What changed

The opt-in `compact-split` layout keeps the seven compact-radius planes. Planes 7 and 8 draw permanent links for the mover and opponent respectively. Planes 9 and 10 draw secure links for those same sides. A secure link survives one geometric placement but has no settled stretch. Links cuttable immediately are omitted. These tests use the existing engine classification before captures. This is distinct from `compact-links`, which separates immediately cuttable links from everything else. Both have 11 channels, so keep the export manifest with the ONNX file.

We rendered the 5,324 [common validation boards](LEARNING_TARGETS.md#input-and-prediction-checks) from the original coordinates. The union of the two new masks for each side reproduced the original plane exactly on every board. All other packed fields matched. The dense and packed Rust paths use the same line rule. The test fixture checks the plane order under both players to move.

## Matched warm starts

Sample 1,700 games without replacement from the overnight update 38 replay window, preserving their original order. All four reports listed the same dataset digests. Use the update 38 recipe, one epoch from update 36, with paired seeds 941 and 942. The window contained 60,412 training and 6,234 validation samples. The global targets, ownership supervision and search data were fixed. No new self-play data were used.

For each side, initialize both new input filters and their Adam moments from the merged filter. Where two types of line cover one pixel, both filters now contribute. This makes the warm start approximate. Overlaps appeared on 3,090 of 5,324 common boards. Before training, mean absolute value change was 0.00068, the highest-scoring legal action changed on 24 boards, and policy cross-entropy changed by −0.000028. On boards without overlaps the measured predictions agreed.

| Learner validation | Policy KL ↓ | Top choice match ↑ | Value MSE ↓ |
|---|---:|---:|---:|
| Merged, seed 941 | 2.16496 | 20.10% | 0.72143 |
| Split, seed 941 | 2.16302 | 20.23% | 0.72136 |
| Merged, seed 942 | 2.16829 | 20.40% | 0.72054 |
| Split, seed 942 | 2.16667 | 20.34% | 0.71807 |

## Common validation boards

These 5,324 boards from 1,066 games include both earlier and precision teachers. They overlap the learner validation population. The two evaluations are complementary. Use FP32 inference, cross-entropy normalized over searched cells, and rank the target favorite against the ordinary legal grid plus pass. Average the two seed differences at each position and resample games 2,500 times. Intervals reflect board sampling and omit uncertainty over training seeds.

| Metric | Merged | Split | Split minus merged, 95% interval |
|---|---:|---:|---:|
| Policy cross-entropy ↓ | 2.76601 | 2.75948 | −0.00653 [−0.01308, −0.00202] |
| Target in legal top 32 ↑ | 54.84% | 54.98% | +0.14 pp [−0.22, +0.53] |
| Value MSE ↓ | 0.67930 | 0.67932 | +0.00001 [−0.00263, +0.00279] |

The policy change was −0.00751 on the 3,317 boards with a secure link and −0.00490 elsewhere. Both sets improved, so the contrast gives little evidence of a specific tactical fix. On position 1, both layouts picked the same top cell within each seed. The overall cross-entropy change is sensitive to a few positions. Removing the game containing the largest absolute difference left −0.00402. Removing the games containing the ten largest absolute differences left −0.00222. These are sensitivity checks selected after observing the scores.

## Permanent links only

The older `compact-connected` tried two greedy placements near a midpoint. The `compact-safe` input merges secure and permanent links. The `compact-split` input gives each kind its own planes. None of those experiments isolated permanent links.

The new `compact-permanent` layout draws a link only when some stretch of its shared Voronoi edge is settled. That edge survives while both stones remain. This uses the two existing link planes and keeps the nine-channel model architecture, packed input size and parameter count unchanged. The [review page](../dashboard/reports/learning-targets.html#1) has a **Permanent only** toggle for the board and input layers. Its search labels still come from the original games.

On all 5,324 validation boards the new inputs exactly matched the first nine planes of `compact-split`. The change affected 3,317 boards. Feeding those inputs directly to the frozen update 36 changed its highest-scoring legal action on 238 boards (4.47% overall). The refits kept the same initial weights and Adam state as the merged control.

Both seeds used the same 1,700 games as before, with identical dataset digests across all six fits. On the learner's 6,234 validation samples, permanent-only gave policy KL 2.16693 and 2.16800, and value MSE 0.71952 and 0.71676. Value error fell in both seeds. Policy KL moved in opposite directions. The table below uses the common validation boards and the paired game bootstrap described above.

| Metric | Merged | Permanent only | Permanent minus merged, 95% interval |
|---|---:|---:|---:|
| Policy cross-entropy ↓ | 2.76601 | 2.76266 | −0.00335 [−0.00985, +0.00185] |
| Target in legal top 32 ↑ | 54.84% | 54.95% | +0.11 pp [−0.27, +0.51] |
| Value MSE ↓ | 0.67930 | 0.67577 | −0.00354 [−0.00704, −0.00014] |

**Interpretation.** This is a modest value signal without a clear policy improvement. On boards containing a one-move link, the value difference was −0.00248 [−0.00682, +0.00198]. On boards where the input was unchanged, the refitted networks improved by −0.00530. The result does not establish that misreading vulnerable links caused the playing weakness. On position 1, the top legal cell stayed the same between layouts for each seed. Removing the five games containing the largest absolute policy changes left +0.00035 policy cross-entropy and −0.00346 value MSE.

Keep the permanent-only variant for further testing. The architecture and input size match the merged control, but throughput was not remeasured for this variant. A packed export and a two-game CPU loading check at 12 plies succeeded. No strength match was run. Local results are in `permanent.log`, `permanent-metrics.log`, `permanent-summary.log` and `perm-smoke.json` in the experiment directory below.

## Cost and reproduction

The four-plane split adds 576 parameters and 4,096 bytes per packed 128 × 128 board. Export seed 941 in the merged and split layouts with packed input, then run the single-lane FP16 TensorRT test at batch 32. Use three alternating pairs and repeat in reverse order. The median fell from 37,274 to 33,964 positions per second (−8.9%). This is inference capacity on this machine. End-to-end self-play speed was not measured. The Rust arena loaded both ONNX files and completed a two-game, 12-ply CPU smoke test without failures.

From the repository root, use a fresh output directory for these refits.

```bash
cargo build --release -p vgo-raster --bins
models=artifacts/overnight-precision-2026-12-13/run/models
out=artifacts/repeat-split-links
for arm in split safe permanent; do
  PYTHONPATH=training training/.venv/bin/python -u evaluation/link_refit.py \
    "$models/update-000036.pt" "$models/update-000038.pt.json" "$out" --arm "$arm"
done
```

Local runs, packed exports, assessment scripts, input checks, per-position scores and timing logs are under `artifacts/separate-links-2026-12-14/`. The timing driver uses the actual binary-plane count from each export with the existing `performance/model_timing.py` runner.
