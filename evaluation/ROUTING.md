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
