# Findings

What the project has learned, and how results get decided. Dated detail is in
[`history/`](history/README.md).

## How results are decided

1. **Adoption.** A change is adopted on a multi-seed, matched-compute arena. Loss curves and
   small pilots don't decide it.
2. **Shortcuts.** An engine shortcut needs a lemma in [`LEMMAS.md`](../spec/LEMMAS.md), or a
   stated approximation listed there as open. Tests can refute a lemma and can't prove one.
3. **Results.** Every experiment ends with a written verdict here. A result that exists only
   under `artifacts/` isn't recorded.

## Adopted

| Change | Evidence |
|---|---|
| Value targets on 16 positions per game, at total value weight 1/16 (2026-11-04) | Two seeds trained on update 23's own window, 8 epochs as update 23 was, beat update 23 and its seed twin 172-28 on 1/38 at 800 simulations, every match 43-7; colour-swapped pairs 73-1. On a 450k window, 16 labels per game had the best held-out value MSE (0.58 against 0.99 unthinned), and policy KL fell as the value weight fell, flat at the no-value bound from 1/8 down. The loop now trains this on a 450k window, 3 epochs, 5% turnover |

## Measured, not yet adopted

| Result | Evidence |
|---|---|
| A Gumbel root (`gumbel=16`) plays far better than plain PUCT at small budgets, and on the big board at every budget measured (2026-11-19) | Same network both seats, 100 games per cell, Gumbel's score against plain at equal simulations. 1/38: 100% at 8, 98% at 32, 94% at 200, 76% at 800 (with 32 moves). 1/18: 79% at 8, 73% at 32, then 52% at 200 and 46% at 800. Repeated on a second network (update 170): 83% and 95% at 8, 52% and 96% at 200. Plain search at 8 lost to its own raw policy, 57% and 94%. It costs 1-3% more time per move. An option in the arena and the browser (`searchWithOptions`), not yet a default anywhere; generation would need Gumbel's improved-policy target first. Detail: `artifacts/low-budget-2026-11-19/REPORT.md` |
| Padded board input: stones keep their 1/38 pixel size, smaller boards centred on the canvas with a mask in plane 6, instead of stretching the board and giving the stone size (2026-11-25) | One matched fit per arm on the same mixed replay, 3 epochs, 400 games per board at 800 Gumbel simulations: against radius, 187-213 (0.47, CI 0.42-0.52) on 1/18, 191-209 (0.48) on 1/28, 240-160 (0.60, CI 0.55-0.65) on 1/38. Better on the big board, not on the small ones, one seed. Being continued as an RL run from strong-mixed on branch `padded-rl` (2026-12-04). Converting a radius net needs the stem's plane-6 weights scaled by 2/38, or the converted net starts at policy KL 107; and the exported pooling must divide before summing, or fp16 TensorRT overflows to NaN. Even converted exactly and refitted on strong-mixed's own replay (5.5% 1/18), the padded net lost to strong-mixed 4-196 on 1/18 and 8-192 on 1/28 while winning 106-94 on 1/38: the conversion keeps big-board skill and small boards must be relearned, so the run bootstraps on a strong-mixed window. Detail: `artifacts/gumbel-rl-2026-11-19/mixed-board-pilot/` The padded net masked only its input, so bias and convolution filled the margin and GroupNorm on 1/18 took 78% of its statistics off the board. `masked` (5a6db92) masks every layer and is exact: equal to radius on 1/38, and to the radius net on the board cropped out on 1/19. Fitted once on the 200k bootstrap window from strong-mixed, against strong-mixed at 800 simulations, 100 pairs: masked 3 epochs 47-153 / 64-136 / 104-96 on 1/18 / 1/28 / 1/38; a radius fit of 1 epoch on the same window 113-87 / 124-76 / 108-92. Exact masking more than doubled padding's small-board score, but radius is better on every board and the pilot's 1/38 gain did not reappear. Masked models also compute wrongly under TensorRT fp32 (logits off by 1e7; fp16 and CUDA are right), now refused (04bdfb8). At a 256 canvas (policy grid still 128), where 1/18 spans ~30 trunk cells as a radius 1/18 board does at 128, masked 3 epochs went 104-96 / 97-103 / 91-109, while radius at 256, 3 epochs, lost 17-183 on 1/18 (1 epoch: 4-196). So in a fine-tune from strong-mixed, whichever format shows a board closest to how strong-mixed saw it wins: changing the canvas hurts both, and these tests measure distance from the parent net, not the format's ceiling. Masked at 256 also costs 2.9x inference. Radius at 128 stays best for a run from strong-mixed; only training from scratch could compare the formats fairly. Detail: `artifacts/masked-rl-2026-12-05/` |
| Short-term value heads: training-only heads predicting TD(λ) returns of the recorded root values at horizons 6, 16 and 50 plies, as KataGo does (2026-12-09) | Update 12 refitted on update 13's window, 1 epoch, two seeds against same-seed baselines. Held-out value MSE fell 0.0035 per seed at weight 0.0625 a horizon and 0.009 / 0.005 at 0.25; policy KL unchanged. Play, 200 games per board at 800 simulations: 0.0625 went 193-207 on 1/38 and 212-188 on 1/18 over both seeds, nulls; 0.25 went 112-88 and 113-87 on 1/38 (together 225-175, 0.56, CI 0.51-0.61) and 111-89 / 85-115 on 1/18 (196-204). Suggestive on 1/38 only, from one refit; not yet run in the loop. Code on branch `short-term-value` (`--short-term-value-weight`). Detail: `artifacts/short-term-value-2026-12-09/` |
| One doubling of search, 6000 against 3000 simulations, same net (update 13), Gumbel 32 (2026-12-09) | 59-41 on 1/18 and 53-47 on 1/38, 100 games each: about +63 and +21 Elo, neither interval excluding zero. In line with the standing ~61 Elo a doubling; no sign that the big board gains more from search. Detail: `artifacts/search-scaling-2026-12-09/` |
| Connection planes (`compact-connected`): compact-radius plus two binary planes, a one-pixel line between each pair of same-coloured stones that `connected_pairs` says cannot be cut, one plane per side (2026-12-10) | Four nets from scratch on the same 600k window (14,075 games up to update 23), 3 epochs, two seeds per arm. Value on 1,497 games none trained on (the window's held-out tenth plus 103 later games), paired by position, CIs resampling games: MSE 0.692 → 0.623 overall (−0.068, CI −0.080 to −0.056), log loss −0.042, sign accuracy 70% → 74%; 1/38 −0.069 (CI −0.084 to −0.054), 1/18 −0.092, between −0.057; both seeds agree within 0.005. Not yet played, and not yet adopted, because `connected_pairs` costs ~0.8 ms at 100 stones and ~7 ms at 200-230 (rasterization 0.6 ms → 7-8 ms on 1/38), too slow for search as it stands. Code on branch `connection-planes`. Detail: `artifacts/connection-planes-2026-12-10/` |

## Closed ideas

Don't reopen these without new evidence.

| Idea | Verdict |
|---|---|
| Self-play on one board size (`VGO_BOARD_MIX=100:38`) | Collapsed the small board unseen. gumbel-rl trained 1/38 only from update 199 and rated 1/38 only; there it plateaued from about update 218. On 1/18, update 233 lost to update 206 2-198 under plain search at 2000 simulations and 9-191 under Gumbel 32 at 800, all 400 games distinct (2026-12-04). Train on the mix of boards that will be played, and rate every one of them (`VGO_ANCHOR_BOARDS`). Detail: `artifacts/gumbel-rl-2026-11-19/check-233-vs-206-2026-12-04/` |
| First-play reduction at small budgets | No effect: 51% and 51% against plain at 8 simulations, 50% and 47% at 32, on 1/18 and 1/38. Kept as option `fpu=R` |
| Plain search is weak at small budgets because the sampler misses good moves | Refuted: sampling the plain seat's candidates closer to the policy (coarse pool 4, or 1 = the exact policy) made it lose more to the raw policy, 75% and 82% against 57% on 1/18 |
| Warm-started incremental training | Lost 41-7 to a from-scratch model on the same corpus |
| Muon optimizer | Led early A/Bs, overtaken by update 24 |
| Bigger nets at this compute | Dead end. One doubling of simulations is worth about 61 Elo |
| Tanh value head with MSE | Gradient vanished on confidently wrong positions |
| Random-candidate sampler | Target carried no board-dependent signal |
| Three inference lanes on the current net | No gain over whole games: 18.5k positions/s against 18.6k at 128, 7.3k against 7.4k at 192. Hung at 256, 2 runs of 2. A net 1.6x faster or more does gain, +15% in 140 s early-game runs at 128. The lighter net then ran 15 minutes on three lanes at 128 with no failures, at 33.8k positions/s. At 192 three lanes lose: 13.5k against 16.4k, because each session slows from 2.8 ms to 4.8 ms a batch |
| Maximum batch 64 | Slower: 16.8k positions/s against 18.8k at 32, two lanes at 128. The card runs near its compute limit at 32 |
| Vectorized bounded transform in place of the envelope | Big boards flat, small boards 25% slower. A row's reach is set by its farthest pixel, which on a small board is 40 offsets or more |
| Fixed-batch TensorRT engines | +0.9% and -1.2% against a batch 1 to 32 profile, so the graph's `Shape` nodes cost nothing |
| GroupNorm lowered through pooling | 17% slower than the exported `InstanceNormalization`, for identical results |
| Depthwise, inverted and grouped blocks | Worst speed for their arithmetic: inverted -24%, grouped -20%, depthwise +10% on 61% of the arithmetic. Fewer plain blocks buy more |
| One resignation threshold for every board and stage | Held its fallback on 23 of 24 picks across three runs. At 128 input it was wrong 2.4% of the time on the 18 board and 17.8% on the 38 board, and on the 38 board no threshold or window beat 12%. Stage mattered far more: 23.2% in the first 15% of the cap, 1.8% past halfway. Replaced by thresholds by board and stage |
| Hard resignation | Unused: all 10,580 games in r128-s2000 read `resigned: false`. Removed, so every game reaches a real result |
| PixelShuffle policy upsampling | No speed gain, and +0.073 validation policy KL after 8 epochs against a seed spread of 0.003. Taking it out of two stacked shapes moved them from +0.075 to +0.013 and +0.018. Option removed |
| Lower priority for actor threads | No gain pinned to 8 cores: lane wake delay went from 119 to 102 us, and the GPU did not rise. The stall was the broker round trip, now removed by the deck |
| Ownership loss off | Lost 88-112 to update 23 and its twin on the 38 board, where the same window with ownership on scored even; colour-swapped pairs went 10-25, p 0.017. Kept at weight 1.5 |
| A wider replay window: 600k samples against the loop's 200k, 1 epoch (2026-12-09) | Update 12 refitted as update 13, two seeds against same-seed 200k baselines, 200 games per board: 96-104 and 106-94 on 1/38 (together 202-198), 118-82 and 77-123 on 1/18 (195-205). Three epochs on the 200k window, the same gradient steps without the extra data, lost 82-118 on 1/38 to the 600k fit. More data in one update buys nothing; more passes over the window hurt. Detail: `artifacts/window-2026-12-09/` |
| Weight decay 0.05 (AdamW) | No change in held-out policy KL or value error on update 23's window, alone or with value thinning; the thinning carried that arm's gain |
