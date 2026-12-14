# Adaptive placement precision in Vo

The goal is stronger play for a fixed amount of thinking and learning time. Keep a whole-board policy for strategic direction. Give a promising region more precision when a small change could matter. Let search generate the evidence that trains the next refinement model.

## Long-term design

1. **Propose.** The global model assigns mass to regions and to pass. Retain a coarse placement as a valid option. Query nearby coordinates, including currently masked centers, and use the existing legal projection. This allows moves at contacts without prescribing which contact a player ought to want.
2. **Zoom.** A region can propose child regions. A shared local model should eventually see a freshly rendered patch from the continuous position, nearby stones in relative coordinates, legal displacement vectors, scale, and the global trunk features. Compare local rerendering with a small coordinate encoder first. Recursion consumes search time and leaves the player and board unchanged. Stop on a good enough placement, exhaustion of the budget, or lack of distinct children.
3. **Allocate.** The value of another refinement competes with a new region or another reply. Start with hard caps. Measure how often a deeper level improves a verified choice, how often it repeats the same move, and how much search time it consumes. Use these observations to learn when to zoom.
4. **Resolve.** A proposal and its resulting action have separate identities. Coalesce identical legal results, preserve distinct placements in a cell, and conserve mass across each split. Retain the original pass semantics and legality checks. No artificial game plies. A fully hierarchical policy factors a placement's probability into its region probability and the conditional choices along its path, including the option to stop.
5. **Teach.** Preserve proposal coordinates, scale or path, resolved coordinates, visit counts, value estimates and the candidate mask. A replay reader should round-trip the exact action and its transformed version under augmentation. Merge aliases for learning while keeping distinct destinations distinct. Separate the policies for exploration, play and learning. Historical cell targets supervise the global policy. Reanalyse exact stored positions for the missing conditional comparisons. Do not invent precision labels by treating old grid representatives as optimal.

## Measurement and the expensive checkpoint

* **Capacity.** On fixed replay games, measure reach within fractions of a stone radius, distinct moves after snapping, and loss from projecting back to a cell. Also count how much of this capacity survives actual policy ranking and a finite candidate budget. Oracle reach only measures what is expressible.
* **Cost.** Measure proposal CPU time on the same positions and end-to-end search throughput on the same hardware. Hold simulations, leaf batching, board mix and inference settings fixed. Compare smaller and larger boards separately. For an arena, account for both time per move and the number of games generated per hour.
* **Learning.** First fit only a small local ranker on fresh comparisons from old boards. Keep games and generating checkpoints separate across fitting and validation. Evaluate choices with independent searches. Compare against both grid-only and expanded snapping. Keep the whole-board network fixed throughout this screen.
* **Playing strength.** Select one candidate after the cheap comparisons. Run one paired pilot against the existing bot at matched resources. An inconclusive pilot warrants investigating the bottleneck. Commit to a full global refit and longer arena only when the candidate improves verified decisions, fits the throughput budget, and the pilot supports a practical gain. Use the same replay, multiple training seeds, paired colours, distinct match seeds and equal time. Require results by board before adoption. Avoid a full train and arena for each ablation.

The [discovery study](../evaluation/DISCOVERY.md) motivated this work. The next constraint is whether the extra precision can survive the search budget and the learning interface.

## First checkpoint, 13 December 2026

The [first pilot](../evaluation/PRECISION.md) kept one placement per cell and trained a small local scorer on fresh comparisons from existing replay. It won 90 of 144 games at 200 simulations with the update 36 network frozen. In the position screen, simple expanded snapping captured most of the measured gain. The top 32 policy cells excluded 53 of 92 earlier targets before any finer placement was considered.

Across the 231 earlier targets, a 64-action shortlist gave 125 hits in the available snap proposals, up from 91 at 32. The [shortlist and replay study](../evaluation/ROUTING.md) traces what survived pruning and compares local direction and context features. Reserve the next global training run for a method that demonstrates an advantage over both the current scorer and simple snapping on fresh positions at comparable throughput. A multi-seed, equal-time arena at the intended play budget remains the adoption test.

## Second checkpoint, 13 December 2026

Gain256 retains 127 of the 231 earlier targets after pruning. Its 78–66 match against ranked leaves playing strength uncertain. With exact cut proposals, 120 of 320 noisy training positions had distinct searched moves sharing a policy address. The combined experiment keeps the global cell probability and a conditional distribution over exact moves. It preserves the selected action, pass and alternative coordinates separately.

The next learning experiment needs more than one plausible option in each training cell. Sample cells before seeing the winner, keep some ordinary cells for calibration, and give the conditional loss the weight of the cell. Preserve the generating decoder version. Measure the exact action distribution on fresh boards, verifying that transformed policy addresses and transformed geometry remain aligned. Include the frozen ranker and the eight-cut variant as controls.

The [graph comparison and RL integration plan](../evaluation/GRAPH_PRECISION.md) identifies which alternatives to sample, how to preserve their targets, and how to test a learned selector before changing self-play.
