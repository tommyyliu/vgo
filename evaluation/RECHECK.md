# How reliable is the Gumbel policy target?

This diagnostic compares the **top move** of alternative training targets. It leaves the self-play loop, replay format, model and search library unchanged.

## Design

The sample draws one full search uniformly per eligible game, skipping the first four plies, games spanning a model swap, fast turns and tails. Each root has 32 visited cells, with two finalists at 596 visits. Each game gets equal weight, even when the board is small and the game short. The two generations came from the mixed-board loop on 13 December 2026. We used the network that generated each game and its recorded seed. The sampler checks the model hash against the replay manifest and the example checks it again when loading the network.

A *finalist* here means the one of those two moves with higher completed-Q target probability. The *challenger* is the highest-probability move among all the others. Both are selected without the Gumbel draw in their final score. The draw still influences which moves were considered and how often they were searched. The move played in self-play can differ from either choice.

For each unique move under comparison, play it on the original continuous board. Run two fresh 640-simulation PUCT searches from the resulting position with the same frozen network. Use the same two new seeds for each alternative and exact utility for terminal positions. Average the two visit-weighted root values from the original mover's perspective, on a scale from −1 to +1. Count a gap of at most 0.02 either way as a near tie. The score is a **same-network search estimate**. Common evaluation errors can persist across seeds. It cannot establish win rate or how much a student will learn from the full distribution.

The example saves all root candidates, priors, visits, values and probabilities. Each non-null `checks` array gives the two follow-up estimates. Only moves that could be chosen by a tested method are rechecked. Each experiment gets the same two scoring seeds, separate from every seed used to choose moves.

## Alternatives

* **Finalist** always takes the finalist, even if the training target favours the challenger.
* **Mild and strong shrinkage** recover the value bonus up to a constant as `log(policy / prior)`. Center it at the prior-weighted mean among visited moves, multiply the deviation by `n / (n + k)` for visit count `n`, then add the log prior. The two values of `k` are 18 and 55.
* **First two rounds** switches to the finalist only if the target favourite stopped at 18 or 55 visits. This threshold came from the first 318 completed searches, all within the first 448 shuffled games of update 35. We excluded those 448 games from confirmation. The remaining 808 games plus all 184 eligible games from update 36 give 992 held-out comparisons.
* **Reserve** searches the same candidates for 2,400 simulations. It then spends up to 300 each on fresh searches of that root's finalist and challenger, taking the higher new value. These searches use a third seed. This tests a fixed simulation allowance. Extra tree construction and different batching can change wall time.
* **Extra search** uses one scoring seed to choose between the original finalist and challenger, then scores only with the other seed. The report averages the two directions per game. This costs extra simulations and serves as a diagnostic.

## Results from 13 December 2026

All 1,440 replayed roots matched the stored policy vectors at float32 precision and had identical cell sets, visit counts and played cells. Two had tied maxima. One tie resolved to a different cell because the replay is sorted by cell index and the search returns candidates in draw order. The figures below use the rerun's tie order.

### Held-out positions

The table gives the challenger's estimated advantage over the finalist when the **training target preferred the challenger**. The intervals are approximate 95% intervals across games. The last three columns compare the fresh estimates with a tolerance of 0.02.

| Challenger visits | Games | Original gap | Fresh gap | Better | Close | Worse |
|---|---:|---:|---:|---:|---:|---:|
| 18 or 55 | 210 | +0.0478 | −0.0222 [−0.0319, −0.0124] | 21 | 120 | 69 |
| 130 or 280 | 202 | +0.0178 | −0.0035 [−0.0091, +0.0021] | 19 | 146 | 37 |

The first two rounds show the same direction in both checkpoints. The fresh gap was −0.0209 across 171 cases at update 35 and −0.0274 across 39 cases at update 36. The early challenger's value fell by 0.0766 on average, while its finalist's fell by 0.0066. Early and later challengers got nearly identical mean peak probability, 68.5% and 68.7%. In the other 580 positions, where the target preferred the finalist, the challenger was behind by 0.0486 on fresh search.

The target gives every candidate's Q the same multiplier based on the **largest** visit count, even when that candidate was dropped at 18 visits. Picking the largest score among noisy estimates and then sharpening the winner can amplify short-lived advantages. The experiment identifies unreliable rankings under re-search. It does not isolate sampling noise from depth effects or shared network errors.

### Alternative choices on the same 992 positions

Each figure is a paired change in fresh mover utility relative to the original target's favourite. Unchanged moves count as zero.

| Choice | Changed | Mean difference | Approximate 95% interval |
|---|---:|---:|---:|
| Always prefer the finalist | 412 | +0.00540 | +0.00299 to +0.00781 |
| Shrink with k = 18 | 158 | +0.00368 | +0.00214 to +0.00523 |
| Shrink with k = 55 | 259 | +0.00470 | +0.00300 to +0.00640 |
| Use the played move | 461 | +0.00469 | +0.00224 to +0.00714 |
| Switch only after the first two rounds | 210 | +0.00469 | +0.00256 to +0.00682 |
| Reserve 600 simulations | 486 | +0.00526 | +0.00277 to +0.00775 |

The reserve scheme gained 0.00057 over strong shrinkage in a direct paired comparison [−0.00130, +0.00243]. Its difference from always taking the finalist was −0.00014 [−0.00135, +0.00107]. These comparisons leave the ranking among alternatives open. Even the extra-search diagnostic (+0.00648 against the original) had an uncertain advantage over simply taking the finalist.

**Next test.** Try k = 55 in a matched student refit. It keeps the played moves fixed and retains a distribution over all the sampled actions. Mean target mass on 18- and 55-visit moves fell from 21.4% to 7.8%. These moves remained the favourite on 66 of 992 positions. The revised top choice beat the old one by more than 0.02 in 76 cases and lost by that much in 21.

For this sample, replay-precision probabilities plus the generating network's root priors recovered all 992 revised choices for both shrinkage settings. An offline refit can therefore try relabelling with a root evaluation per position. Match each generating checkpoint, preserve the original candidate mask, and validate against reruns before scaling up. Use zero value deviation on unvisited moves without taking the log of a stored zero. Check for underflow on visited moves. Compare original and revised targets on identical data with multiple seeds and colour-swapped equal-time games. Keep the current production target until there is evidence that a trained student is stronger.

## Reproduction

From the repository root, with the training environment and TensorRT installed, set `run` to the mixed run's directory. The following uses the original local paths. Use a new output directory for each reproduction.

```bash
set -eu
source scripts/env/ort.sh
export PYTHONPATH=training
py=training/.venv/bin/python
run=artifacts/mixed-rl-2026-12-06/run
cache=artifacts/mixed-rl-2026-12-06/source-safe/artifacts/onnx-cache
out=$(mktemp -d artifacts/recheck-XXXXXX)
cargo build --release -p vgo-selfplay --example recheck
exe=target/release/examples/recheck
for update in 35 36; do
    model=$run/models/update-0000$update.onnx
    if [ "$update" = 35 ]; then
        gen=gen-000004-12130047-d48ef852
        start=449
    else
        gen=gen-000005-12130047-cc51b73d
        start=1
    fi
    "$py" evaluation/recheck_sample.py "$run/games/$gen" "$model" > "$out/input$update"
    "$exe" "$model" "$cache" < "$out/input$update" > "$out/base$update"
    tail -n +"$start" "$out/input$update" |
        "$exe" "$model" "$cache" --reserve > "$out/reserve$update"
    "$py" evaluation/recheck_report.py "$out/input$update" "$out/base$update" \
        --reserve "$out/reserve$update"
done
for key in input base reserve; do
    cat "$out/${key}35" "$out/${key}36" > "$out/$key"
done
"$py" evaluation/recheck_report.py "$out/input" "$out/base" --reserve "$out/reserve"
```

Omit `--reserve` from the report command to summarize the entire original sample. When supplied, that file defines the subset. Confirm its size against the planned count. The report uses paired normal intervals across games, conditional on the chosen checkpoints. Subgroup and alternative comparisons are exploratory and share many of the same positions.
