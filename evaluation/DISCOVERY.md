# Can search find better moves outside its original 32?

13 December 2026. This is an offline experiment. The self-play, arena and training defaults are unchanged.

## Method

Use the first 256 of the shuffled 808 update 35 confirmation games in [the earlier recheck](RECHECK.md) plus all 184 eligible update 36 games. The first 12 update 35 games also served as a smoke test. Each position comes from a different game. Reproduce its 3,000-simulation self-play search with its own frozen network. Start from the more strongly targeted of the two 596-visit finalists. This is the incumbent.

Try five sets of 32 moves after that search.

* **Original** repeats the 32 visited moves as a control.
* **Fresh** takes the first 32 from an independent noisy Gumbel ranking of up to 256 moves.
* **Diverse** walks that same ranking with a minimum separation of one stone radius. Relax the distance to half, a quarter, then zero to fill the set.
* **Local** offsets the four most visited placements, breaking ties by target weight. Alternate 0.1 and 0.3 radii in eight directions and project to legality. Rotate the directions if needed.
* **Vertices** ranks legal intersections of two stone exclusion circles, circle and wall intersections, and inset corners by the policy logit for their cell. The network supplies the cell preference. The engine supplies precise continuous coordinates. Use fresh unused candidates to fill any short set. Vertices filled an average of 29.5 of 32 slots.

Screen each move with 16 simulations. Give the top four 96 fresh simulations each. Compare the winner with the incumbent at 256 fresh simulations each, switching only if better. Measure both choices with two more 640-simulation PUCT searches apiece. Every stage has a distinct seed, paired across moves. Terminal children use exact utility. Repeated moves share the same result. The report verifies the original move set, incumbent and follow-up scores against the previous experiment.

The five alternatives get the same nominal screening and comparison budgets. Each adds up to 1,408 simulations after the original search, plus proposal overhead. Scoring searches are diagnostic only. This measures an opportunity at extra cost. A fixed-time arena is still needed.

## Discovery results

The difference is in mover utility on a −1 to +1 scale, averaged over all 440 positions, including unchanged decisions. The last column compares the approach to rechecking the original set at the same extra search allowance. Intervals are approximate paired 95% intervals across games. The comparisons share games and are exploratory.

| Source | Switches | Better / worse by over 0.02 vs incumbent | Mean vs incumbent | Mean vs original set |
|---|---:|---:|---:|---:|
| Original | 121 | 19 / 15 | +0.0004 | reference |
| Fresh | 187 | 47 / 20 | +0.0028 | +0.0025 [−0.0012, +0.0062] |
| Diverse | 172 | 41 / 22 | +0.0039 | +0.0036 [+0.0007, +0.0065] |
| Local | 248 | 74 / 25 | +0.0124 | +0.0121 [+0.0034, +0.0207] |
| Vertices | 247 | 174 / 10 | +0.1147 | +0.1143 [+0.0924, +0.1362] |

Vertices gained 0.1220 over the control at update 35 and 0.1037 at update 36. Of 247 switches, 231 chose a true vertex absent from the original 32. The others used an existing point or a fill-in. Of 377 vertex winners before the switch decision, 371 mapped back to a legal representative in the same grid cell. The exact point scored 0.2062 above the legal projection from its cell center on average across all 377. Many such distinctions are invisible in a target storing only the cell index.

## Follow-up with scored games

The size of the vertex gain prompted a follow-up. Select **all** 231 switches to new vertices using only the 256-simulation decision, independent of the verification scores. Play three continuations per position from the vertex, its grid projection and the original finalist. Both sides use the original checkpoint, noise-free Gumbel-16 with 64 simulations per move and a common new seed across the trio. Score by area after consecutive passes or at the original ply cap. Disable random stopping. These 693 continuations measure consequences on selected positions under a cheap continuation policy.

| First move | Wins from 231 | Reached cap | Vertex better / equal / worse | Paired change in win rate for vertex |
|---|---:|---:|---:|---:|
| Exact vertex | 147 | 78 | reference | reference |
| Original finalist | 124 | 89 | 45 / 164 / 22 | +10.0 percentage points [+3.1, +16.8] |
| Legal projection from cell center | 116 | 95 | 50 / 162 / 19 | +13.4 percentage points [+6.6, +20.3] |

Against the finalist, the gain was 18 wins over 139 positions from update 35 and 5 over 92 from update 36. The latter interval includes zero. These figures are conditional on a switch, with one continuation seed. The search used extra compute to discover the moves. The experiment does not measure a new agent's win rate or Elo.

**Precision mattered inside a cell.** In 229 of 231 trios the projection landed in the same policy cell as the exact vertex. All 50 improved and 19 worsened results versus the projection occurred in those 229. Restricting further to the 218 cases where both moves took the same number of enemy and friendly stones, the counts were 46 and 19. Moving the vertex only 0.0001 stone radii towards open space cost 0.0199 on average in fresh search utility. The grid projection cost 0.3281. The difference does not require an immediate capture or an exact floating-point tie in every case.

**Connections are a plausible explanation.** In 170 of the 231 trios the vertex touched two opposing stones. In an exploratory CPU ONNX check after the first move, the exact placement's raw mover value averaged 0.2881 above its projection. Replacing only the projection's two safe-link planes with those of the exact placement raised its value by 0.2478. This is an artificial input, so it measures sensitivity of the frozen model. It cannot establish that links caused the wins. The local analysis scripts and arrays are in `artifacts/candidate-discovery-2026-12-13/`.

**Next test.** Spend some of the existing 32 slots on exact legal vertices and compare against unmodified Gumbel at equal time. Preserve pass and measure throughput. A model that can value the result might still be unable to propose it. Before training, distinguish a cell's ordinary placement from a particular legal vertex at that cell, including cases where several vertices share it. Check exact action round trips through replay and augmentation.

## Calibration

A separate exploratory test fitted corrections to 1,256 update 35 games and applied them to 184 different games on update 36. Both sets had already been summarized in the recheck. Predict the fresh gap between the best challenger and the preferred finalist. The root Q gap had RMSE 0.0883. Adding the average correction per visit count gave 0.0799. A standardized ridge regression using root statistics, board size and stage gave 0.0742. Its decisions gained 0.0063 over the current target favourite. Against taking the finalist every time the gain was 0.0014 [−0.0037, +0.0065]. Keep the finalist as a simple benchmark. This comparison only covers two candidates per root.

## Reproduction

Use the paths, environment and baseline outputs from [RECHECK.md](RECHECK.md). The output directory should already contain input35, input36, base35 and base36. Build the recheck example with the current source.

```bash
sed -n '449,704p' "$out/input35" > "$out/sample35"
cp "$out/input36" "$out/sample36"
for n in 35 36; do
    model=$run/models/update-0000$n.onnx
    "$exe" "$model" "$cache" --discover < "$out/sample$n" > "$out/discover$n"
    "$py" evaluation/vertex_pairs.py "$out/sample$n" "$out/discover$n" > "$out/pairs$n"
    "$exe" "$model" "$cache" --continuations --budget 64 < "$out/pairs$n" > "$out/play$n"
done
for key in sample discover pairs play; do
    cat "$out/${key}35" "$out/${key}36" > "$out/$key"
done
"$py" evaluation/discovery_report.py "$out/sample" "$out/base" "$out/discover"
"$py" evaluation/continuation_report.py "$out/pairs" "$out/discover" "$out/play"
"$py" evaluation/calibrate_search.py "$out/input35" "$out/base35" "$out/input36" "$out/base36"
```
