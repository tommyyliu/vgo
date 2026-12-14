# Exact vertices and cut witnesses as root candidates

13 December 2026. Follow-up to the [discovery study](DISCOVERY.md), the [ranked snapping pilot](PRECISION.md) and the [routing shortlist](ROUTING.md). All modes are opt-in, the golden digests are unchanged, and production defaults are untouched.

## Why exact points matter: the links

The discovery study found 231 positions where search switched to an exact legal vertex. The tool `examples/cut_audit.rs` plays each vertex, its grid projection and the original finalist, then compares the links before and after. A link is broken when two surviving enemy stones no longer share a Voronoi edge. Game utility comes from the study's scored continuations, on [−1, 1], with approximate 95% intervals across positions.

| Vertex compared with its grid projection | Positions | Vertex − projection | Vertex − finalist |
|---|---:|---:|---:|
| Breaks more enemy links | 97 | +0.50 ± 0.22 | +0.31 ± 0.22 |
| Same link and capture effects | 119 | +0.00 ± 0.17 | +0.02 ± 0.17 |
| Other link or capture difference | 15 | +0.93 ± 0.65 | +0.93 ± 0.65 |

In these selected positions, every measured gain from exactness came with a change in links. Where the vertex and its projection change the same links, exactness gained nothing. This matches the engine's own theory. The cutting placements for a link reach their extremes at legal-set vertices [A19], so a link that is only just cuttable can be cut at, or very near, a single vertex. The earlier finding that moving a vertex 0.0001 radii into open space cost 0.02 utility fits this picture.

## Candidate sources

`gumbel-vertices=K` gives K of the M considered Gumbel slots to exact points, displacing the lowest-ranked cells. The pass keeps its place. Each point is ranked by the best legal logit in the 3 × 3 cells around it (`gumbel-vertex-rank=near`). Training masks illegal cells, so a vertex's own cell, often illegal, has an untrained logit (`own`). That logit becomes the child's prior. Three sources are available.

* `all`: every legal-set vertex.
* `cuts`: the witness of each cuttable link of either colour (`vgo_core::cut_witnesses`). An enemy witness cuts, and an own witness is the point to occupy before the opponent cuts.
* `sharp`: cut witnesses that no legal cell representative in the surrounding 3 × 3 cells can make. `vgo_core::takes_edge` decides this in closed form [A18]: the squared-distance difference is linear along the shared edge, so its two ends decide. A property test checks it against actually placing the stone on random boards.

Sizes and reach on the 231 discovery positions (`examples/source_coverage.rs`, 128 grid):

| Source | Median points | Targets included | Of the 97 that cut more |
|---|---:|---:|---:|
| all | 92 | 231 | 97 |
| cuts | 32 | 148 | 96 |
| sharp | 2 | 101 | 91 |

For comparison, the routing shortlist reached 145 of 231 after inspecting 256 cells.

## Arena pilots against ranked

Update 36 compact-safe plays both seats with the [precision pilot's](PRECISION.md) settings: leaf batch 4, widening 6, coarse pool 16, 24 colour-swapped pairs per width and seeds 9100000 + 1000U. The opponent is `gumbel=32,gumbel-refine=ranked` and the candidate adds the listed options. Results are candidate W–L for small (U = 18), medium (28) and large (38) boards.

| Candidate | Simulations | Small | Medium | Large | Total |
|---|---:|---:|---:|---:|---:|
| 8 all, near | 200 | 18–30 | 27–21 | 27–21 | 72–72 |
| 16 all, near | 200 | 20–28 | 19–29 | 27–21 | 66–78 |
| 8 all, own | 200 | 19–29 | 22–26 | 21–27 | 62–82 |
| 8 cuts, near | 200 | 19–29 | 27–21 | 26–22 | 72–72 |
| 8 sharp, near | 200 | 25–23 | 23–25 | 25–23 | 73–71 |
| 8 all, near | 800 | 25–23 | 23–25 | 30–18 | 78–66 |
| 8 cuts, near | 800 | 21–27 | 26–22 | 33–15 | 80–64 |

A control with 24 ranked cells against 32 scored 22–26 on the small board, so displacing cells explains only part of the small-board losses.

**Replication.** The large board at 800 simulations was the best cell of this grid, so its first result carries selection luck. A pre-decided replication used 48 pairs, fresh seeds 9500000 + 1000U and the same opponent.

| Candidate | Large, 800 simulations | Arena 95% interval |
|---|---:|---:|
| 8 cuts, near | 55–41 | 0.47–0.67 |
| 8 sharp, near | 58–38 | 0.50–0.70 |

Pooled, cut slots won 88–56 (61%) on the large board at 800 simulations. Sharp cuts, a median of two points per position, won the replication by more than all cuts did, and their interval excludes an even score. Time per move was unchanged: 806 against 811 ms for cuts and 796 against 802 ms for sharp.

**On top of the routing shortlist.** With `gumbel-refine=gain256` on both sides, 48 pairs, seeds 9700000 + 1000U and 800 simulations on the large board, 8 cut slots won 61–35, with an arena interval of 0.54–0.72. The gain adds to the shortlist rather than replacing it. Time per move was 782 against 788 ms.

**Sharp cuts on the other boards at 800 simulations.** With seeds 9500000 + 1000U and 24 pairs, they scored 24–24 on the small board and 28–20 on the medium. Sharp cuts are the only source that was even or better on every board at 800 simulations.

**Sharp cuts on top of the routing shortlist.** With the same `gain256` setup and seeds as the cuts run, sharp cuts scored 48–48 (0.40–0.60). All cuts won 61–35 there. One possible reason is that snapping across 256 cells already reaches many sharp points, leaving the non-sharp witnesses as the addition. The two intervals barely overlap, so the difference may also be noise.

**Which source.** Against `ranked`, cuts and sharp cuts did about equally well on the large board at 800 simulations, at 55–41 and 58–38. Against `gain256`, only cuts helped. Sharp cuts are cheaper and were even on the small board, but each board result rests on 48 games. The choice between them is open.

## What the moves did

`examples/sgf_audit.rs` replays arena SGFs under the rules. For every move it records exact contacts, enemy links broken, own cuttable links mended and captures. Every replay was legal.

* Without these modes, exact vertices are rare in play. In the precision pilot they were 1.4–2.8% of `ranked` moves and about 1% of plain moves. Almost every other move is a cell centre.
* With 8 `all` slots, 15% of the candidate's moves were vertices, and only 27–37% of those broke a link. Most vertices are tactically inert.
* Cut-witness moves broke links 45–53% of the time on medium and large boards.
* Breaking some Voronoi link is common, at about 30–37% of moves on large boards. The rate barely differs between winners and losers. The precise cuts are what matter, not cutting in general.
* The winning side captures more on every board. The capture rate of its ordinary cell moves rises too, so this reflects better positions rather than a mechanism. It applies equally to `ranked`'s 90–54 win over plain play, where `ranked` cut slightly less than its opponent.

## Reading

1. Exactness pays only through rule events. The value of an exact point comes from a link it cuts, or a cut it prevents, that no grid placement nearby can match. The engine already enumerates those points exactly.
2. Offering them at the root is not enough at a 200-simulation budget. Ranked by a neighbouring cell's logit, the points compete for 32 slots under priors the network was never trained to give them. On small boards, where cuts are rare, the displaced cells cost more than the points add.
3. The large board with 800 simulations is where they pay, in four separate matches against two baselines, three of them with intervals that exclude an even score. The board has the most tactical content and the search has the budget to check a cut. That board is also half of self-play generation.
4. The policy is the bottleneck. The search can evaluate a cut when it sees one, but the network cannot propose or rank one. The next step is a policy that scores exact candidates directly, trained on search targets over exact children. See [the long-term plan](../docs/ADAPTIVE_PRECISION.md).

## Reproduction

From the main checkout, with the `vertex-slots` worktree built (`cargo build --release -p vgo-selfplay --bin vgo-arena --examples`):

```bash
A=artifacts/vertex-slots-2026-12-13
R=gumbel=32,gumbel-refine=ranked
$A/match.sh c8near800 24 $R,gumbel-vertices=8,gumbel-vertex-source=cuts $R '18 28 38' 800
SEEDBASE=9500000 $A/match.sh c8near800b 48 $R,gumbel-vertices=8,gumbel-vertex-source=cuts $R 38 800
D=artifacts/candidate-discovery-2026-12-13
cat $D/pairs35.jsonl $D/pairs36.jsonl | target/release/examples/cut_audit > $A/cuts.jsonl
cat $D/pairs35.jsonl $D/pairs36.jsonl | target/release/examples/source_coverage > $A/coverage.jsonl
target/release/examples/sgf_audit $A/c8near800/games38/*.sgf > $A/c8near80038.moves.jsonl
python3 $A/moves_report.py $A/c8near80038.moves.jsonl
```

`match.sh`, `contacts.py`, `moves_report.py` and every match record, SGF and audit are in `artifacts/vertex-slots-2026-12-13/`.
