# Layer 1 — World

Exact rules and geometry engine (external repo, pinned by commit).

- **Space:** `[0, 1]²`, fixed radius `r ∈ (0, 1/2)`, legal centers `L(S) = [r, 1−r]²` at distance `≥ 2r` from all stones.
- **Territory & score:** Voronoi cell areas, `black − white − komi` (fixed `komi`). Adjacent = positive-length shared edge.
- **Settled:** no point in `L(S)` is strictly closer to the region than its owner (capture uses exact interval-then-rational checks, `A5`).
- **Move:** insert stone → remove all settled opponent groups → recompute → remove all settled mover groups (global self-capture legal; `A10` reach up to `~7.66r`). No-op counts as pass; two consecutive passes end the game; repetition unrestricted (`Official` variant exists).
- **Geometry API:** `legal_set_vertices` (`A6`), indexed nearest-legal snapping, distance/clearance queries, exact same-color links (`A18–A20`: `Permanent` / `Secure` / `Cuttable`, settled interval, cut witness; ignores captures).
