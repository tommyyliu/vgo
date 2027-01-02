# Layer 1 — Loop

Turn compute into fresh, stable learning signal.

- **Generation:** continuous overlapping self-play with atomic per-game directories (`.tmp/ → rename`) and in-place model swaps (no drain tail).
- **Curriculum & endings:** board mix `50%` `1/38`, `25%` `1/18`, `25%` uniform `1/r ∈ [18, 38]` (9–19 diameters); komi recentered per board (`±1` pt/refit cap, held until clearly predictive, fixed spread `5.46` pts); **decided games** drop to cheap no-noise search and restore full search on recovery (per-board/stage thresholds rebuilt each generator; `25%` of tail plies train); seeded `random-stop` (`p=0.25` per further pass) once **one side** reaches `4` running passes.
- **Training:** pass-capped warm start (`1 ep`, `12.5%` turnover → ≤8 passes/sample; `450k` default window, `200k` latest), value labels thinned to `16/game` at total weight `1/16`.
- **Cache:** disk cache of Rust-packed shards keyed by manifest digest, loader settings, and renderer/prep-code digest.
