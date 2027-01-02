# Layer 1 — Interface

Bridge exact continuous positions to model tensors and legal moves.

- **Input (`compact-safe`, player-relative `[9, 128, 128]`):**
  - `0,1` binary: current/opponent stone discs · `2` continuous `fp16`: `voronoi_ridge = clip(1 − (d2−d1)/r, 0, 1)` (two nearest stones, either color) · `3` binary: settled mask · `4,5,6` scalar `fp16`: `komi` (`+komi` Black, `−komi` White), `previous_pass`, diameter `2r` · `7,8` binary: current/opponent safe links (1-px line merging `Permanent | Secure`; `Cuttable` omitted).
  - Packed triple: `binary=[0,1,3,7,8]` (LSB-first bits), `continuous=[2]` (`fp16`), `scalar=[4,5,6]`.
- **Policy grid:** `128×128` + 1 `pass` logit; cell legal iff any raster pixel inside has `legal_clearance ≥ 0` (+ boundary aliases).
- **Sampling:** `16×16` max-pool blocks (`8×8` coarse grid) over masked legal logits → `beta = q_coarse · q_fine`; sparse target mass `visits · multiplicity / (K · beta)`. `pass` is deterministic outside the sampler.
- **Ranked snapping:** probe cell center + 8 adjacent grid centers, keep distinct snaps landing inside the target cell (cell-contained, not filtered global nearest), score with learned linear within-cell utility ranker; replace original only if gain `> 0.005`.
- **Storage:** exact `f64` stone positions + metadata, rasterized at load time.
