# Layer 1 — Measurement

Compare playing strength honestly, without promotion gates.

- **Agent identity:** content-addressed `(model_sha256, search_spec, decoder_id)`—never filenames or `update-N`. Load `raster_kind`/`resolution` directly from each model's manifest.
- **Single ledger:** append-only game-level records (`run_id, match_id, seed, black_agent, white_agent, radius, komi, budget_spec, winner, margin, plies, end_reason, repetitions, missed_win_pass, mean_sims, mean_ms, sgf_path`).
- **Rating model:** Bradley-Terry fit per `(board, budget_type, budget)` with a **color-offset term** (B/W bias) and **paired-seed SEs / bootstrap** (resampling swapped seed pairs together).
- **Scheduling:**
  - *Rating graph:* pick opponents maximizing Fisher info (`p ≈ 0.5`), bridging runs and avoiding `48–0` sweeps.
  - *Head-to-head A/Bs:* SPRT early stopping on color-swapped pairs (fixed-sim *and* fixed-wall-time when throughput differs).
- **Discipline:** judge by play across relevant boards, never loss curves or single-move probes; scope every verdict to its regime.
