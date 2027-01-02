# Layer 1 — Observability

Read-only visibility into run health and strength, decoupled from task tracking.

- **Single source:** one append-only `events.jsonl` per run (`run_id, update, wall_s, gpu_s, kind, payload`), consumed by a thin viewer (static HTML or minimal server)—no hardcoded run paths or log scraping.
- **Four views (each tied to a real failure mode):**
  1. **Frontier:** overlaid per-board Elo curves vs. `GPU-hours` / `games` / `update`, plus paired A/B CI matrix *(catches single-board collapse and compute-ratio regressions)*.
  2. **Learning:** train vs. held-out **value MSE gap**, policy KL & entropy, `KL(π_search || π_net)`, median sample age, passes/sample, early-elimination favorite share *(catches value memorization, staleness, and noisy targets)*.
  3. **Games:** B/W win rate & komi trajectory by board, tail-search share, ply-cap %, random-stop %, 4-ply cycle %, missed winning-pass %, with clickable SGF outliers *(catches skew, stalling, and surrogate drift)*.
  4. **Throughput:** games/hr, pos/s, gen vs. train duty, shard-cache hit time, GPU util vs. broker `completion_wait_seconds`, peak RAM *(separates hand-off stalls from GPU saturation)*.
