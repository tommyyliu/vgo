# Layer 1 — Planner

Turn test-time compute into stronger moves and policy targets.

- **Root:** Gumbel search (`m=32`) with sequential halving over sampled candidates plus deterministic `pass`; mix `10%` uniform mass into root proposal.
- **Interior:** progressive widening (`6.0` gen / `4.0` rating) via `16×16` max-pool coarse-to-fine sampling (`pass` deterministic outside sampler).
- **Alignment (`E19`):** run the same ranked snapping decoder (center + 8 neighbor centers, same-cell distinct snaps, learned linear ranker, `> 0.005`) at root and interior replies, lazily on first visit.
- **Terminal win (`E20`):** when `World` confirms a winning second pass at a Gumbel root, back up `1` terminal visit and play `pass`, keeping the other distinct legal alternatives in the training target (not one-hot).
- **Policy target:** Gumbel completed-Q improved policy (`sigma(q)` scaled by max visit count). *Known issue:* shared max-visit scaling amplifies noisy early-dropped (`18`/`55`-visit) estimates.
