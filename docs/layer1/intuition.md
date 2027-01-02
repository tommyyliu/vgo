# Layer 1 — Intuition

Compress experience into move priors and position evaluations.

- **Trunk:** DDRNet-style dual-res CNN, `stem_stride=4` (detail `32×32`, context `16×16` & `8×8`, bilateral fusion, compact `DAPPM`), `GroupNorm(8)`, `1` norm/residual block, `~4.46M` params (`w=64, b=16, detail=[1,1,1], context=[2,2], conv tail`), no attention.
- **Heads:**
  - Policy: `fused` (`32×32`) → bilinear `interpolate` to `128×128` (**not `PixelShuffle`**) + pass logit; masked by max-pooled cell legality (+ boundary aliases).
  - Value: pooled `semantic` (`8×8` `DAPPM`) → 2-logit W/L, collapsed to `p_W − p_L ∈ [−1, 1]`.
  - Ownership (train-only): `fused` → `128×128`, BCE weight `1.5`.
- **Stability:** BatchNorm twins sit *in front of* the heads on raw trunk features and carry `0.8` of loss (prevents trunk weight inflation / fp16 overflow); export only plain unnormalized heads.
- **Serving & training:** Adam. Packed ONNX takes `(bits, dense, scalars)` (LSB-first 256-entry LUT, `fp16` ridge, constant scalars) and expands in-graph; browser uses dense `float32`. Export flat `policy_logits [B, 16385]` + scalar `values [B]`.
