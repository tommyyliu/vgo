# Engine Split & Reconstruction Notes

*Companion operational notes separated from [NORTH_STAR.md](NORTH_STAR.md).*

## Snapshot & doc drift
- Derived from `bot-v2.0` (`ea2c734`, `web-bot/releases/bot-v2.0.json` on `main`), `bot-v1.1` (`ecb40a4`), and `27f572b` / `8bf5d00`.
- `OVERVIEW.md` (`docs/OVERVIEW.md` on `main`) lags behind `bulk-loop.sh` (`training/loop/bulk-loop.sh` on `main`) and `web-bot/releases/bot-v2.0.json` (on `main`): it still describes `compact-radius`, from-scratch training, 2 norms/block, and the 8.2M-param attention net.
- `bulk-loop.sh` itself still defaults `VGO_RASTER_KIND` to `compact-radius` and leaves `VGO_GUMBEL_CANDIDATES` unset / `VGO_RANK_REPLIES=0`; make the reconstructed loop default directly to the live config.

## External engine repo (`vo-engine`)
- Moves out: `crates/vgo-core` (`crates/vgo-core/src/lib.rs` on `main`) (already `#![forbid(unsafe_code)]`, sole dependency `num-bigint = "0.4"`), `js-app/` (behavioral oracle), `vgo-verify` & `vgo-connectivity` (from `vgo-bench`), `spec/RULES.md`, `spec/FORMAL.md`, `spec/OFFICIAL.md`, `spec/lean/`, and `A*`/`N*` lemmas.
- Remove from `vo-engine`: `StoneRun`/`StoneFit` (move to RL repo as a caching helper) and `legacy_connectivity`.
- Add: exported `ENGINE_DIGEST` for replay manifests and shard-cache keys.
- Current `vgo-core` API consumed by RL crates: `Position`, `Stone`, `Color`, `Phase`, `Ruleset`, `Analysis`, `Outcome`, `GameEvent`, `MoveError`, `MoveResult`, `place`, `pass`, `Point`, `planar_length`, `distance_to_segment`, `COORDINATE_EPSILON`, `is_legal_placement`, `legal_set_vertices`, `LegalSetIndex`, `distance_to_legal_set`, `none_closer_than_except_vertices`, `nearest_legal_placement_with`, `nearest_legal_placement_indexed_within`, `links`, `LinkKind`, `link_detail`. Pin by exact commit/tag.

## RL repo boundary & cleanups
- Crates kept: `vgo-raster` (+ `vgo-render-shard`, `vgo-pack-shard`), `vgo-search`, `vgo-pinned`, `vgo-inference`, `vgo-selfplay` (`vgo-generate-continuous`, `vgo-arena`, optional `vgo-serve-move`).
- Small couplings to clean up:
  - `vgo-raster` depends on `vgo-search` solely for `HeapAllocation` / `Policy` / `FineGrid` in `policy.rs` (`crates/vgo-raster/src/policy.rs` on `main`).
  - `test_dataset.py` (`training/tests/test_dataset.py` on `main`) regex-parses `crates/vgo-raster/src/lib.rs` for `LEGAL_CLEARANCE_SLOT`; unify layout definitions across Rust and Python.
  - `vgo-pack-shard` ↔ `training/vgo_training/packed_states.py`, ONNX export manifests ↔ `vgo-inference`, SGF dialect ↔ `js-app/src/io/vgo-sgf.js`.
  - `correctness/check-spec.py` (on `main`) checks `[AENO]\d+` citations against `spec/LEMMAS.md`; split out RL lemmas (`E1–E3`, `E6`, `E15–E20`, `O1`) and update the checker.
- Keep separate/optional: `vgo-wasm` + `web-bot/` (downstream release consumer), `client/`, `dashboard/`.
- Easy prunes: NumPy raster fallback, `compact-connected` / `legacy_connectivity`, old experiment drivers, stale docs.

## Runtime & toolchain footguns
- `rust-toolchain.toml` (on `main`): Rust `1.97.1`, edition `2024`.
- `.cargo/config.toml` (on `main`): `ORT_CUDA_VERSION=13`, `-C target-cpu=native` (non-portable binaries).
- `scripts/env/ort.sh` (on `main`): without `ORT_DYLIB_PATH` + `LD_LIBRARY_PATH` pointing into `training/.venv/...` (`onnxruntime-gpu`), `ort` (`load-dynamic`) hangs silently at 0% CPU. Keep `scripts/setup.sh`'s dlopen check.
- Python: `uv sync --frozen --extra tensorrt` (`tensorrt-cu13-libs==10.16.1.11`, PyTorch `cu130`) plus `gcc` (`mimalloc` + `torch.compile`).
- Correctness fixture: keep `correctness/fixture/` (`model.onnx` + `make-model.py`) for CPU-only `game-digest.sh` and `generator-swap.sh`.
- Back up untracked `artifacts/` (active checkpoints, `games/` window, `anchor*.jsonl`) separately if resuming runs.
