# Repo Organization (From Scratch)

Two sibling repos stay outside this one:
- **`vo-engine`** — pure rules, exact geometry, `js-app` oracle, `A*/N*` lemmas, `ENGINE_DIGEST` (pinned by commit/tag).
- **`vo-web`** — optional downstream consumer (`vo-wasm`, browser bundle, viewer) pinning released models and engine/planner commits.

## Directory layout (`vo-rl/`)

```text
vo-rl/
  Cargo.toml               # workspace; pins vo-engine by git rev
  rust-toolchain.toml      # pinned Rust version
  .cargo/config.toml       # target-cpu=native, ORT_CUDA_VERSION
  pyproject.toml / uv.lock # single Python venv (torch, onnx, onnxruntime-gpu, tensorrt)

  contracts/               # single source of truth shared by Rust & Python
    raster.json            # channel order, packing class, LSB-first, komi sign, grid size
    records.schema.json    # GameRecord, ledger.jsonl, events.jsonl, model.manifest.json

  crates/
    vo-interface/          # rasterizer, shard packer, policy mask, coarse-to-fine, ranked snap
    vo-planner/            # Evaluator trait, Gumbel root, widening, lazy aligned snap, E20
    vo-cache/              # optional StoneRun & E15-E18 prefix caches (parity-tested vs cold)
    vo-pinned/             # isolated unsafe CUDA page-locked host memory
    vo-infer/              # ORT/TRT batching broker + deck queue (forbids unsafe)
    vo-run/                # bins: generate, arena, probe, serve (optional)

  py/
    intuition/             # DDRNet, twin BN heads, packed LUT wrapper, ONNX export
    loop/                  # coordinator, train_once, dataset/window, komi, tail, shard_cache
    measurement/           # content-addressed agents, BT (+ color offset, paired SE), Fisher/SPRT
    observability/         # thin read-only viewer over events.jsonl & ledger.jsonl

  docs/
    NORTH_STAR.md          # Layer 0-4 index + empirical deltas
    layer1/                # world, interface, planner, intuition, loop, measurement, observability
    LEMMAS.md              # RL lemmas only (E*, O1)

  scripts/
    setup.sh               # installs toolchains, builds release bins, verifies ORT dlopen
    env/ort.sh             # sets ORT_DYLIB_PATH + LD_LIBRARY_PATH (prevents silent hang)

  checks/
    check.sh               # CPU-only merge gate (contracts, tests, digests, swap test)
    check_spec.py          # verifies RL lemmas + links against pinned vo-engine IDs
    fixture/               # tiny CPU-only ONNX fixture for digests

  artifacts/               # gitignored; per-run self-contained dirs
    runs/<run_id>/         # games/, models/, ledger.jsonl, events.jsonl, cache/
```

## Dependency rules

- **Strict Rust DAG:** `vo-engine` ← `vo-interface` ← `vo-planner` ← `vo-run`; `vo-cache` sits beside `vo-interface`/`vo-planner` (never required for correctness); `vo-pinned` ← `vo-infer` ← `vo-run`. No `interface → planner` cycle.
- **One Python environment:** `onnxruntime-gpu` lives inside the same `uv` venv that Rust dlopens via `scripts/env/ort.sh`.
- **One directory per run:** `artifacts/runs/<run_id>/` holds everything needed to inspect, compare, or resume a run—no hardcoded paths in `observability/` or `measurement/`.
- **Contracts drive both languages:** `contracts/raster.json` replaces duplicated channel tables and regex tests; every exported model ships a `model.manifest.json` read directly by `vo-infer` and `arena`.
- **Tests mirror layers:** Rust unit tests live inline; `checks/check.sh` runs contract parity (Rust packer ↔ Python loader), cold-vs-cached parity (`vo-cache`), CPU game digests, and model-swap smoke tests.
- **Research experiments stay isolated:** new Layer 2/3 alternatives (e.g., graph models, looped planners, co-learning) plug in as sibling modules inside `py/intuition/`, `crates/vo-planner/`, or `py/loop/` rather than flags tangled into defaults.
