from __future__ import annotations

import argparse
import copy
import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable, Iterable, Iterator

import numpy as np
import torch
from torch import nn

from .dataset import (
    _RUST_RENDERER,
    PreparedRasterDataset,
    RasterDataset,
    file_sha256,
    load_dataset,
)
from .model import build_model
from .packed_states import (
    add_history,
    is_packable,
    pack as pack_states,
    quantize as quantize_states,
)
from .packed_policy import (
    is_packable as is_policy_packable,
    pack as pack_policy,
    is_ownership_packable,
    pack_ownership,
)
from .model import load_model
from .short_term_value import HORIZONS as SHORT_TERM_HORIZONS
from .supervision import (
    DIHEDRAL_TRANSFORMS,
    apply_dihedral,
    atomic_write_text,
    build_scheduler,
    policy_cross_entropy,
    prepare_policy_supervision,
)


POLICY_TARGET = "progressive_empirical_importance_v1"
POLICY_DENOMINATOR = "full_legal_raster_v1"
GUMBEL_POLICY_TARGET = "gumbel_completed_q_v1"
GUMBEL_POLICY_DENOMINATOR = "sampled_root_v1"
PREPARATION_VERSION = "importance-full-legal-v1"
PROTOCOL_SCHEMA = "vgo.learner.protocol.v1"
# Share of the loss carried by the batch-normalized heads, following KataGo.
# They dominate optimization so the trunk gains nothing from inflating weights;
# the remainder trains the unnormalized heads that inference actually uses.
NORMED_HEAD_WEIGHT = 0.8

# Ownership loss weight, relative to policy at 1.0. KataGo uses 1.5 against a
# value weight of 1.2 -- comparable magnitude, because ownership is dense
# supervision worth about as much as the outcome itself, unlike its score
# belief head at 0.0015. Ours is scaled the same way against our value weight.
OWNERSHIP_WEIGHT = 1.5


@dataclass(frozen=True)
class LearnerConfig:
    """All tunable state for one learner update.

    A service accepts these fields on every update. Parameters which do not
    affect model identity (epochs, learning rate, reporting, and sampling) may
    change freely. A device, compilation, or shape change causes
    a deliberate model reinitialization unless an explicit checkpoint supplies
    the new model.
    """

    epochs: int = 120
    batch_size: int = 16
    learning_rate: float = 3e-3
    value_weight: float = 1.0
    model_width: int = 32
    blocks: int = 3
    # Which planes the network reads. A property of the *model*, not of the
    # data: a position shard stores the game, and the raster is rendered at load
    # time, so two runs over the same shards can train different encodings.
    #
    # It has to be configured rather than inferred. The shard header records
    # what generation happened to be set to, and two layouts of equal width can
    # mean different things. None keeps the old header-derived behaviour.
    raster_kind: str | None = None
    # Square input size to render at. None renders at the size in each shard's
    # header, which is what generation happened to run at; set it to train at a
    # different resolution from the games' own.
    resolution: int | None = None
    # GroupNorm groups per residual block; None leaves the block unnormalized.
    norm_groups: int | None = None
    norms_per_block: int = 2
    stem_stride: int = 4
    # Experimental departures from the default shape; see `SHAPE_KEYS` in model.py.
    shape: dict[str, object] | None = None
    # Weight on the auxiliary ownership loss, relative to policy at 1.0. Zero
    # disables the head's supervision *and* stops the window holding its
    # targets, which is 0.016 MB per sample. The head still exists and still
    # exports as nothing, so this is reversible without touching model identity.
    ownership_weight: float = OWNERSHIP_WEIGHT
    # Weight on each short-term value horizon's loss, relative to policy at 1.0
    # (see short_term_value.py). Nonzero adds the training-only heads to a
    # model that lacks them; zero trains as before.
    short_term_value_weight: float = 0.0
    # How a board smaller than 1/38 reaches the net: "radius" stretches it over
    # the canvas and says the stone size in plane 6; "masked" keeps stones at
    # the 1/38 size, centres the board, and has every layer read board cells
    # only. See padded.py.
    board_representation: str = "radius"
    # Share of tail plies to train on. Every ply stays on disk, so this can change
    # without regenerating anything.
    tail_keep: float = 1.0
    # Trailing residual blocks in each ddrnet context stage to replace with
    # transformer blocks. Identity config at 0, which is byte-identical to a
    # net built without it. Attention is the one part of this model that is
    # not resolution-agnostic -- rotary tables are built per board size -- so a
    # checkpoint carrying it is fixed to the raster it was constructed for.
    context_attention_blocks: int = 0
    attention_heads: int = 8
    threads: int = 4
    device: str = "cuda"
    precision: str = "float32"
    seed: int = 7
    compile: bool = True
    restore_optimizer: bool = True
    schedule: str = "wsd"
    # Fractional values are meaningful and sometimes necessary: warmup is
    # converted to steps as warmup_epochs * steps_per_epoch, so with a short
    # epoch count an integer floor of 1 makes warmup consume the whole update
    # and the decay phase never runs.
    warmup_epochs: float = 5
    decay_fraction: float = 0.2
    final_learning_rate_fraction: float = 0.01
    report_every: int = 20
    validation_fraction: float = 0.1
    augment: bool = True
    # Train the value head on every `value_stride`-th position of each game, from
    # a per-game offset; the others train policy and ownership only. Every ply of
    # a game shares one outcome, so a window of ~800 games is ~800 labels repeated
    # hundreds of times, and the value head memorized them (train MAE 0.03,
    # held-out 0.65). Dropped labels are dropped, not reweighted: the loss is
    # summed over kept rows and divided by the whole batch.
    value_stride: int = 1
    # Instead of a stride: this many value labels per game, spread evenly over
    # it, with the value loss scaled back to the unthinned total. 0 is off.
    value_labels_per_game: int = 0
    # Stones of this many previous positions as extra input planes. Training
    # only: the Rust raster does not render them, so such a net cannot play.
    history_plies: int = 0
    # Decoupled (AdamW) weight decay on weights of rank 2 and up; biases and
    # norm scales are exempt. Zero keeps plain Adam.
    weight_decay: float = 0.0

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch size must be positive")
        if self.resolution is not None and self.resolution <= 0:
            raise ValueError("resolution must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning rate must be finite and positive")
        if not math.isfinite(self.value_weight) or self.value_weight < 0.0:
            raise ValueError("value weight must be finite and nonnegative")
        if self.model_width <= 0 or self.blocks <= 0:
            raise ValueError("model width and blocks must be positive")
        if self.norms_per_block not in (1, 2):
            raise ValueError("norms_per_block must be 1 or 2")
        if self.stem_stride not in (1, 2, 4):
            raise ValueError("stem stride must be 1, 2, or 4")
        if self.threads <= 0:
            raise ValueError("thread count must be positive")
        if self.precision not in ("float32", "bfloat16"):
            raise ValueError(f"unknown training precision: {self.precision!r}")
        if self.schedule not in ("wsd", "cosine"):
            raise ValueError(f"unknown learning-rate schedule: {self.schedule!r}")
        if self.warmup_epochs < 0:
            raise ValueError("warmup epochs must be nonnegative")
        if not 0.0 <= self.decay_fraction <= 1.0:
            raise ValueError("decay fraction must be in [0, 1]")
        if not 0.0 < self.final_learning_rate_fraction <= 1.0:
            raise ValueError("final learning-rate fraction must be in (0, 1]")
        if self.report_every <= 0:
            raise ValueError("report interval must be positive")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation fraction must be in [0, 1)")
        if self.board_representation not in {"radius", "masked"}:
            raise ValueError("board representation must be radius or masked")
        if not math.isfinite(self.ownership_weight) or self.ownership_weight < 0.0:
            raise ValueError("ownership weight must be finite and nonnegative")
        if not math.isfinite(self.short_term_value_weight) or self.short_term_value_weight < 0.0:
            raise ValueError("short-term value weight must be finite and nonnegative")
        if not 0.0 < self.tail_keep <= 1.0:
            raise ValueError("tail keep must be in (0, 1]")
        if self.value_stride < 1:
            raise ValueError("value stride must be at least 1")
        if self.history_plies < 0:
            raise ValueError("history plies must be nonnegative")
        if self.value_labels_per_game < 0:
            raise ValueError("value labels per game must be nonnegative")
        if self.value_labels_per_game and self.value_stride != 1:
            raise ValueError("choose a value stride or labels per game, not both")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight decay must be finite and nonnegative")


@dataclass(frozen=True)
class LearnerUpdate:
    datasets: tuple[Path, ...]
    output: Path
    initial_checkpoint: Path | None
    config: LearnerConfig


def _return_freed_memory() -> None:
    """Hand heap the allocator is holding back to the operating system.

    Preparing a shard allocates dense temporaries -- the full policy target,
    the unpacked raster -- that are freed as soon as the packed form exists.
    glibc keeps that freed memory in its arenas rather than returning it, so a
    window of one-game shards grew to 66 KB per sample of resident memory for
    43.6 KB of tensors. Trimming after each shard keeps resident memory at what
    the window actually holds, which is what decides how large a window fits.
    A no-op anywhere `malloc_trim` does not exist.
    """
    trim = _MALLOC_TRIM
    if trim is not None:
        trim(0)


def _load_malloc_trim():
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


_MALLOC_TRIM = _load_malloc_trim()


@dataclass(frozen=True)
class _FileSignature:
    device: int
    inode: int
    size: int
    modified_ns: int
    manifest_digest: str | None


@dataclass(frozen=True)
class PreparedReplayShard:
    """One validated replay shard after raw search-only fields are consumed."""

    path: Path
    digest: str
    dataset: PreparedRasterDataset
    split_hashes: torch.Tensor
    corrected_samples: int
    signature: _FileSignature
    completed_q_samples: int = 0

    @property
    def samples(self) -> int:
        return self.dataset.samples


def _manifest_digest(path: Path) -> str | None:
    manifest_path = path.with_name("manifest.json")
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = manifest.get("dataset_sha256")
    return digest if isinstance(digest, str) else None


def _signature(path: Path) -> _FileSignature:
    metadata = path.stat()
    return _FileSignature(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        size=metadata.st_size,
        modified_ns=metadata.st_mtime_ns,
        manifest_digest=_manifest_digest(path),
    )


def _stable_game_hashes(dataset: RasterDataset, digest: str) -> torch.Tensor:
    """Hash games, not rows, so every ply remains on the same side of a split."""

    games = dataset.game_ids.detach().cpu().numpy().astype(np.uint64, copy=True)
    salt = np.uint64(int(digest[:16], 16))
    values = games ^ salt
    # SplitMix64 is cheap, deterministic, and well distributed even when game
    # ids are consecutive small integers.
    values ^= values >> np.uint64(30)
    values *= np.uint64(0xBF58476D1CE4E5B9)
    values ^= values >> np.uint64(27)
    values *= np.uint64(0x94D049BB133111EB)
    values ^= values >> np.uint64(31)
    # Signed int64 comparisons are portable across PyTorch CPU builds. Dropping
    # one bit leaves a uniform value in [0, 2**63).
    return torch.from_numpy((values >> np.uint64(1)).astype(np.int64, copy=False))


def _drop_ownership(dataset: PreparedRasterDataset) -> PreparedRasterDataset:
    """Release ownership targets a zero-weighted loss will never read.

    Dense over the policy grid, so they are 0.016 MB per sample, resident for
    every update the shard's window spans. The stager already zero-fills the
    ownership slot for shards that have none, so dropping them here takes the
    same path a pre-`final_stones` shard does.
    """
    if dataset.ownerships is None:
        return dataset
    return replace(dataset, ownerships=None, packed_ownership=None)


def _pack_ownership(dataset: PreparedRasterDataset) -> PreparedRasterDataset:
    """Hold ownership at one bit per cell when every target is +/-1.

    `ownerships` stays as an empty view, so a shard with targets is still told
    apart from one without by `ownerships is None`.
    """
    if (
        dataset.ownerships is None
        or dataset.packed_ownership is not None
        or not is_ownership_packable(dataset.ownerships)
    ):
        return dataset
    return replace(
        dataset,
        ownerships=dataset.ownerships[:0].clone(),
        packed_ownership=pack_ownership(dataset.ownerships),
    )


def _pack_states(dataset: RasterDataset) -> RasterDataset:
    """Replace a shard's dense states with the packed planes, when it can.

    `states` is left in place as a zero-sample view so anything reading its
    dtype or channel count still works; the rows themselves come from
    `packed_states`. A layout the packer does not recognise -- a different
    channel count, a komi plane that varies, a channel that stopped being
    binary -- is returned untouched and keeps its dense states.
    """
    if dataset.packed_states is not None or not is_packable(dataset.states):
        return dataset
    return replace(
        dataset,
        states=dataset.states[:0].clone(),
        packed_states=pack_states(dataset.states),
    )


def _pack_policy(dataset: RasterDataset) -> RasterDataset:
    """Replace a shard's dense policy targets and masks with the packed form.

    These dominate the window once states are packed and ownership is released:
    a dense float32 target that is 99.67% zeros, and a boolean mask at one byte
    per cell. `policies` and `policy_masks` are left as zero-sample views so
    anything reading their width still works -- `apply_dihedral` takes the
    policy resolution from `policies.shape[1]` -- and the stager expands only
    the rows a batch needs.
    """
    if dataset.packed_policy is not None or not is_policy_packable(
        dataset.policies, dataset.policy_masks
    ):
        return dataset
    return replace(
        dataset,
        policies=dataset.policies[:0].clone(),
        policy_masks=dataset.policy_masks[:0].clone(),
        packed_policy=pack_policy(dataset.policies, dataset.policy_masks),
    )


def _preparation_code_digest() -> str:
    """Digest of everything besides the shard and settings that shapes a prepared shard.

    Every module of the training package, not a hand-picked list: a list goes
    stale the first time packing moves to a new module, and a stale spill file
    would train on the old format without any error. The price is one full
    re-preparation after any training code change, which is today's cost of
    every update.
    """
    digest = hashlib.sha256(PREPARATION_VERSION.encode())
    package = Path(__file__).resolve().parent
    for source in sorted(package.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    renderer = _RUST_RENDERER
    digest.update(file_sha256(renderer).encode() if renderer.exists() else b"no-renderer")
    return digest.hexdigest()


class ReplayCache:
    """Cache of validated, prepared immutable replay shards.

    In memory for the life of the process, and optionally spilled to
    `spill_directory` so the next process -- the bulk loop starts one per
    update -- loads the 7/8 of its window the last update already prepared
    instead of rendering it again. Rendering is about 3 ms a sample, most of a
    450k update's wall time; loading a spilled shard is a file read.

    `map_spill` keeps every shard as a memory map of its spill file instead of
    in process memory, so a window larger than RAM still trains: the page cache
    holds what fits and the rest is read back as batches touch it, about 30 MB/s
    at training's rate. A 900k window is 24 GB resident; 3M is about 80 GB on a
    60 GB machine. Shards rendered by this process are mapped too, once written.
    """

    def __init__(
        self,
        *,
        loader: Callable[[str | Path], RasterDataset] = load_dataset,
        spill_directory: Path | None = None,
        map_spill: bool = False,
    ) -> None:
        if map_spill and spill_directory is None:
            raise ValueError("map_spill needs a spill_directory to map")
        self._loader = loader
        self._spill = spill_directory
        self._map_spill = map_spill
        self._code_digest: str | None = None
        self._spilled_keys: set[str] = set()
        self.spill_hits = 0
        self._entries: dict[Path, PreparedReplayShard] = {}
        self._raster_kind: str | None = None
        self._resolution: int | None = None
        self._tail_keep = 1.0
        self._history = 0
        self.hits = 0
        self.misses = 0

    def use_raster_kind(
        self,
        raster_kind: str | None,
        resolution: int | None = None,
        tail_keep: float = 1.0,
        history: int = 0,
    ) -> None:
        """Render with `raster_kind` from here on, dropping anything else.

        The kind belongs to the *update*, not to this object: one learner
        process serves every update of a run, and each arrives with its own
        config. Binding the loader once at construction reads the process
        defaults instead, which are whatever the service started with -- for the
        pipeline, nothing.

        A cached shard was rendered under whichever kind was in force when it was
        loaded, so a change invalidates the cache rather than being applied to
        new entries only. In practice the kind is run identity and never changes
        mid-run, which is exactly why a silent mismatch would go unnoticed.
        """
        wanted = (raster_kind, resolution, tail_keep, history)
        if wanted == (self._raster_kind, self._resolution, self._tail_keep, self._history):
            return
        self._raster_kind, self._resolution, self._tail_keep, self._history = wanted
        self._entries.clear()
        keywords: dict[str, object] = {"raster_kind": raster_kind}
        if tail_keep < 1.0:
            keywords["tail_keep"] = tail_keep
        if resolution is not None:
            keywords["resolution"] = resolution
        self._loader = partial(load_dataset, **keywords)

    def get(self, path: str | Path, preparation_batch_size: int) -> PreparedReplayShard:
        resolved = Path(path).resolve(strict=True)
        signature = _signature(resolved)
        cached = self._entries.get(resolved)
        if cached is not None and cached.signature == signature:
            self.hits += 1
            return cached

        self.misses += 1
        spill_path = self._spill_path(resolved, signature, preparation_batch_size)
        if spill_path is not None and spill_path.exists():
            entry = torch.load(spill_path, weights_only=False, mmap=self._map_spill)
            # The key covers content, not where the file sits: refresh the
            # in-process identity so the memory cache compares like with like.
            entry = replace(entry, path=resolved, signature=signature)
            self.spill_hits += 1
            self._entries[resolved] = entry
            return entry
        raw = self._loader(resolved)
        digest = signature.manifest_digest or file_sha256(resolved)
        corrected_samples = int(
            torch.count_nonzero(raw.proposal_counts[:, :-1], dim=1).gt(0).sum().item()
        )
        split_hashes = _stable_game_hashes(raw, digest)
        prepared = prepare_policy_supervision(
            raw,
            preparation_batch_size,
            validate_targets=False,
        )
        # A cached shard stays resident for every update its window spans, so
        # its states are the term that scales. Three of the five compact
        # channels are binary and komi is one value per sample, which packs to
        # 4.2x less; the stager expands only the rows a batch needs, at 0.04%
        # of a training step. Layouts without that structure keep dense states.
        prepared = _pack_states(prepared)
        # The ridge plane is most of what is left: uint8 halves it. See
        # `quantize` in vgo_training/packed_states.py.
        if prepared.packed_states is not None:
            packed = quantize_states(prepared.packed_states)
            if self._history:
                if packed.samples != raw.game_ids.numel():
                    raise ValueError("history needs one prepared row per raw row")
                packed = add_history(packed, raw.game_ids, raw.plies, self._history)
            prepared = replace(prepared, packed_states=packed)
        elif self._history:
            raise ValueError("history planes need packed states")
        # The targets are the rest of the window once states are packed: dense
        # float32 that is 99.67% zeros, plus a mask at one byte per bit.
        prepared = _pack_policy(prepared)
        # Ownership is +/-1 per cell, 16 KB a sample as int8 and 2 KB as bits.
        prepared = _pack_ownership(prepared)
        entry = PreparedReplayShard(
            path=resolved,
            digest=digest,
            dataset=prepared,
            split_hashes=split_hashes,
            corrected_samples=corrected_samples,
            signature=signature,
            completed_q_samples=(
                int(raw.completed_q.sum()) if raw.completed_q is not None else 0
            ),
        )
        self._entries[resolved] = entry
        if spill_path is not None:
            # Write then rename, so a killed update never leaves a truncated
            # file under a valid key.
            partial_path = spill_path.with_suffix(f".{os.getpid()}.partial")
            torch.save(entry, partial_path)
            os.replace(partial_path, spill_path)
            if self._map_spill:
                mapped = torch.load(spill_path, weights_only=False, mmap=True)
                entry = replace(mapped, path=resolved, signature=signature)
                self._entries[resolved] = entry
        return entry

    def _spill_path(
        self, path: Path, signature: _FileSignature, preparation_batch_size: int
    ) -> Path | None:
        """Where this shard's prepared form lives on disk, keyed by everything that shapes it."""
        if self._spill is None or signature.manifest_digest is None:
            # Without a manifest digest the content key would need a full hash
            # of the shard each time; such shards are not the loop's, so skip.
            return None
        if self._code_digest is None:
            self._code_digest = _preparation_code_digest()
        key = hashlib.sha256(
            json.dumps(
                {
                    "manifest_digest": signature.manifest_digest,
                    "size": signature.size,
                    "modified_ns": signature.modified_ns,
                    "loader": [self._raster_kind, self._resolution, self._tail_keep, self._history],
                    "preparation_batch_size": preparation_batch_size,
                    "code": self._code_digest,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._spilled_keys.add(key)
        self._spill.mkdir(parents=True, exist_ok=True)
        return self._spill / f"{key}.pt"

    def prune_spill(self) -> int:
        """Delete spilled shards this process did not ask for.

        The window only slides forward, so a shard that left it never returns;
        keeping its file would grow the directory by a window's worth a day.
        Call after the window is loaded. Returns the number of files removed.
        """
        if self._spill is None or not self._spill.exists():
            return 0
        removed = 0
        for stale in self._spill.glob("*.pt"):
            if stale.stem not in self._spilled_keys:
                stale.unlink(missing_ok=True)
                removed += 1
        for leftover in self._spill.glob("*.partial"):
            leftover.unlink(missing_ok=True)
        return removed

    def window(
        self, paths: Iterable[str | Path], preparation_batch_size: int
    ) -> ReplayWindow:
        resolved = tuple(Path(path).resolve(strict=True) for path in paths)
        if not resolved:
            raise ValueError("at least one replay dataset is required")
        # The RL window is the ownership boundary. Once a shard leaves it,
        # retaining several gigabytes of tensors cannot produce a future hit.
        # Evict before loading the entering shard so a sliding N-shard window
        # never has an avoidable N+1-shard peak in host memory.
        active = set(resolved)
        self._entries = {
            path: shard for path, shard in self._entries.items() if path in active
        }
        shards = []
        for path in resolved:
            shards.append(self.get(path, preparation_batch_size))
            _return_freed_memory()
        return ReplayWindow(tuple(shards))

    def status(self) -> dict[str, object]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "entries": [
                {
                    "path": str(shard.path),
                    "digest": shard.digest,
                    "samples": shard.samples,
                    "preparation": PREPARATION_VERSION,
                }
                for shard in self._entries.values()
            ],
        }


@dataclass(frozen=True)
class ShardSelection:
    shard: PreparedReplayShard
    rows: torch.Tensor


@dataclass(frozen=True)
class BatchPart:
    shard: PreparedReplayShard
    rows: torch.Tensor


@dataclass(frozen=True)
class BatchSpec:
    parts: tuple[BatchPart, ...]
    transform: int = 0

    @property
    def samples(self) -> int:
        return sum(int(part.rows.numel()) for part in self.parts)


@dataclass(frozen=True)
class ReplayView:
    selections: tuple[ShardSelection, ...]

    @property
    def samples(self) -> int:
        return sum(int(selection.rows.numel()) for selection in self.selections)

    @property
    def height(self) -> int:
        return self.selections[0].shard.dataset.height

    @property
    def width(self) -> int:
        return self.selections[0].shard.dataset.width

    @property
    def channels(self) -> int:
        return self.selections[0].shard.dataset.channels

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(str(selection.shard.path) for selection in self.selections)

    def batches(
        self,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None = None,
        augment: bool = False,
    ) -> list[BatchSpec]:
        """Batch specs over this view."""
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        shard_ids = torch.cat(
            [
                torch.full(
                    (selection.rows.numel(),),
                    index,
                    dtype=torch.int64,
                )
                for index, selection in enumerate(self.selections)
            ]
        )
        rows = torch.cat([selection.rows for selection in self.selections])
        if shuffle and rows.numel() > 1:
            order = torch.randperm(rows.numel(), generator=generator)
            shard_ids = shard_ids[order]
            rows = rows[order]

        # Group each batch by shard with one stable sort: parts in shard order,
        # rows within a part in batch order. Scanning every shard per batch did
        # the same in batches x shards tensor ops -- 1e8 at a 900k window (about
        # a tenth of an update) and 1e9 at 3M, called three times an update.
        batches: list[BatchSpec] = []
        for start in range(0, rows.numel(), batch_size):
            stop = min(start + batch_size, rows.numel())
            batch_shards = shard_ids[start:stop]
            order = torch.argsort(batch_shards, stable=True)
            present, counts = torch.unique_consecutive(batch_shards[order], return_counts=True)
            parts = tuple(
                BatchPart(self.selections[index].shard, part_rows)
                for index, part_rows in zip(
                    present.tolist(), torch.split(rows[start:stop][order], counts.tolist())
                )
            )
            transform = (
                int(
                    torch.randint(
                        len(DIHEDRAL_TRANSFORMS),
                        (1,),
                        generator=generator,
                    ).item()
                )
                if augment
                else 0
            )
            batches.append(BatchSpec(parts, transform))
        return batches


@dataclass(frozen=True)
class ReplaySplit:
    training: ReplayView
    validation: ReplayView
    validation_samples: int


class ReplayWindow:
    def __init__(self, shards: tuple[PreparedReplayShard, ...]) -> None:
        if not shards:
            raise ValueError("a replay window cannot be empty")
        first = shards[0].dataset
        expected = (
            first.channels,
            first.height,
            first.width,
            first.policies.shape[1],
        )
        for shard in shards[1:]:
            dataset = shard.dataset
            actual = (
                dataset.channels,
                dataset.height,
                dataset.width,
                dataset.policies.shape[1],
            )
            if actual != expected:
                raise ValueError("all replay shards must have the same tensor shape")
        self.shards = shards

    @property
    def samples(self) -> int:
        return sum(shard.samples for shard in self.shards)

    @property
    def channels(self) -> int:
        return self.shards[0].dataset.channels

    @property
    def height(self) -> int:
        return self.shards[0].dataset.height

    @property
    def width(self) -> int:
        return self.shards[0].dataset.width

    @property
    def policy_size(self) -> int:
        return self.shards[0].dataset.policies.shape[1]

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(str(shard.path) for shard in self.shards)

    def split(self, validation_fraction: float) -> ReplaySplit:
        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError("validation fraction must be in [0, 1)")
        cutoff = int(validation_fraction * (1 << 63))
        validation_masks = [
            shard.split_hashes < cutoff for shard in self.shards
        ]
        validation_samples = sum(int(mask.sum().item()) for mask in validation_masks)

        # Preserve whole games while avoiding an empty side when there is more
        # than one game in the window. A one-game fixture intentionally falls
        # back to evaluating the training view, matching the old no-split path.
        if validation_fraction > 0.0 and validation_samples == 0 and self.samples > 1:
            choices = [
                (int(shard.split_hashes.min().item()), index)
                for index, shard in enumerate(self.shards)
            ]
            _, selected = min(choices)
            score = self.shards[selected].split_hashes.min()
            candidate = self.shards[selected].split_hashes == score
            if int(candidate.sum().item()) < self.samples:
                validation_masks[selected] = candidate
                validation_samples = int(candidate.sum().item())
        if validation_samples == self.samples and self.samples > 1:
            choices = [
                (int(shard.split_hashes.max().item()), index)
                for index, shard in enumerate(self.shards)
            ]
            _, selected = max(choices)
            score = self.shards[selected].split_hashes.max()
            candidate = self.shards[selected].split_hashes == score
            if int(candidate.sum().item()) < self.samples:
                validation_masks[selected] = validation_masks[selected] & ~candidate
                validation_samples -= int(candidate.sum().item())

        training = ReplayView(
            tuple(
                ShardSelection(shard, (~mask).nonzero().flatten())
                for shard, mask in zip(self.shards, validation_masks, strict=True)
                if int((~mask).sum().item()) > 0
            )
        )
        if validation_samples:
            validation = ReplayView(
                tuple(
                    ShardSelection(shard, mask.nonzero().flatten())
                    for shard, mask in zip(self.shards, validation_masks, strict=True)
                    if int(mask.sum().item()) > 0
                )
            )
        else:
            validation = training
        if training.samples == 0:
            raise ValueError("replay split contains no training samples")
        return ReplaySplit(training, validation, validation_samples)


@dataclass
class _StagingSlot:
    host: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    device: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    copy_complete: torch.cuda.Event | None = None
    consumed: torch.cuda.Event | None = None


def ownership_loss(
    predicted: torch.Tensor, targets: torch.Tensor, present: torch.Tensor
) -> torch.Tensor:
    """Binary cross-entropy of the predicted ownership map.

    Each cell's output is read as a logit for "the mover owns this cell", which
    is exactly a two-class softmax with the redundant second logit dropped --
    softmax over two classes depends only on their difference, so one logit
    carries it. Verified identical to `cross_entropy` on the two-logit form.

    BCE rather than MSE because MSE has no finite optimum per cell. Targets are
    exactly +/-1, so MSE keeps pulling the raw value toward the target even once
    the sign is long settled: at logit +8 on a correct cell it still applies a
    gradient of 14, against BCE's 0.0003. That wasted pull is what drove 16.6%
    of cells past +/-1, a magnitude that means nothing since ownership is
    bounded. BCE spends gradient only where the model is wrong or unsure, and
    `sigmoid(logit)` then reads as a per-cell confidence.

    MSE does give a larger gradient on a confidently wrong cell (18 against 1),
    but that was the same argument that favoured MSE for the value head and it
    was the wrong frame there too: what drives learning is the ratio between
    wrong and settled cells, not the absolute magnitude.

    `present` masks samples whose game has no stored final board -- shards
    written before the field existed -- so a mixed window trains on the ones
    that have it rather than on zeros pretending to be a target.
    """
    if not bool(present.any()):
        return predicted.sum() * 0.0
    # Targets arrive as +/-1 from the mover's view; BCE wants 0/1.
    return nn.functional.binary_cross_entropy_with_logits(
        predicted[present], (targets[present] > 0).to(predicted.dtype)
    )


def value_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy of win/loss logits against a +/-1 outcome.

    The head is categorical now, so the loss is too. tanh + MSE carried a
    (1 - v^2) factor that vanished exactly where the model was most wrong: on a
    confidently mistaken prediction the gradient was 1.9e-6 against 1.0 here, a
    factor of half a million. Measured on the trained model, the median position
    saw 0.0004 of the gradient a non-saturating loss would give.

    Accepts the scalar target the shards already store, so no replay version
    changes: +1 means the mover won, -1 that it lost, 0 a tie.

    A tie becomes 0.5/0.5 rather than a third class. Ties need
    black - white - komi inside f64::EPSILON on continuous areas and there were
    zero in 1400 games, so a draw logit would be a class that never fires --
    but a hard `target <= 0` would have trained the rare tie as an outright
    loss, which is a full-strength wrong gradient on a position that was even.
    Soft targets cost nothing and say what actually happened.
    """
    if logits.dim() == 1:
        # A checkpoint from before the head became categorical.
        raise ValueError(
            "value head emitted a scalar; this checkpoint predates the "
            "win/loss head and its value semantics are incompatible"
        )
    win = (targets.to(logits.dtype) + 1.0) / 2.0
    return nn.functional.cross_entropy(
        logits, torch.stack((win, 1.0 - win), dim=1)
    )


class BatchStager:
    """Double-buffered shard gather and asynchronous host-to-device pipeline."""

    def __init__(
        self,
        *,
        batch_size: int,
        channels: int,
        height: int,
        width: int,
        policy_size: int,
        device: torch.device,
        state_dtype: torch.dtype,
    ) -> None:
        self.batch_size = batch_size
        # index_select writes straight into the staging buffer and requires the
        # same scalar type, so this follows the dataset rather than assuming
        # one. Shards load half; a caller holding float32 states says so.
        self.state_dtype = state_dtype
        self.shape = (channels, height, width, policy_size)
        self.device_name = str(device)
        self.device = device
        pin = device.type == "cuda"
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vgo-replay-prefetch"
        )
        self._copy_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._slots = [
            self._new_slot(batch_size, channels, height, width, policy_size, pin)
            for _ in range(2)
        ]
        self._closed = False

    def _new_slot(
        self,
        batch: int,
        channels: int,
        height: int,
        width: int,
        policy_size: int,
        pin: bool,
    ) -> _StagingSlot:
        host = (
            torch.empty(
                (batch, channels, height, width),
                dtype=self.state_dtype,
                pin_memory=pin,
            ),
            torch.empty((batch, policy_size), dtype=torch.float32, pin_memory=pin),
            torch.empty((batch, policy_size), dtype=torch.bool, pin_memory=pin),
            torch.empty((batch,), dtype=torch.float32, pin_memory=pin),
            # Ownership: policy_size - 1 cells, the placement block without the
            # pass slot. Always allocated; shards lacking `final_stones` leave
            # it zero and the loss masks those rows.
            torch.empty((batch, policy_size - 1), dtype=torch.float32, pin_memory=pin),
            # Short-term value targets, one column per horizon. NaN where a
            # game recorded no root values, which the loss masks.
            torch.empty((batch, len(SHORT_TERM_HORIZONS)), dtype=torch.float32, pin_memory=pin),
        )
        device_buffers = None
        if self.device.type == "cuda":
            device_buffers = tuple(
                torch.empty_like(tensor, device=self.device) for tensor in host
            )
        return _StagingSlot(host=host, device=device_buffers)

    def compatible(
        self,
        *,
        batch_size: int,
        channels: int,
        height: int,
        width: int,
        policy_size: int,
        device: torch.device,
        state_dtype: torch.dtype,
    ) -> bool:
        return (
            self.batch_size == batch_size
            and self.shape == (channels, height, width, policy_size)
            and self.device_name == str(device)
            # A cached stager whose buffers are the wrong scalar type would
            # fail on the first index_select rather than be rebuilt.
            and self.state_dtype == state_dtype
            and not self._closed
        )

    @staticmethod
    def _fill(slot: _StagingSlot, spec: BatchSpec) -> int:
        if slot.copy_complete is not None:
            # A pinned buffer can be recycled as soon as its asynchronous copy
            # finishes; it need not wait for the GPU computation consuming the
            # separate device buffer.
            slot.copy_complete.synchronize()
        count = spec.samples
        offset = 0
        for part in spec.parts:
            part_count = int(part.rows.numel())
            dataset = part.shard.dataset
            # States may be held packed: three of the five compact channels are
            # binary and komi is one value per sample, so the window keeps 4.2x
            # less and expands the rows this batch actually needs. See
            # vgo_training/packed_states.py.
            packed = getattr(dataset, "packed_states", None)
            if packed is None:
                torch.index_select(
                    dataset.states,
                    0,
                    part.rows,
                    out=slot.host[0][offset : offset + part_count],
                )
            else:
                packed.expand(
                    part.rows, out=slot.host[0][offset : offset + part_count]
                )
            # Targets may be held packed for the same reason as states: the
            # dense form is a float32 tensor that is 99.67% zeros plus a mask
            # at one byte per bit. See vgo_training/packed_policy.py.
            packed_targets = getattr(dataset, "packed_policy", None)
            if packed_targets is None:
                sources = (dataset.policies, dataset.policy_masks)
                for source, target in zip(sources, slot.host[1:3], strict=False):
                    torch.index_select(
                        source,
                        0,
                        part.rows,
                        out=target[offset : offset + part_count],
                    )
            else:
                packed_targets.expand_policies(
                    part.rows, slot.host[1][offset : offset + part_count]
                )
                packed_targets.expand_masks(
                    part.rows, slot.host[2][offset : offset + part_count]
                )
            torch.index_select(
                dataset.values,
                0,
                part.rows,
                out=slot.host[3][offset : offset + part_count],
            )
            # Ownership separately: a shard predating `final_stones` has none,
            # and zeroing the destination slice is far cheaper than materialising
            # a zero source of `samples x policy_size` to index into.
            destination = slot.host[4][offset : offset + part_count]
            packed_ownership = getattr(dataset, "packed_ownership", None)
            if dataset.ownerships is None:
                destination.zero_()
            elif packed_ownership is not None:
                packed_ownership.expand(part.rows, destination)
            else:
                destination.copy_(dataset.ownerships.index_select(0, part.rows))
            short_term = slot.host[5][offset : offset + part_count]
            source = getattr(dataset, "short_term_values", None)
            if source is None:
                short_term.fill_(float("nan"))
            else:
                torch.index_select(source, 0, part.rows, out=short_term)
            offset += part_count
        if spec.transform:
            dataset = spec.parts[0].shard.dataset
            states, policies, masks = apply_dihedral(
                slot.host[0][:count],
                slot.host[1][:count],
                slot.host[2][:count],
                spec.transform,
                dataset.height,
                dataset.width,
                # `policies` may be a zero-sample view when the targets are
                # packed; its width survives, which is all this needs.
                int(round((dataset.policies.shape[1] - 1) ** 0.5)),
                int(round((dataset.policies.shape[1] - 1) ** 0.5)),
            )
            slot.host[0][:count].copy_(states)
            slot.host[1][:count].copy_(policies)
            slot.host[2][:count].copy_(masks)
            # Ownership is a spatial field over the same grid as the policy's
            # placement block, so it needs the identical reindexing -- without
            # this an augmented batch pairs a rotated board with an unrotated
            # target. `apply_dihedral` takes policy vectors, which carry a
            # trailing pass slot, so a dummy one is padded on and dropped again.
            # Verified equivalent to rotating the map as an image for transforms
            # 1, 3 and 5.
            side = int(round((dataset.policies.shape[1] - 1) ** 0.5))
            owned = slot.host[4][:count]
            padded = torch.cat(
                (owned, torch.zeros((count, 1), dtype=owned.dtype)), dim=1
            )
            _, rotated, _ = apply_dihedral(
                slot.host[0][:count],
                padded,
                slot.host[2][:count],
                spec.transform,
                dataset.height,
                dataset.width,
                side,
                side,
            )
            owned.copy_(rotated[:, :-1])
        return count

    def _transfer(
        self, slot: _StagingSlot, count: int
    ) -> tuple[torch.Tensor, ...]:
        if self.device.type != "cuda":
            return tuple(tensor[:count] for tensor in slot.host)  # type: ignore[return-value]
        assert self._copy_stream is not None
        assert slot.device is not None
        with torch.cuda.stream(self._copy_stream):
            if slot.consumed is not None:
                self._copy_stream.wait_event(slot.consumed)
            for host, device in zip(slot.host, slot.device, strict=True):
                device[:count].copy_(host[:count], non_blocking=True)
            slot.copy_complete = torch.cuda.Event()
            slot.copy_complete.record(self._copy_stream)
        torch.cuda.current_stream(self.device).wait_event(slot.copy_complete)
        return tuple(tensor[:count] for tensor in slot.device)  # type: ignore[return-value]

    def _mark_consumed(self, slot: _StagingSlot) -> None:
        if self.device.type == "cuda":
            slot.consumed = torch.cuda.Event()
            slot.consumed.record(torch.cuda.current_stream(self.device))

    def batches(
        self, specs: Iterable[BatchSpec]
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self._closed:
            raise RuntimeError("batch stager is closed")
        iterator = iter(specs)
        pending: list[tuple[_StagingSlot, Future[int]]] = []
        for slot in self._slots:
            try:
                spec = next(iterator)
            except StopIteration:
                break
            pending.append((slot, self._executor.submit(self._fill, slot, spec)))
        while pending:
            slot, future = pending.pop(0)
            count = future.result()
            try:
                yield self._transfer(slot, count)
            finally:
                # The generator resumes (or closes after an exception) only
                # after the caller launched its work for this batch, so this
                # event precisely protects device-buffer reuse.
                self._mark_consumed(slot)
            try:
                spec = next(iterator)
            except StopIteration:
                continue
            pending.append((slot, self._executor.submit(self._fill, slot, spec)))

    def close(self) -> None:
        if self._closed:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self._executor.shutdown(wait=True)
        self._closed = True


@torch.no_grad()
def evaluate(
    model: nn.Module,
    view: ReplayView,
    stager: BatchStager,
    *,
    batch_size: int,
    value_weight: float,
    precision: str,
) -> dict[str, float]:
    """Evaluate with one device-to-host synchronization for the entire split."""

    if view.samples <= 0:
        raise ValueError("cannot compute metrics over an empty dataset")
    model.eval()
    # One slot per metric summed below; keep in step with the torch.stack call
    # and with the totals[...] indices after it.
    accumulator = torch.zeros(7, dtype=torch.float64, device=stager.device)
    # Five, not four: the stager carries ownership alongside the rest. Metrics
    # do not use it -- the ownership head is training-only -- but the tuple
    # still has to be unpacked.
    for states, targets, masks, values, _ownership, _short_term in stager.batches(
        view.batches(batch_size, shuffle=False)
    ):
        with torch.autocast(
            device_type=stager.device.type,
            dtype=torch.bfloat16,
            enabled=stager.device.type == "cuda" and precision == "bfloat16",
        ):
            logits, predictions = model(states.float())
            masked_logits = logits.masked_fill(
                ~masks, torch.finfo(logits.dtype).min
            )
            cross_entropy = -(
                targets * torch.log_softmax(masked_logits, dim=1)
            ).sum(dim=1)
            target_entropy = -(
                targets * targets.clamp_min(1e-12).log()
            ).sum(dim=1)
            squared_error = (predictions - values).square()
            # Sign agreement: for a categorical head this is the metric that
            # matters -- did it pick the right outcome -- where MAE mixes
            # correctness with confidence.
            value_correct = (
                (predictions.sign() == values.sign()) | (values == 0)
            ).to(dtype=logits.dtype)
            top1 = (
                masked_logits.argmax(dim=1) == targets.argmax(dim=1)
            ).to(dtype=logits.dtype)
            absolute_error = (predictions - values).abs()
        # Log loss of the win probability (1 + v) / 2 against the outcome, in
        # float32: a bfloat16 prediction one step from +/-1 would read as certain.
        win = ((predictions.float() + 1.0) / 2.0).clamp(1e-6, 1.0 - 1e-6)
        outcome = (values.float() + 1.0) / 2.0
        log_loss = -(outcome * win.log() + (1.0 - outcome) * (1.0 - win).log())
        accumulator += torch.stack(
            (
                cross_entropy.sum(),
                target_entropy.sum(),
                squared_error.sum(),
                top1.sum(),
                absolute_error.sum(),
                value_correct.sum(),
                log_loss.sum().to(absolute_error.dtype),
            )
        ).to(dtype=torch.float64)

    # This is intentionally the only CUDA-to-Python synchronization in the
    # metric pass.
    totals = accumulator.cpu().tolist()
    cross_entropy = totals[0] / view.samples
    target_entropy = totals[1] / view.samples
    value_mse = totals[2] / view.samples
    return {
        "loss": cross_entropy + value_weight * value_mse,
        "policy_cross_entropy": cross_entropy,
        "policy_target_entropy": target_entropy,
        "policy_kl": cross_entropy - target_entropy,
        "policy_top1": totals[3] / view.samples,
        "value_mae": totals[4] / view.samples,
        # Proper scores for the value head. MAE is not one: it rewards a
        # confident prediction over a calibrated one, and on update 23's window
        # it ranked a stride-thinned head best (0.56) whose MSE was the worst
        # thinned one (0.70). Squared error is on the [-1, 1] scale, so always
        # predicting 0 scores 1.0; log loss is in nats, ln 2 for 50%.
        "value_mse": value_mse,
        "value_log_loss": totals[6] / view.samples,
        # The head predicts a category now, so report how often it picks the
        # right one. 0.5 is chance; value_mae can look respectable while sign
        # accuracy sits at chance, which is what memorisation looks like.
        "value_sign_accuracy": totals[5] / view.samples,
    }


def _cpu_clone(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def _checkpoint_signature(path: Path) -> tuple[int, int, int, int]:
    metadata = path.stat()
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
    )


def _atomic_torch_save(value: object, output: Path) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(value, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, output)
    if os.name != "nt":
        descriptor = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


# Parameters a warm start may add to its parent's model, by name prefix.
TRAINING_ONLY_ADDED = ("short_term_",)


def _optimizer_groups(named: list[tuple[str, nn.Parameter]], config: "LearnerConfig") -> list[list[str]]:
    """Parameter names per optimizer group, in the order `_build_optimizer` uses."""
    if config.weight_decay == 0.0:
        return [[name for name, _ in named]]
    trained = [(name, p) for name, p in named if p.requires_grad]
    return [
        [name for name, p in trained if p.dim() >= 2],
        [name for name, p in trained if p.dim() < 2],
    ]


def _state_for_added_parameters(
    saved: dict, model: nn.Module, config: "LearnerConfig", added: tuple[str, ...]
) -> dict:
    """An optimizer state saved without the `added` parameters, re-indexed for
    the model that now has them.

    Optimizer state is keyed by position. The parent's positions are what
    `_build_optimizer` gives the model without the added parameters, so each
    saved entry is matched to its parameter by name and moved to that
    parameter's position now. Added parameters start with no state, as on a
    fresh optimizer.
    """
    named = list(model.named_parameters())
    before = _optimizer_groups([(n, p) for n, p in named if not n.startswith(added)], config)
    after = _optimizer_groups(named, config)
    if len(before) != len(saved["param_groups"]) or any(
        len(names) != len(group["params"]) for names, group in zip(before, saved["param_groups"])
    ):
        raise ValueError("saved optimizer state does not match the model without its added heads")
    old = {}
    for names, group in zip(before, saved["param_groups"]):
        old.update(zip(names, group["params"]))
    state, groups, position = {}, [], 0
    for names, group in zip(after, saved["param_groups"]):
        positions = []
        for name in names:
            if name in old and old[name] in saved["state"]:
                state[position] = saved["state"][old[name]]
            positions.append(position)
            position += 1
        groups.append({**group, "params": positions})
    return {"state": state, "param_groups": groups}


def _build_optimizer(model: nn.Module, config: "LearnerConfig") -> torch.optim.Optimizer:
    if config.weight_decay == 0.0:
        return torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    decayed = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    exempt = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decayed, "weight_decay": config.weight_decay},
            {"params": exempt, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


def _game_ranks(games: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's rank among its game's rows in shard order, and its game's length."""
    order = np.argsort(games, kind="stable")
    sorted_games = games[order]
    starts = np.r_[0, np.flatnonzero(sorted_games[1:] != sorted_games[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(games)])
    rank = np.empty(len(games), dtype=np.int64)
    rank[order] = np.arange(len(games)) - np.repeat(starts, lengths)
    length = np.empty(len(games), dtype=np.int64)
    length[order] = np.repeat(lengths, lengths)
    return rank, length


def thin_value_labels(
    view: ReplayView, stride: int, seed: int, per_game: int = 0
) -> tuple[ReplayView, float]:
    """The same view with most value labels of each game masked, and the share kept.

    `stride` keeps every `stride`-th position of a game. `per_game`, when
    positive, instead keeps `per_game` positions spread evenly over each game --
    at `floor((k + u) * length / per_game)` for k < per_game, with u in [0, 1)
    drawn per game -- or every position of a game shorter than that. Counting
    per game gives every outcome the same number of labels whatever the board:
    games run ~58 plies on 1/18 and ~290 on 1/38.

    Masked labels become NaN in a copy of each shard's values, so the cached
    shards, and the validation view that shares them, are untouched. A game is
    identified by its split hash, and its offset is drawn from the seed and the
    game, so no ply of a game is favoured.
    """
    if stride == 1 and per_game == 0:
        return view, 1.0
    selections = []
    kept = total = 0
    for selection in view.selections:
        shard = selection.shard
        games = shard.split_hashes.numpy()
        rank, length = _game_ranks(games)
        mixed = games.astype(np.uint64) ^ np.uint64(seed)
        if per_game:
            # u from the game's hash: the top 24 bits of a SplitMix64-mixed value.
            u = ((mixed * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)).astype(
                np.float64
            ) / float(1 << 24)
            # Row r is chosen when some k has floor((k + u) * length / n) == r,
            # i.e. when [r * n / length - u, (r + 1) * n / length - u) holds an
            # integer. Short games keep every row.
            n = float(per_game)
            low = np.ceil(rank * n / length - u)
            high = (rank + 1) * n / length - u
            keep = (low < high) | (length <= per_game)
        else:
            offset = (mixed % np.uint64(stride)).astype(np.int64)
            keep = (rank + offset) % stride == 0
        rows = selection.rows.numpy()
        kept += int(keep[rows].sum())
        total += len(rows)
        values = shard.dataset.values.clone()
        values[torch.from_numpy(~keep)] = float("nan")
        thinned = replace(shard, dataset=replace(shard.dataset, values=values))
        selections.append(ShardSelection(thinned, selection.rows))
    return ReplayView(tuple(selections)), kept / max(1, total)


def short_term_value_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Win/loss cross-entropy per horizon against soft targets, summed over horizons.

    `logits` is `[batch, horizons, 2]` and `targets` `[batch, horizons]` in
    [-1, 1], mover-relative, NaN where the game recorded no root values. A
    target of 0.4 is a 70% win: the same soft cross-entropy the value head
    takes for a tie, here for every target. Each horizon is a mean over the
    whole batch with unknown rows contributing nothing, so the weight is per
    horizon and a window with no root values trains nothing here.
    """
    known = ~torch.isnan(targets)
    win = (torch.where(known, targets, 0.0).to(torch.float32) + 1.0) / 2.0
    log_probabilities = torch.log_softmax(logits.float(), dim=-1)
    per_entry = -(win * log_probabilities[..., 0] + (1.0 - win) * log_probabilities[..., 1])
    return (per_entry * known.to(per_entry.dtype)).sum() / max(1, targets.shape[0])


def masked_value_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, scale: float = 1.0
) -> torch.Tensor:
    """`value_cross_entropy` over the rows whose target is not NaN, divided by
    the whole batch and multiplied by `scale`.

    At scale 1 a thinned label contributes nothing rather than having its
    weight moved onto the labels that remain. A scale of one over the kept
    share restores the total value gradient of the unthinned window, which is
    what separates "fewer labels" from "less value weight".
    """
    known = ~torch.isnan(targets)
    win = (torch.where(known, targets, 0.0).to(logits.dtype) + 1.0) / 2.0
    per_row = nn.functional.cross_entropy(
        logits, torch.stack((win, 1.0 - win), dim=1), reduction="none"
    )
    return scale * (per_row * known.to(per_row.dtype)).sum() / max(1, targets.numel())


class PersistentLearner:
    """Long-lived model, optimizer, replay cache, and staging-buffer owner."""

    def __init__(
        self,
        *,
        defaults: LearnerConfig | None = None,
        replay_cache: ReplayCache | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.defaults = defaults or LearnerConfig()
        self.defaults.validate()
        self.replay_cache = replay_cache or ReplayCache()
        # Only a seed. Each update carries its own config and calls
        # `use_raster_kind` with it; see the note there.
        self.replay_cache.use_raster_kind(
            self.defaults.raster_kind, self.defaults.resolution
        )
        self._log = log or (lambda message: print(message, file=sys.stderr, flush=True))
        self.model: nn.Module | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self._model_metadata: dict[str, object] | None = None
        self._device: torch.device | None = None
        self._compiled = False
        self._stager: BatchStager | None = None
        self.current_checkpoint: Path | None = None
        self._current_checkpoint_signature: tuple[int, int, int, int] | None = None
        self._current_checkpoint_digest: str | None = None
        self.updates = 0
        self._closed = False

    def _resolve_device(self, name: str) -> torch.device:
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA training requested, but torch.cuda.is_available() is false"
            )
        return device

    def _runtime_matches_checkpoint(
        self,
        path: Path,
        config: LearnerConfig,
        window: ReplayWindow,
        policy_resolution: int,
    ) -> bool:
        metadata = self._model_metadata or {}
        return (
            self.model is not None
            and self.current_checkpoint == path
            and self._current_checkpoint_signature == _checkpoint_signature(path)
            and self._current_checkpoint_digest is not None
            and metadata.get("board_representation", "radius") == config.board_representation
            and (config.short_term_value_weight == 0.0 or bool(metadata.get("short_term_horizons")))
            and self._device == self._resolve_device(config.device)
            and self._compiled
            == bool(
                config.compile and torch.device(config.device).type == "cuda"
            )
            and (
                int(metadata.get("channels", -1)),
                int(metadata.get("height", -1)),
                int(metadata.get("width", -1)),
                int(metadata.get("policy_resolution", -1)),
            )
            == (
                window.channels,
                window.height,
                window.width,
                policy_resolution,
            )
        )

    def _initialize_runtime(
        self,
        window: ReplayWindow,
        config: LearnerConfig,
        initial_checkpoint: Path | None,
    ) -> tuple[bool, str | None, str | None]:
        device = self._resolve_device(config.device)
        if (
            device.type == "cuda"
            and config.precision == "bfloat16"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError(
                "bfloat16 training is not supported by this CUDA device; "
                "select precision=float32"
            )
        policy_cells = window.policy_size - 1
        policy_resolution = int(round(policy_cells**0.5))
        if policy_resolution * policy_resolution != policy_cells:
            raise ValueError(
                f"replay policy vector {window.policy_size} is not a square grid plus pass"
            )
        decoupled = (
            policy_resolution
            if (policy_resolution, policy_resolution) != (window.height, window.width)
            else None
        )

        parent_checkpoint: str | None = None
        parent_checkpoint_digest: str | None = None
        reused = False
        if initial_checkpoint is not None:
            resolved_initial = initial_checkpoint.resolve(strict=True)
            parent_checkpoint = str(resolved_initial)
            reused = self._runtime_matches_checkpoint(
                resolved_initial, config, window, policy_resolution
            )
            parent_checkpoint_digest = (
                self._current_checkpoint_digest
                if reused
                else file_sha256(resolved_initial)
            )
        elif (
            self.model is not None
            and self.current_checkpoint is not None
            and self._current_checkpoint_signature is not None
            and self._current_checkpoint_digest is not None
            and self.current_checkpoint.exists()
            and self._current_checkpoint_signature
            == _checkpoint_signature(self.current_checkpoint)
        ):
            metadata = self._model_metadata or {}
            reused = (
                self._device == device
                and self._compiled == bool(config.compile and device.type == "cuda")
                and (
                    int(metadata.get("channels", -1)),
                    int(metadata.get("height", -1)),
                    int(metadata.get("width", -1)),
                    int(metadata.get("policy_resolution", -1)),
                )
                == (
                    window.channels,
                    window.height,
                    window.width,
                    policy_resolution,
                )
                and int(metadata.get("model_width", -1)) == config.model_width
                and int(metadata.get("blocks", -1)) == config.blocks
                and int(metadata.get("norms_per_block", 2)) == config.norms_per_block
                and int(metadata.get("stem_stride", 4)) == config.stem_stride
                and metadata.get("shape") == config.shape
                and metadata.get("board_representation", "radius") == config.board_representation
                and (config.short_term_value_weight == 0.0 or bool(metadata.get("short_term_horizons")))
            )
            if reused:
                parent_checkpoint = str(self.current_checkpoint)
                parent_checkpoint_digest = self._current_checkpoint_digest

        optimizer_restored = False
        if not reused:
            # Until a new checkpoint is atomically published, a reconstructed
            # runtime has no reusable artifact identity. This also prevents an
            # exception during initial evaluation from associating freshly
            # loaded weights with the previously resident candidate.
            self.current_checkpoint = None
            self._current_checkpoint_signature = None
            self._current_checkpoint_digest = None
            if initial_checkpoint is not None:
                model, checkpoint = load_model(initial_checkpoint.resolve(strict=True))
                if (
                    int(checkpoint["channels"]),
                    int(checkpoint["height"]),
                    int(checkpoint["width"]),
                    int(checkpoint.get("policy_resolution", checkpoint["height"])),
                ) != (
                    window.channels,
                    window.height,
                    window.width,
                    policy_resolution,
                ):
                    raise ValueError("initial checkpoint does not match replay tensor shape")
                # The shape check above does not cover this: two layouts can
                # share a width and differ in what a plane *means*.
                if checkpoint.get("board_representation", "radius") != config.board_representation:
                    raise ValueError(
                        "initial checkpoint uses the "
                        f"{checkpoint.get('board_representation', 'radius')} board representation, "
                        f"not {config.board_representation}"
                    )
                parent_kind = checkpoint.get("raster_kind")
                if (
                    config.raster_kind is not None
                    and parent_kind is not None
                    and parent_kind != config.raster_kind
                ):
                    raise ValueError(
                        f"initial checkpoint was trained on raster kind "
                        f"{parent_kind!r}, cannot warm start into "
                        f"{config.raster_kind!r}"
                    )
                metadata = {
                    "channels": window.channels,
                    "height": window.height,
                    "width": window.width,
                    "policy_resolution": policy_resolution,
                    "model_width": int(checkpoint["model_width"]),
                    "blocks": int(checkpoint["blocks"]),
                    "architecture": "ddrnet",
                    "raster_kind": config.raster_kind or parent_kind,
                    # These follow the parent, not the config: they are part of
                    # the function the loaded weights were trained for.
                    "norm_groups": checkpoint.get("norm_groups"),
                    "norms_per_block": int(checkpoint.get("norms_per_block", 2)),
                    "stem_stride": int(checkpoint.get("stem_stride", 4)),
                    "shape": checkpoint.get("shape"),
                    "context_attention_blocks": int(
                        checkpoint.get("context_attention_blocks", 0)
                    ),
                    "attention_heads": int(checkpoint.get("attention_heads", 8)),
                }
            else:
                model = build_model(
                    channels=window.channels,
                    width=config.model_width,
                    blocks=config.blocks,
                    policy_resolution=decoupled,
                    stem_stride=config.stem_stride,
                    shape=config.shape,
                    norm_groups=config.norm_groups,
                    norms_per_block=config.norms_per_block,
                    context_attention_blocks=config.context_attention_blocks,
                    attention_heads=config.attention_heads,
                    raster_resolution=window.height,
                    board_representation=config.board_representation,
                )
                checkpoint = {}
                metadata = {
                    "channels": window.channels,
                    "height": window.height,
                    "width": window.width,
                    "policy_resolution": policy_resolution,
                    "model_width": config.model_width,
                    "blocks": config.blocks,
                    "architecture": "ddrnet",
                    "raster_kind": config.raster_kind,
                    "norm_groups": config.norm_groups,
                    "norms_per_block": config.norms_per_block,
                    "stem_stride": config.stem_stride,
                    "shape": config.shape,
                    "context_attention_blocks": config.context_attention_blocks,
                    "attention_heads": config.attention_heads,
                }
            metadata["board_representation"] = config.board_representation
            # Heads from the checkpoint come back through load_model; a parent
            # without them gains fresh ones when this run trains them.
            gained_short_term = False
            if config.short_term_value_weight > 0.0 and getattr(model, "short_term_head", None) is None:
                model.add_short_term_heads(len(SHORT_TERM_HORIZONS))
                gained_short_term = True
            if getattr(model, "short_term_head", None) is not None:
                metadata["short_term_horizons"] = model.short_term_horizons
            model = model.to(device)
            compiled = bool(config.compile and device.type == "cuda")
            if compiled:
                torch.set_float32_matmul_precision("high")
                torch.backends.cudnn.benchmark = True
                # An optimisation, not a correctness requirement, so losing it
                # should cost speed rather than the run -- this reports and
                # carries on instead of raising hours into a job.
                #
                # It is worth checking *which* torch raised before working
                # around a refusal. Torch declines outright on interpreters it
                # has not caught up to, and this box has two installs: 2.9.1 on
                # the system interpreter, which refuses Python 3.14, and 2.13.0
                # in training/.venv, which compiles on it fine. A script run
                # through its shebang finds the first.
                try:
                    model.compile()
                except (RuntimeError, AttributeError) as error:
                    self._log(f"[learner] torch.compile unavailable, continuing: {error}")
                    compiled = False
            optimizer = _build_optimizer(model, config)
            if config.restore_optimizer and checkpoint.get("optimizer_state_dict") is not None:
                try:
                    saved = checkpoint["optimizer_state_dict"]
                    if gained_short_term:
                        # The parent's state is indexed by its own parameters,
                        # which lack the new heads; restore it by name.
                        saved = _state_for_added_parameters(
                            saved, model, config, TRAINING_ONLY_ADDED
                        )
                    optimizer.load_state_dict(saved)
                    optimizer_restored = True
                except (ValueError, KeyError) as error:
                    self._log(f"optimizer state not restored: {error}")
            self.model = model
            self.optimizer = optimizer
            self._model_metadata = metadata
            self._device = device
            self._compiled = compiled
        else:
            # Parent lineage was copied into local immutable strings above. From
            # this point onward even resetting Adam or its learning rate means
            # the resident runtime no longer exactly represents that artifact.
            # Clear identity before the first such mutation so every later
            # exception takes the discard path in update().
            self.current_checkpoint = None
            self._current_checkpoint_signature = None
            self._current_checkpoint_digest = None
            assert self.optimizer is not None
            optimizer_restored = config.restore_optimizer
            if not config.restore_optimizer:
                assert self.model is not None
                self.optimizer = _build_optimizer(self.model, config)

        assert self.optimizer is not None
        for group in self.optimizer.param_groups:
            # The scheduler multiplies from `initial_lr`, so both are reset.
            group["lr"] = config.learning_rate
            group["initial_lr"] = config.learning_rate
        return optimizer_restored, parent_checkpoint, parent_checkpoint_digest

    def _ensure_stager(
        self, window: ReplayWindow, config: LearnerConfig
    ) -> tuple[BatchStager, bool]:
        assert self._device is not None
        arguments = {
            "batch_size": config.batch_size,
            "channels": window.channels,
            "height": window.height,
            "width": window.width,
            "policy_size": window.policy_size,
            "device": self._device,
            # The window is a set of shards, not one tensor; every shard is
            # rendered the same way, so the first one's dtype speaks for all.
            "state_dtype": window.shards[0].dataset.states.dtype,
        }
        if self._stager is not None and self._stager.compatible(**arguments):
            return self._stager, True
        if self._stager is not None:
            self._stager.close()
        self._stager = BatchStager(**arguments)
        return self._stager, False

    def _discard_unpublished_runtime(self) -> None:
        """Drop resident state which no longer identifies a published artifact."""

        device = self._device
        if self.optimizer is not None:
            try:
                self.optimizer.zero_grad(set_to_none=True)
            except Exception:
                # Preserve the update's original exception. The references below
                # are sufficient to prevent any later request from reusing this
                # optimizer even when cleanup itself encounters a poisoned CUDA
                # context.
                pass
        self.model = None
        self.optimizer = None
        self._model_metadata = None
        self._device = None
        self._compiled = False
        self.current_checkpoint = None
        self._current_checkpoint_signature = None
        self._current_checkpoint_digest = None
        if device is not None and device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def update(self, request: LearnerUpdate) -> dict[str, object]:
        try:
            return self._update_once(request)
        except BaseException:
            # Once checkpoint identity is cleared, resident parameters may have
            # received only a prefix of the intended optimizer steps. Never let
            # an implicit-parent retry mistake that state for a valid starting
            # point. Failures before mutation leave a published identity intact
            # and can safely retain the compiled runtime.
            if self.current_checkpoint is None:
                self._discard_unpublished_runtime()
            raise

    def _update_once(self, request: LearnerUpdate) -> dict[str, object]:
        if self._closed:
            raise RuntimeError("learner is closed")
        update_started = time.perf_counter()
        config = request.config
        config.validate()
        torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        hits_before = self.replay_cache.hits
        misses_before = self.replay_cache.misses
        self.replay_cache.use_raster_kind(
            config.raster_kind, config.resolution, config.tail_keep, config.history_plies
        )
        spill_hits_before = self.replay_cache.spill_hits
        window_started = time.perf_counter()
        window = self.replay_cache.window(request.datasets, config.batch_size)
        window_seconds = time.perf_counter() - window_started
        pruned = self.replay_cache.prune_spill()
        self._log(
            f"[window] {len(request.datasets)} shards in {window_seconds:.1f}s: "
            f"{self.replay_cache.hits - hits_before} in memory, "
            f"{self.replay_cache.spill_hits - spill_hits_before} from the spill, "
            f"{self.replay_cache.misses - misses_before - (self.replay_cache.spill_hits - spill_hits_before)} prepared; "
            f"{pruned} spilled shards pruned"
        )
        if config.ownership_weight == 0.0:
            # Release the targets the loss will not read. Done here rather than
            # in the cache because only the config knows the weight, and a
            # cached shard may outlive a run that changes it.
            for shard in window.shards:
                object.__setattr__(
                    shard, "dataset", _drop_ownership(shard.dataset)
                )
        split = window.split(config.validation_fraction)
        (
            optimizer_restored,
            parent_checkpoint,
            parent_checkpoint_digest,
        ) = self._initialize_runtime(window, config, request.initial_checkpoint)
        stager, stager_reused = self._ensure_stager(window, config)
        assert self.model is not None
        assert self.optimizer is not None
        assert self._model_metadata is not None
        assert self._device is not None

        generator = torch.Generator().manual_seed(config.seed)
        # The schedule advances per optimizer step, not per epoch. With ten
        # epochs the difference was cosmetic; at one epoch a per-epoch schedule
        # never moves at all -- warmup would consume the whole update and the
        # decay phase would never run. Expressing the horizon in steps keeps
        # the same curve shape whatever the epoch count is.
        steps_per_epoch = max(
            1, len(split.training.batches(config.batch_size, shuffle=False))
        )
        scheduler_arguments = argparse.Namespace(**asdict(config))
        scheduler_arguments.epochs = config.epochs * steps_per_epoch
        scheduler_arguments.warmup_epochs = round(
            config.warmup_epochs * steps_per_epoch
        )
        scheduler = build_scheduler(self.optimizer, scheduler_arguments)
        initial_training = evaluate(
            self.model,
            split.training,
            stager,
            batch_size=config.batch_size,
            value_weight=config.value_weight,
            precision=config.precision,
        )
        initial_validation = evaluate(
            self.model,
            split.validation,
            stager,
            batch_size=config.batch_size,
            value_weight=config.value_weight,
            precision=config.precision,
        )

        # Diagnostics only: the final epoch is published. Value MSE at a fixed
        # weight of 1, not the training value weight, which at 1/16 would leave
        # the value term out of the score.
        def selection_score(current: dict[str, float]) -> float:
            return current["policy_kl"] + current["value_mse"]

        best_epoch = 0
        best = initial_validation
        best_score = selection_score(best)
        optimization_started = time.perf_counter()

        # Value thinning applies to the batches trained on only. Metrics read the
        # full training view, so train value MAE still covers every row.
        trained_view, kept_share = thin_value_labels(
            split.training, config.value_stride, config.seed, config.value_labels_per_game
        )
        if config.value_stride == 1 and config.value_labels_per_game == 0:
            value_loss_function = value_cross_entropy
        else:
            # Per-game thinning restores the total value gradient; stride
            # thinning keeps the drop-not-reweight behaviour it was tested with.
            value_scale = 1.0 / kept_share if config.value_labels_per_game else 1.0
            self._log(
                f"[value] training on {kept_share:.1%} of value labels, "
                f"loss scale {value_scale:.2f}"
            )
            value_loss_function = partial(masked_value_cross_entropy, scale=value_scale)
        self.model.train()
        for epoch in range(1, config.epochs + 1):
            specs = trained_view.batches(
                config.batch_size,
                shuffle=True,
                generator=generator,
                augment=config.augment,
            )
            for (
                states,
                policy_targets,
                policy_masks,
                value_targets,
                ownership_targets,
                short_term_targets,
            ) in stager.batches(specs):
                with torch.autocast(
                    device_type=self._device.type,
                    dtype=torch.bfloat16,
                    enabled=(
                        self._device.type == "cuda"
                        and config.precision == "bfloat16"
                    ),
                ):
                    # Rasters are stored half; the model runs in its own
                    # precision, so widen at the boundary rather than storing
                    # four bytes a pixel for the whole window.
                    outputs = self.model(states.float())
                    logits, values = outputs[0], outputs[1]
                    policy_loss = policy_cross_entropy(
                        logits, policy_targets, policy_masks
                    )
                    value_loss = value_loss_function(values, value_targets)
                    loss = policy_loss + config.value_weight * value_loss
                    # Ownership is dense spatial supervision: one target per
                    # cell rather than one scalar per position, which is what
                    # forces the trunk to represent *where* a group lives
                    # instead of only who won. Absent for shards written before
                    # `final_stones`, whose rows arrive zeroed and are masked.
                    # Zero weight drops the targets from the window too, so
                    # `present` would be all-false; compute it once here and
                    # let both head sets read it rather than deriving it inside
                    # one branch that the other silently depends on.
                    train_ownership = config.ownership_weight > 0.0
                    present = (
                        ownership_targets.abs().sum(dim=1) > 0
                        if train_ownership
                        else None
                    )
                    if len(outputs) >= 5 and train_ownership:
                        loss = loss + config.ownership_weight * ownership_loss(
                            outputs[4], ownership_targets, present
                        )
                    train_short_term = config.short_term_value_weight > 0.0
                    if train_short_term:
                        if len(outputs) < 8:
                            raise RuntimeError("short-term value weight is set but the model has no short-term heads")
                        loss = loss + config.short_term_value_weight * short_term_value_loss(
                            outputs[6], short_term_targets
                        )
                    # KataGo's one-batch-norm split: the normalized heads take
                    # most of the weight so they drive the trunk, while the
                    # inference heads above learn the same targets without
                    # normalization. Architectures that emit only two outputs
                    # are unaffected.
                    # Dispatch on presence, not on tuple length: this was
                    # `len(outputs) == 4` and stopped matching the moment the
                    # ownership head made it six, which silently dropped the
                    # 80% of the loss that shapes the trunk.
                    if len(outputs) >= 4:
                        normed_logits, normed_values = outputs[2], outputs[3]
                        normed_loss = policy_cross_entropy(
                            normed_logits, policy_targets, policy_masks
                        ) + config.value_weight * value_loss_function(
                            normed_values, value_targets
                        )
                        if len(outputs) >= 6 and train_ownership:
                            normed_loss = normed_loss + config.ownership_weight * ownership_loss(
                                outputs[5], ownership_targets, present
                            )
                        if train_short_term:
                            normed_loss = normed_loss + config.short_term_value_weight * short_term_value_loss(
                                outputs[7], short_term_targets
                            )
                        loss = (
                            NORMED_HEAD_WEIGHT * normed_loss
                            + (1.0 - NORMED_HEAD_WEIGHT) * loss
                        )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                scheduler.step()
            if (
                epoch == 1
                or epoch % config.report_every == 0
                or epoch == config.epochs
            ):
                current = evaluate(
                    self.model,
                    split.validation,
                    stager,
                    batch_size=config.batch_size,
                    value_weight=config.value_weight,
                    precision=config.precision,
                )
                score = selection_score(current)
                if score < best_score:
                    best_epoch = epoch
                    best = current
                    best_score = score
                self._log(
                    f"epoch={epoch:4d} policy_kl={current['policy_kl']:.5f} "
                    f"top1={current['policy_top1']:.3f} "
                    f"value_mse={current['value_mse']:.5f} "
                    f"value_mae={current['value_mae']:.5f} "
                    f"lr={scheduler.get_last_lr()[0]:.6f}"
                )
                self.model.train()

        # Snapshot after the loop so this is the weights training actually ended
        # on. config.epochs is always evaluated, so `current` above is the final
        # epoch's metrics, but taking the state here does not depend on that.
        final_state = {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
        }
        final_optimizer_state = _cpu_clone(self.optimizer.state_dict())
        # epochs=0 would leave `current` unbound; fall back to the initial
        # measurement so the field always describes the published weights.
        final_validation_metrics = current if config.epochs else initial_validation

        optimization_seconds = time.perf_counter() - optimization_started
        # Publish the last epoch, not the best-scoring one.
        #
        # Selection compares candidates that differ by ~0.07 on
        # policy_kl + value_weight * value_mae, using a validation set of ~38
        # *games* -- the split hashes games rather than rows, and every ply of a
        # game shares one terminal value, so value_mae is estimated from ~38
        # binary outcomes. Its standard error is ~0.16, doubled to ~0.32 by
        # value_weight=2. The signal is roughly a quarter of its own noise, so
        # picking the argmin mostly selects the luckiest measurement.
        #
        # That shows up in the best_epoch distribution across two runs: heavy
        # mass at both 0 (kept nothing: 38% of ddrnet-pipe's updates) and at the
        # final epoch, with a thin middle -- the shape of a max over a random
        # walk, not of a curve that improves then flattens.
        #
        # The last epoch is at least unbiased. best_* stay in the report as
        # diagnostics: their disagreement with the final epoch is the running
        # measure of how noisy selection is, and a validation set large enough
        # to make selection meaningful would show them converging.
        self.model.load_state_dict(final_state)
        self.optimizer.load_state_dict(final_optimizer_state)
        final_training = evaluate(
            self.model,
            split.training,
            stager,
            batch_size=config.batch_size,
            value_weight=config.value_weight,
            precision=config.precision,
        )
        final_validation = evaluate(
            self.model,
            split.validation,
            stager,
            batch_size=config.batch_size,
            value_weight=config.value_weight,
            precision=config.precision,
        )
        # Both halves have always been stored in the checkpoint metadata, but
        # only validation was ever printed, so the generalization gap -- the
        # thing that says whether an update memorized its window -- was
        # invisible without reading the JSON afterwards. Log it per update.
        self._log(
            "train/val  "
            f"value_mse {final_training['value_mse']:.5f}/"
            f"{final_validation['value_mse']:.5f} "
            f"gap {final_validation['value_mse'] - final_training['value_mse']:+.5f}  "
            f"value_mae {final_training['value_mae']:.5f}/"
            f"{final_validation['value_mae']:.5f}  "
            f"policy_kl {final_training['policy_kl']:.5f}/"
            f"{final_validation['policy_kl']:.5f} "
            f"gap {final_validation['policy_kl'] - final_training['policy_kl']:+.5f}"
        )

        output = request.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        completed_q_samples = sum(shard.completed_q_samples for shard in window.shards)
        if completed_q_samples == 0:
            policy_target, policy_denominator = POLICY_TARGET, POLICY_DENOMINATOR
        elif any(shard.completed_q_samples < shard.samples for shard in window.shards):
            policy_target, policy_denominator = "mixed", "per_sample"
        else:
            policy_target, policy_denominator = GUMBEL_POLICY_TARGET, GUMBEL_POLICY_DENOMINATOR
        checkpoint = {
            "schema": "vgo.raster-policy-value.v1",
            **self._model_metadata,
            "state_dict": final_state,
            "optimizer_state_dict": final_optimizer_state,
            "parent_checkpoint": parent_checkpoint,
            "parent_checkpoint_sha256": parent_checkpoint_digest,
            "replay_sources": list(window.sources),
            "policy_target": policy_target,
            "policy_denominator": policy_denominator,
        }
        _atomic_torch_save(checkpoint, output)

        self.current_checkpoint = output
        self._current_checkpoint_signature = _checkpoint_signature(output)
        self._current_checkpoint_digest = file_sha256(output)
        self.updates += 1
        corrected_samples = sum(shard.corrected_samples for shard in window.shards)
        report = {
            "schema": "vgo.training-run.v3",
            "datasets": list(window.sources),
            "dataset_digests": [shard.digest for shard in window.shards],
            "checkpoint": str(output),
            "checkpoint_sha256": self._current_checkpoint_digest,
            "parent_checkpoint": parent_checkpoint,
            "parent_checkpoint_sha256": parent_checkpoint_digest,
            "device": str(self._device),
            "precision": (
                config.precision
                if self._device.type == "cuda"
                else "float32"
            ),
            "samples": window.samples,
            "training_samples": split.training.samples,
            "validation_samples": split.validation_samples,
            "shape": [
                window.samples,
                window.channels,
                window.height,
                window.width,
            ],
            "parameters": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "epochs": config.epochs,
            "training_config": asdict(config),
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "schedule": config.schedule,
            "compiled": self._compiled,
            "optimizer_restored": optimizer_restored,
            "stager_reused": stager_reused,
            "replay_cache_hits": self.replay_cache.hits - hits_before,
            "replay_cache_misses": self.replay_cache.misses - misses_before,
            "replay_spill_hits": self.replay_cache.spill_hits - spill_hits_before,
            "window_seconds": window_seconds,
            "value_weight": config.value_weight,
            "policy_target": policy_target,
            "policy_denominator": policy_denominator,
            "completed_q_samples": completed_q_samples,
            "importance_corrected_samples": corrected_samples,
            "uncorrected_samples": window.samples - corrected_samples,
            # The published weights are the final epoch's. best_* are kept as
            # diagnostics: selection_regret is how much better the best-scoring
            # epoch measured than the one actually published, and it is the
            # running estimate of how much of that gap is noise. On a validation
            # set large enough for selection to mean something, best_epoch would
            # concentrate near the end and this would go to roughly zero.
            "published_epoch": "final",
            "selection_metric": "policy_kl + value_mse",
            "selection_regret": (
                selection_score(final_validation_metrics) - best_score
            ),
            "wall_seconds": time.perf_counter() - update_started,
            "optimization_seconds": optimization_seconds,
            "best_epoch": best_epoch,
            "initial_training": initial_training,
            "initial_validation": initial_validation,
            "best_validation": best,
            "final_training": final_training,
            "final_validation": final_validation,
        }
        report_path = output.with_suffix(output.suffix + ".json")
        atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
        # The service keeps weights, Adam moments, and staging buffers resident,
        # but no completed update needs parameter gradients or transient
        # activation blocks. Release those before the coordinator publishes the
        # response so an overlapping TensorRT actor can reclaim the headroom.
        self.optimizer.zero_grad(set_to_none=True)
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        return report

    def status(self) -> dict[str, object]:
        metadata = None if self._model_metadata is None else dict(self._model_metadata)
        return {
            "schema": "vgo.learner.status.v1",
            "updates": self.updates,
            "current_checkpoint": (
                None if self.current_checkpoint is None else str(self.current_checkpoint)
            ),
            "current_checkpoint_sha256": self._current_checkpoint_digest,
            "model": metadata,
            "device": None if self._device is None else str(self._device),
            "compiled": self._compiled,
            "replay_cache": self.replay_cache.status(),
        }

    def close(self) -> None:
        if self._closed:
            return
        if self._stager is not None:
            self._stager.close()
        self._closed = True
