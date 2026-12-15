from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterable
import hashlib
import json
import struct

import subprocess

if TYPE_CHECKING:
    from .packed_states import PackedStates
    from .packed_policy import PackedOwnership, PackedPolicy
import tempfile

import numpy as np
import torch

from .short_term_value import shard_short_term_values


MAGIC = b"VGODATA1"
VERSION = 2
REPLAY_MAGIC = b"VGORPLY1"
# v1: state, policy, mask, value, ...
# v2: inserts per-cell visits + beta after the mask
# v3: inserts per-cell u32 proposal multiplicities immediately after beta
#
# Older records synthesize unavailable fields so replay windows can span schema
# versions. REPLAY_VERSION is the version the current generator writes.
REPLAY_VERSION = 8
COMPLETED_Q_REPLAY_VERSION = 9
REPLAY_VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8, COMPLETED_Q_REPLAY_VERSION)

# v4 stores the position and a sparse policy instead of a rendered raster.
# These capacities are the writer's, in crates/vgo-selfplay/src/replay_stream.rs,
# and a mismatch silently misparses every record -- the size check in
# _load_replay_v4 is what catches it.
V4_STONE_CAPACITY = 128
V4_POLICY_CAPACITY = 64
# v6 doubles the policy slots. Search at 1600 simulations touches more distinct
# cells per position than 64 -- measured 81 -- and the record pads to a fixed
# capacity, so deeper search needs a wider one. Reading stays version-dependent
# so v4 and v5 shards keep loading unchanged.
V6_POLICY_CAPACITY = 128


def policy_capacity(version: int) -> int:
    """Policy slots per record for a replay version.

    v7 shards carry their own capacity in the header and never reach here; this
    covers v4 through v6, whose capacity was a constant the writer and reader
    had to keep in sync by hand.
    """
    return V6_POLICY_CAPACITY if version >= 6 else V4_POLICY_CAPACITY


CHANNEL_COUNT = 10

# Built by `cargo build --release -p vgo-raster`.

# Raster kind -> how many planes it writes. Mirrors `RasterKind::channels` in
# crates/vgo-raster/src/lib.rs, which is the source of truth.
RASTER_CHANNELS = {
    "semantic": 12,
    "compact": 5,
    "compact-radius": 7,
    "compact-connected": 9,
    "compact-links": 11,
    "compact-split": 11,
    "compact-safe": 9,
    "compact-permanent": 9,
}

# The reverse, for shards loaded without a configured kind.
#
# This is a legacy convenience, not a lookup to extend. A shard stores positions
# rather than pictures, so which raster to render is a training-time choice and
# belongs to the model -- the header's channel count records what *generation*
# happened to be configured with, which is a different question and stopped
# being a usable proxy the moment two layouts shared a width (two six-plane
# layouts once differed only in the capture predicate),
# so nothing here can tell them apart, and nothing should try: pass the kind.
_LEGACY_KIND_BY_CHANNELS = {5: "compact", 12: "semantic"}

_RUST_RENDERER = (
    Path(__file__).resolve().parents[2] / "target/release/vgo-render-shard"
)
# Renders straight into the packed planes instead of dense f32. At 256x256x7
# that is 152 KB per sample crossing the process boundary rather than 1.75 MB,
# and the dense form is never built at all -- it existed only to be packed and
# dropped. Byte-identical to `pack()` on the dense render; see
# tests/test_pack_shard.py.
_RUST_PACKER = (
    Path(__file__).resolve().parents[2] / "target/release/vgo-pack-shard"
)
HEADER = struct.Struct("<8s6I")
# v7 appends the shard's policy capacity, so the record size is a property of
# the file rather than of the reader's version table. Widening is a run-level
# choice now -- 227 draws touch ~151 cells and 453 touch ~214 -- and a single
# constant would have to be sized for the widest run anyone might make, padding
# every other shard to match. Older headers stop at HEADER.size and take their
# capacity from `policy_capacity()`.
HEADER_V7 = struct.Struct("<8s7I")
# v8 adds the stone capacity, for the same reason v7 added the policy capacity:
# a board mix spanning 18 to 50 units holds anywhere from 74 to ~540 stones, and
# one global constant would pad every small-board shard to the largest.
HEADER_V8 = struct.Struct("<8s8I")


@dataclass(frozen=True)
class SparsePolicy:
    """Touched cells only, in the shard's own layout.

    A record stores at most `V4_POLICY_CAPACITY` (64) cells, but the dense
    tensor is `policy_size` wide -- 16385 at policy resolution 128. Expanding at
    load time costs 24 GB of a 39 GB replay window, all of it zeros, which is
    what caps the window and therefore how many independent game outcomes
    training can see at once. Held sparse here and expanded per batch instead.
    """

    indices: torch.Tensor      # (samples, capacity) int64, valid where < counts
    policies: torch.Tensor     # (samples, capacity) float32
    visits: torch.Tensor
    betas: torch.Tensor
    proposal_counts: torch.Tensor
    counts: torch.Tensor       # (samples,) int64: live cells per sample
    policy_size: int

    def expand(self, rows: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Dense policy, mask, visits, beta and proposals for `rows`."""
        picked = self.counts[rows]
        slot = torch.arange(self.indices.shape[1]).unsqueeze(0)
        live = slot < picked.unsqueeze(1)
        size = (rows.numel(), self.policy_size)
        columns = self.indices[rows]
        # Park dead slots on a scratch column so one scatter handles the whole
        # batch; the column is dropped before returning.
        scratch = torch.where(live, columns, torch.full_like(columns, self.policy_size))
        dense = []
        for source in (self.policies, self.visits, self.betas):
            out = torch.zeros(size[0], size[1] + 1, dtype=torch.float32)
            out.scatter_(1, scratch, torch.where(live, source[rows], torch.zeros(())))
            dense.append(out[:, : self.policy_size])
        mask = torch.zeros(size[0], size[1] + 1, dtype=torch.float32)
        mask.scatter_(1, scratch, live.float())
        counts_dense = torch.zeros(size[0], size[1] + 1, dtype=torch.float32)
        counts_dense.scatter_(
            1, scratch, torch.where(live, self.proposal_counts[rows], torch.zeros(()))
        )
        return (
            dense[0],
            mask[:, : self.policy_size],
            dense[1],
            dense[2],
            counts_dense[:, : self.policy_size],
        )


@dataclass(frozen=True)
class RasterDataset:
    states: torch.Tensor
    policies: torch.Tensor
    policy_masks: torch.Tensor
    # Raw MCTS visit counts, coarse->fine sampling probabilities (beta), and raw
    # cumulative proposal multiplicities per cell. Legacy/v1 shards proxy visits
    # with the policy; pre-v3 shards synthesize zero proposal counts.
    visits: torch.Tensor
    betas: torch.Tensor
    proposal_counts: torch.Tensor
    values: torch.Tensor
    selected_actions: torch.Tensor
    game_ids: torch.Tensor
    plies: torch.Tensor
    seeds: torch.Tensor
    height: int
    width: int
    sources: tuple[str, ...]
    # The same policy targets in the shard's own sparse layout. The dense
    # tensors above stay for callers that want a whole shard at once; the
    # replay window holds only this, which is 254x smaller.
    sparse: "SparsePolicy | None" = None
    # Rows whose stored policy is completed-Q, conditional on their policy mask.
    completed_q: torch.Tensor | None = None
    # Final-board ownership per sample, mover-relative, flattened to
    # policy_resolution**2. None for shards written before `final_stones`
    # existed, which the loss masks rather than treating as "nobody owns it".
    ownerships: "torch.Tensor | None" = None
    # Set when the shard was rendered straight into packed planes, which is the
    # normal path for a configured raster kind. `states` is then an empty view
    # kept for its dtype and channel count, exactly as after `_pack_states`.
    packed_states: "PackedStates | None" = None
    # Short-term value targets, `[samples, len(HORIZONS)]`, mover-relative; NaN
    # rows for games without recorded root values, None for a shard with no
    # sidecar. See vgo_training/short_term_value.py.
    short_term_values: "torch.Tensor | None" = None

    @property
    def samples(self) -> int:
        if self.packed_states is not None:
            return self.packed_states.samples
        return self.states.shape[0]

    @property
    def channels(self) -> int:
        if self.packed_states is not None:
            return self.packed_states.channels
        return self.states.shape[1]


@dataclass(frozen=True)
class PreparedRasterDataset:
    """Training tensors after raw replay policy supervision has been consumed."""

    states: torch.Tensor
    policies: torch.Tensor
    policy_masks: torch.Tensor
    values: torch.Tensor
    height: int
    width: int
    sources: tuple[str, ...]
    # Carried from the raw dataset. None when no shard in the window had a
    # `final_stones` sidecar, which the ownership loss masks rather than
    # training on as "nobody owns anything".
    ownerships: "torch.Tensor | None" = None
    # The same states in packed form, set by the replay cache when the layout
    # allows it. A cached shard stays resident for every update its window
    # spans, so packing here is what bounds the window's memory. `states` then
    # holds an empty view kept for its dtype and channel count, and callers
    # wanting rows expand this instead. See vgo_training/packed_states.py.
    packed_states: "PackedStates | None" = None
    # Policy targets and legal masks, compactly. Once states are packed and
    # ownership released these are the whole window: measured on a real shard,
    # 65,540 bytes of dense float32 target that is 99.67% zeros, plus 16,385
    # bytes of mask held one byte per bit. `policies` and `policy_masks` then
    # keep empty views for their shapes, and callers wanting rows expand this.
    # See vgo_training/packed_policy.py.
    packed_policy: "PackedPolicy | None" = None
    # Ownership at one bit per cell, 2 KB a sample against 16 KB as int8. When
    # set, `ownerships` is an empty view, so `ownerships is None` still means
    # "this shard has no targets". See vgo_training/packed_policy.py.
    packed_ownership: "PackedOwnership | None" = None
    # Carried from the raw dataset, as `ownerships` is.
    short_term_values: "torch.Tensor | None" = None

    @property
    def samples(self) -> int:
        if self.packed_states is not None:
            return self.packed_states.samples
        return self.states.shape[0]

    @property
    def channels(self) -> int:
        if self.packed_states is not None:
            return self.packed_states.channels
        return self.states.shape[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_header(
    path: Path,
) -> tuple[bytes, int, int, int, int, int, int, int, int]:
    """Header fields, with the policy and stone capacities last.

    Pre-v7 headers do not carry a capacity, so it is filled in from the version
    table and the tuple keeps one shape for every caller.
    """
    with path.open("rb") as stream:
        header = stream.read(HEADER_V8.size)
    if len(header) < HEADER.size:
        raise ValueError("dataset header is truncated")
    magic, version, samples, channels, height, width, policy_size = HEADER.unpack(
        header[: HEADER.size]
    )
    capacity = 0
    stone_capacity = V4_STONE_CAPACITY
    if magic == REPLAY_MAGIC and version >= 7:
        if len(header) < HEADER_V7.size:
            raise ValueError("v7 dataset header is truncated")
        capacity = HEADER_V7.unpack(header[: HEADER_V7.size])[-1]
        if capacity == 0:
            raise ValueError("v7 header declares a zero policy capacity")
    if magic == REPLAY_MAGIC and version >= 8:
        if len(header) != HEADER_V8.size:
            raise ValueError("v8 dataset header is truncated")
        stone_capacity = HEADER_V8.unpack(header)[-1]
        if stone_capacity == 0:
            raise ValueError("v8 header declares a zero stone capacity")
    if magic not in (MAGIC, REPLAY_MAGIC):
        raise ValueError(f"unexpected dataset magic: {magic!r}")
    if magic == MAGIC:
        if version != VERSION:
            raise ValueError(f"unsupported dataset version: {version}")
    elif version not in REPLAY_VERSIONS:
        raise ValueError(f"unsupported replay version: {version}")
    if samples == 0 or channels == 0 or height == 0 or width == 0:
        raise ValueError("dataset dimensions must be positive")
    # The placement grid may be coarser than the render raster, so policy_size
    # need not equal raster pixels. When it does not, the placement grid must be
    # square (the decoupled grid is always `policy_resolution^2 + 1`) and no
    # finer than the raster it is pooled from.
    placement_cells = policy_size - 1
    if placement_cells <= 0:
        raise ValueError("policy size must include at least one placement cell plus pass")
    if placement_cells != height * width:
        side = round(placement_cells**0.5)
        if side * side != placement_cells:
            raise ValueError(
                "decoupled policy size must be a square placement grid plus pass"
            )
        if side > min(height, width):
            raise ValueError("placement grid must not exceed the raster resolution")
    return (
        magic,
        version,
        samples,
        channels,
        height,
        width,
        policy_size,
        capacity or policy_capacity(version),
        stone_capacity,
    )


def _validate_manifest(path: Path) -> None:
    manifest_path = path.with_name("manifest.json")
    if not manifest_path.exists():
        raise ValueError("replay shard is incomplete: manifest.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "vgo.replay-shard.v1":
        raise ValueError(f"unsupported replay manifest: {manifest.get('schema')!r}")
    expected = manifest.get("dataset_sha256")
    actual = file_sha256(path)
    if expected != actual:
        raise ValueError(f"replay checksum mismatch: expected {expected}, got {actual}")


def _load_legacy(
    path: Path,
    samples: int,
    channels: int,
    height: int,
    width: int,
    policy_size: int,
) -> tuple[np.ndarray, ...]:
    state_size = channels * height * width
    record_size = state_size + 2 * policy_size + 1
    expected_bytes = HEADER.size + samples * record_size * np.dtype("<f4").itemsize
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"dataset size mismatch: expected {expected_bytes}, got {path.stat().st_size}"
        )
    records = np.memmap(
        path,
        dtype="<f4",
        mode="r",
        offset=HEADER.size,
        shape=(samples, record_size),
    )
    states = np.array(records[:, :state_size], copy=True)
    policies = np.array(records[:, state_size : state_size + policy_size], copy=True)
    masks = np.array(
        records[:, state_size + policy_size : state_size + 2 * policy_size], copy=True
    )
    values = np.array(records[:, -1], copy=True)
    selected = np.full(samples, -1, dtype=np.int64)
    zeros = np.zeros(samples, dtype=np.int64)
    # legacy datasets carry no raw visits/beta: proxy visits with the policy.
    visits = policies.copy()
    beta = np.zeros_like(policies)
    proposal_counts = np.zeros_like(policies, dtype=np.uint32)
    return (
        states,
        # Legacy shards have no sparse cell list; the window falls back to the
        # dense tensors for them.
        None,
        None,
        policies,
        masks,
        visits,
        beta,
        proposal_counts,
        values,
        selected,
        zeros,
        zeros.copy(),
        zeros.copy(),
        None,
    )


def _render_states(
    path: Path,
    records: np.ndarray,
    channels: int,
    height: int,
    width: int,
    raster_kind: str | None = None,
) -> np.ndarray:
    """Renders a shard's positions, preferring the Rust rasterizer.

    `rasterize_records` below is a hand-kept NumPy port of `rasterize_into`.
    That was affordable while every channel was a closed-form function of
    stone distances. It stopped being so once `settled` arrived: it is a
    radial contour solve over the legal set, and a second implementation of
    that geometry would have to agree exactly, which is the drift the position
    format exists to remove.

    So when the Rust renderer is available and the caller wants channels the
    port does not implement, shell out to it. The port still serves the ten
    channels it was written for, which keeps older runs loading unchanged.

    A configured `raster_kind` always takes the Rust path, even at ten channels.
    The port renders a layout no `RasterKind` produces any more -- the semantic
    raster is twelve planes now -- so `CHANNEL_COUNT` here is the port's own
    capability rather than a kind, and matching it is not a reason to prefer it
    over the layout the caller asked for.
    """
    if raster_kind is None:
        if channels == CHANNEL_COUNT:
            return rasterize_records(records, channels, height, width)
        raster_kind = _LEGACY_KIND_BY_CHANNELS.get(channels)
        if raster_kind is None:
            raise ValueError(
                f"no raster kind was configured and {channels} channels does not "
                "identify one; pass raster_kind"
            )
    binary = _RUST_RENDERER
    if not binary.exists():
        raise ValueError(
            f"{channels} channels needs the Rust rasterizer at {binary}; "
            "build it with "
            "`cargo build --release -p vgo-raster`"
        )
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "rasters.bin"
        completed = subprocess.run(
            [
                str(binary),
                str(path),
                str(destination),
                str(width),
                raster_kind,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        produced = completed.stdout.split()
        if len(produced) != 3 or int(produced[1]) != channels:
            raise ValueError(
                f"renderer produced {completed.stdout.strip()!r}, expected "
                f"{len(records)} {channels} {width}"
            )
        return np.fromfile(destination, dtype="<f4").reshape(
            len(records), channels, height, width
        )


def rasterize_records(
    records: np.ndarray, channels: int, height: int, width: int
) -> np.ndarray:
    """Renders v4 positions into semantic rasters.

    A port of `rasterize_into` in `crates/vgo-raster/src/lib.rs`, vectorized over
    samples and pixels. The two must agree exactly: generation feeds the model
    from the Rust path and training feeds it from here, so any divergence is a
    train/serve skew that no test downstream of this would catch. See
    `tests/test_dataset.py::rasterization_matches_the_rust_reference`.

    Distances are accumulated squared, as in the Rust, so the two take square
    roots at the same points and round identically.
    """
    if channels != CHANNEL_COUNT:
        raise ValueError(
            f"v4 shards render {CHANNEL_COUNT} semantic channels, header says {channels}"
        )
    samples = records.shape[0]
    # Pixel centres, matching the Rust's (index + 0.5) / extent.
    ys = (np.arange(height, dtype=np.float64) + 0.5) / height
    xs = (np.arange(width, dtype=np.float64) + 0.5) / width
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    grid_x = grid_x.reshape(-1)
    grid_y = grid_y.reshape(-1)

    radius = np.asarray(records["radius"], dtype=np.float64)
    to_move = np.asarray(records["to_move"], dtype=np.uint8)
    passes = np.asarray(records["consecutive_passes"], dtype=np.uint32)
    counts = np.asarray(records["stone_count"], dtype=np.int64)
    stone_x = np.asarray(records["stones"]["x"], dtype=np.float64)
    stone_y = np.asarray(records["stones"]["y"], dtype=np.float64)
    stone_c = np.asarray(records["stones"]["color"], dtype=np.uint8)

    out = np.zeros((samples, CHANNEL_COUNT, height * width), dtype=np.float32)
    infinity = np.float64(np.inf)
    empty = np.full(grid_x.shape, infinity)
    for index in range(samples):
        # Slice to the live stones before computing anything. Records pad to
        # V4_STONE_CAPACITY, and a typical position fills ~30 of 128 slots, so
        # working at capacity spends most of the time on padding -- measured at
        # 47.9 ms against 2.9 ms for the same block over live stones only.
        #
        # One sample at a time rather than one array over all of them: stones x
        # pixels is already several megabytes, and samples x stones x pixels at
        # 128x128 would be tens of gigabytes.
        count = int(counts[index])
        if count:
            sx = stone_x[index, :count]
            sy = stone_y[index, :count]
            dx = grid_x[None, :] - sx[:, None]
            dy = grid_y[None, :] - sy[:, None]
            square = dx * dx + dy * dy

            current_mask = stone_c[index, :count] == to_move[index]
            current_square = (
                square[current_mask].min(axis=0) if current_mask.any() else empty
            )
            opponent_square = (
                square[~current_mask].min(axis=0) if (~current_mask).any() else empty
            )
            if count >= 2:
                # Only the two smallest are needed, so partition rather than sort.
                partitioned = np.partition(square, 1, axis=0)
                nearest_square = partitioned[0]
                second_square = partitioned[1]
            else:
                nearest_square = square[0]
                second_square = empty
        else:
            current_square = empty
            opponent_square = empty
            nearest_square = empty
            second_square = empty

        r = radius[index]
        current_distance = np.sqrt(current_square)
        opponent_distance = np.sqrt(opponent_square)
        nearest = np.sqrt(nearest_square)
        second = np.sqrt(second_square)
        scale = max(4.0 * r, np.finfo(np.float64).eps)

        out[index, 0] = (current_distance <= r).astype(np.float32)
        out[index, 1] = (opponent_distance <= r).astype(np.float32)
        # ownership(): nearer side takes the cell, a tie splits it, and neither
        # owns a cell when the board is empty.
        both_infinite = ~np.isfinite(current_distance) & ~np.isfinite(opponent_distance)
        current_area = np.where(current_distance < opponent_distance, 1.0, 0.0)
        opponent_area = np.where(opponent_distance < current_distance, 1.0, 0.0)
        tie = (current_distance == opponent_distance) & ~both_infinite
        current_area = np.where(tie, 0.5, current_area)
        opponent_area = np.where(tie, 0.5, opponent_area)
        out[index, 2] = current_area
        out[index, 3] = opponent_area
        out[index, 4] = np.where(
            np.isfinite(current_distance), np.clip(current_distance / scale, 0.0, 1.0), 1.0
        )
        out[index, 5] = np.where(
            np.isfinite(opponent_distance), np.clip(opponent_distance / scale, 0.0, 1.0), 1.0
        )
        # second - nearest is inf - inf on an empty board; isfinite discards it,
        # but compute it under errstate so the warning does not train readers to
        # ignore warnings.
        with np.errstate(invalid="ignore"):
            ridge = np.clip(1.0 - (second - nearest) / r, 0.0, 1.0)
        out[index, 6] = np.where(np.isfinite(second), ridge, 0.0)
        board_clearance = np.minimum(
            np.minimum(grid_x - r, 1.0 - r - grid_x),
            np.minimum(grid_y - r, 1.0 - r - grid_y),
        )
        stone_clearance = np.where(np.isfinite(nearest), nearest - 2.0 * r, infinity)
        out[index, 7] = np.clip(
            np.minimum(board_clearance, stone_clearance) / r, -1.0, 1.0
        )
        out[index, 8] = 2.0 * r
        out[index, 9] = 1.0 if passes[index] > 0 else 0.0

    return out.reshape(samples, CHANNEL_COUNT * height * width)


def _v4_record_dtype(
    policy_size: int,
    version: int = REPLAY_VERSION,
    capacity: int | None = None,
    stone_capacity: int | None = None,
) -> np.dtype:
    """Fixed-size v4 record: position, sparse policy, scalars.

    Both variable-length parts pad to a capacity so records stay memory-mappable;
    the live counts precede them. Capacities are the writer's, in
    `crates/vgo-selfplay/src/replay_stream.rs`, and must match exactly.
    """
    return np.dtype(
        [
            ("radius", "<f8"),
            *(
                # v5 onward. Part of the position: the same stones under
                # different komi have different winners, so a v4 shard read
                # with this field would misparse every record after it.
                [("komi", "<f8")] if version >= 5 else []
            ),
            ("to_move", "u1"),
            ("consecutive_passes", "<u4"),
            ("phase", "u1"),
            ("stone_count", "<u4"),
            (
                "stones",
                np.dtype([("x", "<f8"), ("y", "<f8"), ("color", "u1")]),
                (stone_capacity or V4_STONE_CAPACITY,),
            ),
            ("touched", "<u4"),
            (
                "cells",
                # v7 repacks the cell from 20 bytes to 12 and drops `policy`,
                # which is exactly `visits / sum(visits)` -- verified to 0.0
                # across 13,877 rows including every pass entry -- so the reader
                # derives it. `index` fits u16 against a 16,385-cell grid;
                # `proposal_counts` needs u16 because a concentrated cell took
                # 92 of 96 draws and that scales with the budget; `visits` stays
                # u32 so the simulation count is not capped at 65,535.
                np.dtype(
                    [
                        ("index", "<u2"),
                        ("visits", "<u4"),
                        ("beta", "<f4"),
                        ("proposal_counts", "<u2"),
                        *(
                            [("policy", "<f4")]
                            if version == COMPLETED_Q_REPLAY_VERSION
                            else []
                        ),
                    ]
                    if version >= 7
                    else [
                        ("index", "<u4"),
                        ("policy", "<f4"),
                        ("visits", "<f4"),
                        ("beta", "<f4"),
                        ("proposal_counts", "<u4"),
                    ]
                ),
                (capacity if version >= 7 and capacity else policy_capacity(version),),
            ),
            ("value", "<f4"),
            ("selected_action", "<u4"),
            ("game", "<u8"),
            ("ply", "<u4"),
            ("seed", "<u8"),
        ],
        align=False,
    )


def _expand_sparse_policy(
    records: np.ndarray, samples: int, policy_size: int
) -> tuple[np.ndarray, ...]:
    """Scatter the touched cells back into dense per-sample arrays.

    The mask is not stored: presence in the sparse list is the mask, so a cell
    absent from a record's list has zero policy, visits, beta, and proposals.
    """
    policies = np.zeros((samples, policy_size), dtype=np.float32)
    masks = np.zeros((samples, policy_size), dtype=np.float32)
    visits = np.zeros((samples, policy_size), dtype=np.float32)
    beta = np.zeros((samples, policy_size), dtype=np.float32)
    proposal_counts = np.zeros((samples, policy_size), dtype=np.uint32)

    counts = np.asarray(records["touched"], dtype=np.int64)
    cells = records["cells"]
    # The dtype was built for this shard, so its width is the capacity -- v4/v5
    # hold 64, v6 holds 128, and v7 holds whatever its header declared.
    capacity = cells.shape[1]
    if int(counts.max(initial=0)) > capacity:
        raise ValueError("replay record claims more touched cells than the capacity")
    # One flat scatter rather than a per-sample loop: build the row index for
    # every live cell, then index once.
    slot = np.arange(capacity, dtype=np.int64)[None, :]
    live = slot < counts[:, None]
    rows = np.broadcast_to(
        np.arange(samples, dtype=np.int64)[:, None], live.shape
    )[live]
    columns = np.asarray(cells["index"], dtype=np.int64)[live]
    if columns.size and int(columns.max()) >= policy_size:
        raise ValueError("replay cell index is outside the policy tensor")
    masks[rows, columns] = 1.0
    visits[rows, columns] = np.asarray(cells["visits"])[live]
    if "policy" in (cells.dtype.names or ()):
        policies[rows, columns] = np.asarray(cells["policy"])[live]
    else:
        # v7 does not store the policy: it is the visit distribution, and
        # keeping both meant four redundant bytes in every cell. Rows whose
        # visits are all zero stay zero rather than dividing by it.
        totals = visits.sum(axis=1, keepdims=True)
        np.divide(visits, totals, out=policies, where=totals > 0)
    beta[rows, columns] = np.asarray(cells["beta"])[live]
    proposal_counts[rows, columns] = np.asarray(cells["proposal_counts"])[live]
    return policies, masks, visits, beta, proposal_counts


def header_size(version: int) -> int:
    """Bytes before the first record.

    v7 appended the policy capacity, so its header is one u32 longer. Reading a
    v7 shard at the old offset shifts every record by four bytes and fails as a
    size mismatch, which is the good outcome -- but only because the length
    check runs first.
    """
    if version >= 8:
        return HEADER_V8.size
    return HEADER_V7.size if version >= 7 else HEADER.size


def _sparse_policies(cells: np.ndarray) -> np.ndarray:
    """Per-cell policy for a sparse block, stored or derived.

    v7 records the visit counts and nothing else, because the policy was exactly
    their normalisation -- confirmed to 0.0 across 13,877 rows. Rows with no
    visits normalise to zero rather than dividing by it; a search that recorded
    no visits has no distribution to express.
    """
    names = cells.dtype.names or ()
    if "policy" in names:
        return cells["policy"].astype(np.float32)
    visits = cells["visits"].astype(np.float32)
    totals = visits.sum(axis=1, keepdims=True)
    out = np.zeros_like(visits)
    np.divide(visits, totals, out=out, where=totals > 0)
    return out


def _packed_states(
    path: Path, resolution: int, raster_kind: str
) -> "PackedStates | None":
    """Render a shard directly into packed planes, or None if it cannot.

    Returns None when the binary is missing or the layout has no packing
    classification, so the caller falls back to the dense path rather than
    failing. A shard that *should* pack but does not -- a plane that stopped
    being binary, say -- makes the packer exit non-zero, which is also a
    fallback rather than a crash: the dense path then re-derives the same
    answer and `pack()` reports the mismatch properly.
    """
    from .packed_states import PackedStates, _LAYOUTS

    if not _RUST_PACKER.exists():
        return None
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / "packed.bin"
        try:
            subprocess.run(
                [str(_RUST_PACKER), str(path), str(destination), str(resolution),
                 raster_kind],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError:
            return None
        raw = destination.read_bytes()
    if len(raw) < 36 or raw[:8] != b"VGOPACK1":
        return None
    samples, channels, height, width, binary, continuous, scalar = struct.unpack(
        "<7I", raw[8:36]
    )
    layout = _LAYOUTS.get(channels)
    if layout is None or (len(layout.binary), len(layout.continuous), len(layout.scalar)) != (
        binary, continuous, scalar
    ):
        return None
    pixels = height * width
    bit_bytes = -(-pixels // 8)
    at = 36
    bits = np.frombuffer(raw, np.uint8, samples * binary * bit_bytes, at)
    at += samples * binary * bit_bytes
    cont = np.frombuffer(raw, "<f2", samples * continuous * pixels, at)
    at += samples * continuous * pixels * 2
    scal = np.frombuffer(raw, "<f2", samples * scalar, at)
    at += samples * scalar * 2
    if at != len(raw):
        raise ValueError(f"packed shard is {len(raw)} bytes, expected {at}")
    # Copied off the mapping: `raw` is a transient temp file's contents and the
    # window keeps these for the life of the shard.
    return PackedStates(
        bits=torch.from_numpy(bits.reshape(samples, binary, bit_bytes).copy()),
        continuous=torch.from_numpy(
            cont.reshape(samples, continuous, height, width).copy()
        ),
        scalars=torch.from_numpy(scal.reshape(samples, scalar).copy()),
        height=height,
        width=width,
        layout=layout,
    )


def _load_replay_v4(
    path: Path,
    samples: int,
    channels: int,
    height: int,
    width: int,
    policy_size: int,
    version: int = REPLAY_VERSION,
    raster_kind: str | None = None,
    capacity: int | None = None,
    stone_capacity: int | None = None,
) -> tuple[np.ndarray, ...]:
    """Loads a position shard, rendering each state at load time.

    v4 stores the position rather than a picture of it, so the raster is
    produced here and the layout is a training-time choice rather than a
    property of the data -- see docs/reference/POSITION_SHARDS.md.
    """
    record_dtype = _v4_record_dtype(policy_size, version, capacity, stone_capacity)
    expected_bytes = header_size(version) + samples * record_dtype.itemsize
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"replay size mismatch: expected {expected_bytes}, got {path.stat().st_size}"
        )
    records = np.memmap(
        path, dtype=record_dtype, mode="r", offset=header_size(version), shape=(samples,)
    )
    if int(np.asarray(records["stone_count"]).max(initial=0)) > (
        stone_capacity or V4_STONE_CAPACITY
    ):
        raise ValueError("replay record claims more stones than the capacity")

    # Pack in the renderer when we can. The dense raster exists only to be
    # packed and dropped, so building it costs 11.8x the bytes for nothing; the
    # fallback stays for layouts the packer has no classification for.
    packed = _packed_states(path, width, raster_kind) if raster_kind else None
    if packed is None:
        states = _render_states(path, records, channels, height, width, raster_kind)
    else:
        # An empty view, kept for its dtype and channel count -- the same shape
        # `_pack_states` leaves behind when packing happens after the fact.
        states = np.zeros((0, channels, height, width), dtype=np.float32)
    policies, masks, visits, beta, proposal_counts = _expand_sparse_policy(
        records, samples, policy_size
    )
    # The sparse cells as stored, copied off the memmap so the dataset does not
    # pin the file. This is what the replay window keeps.
    sparse_cells = np.array(records["cells"], copy=True)
    sparse_counts = np.array(records["touched"], copy=True)
    return (
        states,
        sparse_cells,
        sparse_counts,
        policies,
        masks,
        visits,
        beta,
        proposal_counts,
        np.array(records["value"], copy=True),
        np.array(records["selected_action"], copy=True).astype(np.int64),
        np.array(records["game"], copy=True).astype(np.int64),
        np.array(records["ply"], copy=True).astype(np.int64),
        np.array(records["seed"], copy=True).astype(np.int64),
        packed,
    )


def _load_replay(
    path: Path,
    version: int,
    samples: int,
    channels: int,
    height: int,
    width: int,
    policy_size: int,
) -> tuple[np.ndarray, ...]:
    state_size = channels * height * width
    fields = [
        ("state", "<f4", (state_size,)),
        ("policy", "<f4", (policy_size,)),
        ("mask", "<f4", (policy_size,)),
    ]
    if version >= 2:
        fields += [
            ("visits", "<f4", (policy_size,)),
            ("beta", "<f4", (policy_size,)),
        ]
    if version >= 3:
        fields.append(("proposal_counts", "<u4", (policy_size,)))
    fields += [
        ("value", "<f4"),
        ("selected_action", "<u4"),
        ("game", "<u8"),
        ("ply", "<u4"),
        ("seed", "<u8"),
    ]
    record_dtype = np.dtype(fields, align=False)
    expected_bytes = header_size(version) + samples * record_dtype.itemsize
    if path.stat().st_size != expected_bytes:
        raise ValueError(
            f"replay size mismatch: expected {expected_bytes}, got {path.stat().st_size}"
        )
    records = np.memmap(
        path,
        dtype=record_dtype,
        mode="r",
        offset=header_size(version),
        shape=(samples,),
    )
    policies = np.array(records["policy"], copy=True)
    masks = np.array(records["mask"], copy=True)
    if version >= 2:
        visits = np.array(records["visits"], copy=True)
        beta = np.array(records["beta"], copy=True)
    else:
        # v1 has no raw visits/beta: the normalized policy is the best proxy for
        # visit share, and beta is zero (no factored sampling was recorded).
        visits = policies.copy()
        beta = np.zeros_like(policies)
    if version >= 3:
        proposal_counts = np.array(records["proposal_counts"], copy=True)
    else:
        proposal_counts = np.zeros_like(policies, dtype=np.uint32)
    return (
        np.array(records["state"], copy=True),
        None,
        None,
        policies,
        masks,
        visits,
        beta,
        proposal_counts,
        np.array(records["value"], copy=True),
        np.array(records["selected_action"], copy=True).astype(np.int64),
        np.array(records["game"], copy=True).astype(np.int64),
        np.array(records["ply"], copy=True).astype(np.int64),
        np.array(records["seed"], copy=True).astype(np.int64),
        None,
    )


def _reject_stored_raster_mismatch(raster_kind: str | None, channels: int) -> None:
    """Guards the formats that really do store planes.

    v3 and legacy shards contain rendered pixels, so their channel count is a
    fact about the file rather than a choice. Asking for a different layout
    cannot be honoured and must not be silently ignored -- the caller would get
    a model fed planes it was not trained on, which is the failure this whole
    parameter exists to prevent.
    """
    if raster_kind is None:
        return
    stored = RASTER_CHANNELS[raster_kind]
    if stored != channels:
        raise ValueError(
            f"this shard stores {channels} rendered channels, so it cannot be "
            f"read as {raster_kind!r} ({stored} channels). Only position shards "
            "(v4 and later) let the raster be chosen at training time."
        )


def load_dataset(
    path: str | Path,
    *,
    raster_kind: str | None = None,
    resolution: int | None = None,
    tail_keep: float = 1.0,
) -> RasterDataset:
    """Loads a shard, rendering its positions with `raster_kind`.

    `resolution` renders at that square size instead of the one in the header,
    which records what generation ran at. Like the kind, the raster is the
    model's choice: games played at 256 train a 128 model as well as a 256 one.
    Only position shards (v4 and later) can be re-rendered.

    The raster is a **training-time choice and a property of the model**, not of
    the data: a position shard stores the game, and which planes a network reads
    is decided by whatever is being trained. Pass the kind.

    `None` falls back to reading the header's channel count, which is a legacy
    convenience for shards and tests that predate the question. It cannot be
    relied on: two layouts of equal width can mean different things.

    `tail_keep` is the share of tail plies to keep. All of them stay on disk, so
    this can change without regenerating anything.
    """
    # Checked before the file is touched: a misspelled kind is the caller's
    # mistake, and reporting it as a bad shard sends the reader to the wrong
    # place entirely.
    if raster_kind is not None and raster_kind not in RASTER_CHANNELS:
        raise ValueError(
            f"unknown raster kind {raster_kind!r}; expected one of "
            f"{sorted(RASTER_CHANNELS)}"
        )
    if resolution is not None and resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    path = Path(path).resolve(strict=True)
    (
        magic,
        version,
        samples,
        channels,
        height,
        width,
        policy_size,
        capacity,
        stone_capacity,
    ) = _read_header(path)
    if magic == REPLAY_MAGIC:
        _validate_manifest(path)
        if version >= 4:
            # The header's count describes what generation was configured with,
            # which is a different question from what this training run wants.
            if raster_kind is not None:
                channels = RASTER_CHANNELS[raster_kind]
            if resolution is not None:
                side = round((policy_size - 1) ** 0.5)
                if side > resolution:
                    raise ValueError(
                        f"a {side}x{side} policy grid cannot be pooled from a "
                        f"{resolution} raster"
                    )
                height = width = resolution
            arrays = _load_replay_v4(
                path,
                samples,
                channels,
                height,
                width,
                policy_size,
                version,
                raster_kind,
                capacity,
                stone_capacity,
            )
        else:
            if resolution is not None and resolution != height:
                raise ValueError("only position shards (v4+) can be re-rendered")
            _reject_stored_raster_mismatch(raster_kind, channels)
            arrays = _load_replay(
                path, version, samples, channels, height, width, policy_size
            )
    else:
        _reject_stored_raster_mismatch(raster_kind, channels)
        arrays = _load_legacy(path, samples, channels, height, width, policy_size)
    (
        states,
        sparse_cells,
        sparse_counts,
        policies,
        policy_masks,
        visits,
        beta,
        proposal_counts,
        values,
        selected,
        games,
        plies,
        seeds,
        packed,
    ) = arrays
    if packed is None:
        states = states.reshape(samples, channels, height, width)
    elif packed.samples != samples:
        raise ValueError(
            f"packed shard holds {packed.samples} samples, header says {samples}"
        )

    if not np.isfinite(states).all() or not np.isfinite(policies).all():
        raise ValueError("dataset contains non-finite tensors")
    # `states` is an empty view when packed, so the check above is vacuous for
    # it. The continuous plane is the only float the packer carries through, and
    # a NaN there would otherwise reach the loss unexamined.
    if packed is not None and not torch.isfinite(packed.continuous).all():
        raise ValueError("packed states contain non-finite values")
    if not np.isfinite(visits).all() or np.any(visits < 0.0):
        raise ValueError("visit counts must be finite and nonnegative")
    if not np.isfinite(beta).all() or np.any((beta < 0.0) | (beta > 1.0)):
        raise ValueError("sampling probabilities must be finite and in [0, 1]")
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1.0):
        raise ValueError("value targets must be finite and in [-1, 1]")
    if np.any(policies < 0.0) or not np.allclose(policies.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("policy targets must be probability distributions")
    if np.any((policy_masks != 0.0) & (policy_masks != 1.0)):
        raise ValueError("policy masks must be binary")
    if np.any(policy_masks.sum(axis=1) == 0.0):
        raise ValueError("every sample must expose at least one policy action")
    if np.any((policies > 0.0) & (policy_masks == 0.0)):
        raise ValueError("positive policy targets must be included in the mask")
    if np.any((visits > 0.0) & (policy_masks == 0.0)):
        raise ValueError("positive visit counts must be included in the mask")
    if np.any((beta > 0.0) & (policy_masks == 0.0)):
        raise ValueError("positive sampling probabilities must be included in the mask")
    if np.any((proposal_counts > 0) & (policy_masks == 0.0)):
        raise ValueError("positive proposal counts must be included in the mask")
    visit_totals = visits.sum(axis=1, keepdims=True)
    if np.any(visit_totals <= 0.0):
        raise ValueError("every sample must contain at least one visit")
    completed_q = magic == REPLAY_MAGIC and version == COMPLETED_Q_REPLAY_VERSION
    if not completed_q and not np.allclose(visits / visit_totals, policies, atol=1e-5):
        raise ValueError("policy targets must equal normalized visit counts")
    if np.any(beta[:, -1] != 0.0):
        raise ValueError("the deterministically enumerated pass action must have beta zero")
    if np.any(proposal_counts[:, -1] != 0):
        raise ValueError(
            "the deterministically enumerated pass action must have proposal count zero"
        )
    counted_rows = np.any(proposal_counts[:, :-1] > 0, axis=1)
    proposal_support = proposal_counts[:, :-1] > 0
    beta_support = beta[:, :-1] > 0.0
    if np.any(counted_rows[:, None] & (proposal_support != beta_support)):
        raise ValueError(
            "counted placement support must equal positive-beta placement support"
        )
    coarse_rows = np.any(beta[:, :-1] > 0.0, axis=1)
    missing_beta = (
        coarse_rows[:, None]
        & (policy_masks[:, :-1] != 0.0)
        & (beta[:, :-1] == 0.0)
    )
    if np.any(missing_beta):
        raise ValueError("coarse-sampled placement candidates must have positive beta")
    replay_actions = selected >= 0
    if np.any(selected[replay_actions] >= policy_size):
        raise ValueError("selected replay action is outside the policy tensor")
    if np.any(policy_masks[np.arange(samples)[replay_actions], selected[replay_actions]] == 0.0):
        raise ValueError("selected replay action is absent from the policy mask")

    dataset = RasterDataset(
        # Half precision. A raster is 0/1 planes and one ramp; fp16 is exact for
        # the first and keeps about three decimals of the second, which an
        # ablation could not distinguish from fp32 (2.8211 CE against 2.8441 for
        # a 256-level quantization -- but that arm lost, so the margin is where
        # fp16 sits, not below it). Halving the replay window's footprint is
        # what lets it hold sixteen shards rather than five.
        states=torch.from_numpy(states).half(),
        policies=torch.from_numpy(policies),
        policy_masks=torch.from_numpy(policy_masks).bool(),
        visits=torch.from_numpy(visits),
        betas=torch.from_numpy(beta),
        proposal_counts=torch.from_numpy(proposal_counts),
        values=torch.from_numpy(values),
        selected_actions=torch.from_numpy(selected),
        game_ids=torch.from_numpy(games),
        plies=torch.from_numpy(plies),
        seeds=torch.from_numpy(seeds),
        height=height,
        width=width,
        sources=(str(path),),
        completed_q=torch.ones(samples, dtype=torch.bool) if completed_q else None,
        packed_states=packed,
        ownerships=(
            None
            if (own := shard_ownership(path, plies, int(round((policy_size - 1) ** 0.5))))
            is None
            else torch.from_numpy(own)
        ),
        short_term_values=(
            None
            if (short := shard_short_term_values(path, plies)) is None
            else torch.from_numpy(short)
        ),
        sparse=None if sparse_cells is None else SparsePolicy(
            indices=torch.from_numpy(sparse_cells["index"].astype(np.int64)),
            # v7 drops the stored policy; it is the normalised visit counts.
            policies=torch.from_numpy(_sparse_policies(sparse_cells)),
            visits=torch.from_numpy(sparse_cells["visits"].astype(np.float32)),
            betas=torch.from_numpy(sparse_cells["beta"].astype(np.float32)),
            proposal_counts=torch.from_numpy(
                sparse_cells["proposal_counts"].astype(np.float32)
            ),
            counts=torch.from_numpy(sparse_counts.astype(np.int64)),
            policy_size=policy_size,
        ),
    )
    return thin_tail(dataset, path, tail_keep)


_CONCATENATED_FIELDS = (
    "states",
    "policies",
    "policy_masks",
    "visits",
    "betas",
    "proposal_counts",
    "values",
    "selected_actions",
    "game_ids",
    "plies",
    "seeds",
)


def load_datasets(paths: Iterable[str | Path]) -> RasterDataset:
    """Concatenate replay shards without ever holding two full copies.

    `torch.cat` over a list of loaded shards allocates the whole output while
    every input is still referenced, so peak memory is twice the window. At a
    coupled 128x128 policy a shard is ~6 GB, and a five-shard window peaked at
    60 GB against 60 GB of RAM -- see the ddrnet-wide OOM. Here each shard is
    copied into a preallocated output and then dropped, so the peak is the
    window plus one shard rather than the window twice.
    """
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("at least one replay dataset is required")

    # Headers are cheap to read and give the total sample count up front, which
    # is what lets the output be allocated once.
    headers = [_read_header(Path(path).resolve(strict=True)) for path in paths]
    first_shape = headers[0][3:6]
    for header in headers[1:]:
        if header[3:6] != first_shape:
            raise ValueError("all replay datasets must have the same raster shape")
    total = sum(header[2] for header in headers)

    output: dict[str, torch.Tensor] = {}
    sources: list[str] = []
    # The sparse cells concatenate too, at 1/254 the size of the dense form.
    sparse_parts: list[SparsePolicy] = []
    ownership_parts: list[torch.Tensor] = []
    completed_q = torch.zeros(total, dtype=torch.bool)
    offset = 0
    for path in paths:
        shard = load_dataset(path)
        if not output:
            for field in _CONCATENATED_FIELDS:
                template = getattr(shard, field)
                output[field] = torch.empty(
                    (total, *template.shape[1:]), dtype=template.dtype
                )
        stop = offset + shard.samples
        for field in _CONCATENATED_FIELDS:
            output[field][offset:stop].copy_(getattr(shard, field))
        sources.extend(shard.sources)
        if shard.completed_q is not None:
            completed_q[offset:stop].copy_(shard.completed_q)
        if shard.sparse is not None:
            sparse_parts.append(shard.sparse)
        if shard.ownerships is not None:
            ownership_parts.append(shard.ownerships)
        offset = stop
        # Drop the shard before loading the next one; without this the peak is
        # the window plus every shard already consumed.
        del shard

    if offset != total:
        raise ValueError(f"expected {total} concatenated samples, wrote {offset}")

    sparse = None
    if (
        len(sparse_parts) == len(paths)
        and len({part.indices.shape[1] for part in sparse_parts}) == 1
    ):
        sparse = SparsePolicy(
            indices=torch.cat([part.indices for part in sparse_parts]),
            policies=torch.cat([part.policies for part in sparse_parts]),
            visits=torch.cat([part.visits for part in sparse_parts]),
            betas=torch.cat([part.betas for part in sparse_parts]),
            proposal_counts=torch.cat(
                [part.proposal_counts for part in sparse_parts]
            ),
            counts=torch.cat([part.counts for part in sparse_parts]),
            policy_size=sparse_parts[0].policy_size,
        )

    # Only when every shard has it: a partial stack would silently misalign
    # rows against the other tensors.
    ownerships = (
        torch.cat(ownership_parts)
        if len(ownership_parts) == len(paths) and ownership_parts
        else None
    )
    return RasterDataset(
        **output,
        height=first_shape[1],
        width=first_shape[2],
        sources=tuple(sources),
        completed_q=completed_q if completed_q.any() else None,
        sparse=sparse,
        ownerships=ownerships,
    )


def kept_rows(path: Path, plies: np.ndarray, tail_keep: float) -> np.ndarray:
    """Which rows of a shard survive thinning, from its `games.jsonl`.

    Seeded by game number, so a window holds the same rows every time it loads.
    Rows of games without tail spans all survive.
    """
    keep = np.ones(plies.shape[0], dtype=bool)
    sidecar = path.parent / "games.jsonl"
    if tail_keep >= 1.0 or not sidecar.exists():
        return keep
    for row in map(json.loads, filter(str.strip, sidecar.read_text().splitlines())):
        spans = row.get("tail_spans") or []
        if not spans:
            continue
        start, count = int(row["first_sample"]), int(row["sample_count"])
        draws = np.random.default_rng(int(row["game"])).random(int(row["plies"]) + 1)
        game_plies = plies[start : start + count]
        in_tail = np.zeros(game_plies.shape[0], dtype=bool)
        for first, end in spans:
            in_tail |= (game_plies >= first) & (game_plies < end)
        keep[start : start + count] = ~in_tail | (draws[game_plies] < tail_keep)
    return keep


def _select_rows(value, rows: torch.Tensor, samples: int):
    """`value` with `rows` kept in every per-sample tensor, however it's nested."""
    if isinstance(value, torch.Tensor):
        return value[rows] if value.ndim and value.shape[0] == samples else value
    if is_dataclass(value):
        changes = {
            field.name: _select_rows(getattr(value, field.name), rows, samples)
            for field in fields(value)
            if isinstance(getattr(value, field.name), torch.Tensor)
            or is_dataclass(getattr(value, field.name))
        }
        return replace(value, **changes)
    return value


def thin_tail(dataset: RasterDataset, path: Path, tail_keep: float) -> RasterDataset:
    keep = kept_rows(path, dataset.plies.numpy(), tail_keep)
    if keep.all():
        return dataset
    return _select_rows(dataset, torch.from_numpy(keep), dataset.samples)


def shard_ownership(path: Path, plies: np.ndarray, resolution: int) -> "np.ndarray | None":
    """Per-sample ownership targets for a shard, or None if it has no sidecar.

    One map is rendered per *game* and broadcast across that game's sample
    range: the target is the final board, which every position in a game shares.
    Rendering per position would be ~55x the work for identical rows.

    `first_sample` and `sample_count` in games.jsonl are the join, which is what
    they were written for. Games missing `final_stones` -- shards from before
    that field existed -- leave their rows zero, and the caller masks them.
    """
    sidecar = path.parent / "games.jsonl"
    if not sidecar.exists():
        return None
    rows = [json.loads(line) for line in sidecar.read_text().splitlines() if line.strip()]
    if not rows or "final_stones" not in rows[0]:
        return None

    cells = resolution * resolution
    # Bytes: these are +1 and -1, and a float per cell of a 128 grid costs as much
    # as a third of a packed sample.
    samples = len(plies)
    out = np.zeros((samples, cells), dtype=np.int8)
    for row in rows:
        stones = row.get("final_stones") or []
        start, count = int(row["first_sample"]), int(row["sample_count"])
        if not stones or count <= 0 or start + count > samples:
            continue
        # Fast turns are omitted from replay. Use the recorded ply, since the
        # index in the shard no longer gives the mover's color.
        mover_is_black = plies[start : start + count] % 2 == 0
        out[start : start + count] = ownership_targets(
            [tuple(stone) for stone in stones], mover_is_black, resolution
        )
    return out


def ownership_targets(
    final_stones: list[tuple[float, float, int]],
    mover_is_black: np.ndarray,
    resolution: int,
) -> np.ndarray:
    """Per-cell ownership of the final board, from each sample's mover's view.

    Ownership at a point is the colour of the nearest stone -- the same rule the
    rasteriser uses for the voronoi channels, so the target cannot drift from
    the inputs the net reads. Rendered from the stored final position rather
    than stored as a map: 26x smaller, and it stays correct if the resolution
    changes.

    Returns +1 where the sample's mover owns the cell and -1 where the opponent
    does, so the target is mover-relative exactly as the value target is.
    """
    cells = resolution * resolution
    if not final_stones:
        return np.zeros((mover_is_black.shape[0], cells), dtype=np.int8)

    step = 1.0 / resolution
    axis = (np.arange(resolution, dtype=np.float64) + 0.5) * step
    grid_y, grid_x = np.meshgrid(axis, axis, indexing="ij")
    points = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)

    stones = np.asarray(final_stones, dtype=np.float64)
    deltas = points[:, None, :] - stones[None, :, :2]
    nearest = np.argmin(np.einsum("ijk,ijk->ij", deltas, deltas), axis=1)
    # Stored colour is 0 for Black and 1 for White.
    black_owns = stones[nearest, 2] == 0.0

    # Mover-relative: flip the sign for samples where White is to move.
    view = np.where(mover_is_black[:, None], 1.0, -1.0)
    return (np.where(black_owns, 1.0, -1.0)[None, :] * view).astype(np.int8)


def replay_diagnostics(dataset: RasterDataset, *, maximum_pairs: int = 400) -> dict[str, object]:
    """Health metrics for a replay shard, keyed on whether the policy target is
    learnable at all.

    `ply0_candidate_jaccard` is the mean pairwise overlap of candidate sets across
    games at ply zero, where every game sees the identical empty board. If the
    coarse-to-fine sampler is drawing from a board-dependent map, those sets
    should substantially agree. Near zero means the target's support relocates
    every game, which is the unlearnable-target failure the redesign exists to
    fix -- see docs/history/POLICY_REDESIGN.md.

    `top1_visit_share` is the mean fraction of root visits landing on the
    most-visited child. Very high with a small candidate count suggests search is
    committing before progressive widening has introduced later candidates.

    `distinct_opening_moves` counts how many different first moves the shard
    contains. Under deterministic (argmax) selection with a stable candidate
    sampler this collapses toward one.
    """
    import itertools

    plies = dataset.plies
    opening = (plies == 0).nonzero().flatten()
    visits = dataset.visits.float()
    totals = visits.sum(dim=1).clamp(min=1.0)
    top1 = float((visits.max(dim=1).values / totals).mean()) if dataset.samples else 0.0

    jaccard = float("nan")
    distinct_openings = 0
    if len(opening) >= 1:
        distinct_openings = int(torch.unique(dataset.selected_actions[opening]).numel())
    if len(opening) >= 2:
        # uint32 proposal counts do not support comparison on all torch builds.
        support = dataset.proposal_counts[opening].long() > 0
        overlaps = []
        for left, right in itertools.islice(
            itertools.combinations(range(len(opening)), 2), maximum_pairs
        ):
            first, second = support[left], support[right]
            union = (first | second).sum().clamp(min=1)
            overlaps.append(float((first & second).sum() / union))
        if overlaps:
            jaccard = sum(overlaps) / len(overlaps)

    explored = (visits > 0).sum(dim=1).float()
    return {
        "ply0_games": int(len(opening)),
        "ply0_candidate_jaccard": jaccard,
        "distinct_opening_moves": distinct_openings,
        "top1_visit_share": top1,
        "explored_candidates_per_position": float(explored.mean()) if dataset.samples else 0.0,
    }
