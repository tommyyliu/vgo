#!/usr/bin/env bash
# Start the model move server for the JS client.
#
# The Rust binaries are built against ort with `load-dynamic`, so they dlopen
# libonnxruntime.so from ORT_DYLIB_PATH at runtime and need the venv's CUDA and
# TensorRT libraries on LD_LIBRARY_PATH. Without those they block in library
# loading with no output and no error -- the process simply appears to hang
# before it ever reaches the listen call. scripts/env/ort.sh sets it up.
#
#   ./scripts/play.sh                                   # newest model of any run
#   ./scripts/play.sh path/to/model.onnx                # a specific model
#   ./scripts/play.sh --simulations 4096 path/to.onnx   # stronger, slower
#   ./scripts/play.sh --search-options gumbel=32 path/to.onnx
#                                    # Gumbel root, as the gumbel-rl run trained
#
# --simulations, --address, --coarse-pool and --search-options may also be set
# as SIMULATIONS, ADDRESS, COARSE_POOL and SEARCH_OPTIONS in the environment.
# Search options take the arena's string (see vgo-arena --help); empty, the
# default, is the plain search.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

model=""
while (( $# > 0 )); do
  case "$1" in
    --simulations) SIMULATIONS="${2:?--simulations needs a number}"; shift 2 ;;
    --address) ADDRESS="${2:?--address needs host:port}"; shift 2 ;;
    --coarse-pool) COARSE_POOL="${2:?--coarse-pool needs a number}"; shift 2 ;;
    --search-options) SEARCH_OPTIONS="${2?--search-options needs a value}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    *)
      [[ -n "$model" ]] && { echo "more than one model given: $model and $1" >&2; exit 2; }
      model="$1"; shift ;;
  esac
done
if [[ -z "$model" ]]; then
  # Newest checkpoint of the newest run that has one, rather than a run named
  # here: a hardcoded path goes stale every time a run is superseded, and this
  # one had been pointing at a directory with no models in it.
  # Three layouts now: the continuous loop writes `<run>/models/update-N.onnx`,
  # while the older pipeline wrote `<run>/updates/update-N/candidate.onnx` with
  # or without a `model/` level.
  #
  # Collected first and sorted afterwards, because concatenating separate `ls -t`
  # runs sorts within each glob and not across them -- whichever pattern matched
  # first won regardless of age, which is how this came to serve a model from a
  # superseded run while a much newer one sat in `models/`. Unmatched globs are
  # passed through literally and make `ls` exit non-zero, hence the `|| true`.
  mapfile -t candidates < <(
    ls -1 "$root"/artifacts/*/models/update-*.onnx \
          "$root"/artifacts/*/updates/update-*/candidate.onnx \
          "$root"/artifacts/*/updates/update-*/model/candidate.onnx \
          2>/dev/null || true
  )
  #
  # Read into an array rather than piping to `head`. With this many candidates
  # `head` closes the pipe after one line, `ls` takes SIGPIPE, and `pipefail`
  # plus `set -e` kills the script with 141 and no output at all -- it exits
  # before printing so much as the model it chose.
  if (( ${#candidates[@]} > 0 )); then
    mapfile -t newest < <(ls -1t "${candidates[@]}" 2>/dev/null)
    model="${newest[0]:-}"
  fi
fi
if [[ -n "$model" && ! -f "$model" ]]; then
  echo "no such model: $model" >&2
  exit 1
fi
if [[ -z "$model" ]]; then
  echo "no model found; pass one explicitly: ./scripts/play.sh <model.onnx>" >&2
  exit 1
fi

source "$root/scripts/env/ort.sh"
if [[ -z "${ORT_DYLIB_PATH:-}" || ! -f "${ORT_DYLIB_PATH}" ]]; then
  # Refuse rather than proceed: a failed dlopen deadlocks in ort::api() instead
  # of returning an error, so the server would hang silently before listening.
  echo "libonnxruntime not found via the training venv (ORT_DYLIB_PATH=${ORT_DYLIB_PATH:-unset})." >&2
  echo "Is it installed?  cd training && uv sync --frozen --extra tensorrt" >&2
  exit 1
fi

# Read the raster shape from the model rather than hardcoding it: the server
# validates --resolution and --policy-resolution against the exported contract.
# The layout comes from the export manifest (MODEL.onnx.json), read the way the
# RL loop reads it. The ONNX metadata holds only a channel count, and 9 channels
# is either compact-safe or compact-connected, so a model without a manifest is
# served only when its count names one layout. Both sides agree or it refuses:
# the server checks the count alone and would rasterize the wrong 9 planes.
read -r resolution policy_resolution raster_kind < <(
  "$root/training/.venv/bin/python3" - "$model" "$root/training/loop" <<'PY'
import json
import sys
from pathlib import Path

import onnx

sys.path.insert(0, sys.argv[2])
raster_kind_of = __import__("raster-kind-of")

CHANNELS = {"compact-radius": 7, "compact-connected": 9,
            "compact-safe": 9, "compact-links": 11}
model = Path(sys.argv[1])
metadata = {p.key: p.value for p in onnx.load(model).metadata_props}
channels = int(metadata["vgo.channels"])
manifest = model.with_name(model.name + ".json")
if manifest.is_file():
    kind = raster_kind_of.raster_kind(json.loads(manifest.read_text()))
else:
    named = [k for k, n in CHANNELS.items() if n == channels]
    if len(named) != 1:
        sys.exit(f"model takes {channels} channels, which is {' or '.join(named) or 'no known layout'}, "
                 f"and has no {manifest.name} to say which")
    kind = named[0]
if CHANNELS.get(kind) != channels:
    sys.exit(f"manifest says {kind}, which is {CHANNELS.get(kind)} channels, but the model takes {channels}")
side = round((int(metadata["vgo.policy_size"]) - 1) ** 0.5)
print(int(metadata["vgo.height"]), side, kind)
PY
)
# The coarse pool is a search setting, not part of the model contract, so it
# cannot be read back. 16 is what every 128-policy run trained against; a model
# searched with a different pool than it learned under plays worse.
coarse_pool=16
if (( policy_resolution <= 32 )); then
  coarse_pool=4
fi

echo "model:       ${model#"$root/"}"
echo "raster:      ${resolution}x${resolution} ${raster_kind}  policy ${policy_resolution}x${policy_resolution}  coarse-pool ${COARSE_POOL:-$coarse_pool}"
echo "simulations: ${SIMULATIONS:-1600}  widening ${WIDENING_COEFFICIENT:-6.0} cap ${MAXIMUM_CANDIDATES:-321}"
echo "search:      ${SEARCH_OPTIONS:-plain}"
echo "first start builds a TensorRT engine for this model and takes ~30s."
echo

exec "$root/target/release/vgo-serve-move" \
  --model "$model" \
  --simulations "${SIMULATIONS:-1600}" \
  --coarse-pool "${COARSE_POOL:-$coarse_pool}" \
  --leaf-batch 4 \
  --widening-coefficient "${WIDENING_COEFFICIENT:-6.0}" \
  --maximum-candidates "${MAXIMUM_CANDIDATES:-321}" \
  --search-options "${SEARCH_OPTIONS:-}" \
  --resolution "$resolution" \
  --policy-resolution "$policy_resolution" \
  --raster-kind "$raster_kind" \
  --cache-directory "$root/artifacts/onnx-cache" \
  --address "${ADDRESS:-127.0.0.1:8181}"
