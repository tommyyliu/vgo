"""Print the raster kind an exported model reads, from its export manifest.

    raster-kind-of.py MODEL.onnx

Reads MODEL.onnx.json, where export_onnx records the checkpoint's kind under
`model.raster_kind`. Exports from before the field existed are compact-radius,
the only layout the loop used then; a manifest that is missing, or names a
kind under neither key, is that case only if it has no `model` section either.
"""

import json
import sys
from pathlib import Path


def raster_kind(manifest: dict) -> str:
    model = manifest.get("model")
    kind = (model or {}).get("raster_kind") or manifest.get("raster_kind")
    if kind:
        return kind
    if model is not None and "raster_kind" in model:
        raise SystemExit("export manifest records an empty raster_kind")
    return "compact-radius"


if __name__ == "__main__":
    print(raster_kind(json.loads(Path(sys.argv[1] + ".json").read_text())))
