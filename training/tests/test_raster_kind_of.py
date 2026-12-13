from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "raster_kind_of", Path(__file__).resolve().parents[1] / "loop" / "raster-kind-of.py"
)
raster_kind_of = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(raster_kind_of)


class RasterKindOfTests(unittest.TestCase):
    def test_reads_the_kind_export_onnx_nests_under_model(self) -> None:
        # The shape export_onnx writes: the checkpoint's kind sits in `model`.
        manifest = {"schema": "vgo.onnx-manifest.v1", "model": {"raster_kind": "compact-safe", "channels": 9}}
        self.assertEqual(raster_kind_of.raster_kind(manifest), "compact-safe")

    def test_exports_from_before_the_field_are_compact_radius(self) -> None:
        self.assertEqual(raster_kind_of.raster_kind({"schema": "vgo.onnx-manifest.v1"}), "compact-radius")
        self.assertEqual(raster_kind_of.raster_kind({"model": {"channels": 7}}), "compact-radius")

    def test_an_empty_recorded_kind_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            raster_kind_of.raster_kind({"model": {"raster_kind": None}})


if __name__ == "__main__":
    unittest.main()
