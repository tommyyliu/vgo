"""The padded board representation: geometry, policy mapping, and plumbing."""

from pathlib import Path
import tempfile
import unittest

import torch

from vgo_training.learner import LearnerConfig
from vgo_training.model import build_model, load_model
from vgo_training.padded import center_pad, masked_pool, native_field

SIZE = 32


def states_for(radius, batch=1, seed=0):
    generator = torch.Generator().manual_seed(seed)
    states = torch.rand(batch, 7, SIZE, SIZE, generator=generator)
    states[:, 6] = 2 * radius
    return states


def cell(position):
    """The cell index holding board-relative position `position` in [0, 1)."""
    return int(position * SIZE)


class CenterPadTests(unittest.TestCase):
    def test_largest_board_is_left_alone_with_a_full_mask(self):
        states = states_for(1 / 38)
        canvas, extent, valid = center_pad(states)
        self.assertEqual(extent.tolist(), [1.0])
        self.assertTrue(torch.equal(canvas[:, :6], states[:, :6]))
        self.assertTrue(torch.equal(canvas[:, 6], torch.ones(1, SIZE, SIZE)))
        self.assertTrue(torch.equal(valid, torch.ones(1, 1, SIZE, SIZE)))

    def test_small_board_keeps_stone_scale_and_is_centred(self):
        states = torch.zeros(1, 7, SIZE, SIZE)
        states[:, 6] = 2 / 18
        # Stone-sized marks, at the board's centre and its top-left corner: the
        # board is sampled onto fewer canvas pixels, so a single pixel can fall
        # between samples, while a stone is a filled disk several pixels wide.
        states[0, 0, SIZE // 2 - 2 : SIZE // 2 + 2, SIZE // 2 - 2 : SIZE // 2 + 2] = 1
        states[0, 1, :4, :4] = 1
        canvas, extent, valid = center_pad(states)
        self.assertAlmostEqual(extent.item(), 18 / 38, places=5)
        # The board covers the middle 18/38 of each axis; the rest is masked off.
        covered = valid[0, 0].sum(dim=0).max().item()
        self.assertAlmostEqual(covered / SIZE, 18 / 38, delta=2 / SIZE)
        self.assertEqual(valid[0, 0, 0, 0].item(), 0)
        self.assertEqual(valid[0, 0, SIZE // 2, SIZE // 2].item(), 1)
        self.assertTrue(torch.equal(canvas[:, 6:7], valid))
        # The centre stays at the centre; the corner moves in to the board's edge.
        centre = canvas[0, 0].nonzero().float().mean(dim=0)
        self.assertLess((centre - (SIZE / 2 - 0.5)).abs().max().item(), 1.5)
        corner = canvas[0, 1].nonzero().float().min(dim=0).values
        edge = (1 - 18 / 38) / 2 * SIZE
        self.assertLess((corner - edge).abs().max().item(), 1.5)
        # Nothing leaks into the margin.
        self.assertEqual((canvas[:, :6] * (1 - valid)).abs().sum().item(), 0)

    def test_policy_comes_back_on_the_board_grid(self):
        # A field marked at a board position, placed on the canvas the way
        # center_pad would put it, must map back to that board position.
        for radius in (1 / 18, 1 / 28, 1 / 38):
            states = torch.zeros(1, 7, SIZE, SIZE)
            states[:, 6] = 2 * radius
            row, col = cell(0.25), cell(0.7)
            states[0, 0, row - 2 : row + 2, col - 2 : col + 2] = 1
            canvas, extent, _ = center_pad(states)
            board = native_field(canvas[:, :1], extent)
            mass = board[0, 0].clamp_min(0)
            rows = torch.arange(SIZE, dtype=torch.float32)
            peak = ((mass.sum(1) * rows).sum() / mass.sum(), (mass.sum(0) * rows).sum() / mass.sum())
            self.assertLess(abs(peak[0].item() - (row - 0.5)), 1.5, radius)
            self.assertLess(abs(peak[1].item() - (col - 0.5)), 1.5, radius)


class MaskedPoolTests(unittest.TestCase):
    def test_mean_survives_half_precision(self):
        # The exported graph runs in fp16 under TensorRT. A raw sum over the map
        # overflows there long before the mean does; that came out of the value
        # head as NaN and stopped the generator.
        valid = torch.zeros(1, 1, 128, 128)
        valid[..., 32:96, 32:96] = 1
        features = torch.full((1, 4, 64, 64), 300.0)
        for dtype in (torch.float32, torch.float16):
            pooled = masked_pool(features.to(dtype), valid)
            self.assertTrue(torch.isfinite(pooled).all(), dtype)
            self.assertTrue(torch.allclose(pooled.float(), torch.full((1, 4), 300.0), rtol=1e-2), dtype)


class PaddedModelTests(unittest.TestCase):
    def model(self, representation):
        torch.manual_seed(0)
        return build_model(
            7, 8, 4, policy_resolution=16, norm_groups=4, raster_resolution=SIZE,
            norms_per_block=1, board_representation=representation,
        ).eval()

    def test_padded_changes_what_the_net_sees_on_small_boards(self):
        radius, padded = self.model("radius"), self.model("padded")
        padded.load_state_dict(radius.state_dict())
        states = states_for(1 / 18, batch=2)
        logits, values = padded(states)
        self.assertEqual(logits.shape, (2, 16 * 16 + 1))
        self.assertEqual(values.shape, (2,))
        self.assertFalse(torch.allclose(logits, radius(states)[0]))

    def test_unknown_representation_and_wrong_raster_are_refused(self):
        with self.assertRaises(ValueError):
            build_model(7, 8, 4, norm_groups=4, board_representation="cropped")
        with self.assertRaises(ValueError):
            build_model(10, 8, 4, norm_groups=4, board_representation="padded")
        with self.assertRaises(ValueError):
            LearnerConfig(board_representation="cropped").validate()

    def test_checkpoint_round_trips_the_representation(self):
        padded = self.model("padded")
        states = states_for(1 / 28, batch=2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "padded.pt"
            checkpoint = {
                "architecture": "ddrnet", "channels": 7, "height": SIZE, "width": SIZE,
                "model_width": 8, "blocks": 4, "policy_resolution": 16, "norm_groups": 4,
                "norms_per_block": 1, "board_representation": "padded",
                "state_dict": padded.state_dict(),
            }
            torch.save(checkpoint, path)
            restored, _ = load_model(path)
            self.assertEqual(restored.board_representation, "padded")
            for original, rebuilt in zip(padded(states), restored(states)):
                self.assertTrue(torch.equal(original, rebuilt))
            # A checkpoint from before the field existed is a radius model.
            checkpoint.pop("board_representation")
            torch.save(checkpoint, path)
            restored, _ = load_model(path)
            self.assertEqual(restored.board_representation, "radius")


if __name__ == "__main__":
    unittest.main()
