"""The masked board representation: geometry, masked layers, and plumbing."""

from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from vgo_training.learner import LearnerConfig
from vgo_training.model import build_model, load_model
from vgo_training.padded import Board, center_pad, masked_group_norm, masked_pool, native_field

SIZE = 32


def states_for(radius, batch=1, seed=0, size=SIZE):
    generator = torch.Generator().manual_seed(seed)
    states = torch.rand(batch, 7, size, size, generator=generator)
    states[:, 6] = 2 * radius
    return states


def cell(position):
    """The cell index holding board-relative position `position` in [0, 1)."""
    return int(position * SIZE)


class CenterPadTests(unittest.TestCase):
    def test_largest_board_is_left_alone(self):
        states = states_for(1 / 38)
        canvas, board = center_pad(states)
        self.assertEqual(board.extent.tolist(), [1.0])
        self.assertTrue(torch.equal(canvas, states))

    def test_small_board_keeps_stone_scale_and_is_centred(self):
        states = torch.zeros(1, 7, SIZE, SIZE)
        states[:, 6] = 2 / 18
        # Stone-sized marks, at the board's centre and its top-left corner: the
        # board is sampled onto fewer canvas pixels, so a single pixel can fall
        # between samples, while a stone is a filled disk several pixels wide.
        states[0, 0, SIZE // 2 - 2 : SIZE // 2 + 2, SIZE // 2 - 2 : SIZE // 2 + 2] = 1
        states[0, 1, :4, :4] = 1
        canvas, board = center_pad(states)
        self.assertAlmostEqual(board.extent.item(), 18 / 38, places=5)
        valid = board.mask(canvas)
        # The board covers the middle 18/38 of each axis; the rest is masked off.
        covered = valid[0, 0].sum(dim=0).max().item()
        self.assertAlmostEqual(covered / SIZE, 18 / 38, delta=2 / SIZE)
        self.assertEqual(valid[0, 0, 0, 0].item(), 0)
        self.assertEqual(valid[0, 0, SIZE // 2, SIZE // 2].item(), 1)
        # Plane 6 keeps the stone diameter on the board, as a radius net saw it.
        self.assertTrue(torch.equal(canvas[:, 6:7], valid * (2 / 18)))
        # The centre stays at the centre; the corner moves in to the board's edge.
        centre = canvas[0, 0].nonzero().float().mean(dim=0)
        self.assertLess((centre - (SIZE / 2 - 0.5)).abs().max().item(), 1.5)
        corner = canvas[0, 1].nonzero().float().min(dim=0).values
        edge = (1 - 18 / 38) / 2 * SIZE
        self.assertLess((corner - edge).abs().max().item(), 1.5)
        # Nothing leaks into the margin.
        self.assertEqual((canvas * (1 - valid)).abs().sum().item(), 0)

    def test_masks_are_centred_and_nested(self):
        board = Board(torch.tensor([18 / 38]))
        for size, cells in ((128, 60), (64, 30), (32, 16), (16, 8), (8, 4), (4, 2)):
            mask = board.mask(torch.zeros(1, 1, size, size))[0, 0]
            rows = mask.sum(dim=1).nonzero().flatten()
            self.assertEqual(len(rows), cells, size)
            self.assertEqual(rows[0].item() + rows[-1].item(), size - 1, size)

    def test_policy_comes_back_on_the_board_grid(self):
        # A field marked at a board position, placed on the canvas the way
        # center_pad would put it, must map back to that board position.
        for radius in (1 / 18, 1 / 28, 1 / 38):
            states = torch.zeros(1, 7, SIZE, SIZE)
            states[:, 6] = 2 * radius
            row, col = cell(0.25), cell(0.7)
            states[0, 0, row - 2 : row + 2, col - 2 : col + 2] = 1
            canvas, board = center_pad(states)
            field = native_field(canvas[:, :1], board)
            mass = field[0, 0].clamp_min(0)
            rows = torch.arange(SIZE, dtype=torch.float32)
            peak = ((mass.sum(1) * rows).sum() / mass.sum(), (mass.sum(0) * rows).sum() / mass.sum())
            self.assertLess(abs(peak[0].item() - (row - 0.5)), 1.5, radius)
            self.assertLess(abs(peak[1].item() - (col - 0.5)), 1.5, radius)


class MaskedStatisticsTests(unittest.TestCase):
    def test_group_norm_on_a_full_board_is_group_norm(self):
        norm = nn.GroupNorm(4, 16)
        nn.init.normal_(norm.weight)
        nn.init.normal_(norm.bias)
        features = torch.randn(3, 16, 8, 8) * 5 + 2
        board = Board(torch.ones(3))
        self.assertTrue(torch.allclose(masked_group_norm(norm, features, board), norm(features), atol=1e-5))

    def test_group_norm_ignores_the_margin(self):
        norm = nn.GroupNorm(4, 16)
        board = Board(torch.tensor([0.5]))
        features = torch.randn(1, 16, 8, 8)
        noisy = features + (1 - board.mask(features)) * 1000
        mask = board.mask(features)
        self.assertTrue(torch.equal(masked_group_norm(norm, features, board) * mask,
                                    masked_group_norm(norm, noisy, board) * mask))
        # And on the board it is the norm of the board alone.
        alone = norm(features[..., 2:6, 2:6])
        self.assertTrue(torch.allclose(masked_group_norm(norm, features, board)[..., 2:6, 2:6], alone, atol=1e-5))

    def test_statistics_survive_half_precision(self):
        # The exported graph runs in fp16 under TensorRT. A raw sum over the map,
        # or a squared deviation, passes 65504 long before the mean does; that
        # once came out of the value head as NaN and stopped the generator.
        board = Board(torch.tensor([0.5]))
        features = torch.full((1, 4, 64, 64), 300.0)
        features[..., ::2, :] = -300.0
        norm = nn.GroupNorm(2, 4)
        for dtype in (torch.float32, torch.float16):
            pooled = masked_pool(features.to(dtype), board)
            self.assertTrue(torch.isfinite(pooled).all(), dtype)
            self.assertLess(pooled.float().abs().max().item(), 1.0, dtype)
            normed = masked_group_norm(norm.to(dtype), features.to(dtype), board)
            self.assertTrue(torch.isfinite(normed).all(), dtype)
            self.assertTrue(torch.allclose(normed.float().abs() * board.mask(normed).float(),
                                           board.mask(normed).float(), atol=1e-2), dtype)


class MaskedModelTests(unittest.TestCase):
    def model(self, representation, size=SIZE, policy_resolution=16, tail="residual"):
        torch.manual_seed(0)
        return build_model(
            7, 8, 4, policy_resolution=policy_resolution, norm_groups=4,
            raster_resolution=size, norms_per_block=1, board_representation=representation,
            shape={"tail": tail},
        ).eval()

    def pair(self, **options):
        radius, masked = self.model("radius", **options), self.model("masked", **options)
        # A fresh net has zero conv biases, and then a margin cell that sees
        # only margin stays zero even when nothing masks it: an unmasked
        # fusion went unnoticed that way. A trained net has biases.
        generator = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for name, parameter in radius.named_parameters():
                if name.endswith("bias") or parameter.dim() == 1:
                    parameter.add_(0.3 * torch.randn(parameter.shape, generator=generator))
        masked.load_state_dict(radius.state_dict())
        return radius, masked

    def test_on_the_largest_board_it_is_the_radius_net(self):
        for tail in ("residual", "bottleneck", "conv"):
            radius, masked = self.pair(tail=tail)
            states = states_for(1 / 38, batch=3)
            for left, right in zip(radius(states), masked(states)):
                self.assertTrue(torch.allclose(left, right, atol=1e-5), tail)
            # Training mode too: the normalized heads and the ownership head.
            radius.train(), masked.train()
            for left, right in zip(radius(states), masked(states)):
                self.assertTrue(torch.allclose(left, right, atol=1e-4), tail)

    def test_a_board_on_cell_boundaries_is_the_board_cropped_out(self):
        # A 1/19 board fills exactly the middle half of a 128 canvas, so its
        # edges fall on cell boundaries at every stride down to the context
        # module's 4x4. The masked net must then compute what the radius net
        # computes on the 64x64 board alone, its edge the canvas edge.
        radius, masked = self.pair(size=128, policy_resolution=32)
        states = states_for(1 / 19, batch=2, size=128)
        canvas, board = center_pad(states)
        self.assertAlmostEqual(board.extent[0].item(), 0.5, places=6)
        crop = canvas[..., 32:96, 32:96]
        cropped_logits, cropped_values = radius(crop)
        logits, values = masked(states)
        self.assertTrue(torch.allclose(values, cropped_values, atol=1e-5))
        # The pass logit reads the same pooled features as the value.
        self.assertTrue(torch.allclose(logits[:, -1], cropped_logits[:, -1], atol=1e-5))
        # Placement too, edge cells included: the policy grid is the fused grid
        # here, so the board's cells map back one to one, with the radius net's
        # clamping at the edge.
        self.assertTrue(torch.allclose(logits[:, :-1], cropped_logits[:, :-1], atol=1e-5))
        # Training mode as well, where batch-normalized heads take the loss:
        # their statistics must come from the board too.
        radius.train(), masked.train()
        for left, right in zip(radius(crop), masked(states)):
            self.assertTrue(torch.allclose(left, right, atol=1e-4))

    def test_small_boards_come_back_on_the_board_grid(self):
        radius, masked = self.pair()
        states = states_for(1 / 18, batch=2)
        logits, values = masked(states)
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(values).all())
        self.assertEqual(logits.shape, (2, 16 * 16 + 1))
        self.assertFalse(torch.allclose(logits, radius(states)[0]))

    def test_unknown_and_retired_representations_are_refused(self):
        with self.assertRaises(ValueError):
            build_model(7, 8, 4, norm_groups=4, board_representation="cropped")
        with self.assertRaisesRegex(ValueError, "experiment/padded-rl"):
            build_model(7, 8, 4, norm_groups=4, board_representation="padded")
        with self.assertRaises(ValueError):
            build_model(10, 8, 4, norm_groups=4, board_representation="masked")
        with self.assertRaises(ValueError):
            build_model(7, 8, 4, norm_groups=4, board_representation="masked",
                        context_attention_blocks=1, raster_resolution=SIZE)
        with self.assertRaises(ValueError):
            LearnerConfig(board_representation="padded").validate()

    def test_checkpoint_round_trips_the_representation(self):
        masked = self.model("masked")
        states = states_for(1 / 28, batch=2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "masked.pt"
            checkpoint = {
                "architecture": "ddrnet", "channels": 7, "height": SIZE, "width": SIZE,
                "model_width": 8, "blocks": 4, "policy_resolution": 16, "norm_groups": 4,
                "norms_per_block": 1, "board_representation": "masked",
                "shape": {"tail": "residual"}, "state_dict": masked.state_dict(),
            }
            torch.save(checkpoint, path)
            restored, _ = load_model(path)
            self.assertEqual(restored.board_representation, "masked")
            for original, rebuilt in zip(masked(states), restored(states)):
                self.assertTrue(torch.equal(original, rebuilt))
            # A checkpoint from before the field existed is a radius model.
            checkpoint.pop("board_representation")
            torch.save(checkpoint, path)
            restored, _ = load_model(path)
            self.assertEqual(restored.board_representation, "radius")


if __name__ == "__main__":
    unittest.main()
