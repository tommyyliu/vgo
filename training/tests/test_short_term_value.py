"""Short-term value targets: the returns, the sidecar join, the heads, the loss."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from vgo_training.learner import (
    BatchStager,
    LearnerConfig,
    LearnerUpdate,
    PersistentLearner,
    ReplayCache,
    _build_optimizer,
    _state_for_added_parameters,
    short_term_value_loss,
)
from vgo_training.model import build_model, load_model
from vgo_training.short_term_value import HORIZONS, horizon_returns, shard_short_term_values

from test_learner import raw_fixture


def direct_return(values, outcome, ply, horizon):
    """T(t) summed term by term, the definition the recursion must equal."""
    decay = 1 - 1 / horizon
    total = sum((1 - decay) * decay**k * values[ply + k] for k in range(len(values) - ply))
    return total + decay ** (len(values) - ply) * outcome


class HorizonReturnTests(unittest.TestCase):
    def test_recursion_is_the_weighted_sum_with_the_outcome_after_the_end(self):
        values = np.random.default_rng(0).uniform(-1, 1, 40)
        returns = horizon_returns(values, -1.0, (1, 6, 50))
        for ply in (0, 7, 39):
            for column, horizon in enumerate((1, 6, 50)):
                self.assertAlmostEqual(returns[ply, column], direct_return(values, -1.0, ply, horizon), places=10)
        # A horizon of one is the ply's own search, nothing later.
        self.assertTrue(np.allclose(returns[:, 0], values))

    def test_weights_sum_to_one(self):
        returns = horizon_returns(np.full(30, 0.25), 0.25, HORIZONS)
        self.assertTrue(np.allclose(returns, 0.25))

    def test_long_horizons_lean_on_the_outcome_near_the_end(self):
        returns = horizon_returns(np.zeros(100), 1.0, (6, 50))
        # One ply from the end, a 50-ply horizon is mostly the outcome's weight.
        self.assertAlmostEqual(returns[-1, 1], 1 - 1 / 50)
        self.assertLess(returns[0, 0], 1e-6)


def write_games(directory: Path, rows: list[dict]) -> Path:
    path = directory / "dataset.vgo"
    path.write_bytes(b"fixture")
    (directory / "games.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


class SidecarTests(unittest.TestCase):
    def test_targets_are_joined_per_game_and_turned_to_the_mover(self):
        first = np.linspace(-0.5, 0.5, 6)
        second = np.linspace(0.3, 0.9, 5)
        with tempfile.TemporaryDirectory() as temporary:
            path = write_games(Path(temporary), [
                {"game": 1, "plies": 6, "black_utility": 1, "first_sample": 0, "sample_count": 3,
                 "root_values": first.tolist()},
                {"game": 2, "plies": 5, "black_utility": -1, "first_sample": 3, "sample_count": 2,
                 "root_values": second.tolist()},
                # No root values recorded: masked, not zero.
                {"game": 3, "plies": 4, "black_utility": 1, "first_sample": 5, "sample_count": 1},
            ])
            plies = np.array([0, 3, 5, 1, 4, 2])
            targets = shard_short_term_values(path, plies)
        expected_first = horizon_returns(first, 1.0)
        expected_second = horizon_returns(second, -1.0)
        # Black moves at even plies: those keep Black's view, odd ones flip it.
        np.testing.assert_allclose(targets[0], expected_first[0], rtol=1e-6)
        np.testing.assert_allclose(targets[1], -expected_first[3], rtol=1e-6)
        np.testing.assert_allclose(targets[2], -expected_first[5], rtol=1e-6)
        np.testing.assert_allclose(targets[3], -expected_second[1], rtol=1e-6)
        np.testing.assert_allclose(targets[4], expected_second[4], rtol=1e-6)
        self.assertTrue(np.isnan(targets[5]).all())

    def test_a_game_whose_values_do_not_cover_its_plies_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = write_games(Path(temporary), [
                {"game": 1, "plies": 6, "black_utility": 1, "first_sample": 0, "sample_count": 1,
                 "root_values": [0.0] * 5},
            ])
            with self.assertRaises(ValueError):
                shard_short_term_values(path, np.array([0]))

    def test_no_sidecar_or_no_values_is_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(shard_short_term_values(Path(temporary) / "dataset.vgo", np.array([0])))
            path = write_games(Path(temporary), [
                {"game": 1, "plies": 3, "black_utility": 1, "first_sample": 0, "sample_count": 1},
            ])
            self.assertIsNone(shard_short_term_values(path, np.array([0])))


class LossTests(unittest.TestCase):
    def test_soft_cross_entropy_per_horizon_with_unknown_rows_masked(self):
        logits = torch.randn(4, 3, 2, generator=torch.Generator().manual_seed(0))
        targets = torch.tensor([[0.2, -0.4, 1.0], [float("nan")] * 3, [-1.0, 0.0, 0.6], [0.5, 0.5, 0.5]])
        expected = 0.0
        for row in (0, 2, 3):
            for horizon in range(3):
                win = (targets[row, horizon] + 1) / 2
                log_p = torch.log_softmax(logits[row, horizon], dim=0)
                expected -= float(win * log_p[0] + (1 - win) * log_p[1])
        self.assertAlmostEqual(float(short_term_value_loss(logits, targets)), expected / 4, places=5)

    def test_all_unknown_trains_nothing(self):
        logits = torch.randn(3, 3, 2, requires_grad=True)
        loss = short_term_value_loss(logits, torch.full((3, 3), float("nan")))
        loss.backward()
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(logits.grad.abs().sum()), 0.0)


def small_model():
    torch.manual_seed(0)
    return build_model(10, 4, 1, norm_groups=None, raster_resolution=32)


class HeadTests(unittest.TestCase):
    def test_heads_are_training_only(self):
        plain = small_model()
        with_heads = small_model()
        with_heads.add_short_term_heads(len(HORIZONS))
        states = torch.rand(2, 10, 32, 32)
        plain.eval(), with_heads.eval()
        for left, right in zip(plain(states), with_heads(states)):
            self.assertTrue(torch.equal(left, right))
        self.assertEqual(len(with_heads(states)), 2)
        with_heads.train()
        outputs = with_heads(states)
        self.assertEqual(len(outputs), 8)
        self.assertEqual(outputs[6].shape, (2, len(HORIZONS), 2))
        self.assertEqual(outputs[7].shape, (2, len(HORIZONS), 2))
        # The normalized twin reads normalized features: a different function.
        self.assertFalse(torch.allclose(outputs[6], outputs[7]))

    def test_checkpoint_round_trip_keeps_the_heads(self):
        model = small_model()
        model.add_short_term_heads(len(HORIZONS))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            torch.save({
                "architecture": "ddrnet", "channels": 10, "height": 32, "width": 32, "model_width": 4,
                "blocks": 1, "norm_groups": None, "short_term_horizons": len(HORIZONS),
                "state_dict": model.state_dict(),
            }, path)
            restored, _ = load_model(path)
        restored.train(), model.train()
        states = torch.rand(2, 10, 32, 32)
        torch.manual_seed(1)
        first = model(states)[6]
        torch.manual_seed(1)
        second = restored(states)[6]
        self.assertTrue(torch.allclose(first, second))


class OptimizerTests(unittest.TestCase):
    def check(self, weight_decay):
        config = LearnerConfig(weight_decay=weight_decay, learning_rate=1e-3)
        parent = small_model()
        optimizer = _build_optimizer(parent, config)
        parent.train()
        sum(output.float().sum() for output in parent(torch.rand(2, 10, 32, 32))[:2]).backward()
        optimizer.step()
        saved = optimizer.state_dict()
        child = small_model()
        child.load_state_dict(parent.state_dict())
        child.add_short_term_heads(len(HORIZONS))
        restored = _build_optimizer(child, config)
        restored.load_state_dict(_state_for_added_parameters(saved, child, config, ("short_term_",)))
        by_name = dict(parent.named_parameters())
        carried = 0
        for name, parameter in child.named_parameters():
            state = restored.state.get(parameter, {})
            expected = {} if name.startswith("short_term_") else optimizer.state.get(by_name[name], {})
            # Parameters the step gave no gradient have no state on either side.
            self.assertEqual(set(state), set(expected), name)
            if expected:
                carried += 1
                self.assertTrue(torch.equal(state["exp_avg"], expected["exp_avg"]), name)
                self.assertTrue(torch.equal(state["exp_avg_sq"], expected["exp_avg_sq"]), name)
        self.assertGreater(carried, 10)

    def test_adam_state_follows_each_parameter_by_name(self):
        self.check(0.0)

    def test_adamw_groups_follow_each_parameter_by_name(self):
        self.check(0.05)


def fixture_with_targets():
    raw = raw_fixture()
    # The first column copies the outcome, so a batch shows whether its
    # targets came from the same rows as its values.
    targets = torch.stack([raw.values, -raw.values, torch.full_like(raw.values, 0.5)], dim=1)
    targets[3] = float("nan")
    return replace(raw, short_term_values=targets)


def fixture_cache(directory: Path, loader) -> tuple[ReplayCache, Path]:
    path = directory / "dataset.vgo"
    path.write_bytes(b"short-term fixture")
    path.with_name("manifest.json").write_text(json.dumps({"dataset_sha256": "cd" * 32}))
    return ReplayCache(loader=lambda _: loader()), path


class PipelineTests(unittest.TestCase):
    def test_batches_carry_each_row_with_its_own_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache, path = fixture_cache(Path(temporary), fixture_with_targets)
            window = cache.window([path], 4)
            view = window.split(0.0).training
            stager = BatchStager(
                batch_size=5, channels=window.channels, height=window.height, width=window.width,
                policy_size=window.policy_size, device=torch.device("cpu"),
                state_dtype=window.shards[0].dataset.states.dtype,
            )
            seen = 0
            try:
                generator = torch.Generator().manual_seed(3)
                for *_, values, _ownership, short_term in stager.batches(
                    view.batches(5, shuffle=True, generator=generator, augment=True)
                ):
                    known = ~torch.isnan(short_term[:, 0])
                    self.assertTrue(torch.equal(short_term[known, 0], values[known]))
                    self.assertTrue(torch.equal(short_term[known, 1], -values[known]))
                    seen += int((~known).sum())
            finally:
                stager.close()
        self.assertEqual(seen, 1)

    def test_shards_without_targets_stage_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache, path = fixture_cache(Path(temporary), raw_fixture)
            window = cache.window([path], 4)
            stager = BatchStager(
                batch_size=4, channels=window.channels, height=window.height, width=window.width,
                policy_size=window.policy_size, device=torch.device("cpu"),
                state_dtype=window.shards[0].dataset.states.dtype,
            )
            try:
                for *_, short_term in stager.batches(window.split(0.0).training.batches(4, shuffle=False)):
                    self.assertTrue(torch.isnan(short_term).all())
            finally:
                stager.close()

    def test_a_warm_start_gains_trained_heads_and_keeps_its_optimizer(self):
        base = dict(epochs=1, batch_size=3, learning_rate=1e-3, model_width=4, blocks=1, threads=1,
                    device="cpu", compile=False, report_every=1, validation_fraction=0.25, augment=False)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache, path = fixture_cache(root, fixture_with_targets)
            plain = LearnerConfig(**base)
            learner = PersistentLearner(defaults=plain, replay_cache=cache, log=lambda _: None)
            try:
                learner.update(LearnerUpdate((path,), root / "parent.pt", None, plain))
            finally:
                learner.close()
            parent = torch.load(root / "parent.pt", weights_only=False)
            self.assertNotIn("short_term_horizons", parent)

            with_heads = LearnerConfig(**base, short_term_value_weight=0.5)
            learner = PersistentLearner(defaults=with_heads, replay_cache=cache, log=lambda _: None)
            try:
                report = learner.update(LearnerUpdate((path,), root / "child.pt", root / "parent.pt", with_heads))
                trained = {name: p.detach().clone() for name, p in learner.model.named_parameters()
                           if name.startswith("short_term_head.")}
            finally:
                learner.close()
            child = torch.load(root / "child.pt", weights_only=False)
            restored, _ = load_model(root / "child.pt")

        self.assertTrue(report["optimizer_restored"])
        self.assertEqual(child["short_term_horizons"], len(HORIZONS))
        self.assertTrue(any(name.startswith("short_term_head_normed.") for name in child["state_dict"]))
        # Adam state exists for the new heads: they took gradient steps.
        named = [name for name, _ in restored.named_parameters()]
        state = child["optimizer_state_dict"]["state"]
        for position, name in enumerate(named):
            if name.startswith("short_term_"):
                self.assertIn(position, state, name)
                self.assertGreater(float(state[position]["exp_avg_sq"].abs().sum()), 0.0, name)
        self.assertTrue(trained)


if __name__ == "__main__":
    unittest.main()
