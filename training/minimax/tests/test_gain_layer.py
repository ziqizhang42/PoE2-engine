"""Gain layers in v2 through v4, from features through training to net files."""

from __future__ import annotations

import io
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

import numpy as np

from fixture import REFERENCE_NET, FixtureRecord, write_feature_fixture
from test_training_data import learnable_rows
from poe2_training.dataset import MappedFeatureDataset
from poe2_training.memory_guard import GIB, training_estimate
from poe2_training.net_export import export_net
from poe2_training.net_file import (
    LAYER_INPUT_BOUNDS,
    PARAMETER_COUNT,
    PATTERN_GAIN_DESIGN,
    PATTERN_GAIN_LAYER_DESIGN,
    PATTERN_GAIN_SEGMENT_DESIGN,
    PATTERN_GAIN_POTENTIAL_DESIGN,
    GainLayerParameters,
    NetFileError,
    decode_net,
    encode_net,
    read_net,
)
from poe2_training.pattern_evaluation import run_pattern_evaluation
from poe2_training.pattern_experiment import (
    frozen_pattern_gain_suite,
    pattern_gain_layer_suite,
    pattern_gain_segment_suite,
    pattern_gain_potential_suite,
    run_pattern_experiment,
)
from poe2_training.pattern_integration import _quantized_model
from poe2_training.pattern_suites import ENGINE_SUITE_NAMES, pattern_suite
from poe2_training.potentials import POTENTIAL_NAMES, potential_features
from poe2_training.quantization import (
    FoldedLayer,
    FoldedPatternModel,
    LAYER_QUANTIZATION,
    QuantizedLayer,
    layer_inputs,
    predict_layer_fixed,
    predict_quantized_fixed,
    quantize_pattern_model,
)
from poe2_training.segments import SEGMENT_NAMES, segment_counts
from poe2_training.summaries import (
    GAIN_SUMMARY_NAMES,
    OCCUPIED_GAIN,
    RANKING_FEATURE_NAMES,
    ranking_features,
)

GAIN_KNOTS = (0, 12, 24, 36, 49)


def _layer_parameters(seed: int = 1) -> GainLayerParameters:
    random = np.random.default_rng(seed)
    return GainLayerParameters(
        bias=tuple(int(value) for value in random.integers(-5000, 5000, 80)),
        weights=tuple(int(value) for value in random.integers(-300, 300, 2480)),
        output=tuple(int(value) for value in random.integers(-3000, 3000, 16)))


def _signal_rows(count: int, seed: int) -> list[FixtureRecord]:
    """Records whose residual is a kinked function of one ranking feature, on one line pattern."""
    random = np.random.default_rng(seed)
    rows = []
    for row in learnable_rows(count, seed):
        feature = ranking_features(np.asarray([row.own_gains], dtype=np.int16),
                                   np.asarray([row.opponent_gains], dtype=np.int16))[0, 6]
        rows.append(replace(
            row, line_patterns=(0,) * 36,
            teacher_value=(row.two_ply_closure_value + int(3 * abs(feature)) +
                           int(random.integers(-2, 3)))))
    return rows


def _rounded(numerator: int, denominator: int) -> int:
    magnitude = (abs(numerator) + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


def _specified_residual(layer: QuantizedLayer, ply: int, inputs: list[int]) -> int:
    """The layer's residual in 1/32 points, in plain integers as docs/nets.md specifies it."""
    upper = next(index for index in range(1, len(GAIN_KNOTS)) if ply <= GAIN_KNOTS[index])
    left, right = GAIN_KNOTS[upper - 1], GAIN_KNOTS[upper]

    def at_ply(table: np.ndarray, *place: int) -> int:
        return _rounded((right - ply) * int(table[(upper - 1, *place)]) +
                        (ply - left) * int(table[(upper, *place)]), right - left)

    total = 0
    for unit in range(16):
        unit_sum = at_ply(layer.bias, unit) + sum(
            at_ply(layer.weights, unit, index) * value for index, value in enumerate(inputs))
        total += max(unit_sum, 0) * int(layer.output[unit])
    return _rounded(total, 1 << 17)


class RankingFeaturesTest(unittest.TestCase):
    def test_squares_are_ranked_by_swing_then_own_gain_and_taken_in_turn(self) -> None:
        own = np.ones((1, 49), dtype=np.int16)
        opponent = np.ones((1, 49), dtype=np.int16)
        own[0, 10:18] = (2, 6, 4, 1, 9, 7, 3, 10)
        opponent[0, 10:18] = (3, 1, 4, 9, 2, 7, 12, 5)
        own[0, 30] = opponent[0, 30] = OCCUPIED_GAIN
        # Ranked (swing, own): (15, 10) (15, 3) (14, 7) (11, 9) (10, 1) (8, 4) (7, 6) (5, 2).
        # The mover takes ranks 1, 3, 5, 7 and gains 10, 7, 1, 6; the opponent takes the others
        # and gains 12, 2, 4, 3.
        features = dict(zip(RANKING_FEATURE_NAMES, ranking_features(own, opponent)[0],
                            strict=True))
        self.assertEqual(features, {
            "swing_rank_1": 15, "swing_rank_2": 15, "swing_rank_3": 14, "swing_rank_4": 11,
            "swing_rank_5": 10, "swing_rank_6": 8,
            "alternating_gain_first_4": 10 - 12 + 7 - 2, "alternating_swing_first_4": 3,
            "alternating_gain_first_6": 3 + 1 - 4, "alternating_swing_first_6": 3 + 10 - 8,
            "alternating_gain_first_8": 0 + 6 - 3, "alternating_swing_first_8": 5 + 7 - 5,
        })

    def test_features_do_not_depend_on_where_the_squares_are(self) -> None:
        random = np.random.default_rng(8)
        legal = random.random((200, 49)) < 0.4
        own = np.where(legal, random.integers(1, 6, (200, 49)), OCCUPIED_GAIN).astype(np.int16)
        opponent = np.where(legal, random.integers(1, 6, (200, 49)),
                            OCCUPIED_GAIN).astype(np.int16)
        order = random.permutation(49)
        np.testing.assert_array_equal(ranking_features(own[:, order], opponent[:, order]),
                                      ranking_features(own, opponent))

    def test_missing_squares_count_nothing_and_inputs_stay_within_their_bounds(self) -> None:
        own = np.full((1, 49), OCCUPIED_GAIN, dtype=np.int16)
        opponent = own.copy()
        own[0, :3] = (255, 255, 1)
        opponent[0, :3] = (255, 1, 255)
        features = ranking_features(own, opponent)[0]
        self.assertEqual(features.tolist(), [510, 256, 256, 0, 0, 0,
                                             255 - 1 + 1, 510, 255, 510, 255, 510])
        self.assertTrue((np.abs(features) <= LAYER_INPUT_BOUNDS[19:]).all())
        with self.assertRaisesRegex(ValueError, "occupancy masks"):
            ranking_features(own, np.ones((1, 49), dtype=np.int16))


class LayerNetFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.additive = read_net(REFERENCE_NET).parameters
        self.parameters = replace(self.additive, layer=_layer_parameters())

    def test_a_net_with_a_layer_round_trips_as_pattern_gain_v2(self) -> None:
        data = encode_net(self.parameters, {"name": "run9/g000"})
        net = decode_net(data)
        self.assertEqual(net.design, PATTERN_GAIN_LAYER_DESIGN)
        self.assertEqual(net.parameters, self.parameters)
        self.assertEqual(encode_net(net.parameters, net.metadata), data)
        self.assertEqual(net.parameters.parameter_count, PARAMETER_COUNT + 80 + 2480 + 16)
        self.assertEqual(self.additive.design, PATTERN_GAIN_DESIGN)
        self.assertEqual(self.additive.parameter_count, PARAMETER_COUNT)
        # Three more table sizes in the header, then the layer's tables.
        self.assertEqual(len(data) - len(encode_net(self.additive, {"name": "run9/g000"})),
                         3 * 4 + 80 * 4 + 2480 * 2 + 16 * 2)

    def test_segment_layer_shape_and_reach_are_checked(self) -> None:
        layer = replace(self.parameters.layer, with_segments=True)
        with self.assertRaisesRegex(NetFileError, "layer weights must contain 6800 values"):
            encode_net(replace(self.parameters, layer=layer), {"name": "x"})
        wide = replace(layer, bias=(100_000_000,) * 80, output=(32767,) * 16,
                       weights=((0,) * 31 + (32767,) * 54) * 80)
        with self.assertRaisesRegex(NetFileError, "residual beyond"):
            encode_net(replace(self.parameters, layer=wide), {"name": "x"})

    def test_potential_layer_requires_both_rankings_and_bounds_its_extra_weights(self) -> None:
        layer = replace(self.parameters.layer, with_segments=True, with_potentials=True)
        with self.assertRaisesRegex(NetFileError, "layer weights must contain 8080 values"):
            encode_net(replace(self.parameters, layer=layer), {"name": "x"})
        wide = replace(layer, bias=(0,) * 80, output=(32767,) * 16,
                       weights=((0,) * 85 + (32767,) * 16) * 80)
        with self.assertRaisesRegex(NetFileError, "residual beyond"):
            encode_net(replace(self.parameters, layer=wide), {"name": "x"})
        with self.assertRaisesRegex(NetFileError, "requires segment"):
            encode_net(replace(self.parameters, layer=replace(wide, with_segments=False)),
                       {"name": "x"})

    def test_layers_the_engine_cannot_evaluate_exactly_are_refused(self) -> None:
        layer = self.parameters.layer
        cases = (
            (replace(layer, bias=layer.bias[:-1]), "layer biases must contain 80 values"),
            (replace(layer, weights=layer.weights + (0,)),
             "layer weights must contain 2480 values"),
            (replace(layer, output=(40000,) + layer.output[1:]), "must fit int16"),
            (replace(layer, bias=((1 << 30) + 1,) + layer.bias[1:]), "within \\+/-2\\^30"),
            (replace(layer, weights=(32767,) * 2480, output=(32767,) * 16),
             "residual beyond 2\\^29"),
        )
        for changed, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(NetFileError, reason):
                encode_net(replace(self.parameters, layer=changed), {"name": "x"})


class LayerTrainingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.features = write_feature_fixture(self.root / "features",
                                              rows=learnable_rows(1500, 1), corpus_id="layer")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _train(self, name: str, suite=pattern_gain_layer_suite, **options):
        config = [replace(suite()[0], max_steps=300)]
        with mock.patch("sys.stdout", io.StringIO()):
            return run_pattern_experiment(self.features, self.root / name,
                                          requested_device="cpu", seed=3, configs=config,
                                          **options)

    def test_every_method_trains_the_layer_and_reports_its_tables(self) -> None:
        dense = self._train("dense")
        model = dense["models"][0]
        self.assertEqual(model["parameters"], PARAMETER_COUNT + 5 * 16 * 31 + 16 + 16)
        self.assertEqual(np.shape(model["layer_weights"]), (5, 16, 31))
        self.assertEqual((len(model["layer_bias"]), len(model["layer_output"])), (16, 16))
        self.assertTrue(np.any(model["layer_output"]))
        self.assertEqual(dense["features"]["layer_names"],
                         [*GAIN_SUMMARY_NAMES, *RANKING_FEATURE_NAMES])
        quantization = model["quantization"]
        self.assertEqual(quantization["selection"], "fixed_scale_32_engine_contract")
        self.assertEqual(quantization["layer"]["definition"], LAYER_QUANTIZATION)
        self.assertEqual(np.shape(quantization["layer"]["bias"]), (5, 16))
        for name, options in (("lookup", {"method": "lookup"}),
                              ("pieces", {"piece_records": 173})):
            with self.subTest(method=name):
                other = self._train(name, **options)
                for key in ("layer_center", "layer_scale"):
                    np.testing.assert_allclose(other["features"][key], dense["features"][key],
                                               rtol=1e-12)
                for split in ("train", "validation"):
                    for metric in ("mae", "rmse"):
                        expected = model[split]["overall"][metric]
                        self.assertAlmostEqual(other["models"][0][split]["overall"][metric],
                                               expected, delta=0.02 * expected)

    def test_segments_split_at_opposing_stones_and_ignore_empty_spans(self) -> None:
        with MappedFeatureDataset(self.features) as dataset:
            batch = dataset.materialize("validation")
        patterns = np.zeros_like(batch.line_patterns)
        # X.X O .X. gives two mover spans. O also has a span of length two.
        base = sum(3**n for n in range(2, 7))
        for row, word in enumerate(("1012010", "0102101", "2021020")):
            patterns[row, 0] = base + int(word, 3)
        counts = segment_counts(replace(batch, line_patterns=patterns))
        np.testing.assert_array_equal(counts[0], counts[1])
        np.testing.assert_array_equal(counts[0, :27], counts[2, 27:])
        np.testing.assert_array_equal(counts[0, 27:], counts[2, :27])
        self.assertEqual({key: val for key, val in zip(SEGMENT_NAMES, counts[0], strict=True)
                          if val}, {"own_span_3_stones_2": 1, "own_span_3_stones_1": 1,
                                    "opponent_span_2_stones_1": 1})
        self.assertEqual(counts[3:].sum(), 0)

    def test_segment_layer_trains_evaluates_and_exports_as_v3(self) -> None:
        for name, options in (("dense", {}), ("lookup", {"method": "lookup"}),
                              ("pieces", {"piece_records": 173})):
            with self.subTest(method=name):
                report = self._train(name, pattern_gain_segment_suite, **options)
                self.assertEqual(report["features"]["layer_names"],
                                 [*GAIN_SUMMARY_NAMES, *RANKING_FEATURE_NAMES, *SEGMENT_NAMES])
                model = _quantized_model(report["models"][0])
                self.assertEqual(model.layer.weights.shape, (5, 16, 85))
                if name == "dense":
                    centers = report["features"]["layer_center"]
                else:
                    np.testing.assert_allclose(centers, report["features"]["layer_center"])
        with mock.patch("sys.stdout", io.StringIO()):
            run_pattern_evaluation(self.features, self.root / "lookup", self.root / "sealed")
        data = export_net(self.root / "lookup", name="run3/g000",
                          teacher="run2/g000", parent="run2/g000", created="2026-12-20")
        net = decode_net(data)
        self.assertEqual(net.design, PATTERN_GAIN_SEGMENT_DESIGN)
        self.assertEqual(net.parameters.parameter_count, 12189)
        self.assertEqual(encode_net(net.parameters, net.metadata), data)

    def test_potentials_preserve_wide_gains_missing_ranks_and_player_order(self) -> None:
        with MappedFeatureDataset(self.features) as dataset:
            batch = dataset.select(np.arange(3))
        # Every scoring line through the center is length seven with three
        # stones on either side. Its bonus is 2*8 + 4*8 + 3*16 + 2*32.
        base = sum(3**n for n in range(2, 7))
        word = sum(3**i for i in range(7) if i != 3)
        patterns = np.full_like(batch.line_patterns, base + word)
        patterns[1] = base + 2 * word
        gains = np.full_like(batch.own_gains, OCCUPIED_GAIN)
        gains[:2, 24] = 255
        values = potential_features(replace(batch, line_patterns=patterns,
                                             own_gains=gains, opponent_gains=gains))
        for row, own, opponent in ((0, 735, 255), (1, 255, 735)):
            np.testing.assert_array_equal(values[row], [990, 0, 0, 0, 0, 0] +
                                          [own, 990] * 3 + [own, 0, opponent, 0])
        np.testing.assert_array_equal(values[2], np.zeros(16))

    def test_potential_layer_trains_evaluates_and_exports_as_v4(self) -> None:
        for name, options in (("dense", {}), ("lookup", {"method": "lookup"}),
                              ("pieces", {"piece_records": 173})):
            with self.subTest(method=name):
                report = self._train(name, pattern_gain_potential_suite, **options)
                self.assertEqual(report["features"]["layer_names"],
                                 [*GAIN_SUMMARY_NAMES, *RANKING_FEATURE_NAMES,
                                  *SEGMENT_NAMES, *POTENTIAL_NAMES])
                self.assertEqual(report["models"][0]["parameters"], 13405)
                model = _quantized_model(report["models"][0])
                self.assertEqual(model.layer.weights.shape, (5, 16, 101))
                if name == "dense":
                    centers = report["features"]["layer_center"]
                else:
                    np.testing.assert_allclose(centers, report["features"]["layer_center"])
        with mock.patch("sys.stdout", io.StringIO()):
            run_pattern_evaluation(self.features, self.root / "lookup", self.root / "sealed")
        data = export_net(self.root / "lookup", name="run4/g000",
                          teacher="run3/g000", parent="run3/g000", created="2026-12-21")
        net = decode_net(data)
        self.assertEqual(net.design, PATTERN_GAIN_POTENTIAL_DESIGN)
        self.assertEqual(net.parameters.parameter_count, 13469)
        self.assertEqual(encode_net(net.parameters, net.metadata), data)

    def test_the_trained_net_evaluates_and_exports_as_pattern_gain_v2(self) -> None:
        report = self._train("training", method="lookup")
        with mock.patch("sys.stdout", io.StringIO()):
            evaluation = run_pattern_evaluation(self.features, self.root / "training",
                                                self.root / "evaluation")["evaluation"]
        self.assertAlmostEqual(evaluation["quantized_model_metrics"]["overall"]["mae"],
                               evaluation["model_metrics"]["overall"]["mae"], delta=0.3)
        net = decode_net(export_net(self.root / "training", name="run9/g000",
                                    teacher="run8/g004", parent="run8/g004",
                                    created="2026-11-21"))
        self.assertEqual(net.design, PATTERN_GAIN_LAYER_DESIGN)
        layer = report["models"][0]["quantization"]["layer"]
        self.assertEqual(net.parameters.layer.bias[16:32], tuple(layer["bias"][1]))
        self.assertEqual(net.parameters.layer.weights[31 * 17:31 * 18],
                         tuple(layer["weights"][1][1]))
        self.assertEqual(net.parameters.layer.output, tuple(layer["output"]))

    def test_the_report_s_tables_are_the_ones_the_parity_check_evaluates(self) -> None:
        report = self._train("training")["models"][0]
        model = _quantized_model(report)
        np.testing.assert_array_equal(model.layer.weights,
                                      report["quantization"]["layer"]["weights"])
        with MappedFeatureDataset(self.features) as dataset:
            batch = dataset.materialize("validation")
        np.testing.assert_array_equal(
            predict_quantized_fixed(batch, model),
            predict_quantized_fixed(batch, replace(model, layer=None)) +
            predict_layer_fixed(batch, model.layer, GAIN_KNOTS, model.fractional_bits))

    def test_the_layer_learns_what_the_gain_summaries_cannot_carry(self) -> None:
        features = write_feature_fixture(self.root / "signal", rows=_signal_rows(1500, 1),
                                         corpus_id="signal")
        misses = {}
        for name, suite in (("frozen", frozen_pattern_gain_suite),
                            ("layer", pattern_gain_layer_suite)):
            with mock.patch("sys.stdout", io.StringIO()):
                model = run_pattern_experiment(
                    features, self.root / name, requested_device="cpu", seed=3,
                    configs=[replace(suite()[0], max_steps=600)])["models"][0]
            misses[name] = (model["validation"]["overall"]["mae"],
                            model["quantization"]["validation"]["overall"]["mae"])
        for layer, frozen in zip(misses["layer"], misses["frozen"]):
            self.assertLess(layer, 0.6 * frozen)


class LayerArithmeticTest(unittest.TestCase):
    def test_fixed_point_values_follow_the_net_specification(self) -> None:
        parameters = _layer_parameters(4)
        layer = QuantizedLayer(
            bias=np.asarray(parameters.bias, dtype=np.int32).reshape(5, 16),
            weights=np.asarray(parameters.weights, dtype=np.int16).reshape(5, 16, 31),
            output=np.asarray(parameters.output, dtype=np.int16))
        with tempfile.TemporaryDirectory() as temporary:
            features = write_feature_fixture(Path(temporary) / "features",
                                             rows=learnable_rows(600, 2))
            with MappedFeatureDataset(features) as dataset:
                batch = dataset.materialize()
        residual = predict_layer_fixed(batch, layer, GAIN_KNOTS, 5)
        self.assertEqual({int(ply) for ply in batch.plys}, set(range(50)))
        self.assertTrue((residual > 32).any() and (residual < -32).any())
        inputs = layer_inputs(batch).astype(np.int64)
        for record in range(batch.records):
            self.assertEqual(int(residual[record]), _specified_residual(
                layer, int(batch.plys[record]), inputs[record].tolist()))


class LayerSuiteTest(unittest.TestCase):
    def test_the_frozen_suite_keeps_the_settings_earlier_reports_recorded(self) -> None:
        # A training report authenticates only against exactly its suite's settings.
        self.assertEqual(asdict(pattern_suite("frozen-pattern-gain")[0]), {
            "name": "frozen_c_line_0_28_49_gain_phase_5_huber8", "line_knots": (0, 28, 49),
            "gain_knots": GAIN_KNOTS, "loss": "huber", "huber_delta": 8.0, "l2": 1.0e-4,
            "learning_rate": 0.05, "max_steps": 2000, "evaluation_interval": 25,
            "patience_steps": 500})
        layer = asdict(pattern_suite("pattern-gain-v2")[0])
        self.assertEqual((layer["name"], layer["layer_units"], layer["layer_learning_rate"],
                          layer["max_steps"]),
                         ("pattern_gain_v2_layer_16_huber8", 16, 0.005, 4000))
        self.assertEqual(ENGINE_SUITE_NAMES, ("frozen-pattern-gain", "pattern-gain-v2",
                                              "pattern-gain-v3", "pattern-gain-v4"))
        v3 = asdict(pattern_suite("pattern-gain-v3")[0])
        self.assertEqual(v3, {**layer, "name": "pattern_gain_v3_segments_layer_16_huber8",
                              "segment_inputs": 54})
        v4 = asdict(pattern_suite("pattern-gain-v4")[0])
        self.assertEqual(v4, {**v3, "name": "pattern_gain_v4_potential_layer_16_huber8",
                              "potential_inputs": 16})

    def test_only_v4_rescales_units_with_room_for_an_extra_bit(self) -> None:
        for width in (31, 85, 101):
            weights = np.ones((5, 16, width))
            weights[-1, 0, -1] = -17.0
            layer = FoldedLayer(np.ones((5, 16)), weights, np.ones(16))
            raw = FoldedPatternModel("test", (0, 28, 49), GAIN_KNOTS, np.zeros(50),
                                     np.zeros((3, 1716)), np.zeros((5, 19)), layer)
            fixed = quantize_pattern_model(raw, 5).layer
            self.assertEqual(fixed.weights[-1, 0, -1], -17 * 1024)
            self.assertEqual((fixed.bias[0, 0], fixed.output[0]), (1024, 4096))
            factor = 2 if width == 101 else 1
            self.assertEqual((fixed.bias[0, 1], fixed.weights[0, 1, 0], fixed.output[1]),
                             (1024 * factor, 1024 * factor, 4096 // factor))

    def test_the_memory_estimate_covers_a_measured_training_with_the_layer(self) -> None:
        needed = training_estimate("lookup", 223_412, 39_941, with_layer=True)
        plain = training_estimate("lookup", 223_412, 39_941)
        self.assertTrue(2.35 <= needed.host / GIB <= 2.35 * 1.15)
        self.assertGreaterEqual(needed.device / GIB, 0.44)
        self.assertGreater(needed.host, plain.host)
        self.assertGreater(needed.device, plain.device)


if __name__ == "__main__":
    unittest.main()
