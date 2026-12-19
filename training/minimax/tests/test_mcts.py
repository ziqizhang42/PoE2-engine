from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

import numpy as np
import torch

from fixture import REPOSITORY, repository_temporary_directory
from poe2_training import mcts_training
from poe2_training.mcts_net import (
    CELL_COUNT,
    LOGIT_SCALE,
    MCTS_DESIGNS,
    MCTS_V0_DESIGN,
    MCTS_V1_DESIGN,
    MCTS_V2_DESIGN,
    MCTS_V3_DESIGN,
    MCTS_V4_DESIGN,
    MCTS_V5_DESIGN,
    policy_neighbors,
    LINE_ORBIT_COUNT,
    PHASE_COUNT,
    POLICY_LINE_CLASS_COUNT,
    V3_MAX_HIDDEN_BIAS,
    V3_MAX_LINE_EMBEDDING,
    V3_MAX_W1_LINE,
    V4_LAYER_PARTS,
    V4_MAX_BASE,
    V4_MAX_GAIN_WEIGHT,
    V4_MAX_ROW,
    MctsNetParameters,
    decode_mcts_net,
    encode_mcts_net,
    input_gain_summaries,
    integer_outputs,
    is_mcts_net,
    line_orbits,
    policy_line_classes,
    position_inputs,
    read_mcts_net,
    scoring_lines,
    square_classes,
    square_policy_line_classes,
    symmetric_squares,
)
from poe2_training.mcts_training import (
    FEATURE_DTYPE,
    OCCUPIED_GAIN,
    MctsDataError,
    POLICY_LINE_PADDING,
    fit,
    fit_policy_v3,
    gain_scaling,
    integer_parameters,
    line_orbit_ids,
    logits,
    metrics,
    open_mcts_features,
    parameters_from_report,
    policy_line_ids,
    quantize,
    record_gain_summaries,
    record_handicaps,
    record_inputs,
    tensor_chunks,
    tensors,
    train,
    window_train_splits,
)
from poe2_training.patterns import REVERSAL_ORBITS
from poe2_training.net_file import NetFileError, decode_net

MCTS_FIXTURES = REPOSITORY / "tests" / "fixtures" / "mcts-nets"
FIXTURES = MCTS_FIXTURES / MCTS_V0_DESIGN
REFERENCE_NET = FIXTURES / "reference.poe2net"
MINIMAX_NET = REPOSITORY / "tests" / "fixtures" / "nets" / "pattern-gain-v1" / "reference.poe2net"


def fixture_positions(design: str = MCTS_V0_DESIGN) -> list[tuple[int, int, list[int]]]:
    rows = []
    for line in (MCTS_FIXTURES / design / "positions.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        rows.append((int(fields[0], 16), int(fields[1], 16), [int(item) for item in fields[2:]]))
    return rows


def write_features(directory: Path, records: np.ndarray) -> None:
    """Write records as poe2_mcts_data features does."""
    directory.mkdir()
    data = records.tobytes()
    splits = {name: int(np.count_nonzero(records["split"] == index))
              for index, name in enumerate(("train", "validation", "test"))}
    manifest = json.dumps({
        "schema": "poe2-mcts-features", "schema_version": 1,
        "corpus": {"corpus_id": "test", "manifest_sha256": "0" * 64},
        "records": len(records), "splits": splits, "occupied_gain": OCCUPIED_GAIN,
        "features": {"file": "features.bin", "record_bytes": FEATURE_DTYPE.itemsize,
                     "sha256": hashlib.sha256(data).hexdigest()},
    }).encode()
    (directory / "features.bin").write_bytes(data)
    (directory / "manifest.json").write_bytes(manifest)
    (directory / "COMPLETE").write_text(
        f"poe2-mcts-features\nmanifest_sha256={hashlib.sha256(manifest).hexdigest()}\n")


def planted_records(parameters: MctsNetParameters, count: int, seed: int) -> np.ndarray:
    """Random positions whose visits and results follow the planted net's outputs."""
    generator = np.random.default_rng(seed)
    records = np.zeros(count, dtype=FEATURE_DTYPE)
    for index in range(count):
        ply = int(generator.integers(0, CELL_COUNT))
        squares = generator.permutation(CELL_COUNT)
        one = sum(1 << int(square) for square in squares[:(ply + 1) // 2])
        two = sum(1 << int(square) for square in squares[(ply + 1) // 2:ply])
        inputs = position_inputs(one, two)
        value, policy = integer_outputs(parameters, inputs)
        legal = sorted(policy)
        logit = np.array([policy[square] for square in legal], dtype=np.float64) / LOGIT_SCALE
        probabilities = np.exp(logit - logit.max())
        probabilities /= probabilities.sum()
        visits = generator.multinomial(400, probabilities)
        copies = int(generator.integers(1, 4))
        wins = generator.binomial(copies, 1.0 / (1.0 + np.exp(-value / LOGIT_SCALE)))
        record = records[index]
        record["player_one"], record["player_two"], record["ply"] = one, two, ply
        record["count"], record["result_sum"] = copies, 2 * wins
        record["split"] = index % 5 if index % 5 < 3 else 0
        record["visits"][legal] = visits
        record["visits"][legal[0]] += 1
        record["own_gains"][:] = [OCCUPIED_GAIN if gain is None else gain
                                  for gain in inputs.own_gains]
        record["opponent_gains"][:] = [OCCUPIED_GAIN if gain is None else gain
                                       for gain in inputs.opponent_gains]
        record["margin"] = inputs.margin
    return records


class MctsNetTest(unittest.TestCase):
    def test_reference_net_round_trips_to_identical_bytes(self) -> None:
        net = read_mcts_net(REFERENCE_NET)
        self.assertEqual(net.design, MCTS_V0_DESIGN)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), REFERENCE_NET.read_bytes())
        self.assertTrue(is_mcts_net(REFERENCE_NET))
        self.assertFalse(is_mcts_net(MINIMAX_NET))

    def test_each_reader_refuses_the_other_engines_designs(self) -> None:
        with self.assertRaisesRegex(NetFileError, "not an MCTS design"):
            decode_mcts_net(MINIMAX_NET.read_bytes())
        with self.assertRaisesRegex(NetFileError, "not supported"):
            decode_net(REFERENCE_NET.read_bytes())

    def test_damaged_and_out_of_range_nets_are_refused(self) -> None:
        data = bytearray(REFERENCE_NET.read_bytes())
        data[100] ^= 1
        with self.assertRaisesRegex(NetFileError, "damaged"):
            decode_mcts_net(bytes(data))
        net = read_mcts_net(REFERENCE_NET)
        wide = replace(net.parameters, value_intercept=(1 << 25, *net.parameters.value_intercept[1:]))
        with self.assertRaisesRegex(NetFileError, "intercepts"):
            encode_mcts_net(wide, net.metadata)

    def test_square_classes_follow_the_documented_numbering(self) -> None:
        classes = square_classes()
        named = {"a1": 0, "b1": 1, "c1": 2, "d1": 3, "b2": 4, "c2": 5, "d2": 6, "c3": 7,
                 "d3": 8, "d4": 9}
        for name, expected in named.items():
            square = (int(name[1]) - 1) * 7 + ord(name[0]) - ord("a")
            self.assertEqual(classes[square], expected, name)
        for square in range(CELL_COUNT):
            self.assertEqual({classes[image] for image in symmetric_squares(square)},
                             {classes[square]})

    def test_rules_reproduce_the_engines_fixture_outputs(self) -> None:
        self.assertEqual(sorted(path.name for path in MCTS_FIXTURES.iterdir()),
                         sorted(MCTS_DESIGNS))
        for design in MCTS_DESIGNS:
            net = read_mcts_net(MCTS_FIXTURES / design / "reference.poe2net")
            self.assertEqual(net.design, design)
            self.assertEqual(net.parameters.design, design)
            for player_one, player_two, expected in fixture_positions(design)[::5]:
                value, policy = integer_outputs(net.parameters,
                                                position_inputs(player_one, player_two))
                self.assertEqual([value, *(policy[square] for square in sorted(policy))],
                                 expected)

    def test_v1_reference_net_round_trips_and_names_its_design(self) -> None:
        path = MCTS_FIXTURES / MCTS_V1_DESIGN / "reference.poe2net"
        net = read_mcts_net(path)
        self.assertEqual(net.parameters.parameter_count, 5425)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), path.read_bytes())
        self.assertTrue(is_mcts_net(path))
        without = replace(net.parameters, line=None, gain=None)
        self.assertEqual(decode_mcts_net(encode_mcts_net(without, net.metadata)).design,
                         MCTS_V0_DESIGN)
        with self.assertRaisesRegex(NetFileError, "both line and gain"):
            encode_mcts_net(replace(net.parameters, gain=None), net.metadata)

    def test_v2_reference_net_round_trips_and_names_its_design(self) -> None:
        path = MCTS_FIXTURES / MCTS_V2_DESIGN / "reference.poe2net"
        net = read_mcts_net(path)
        self.assertEqual(net.parameters.parameter_count, 5425 + 7 * 3573)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), path.read_bytes())
        self.assertTrue(is_mcts_net(path))
        without = replace(net.parameters, policy_line=None)
        self.assertEqual(decode_mcts_net(encode_mcts_net(without, net.metadata)).design,
                         MCTS_V1_DESIGN)
        with self.assertRaisesRegex(NetFileError, "mcts-v1's line and gain"):
            encode_mcts_net(replace(net.parameters, line=None, gain=None), net.metadata)

    def test_v3_reference_net_round_trips_and_validates(self) -> None:
        path = MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net"
        net = read_mcts_net(path)
        self.assertEqual(net.design, MCTS_V3_DESIGN)
        self.assertEqual(net.parameters.design, MCTS_V3_DESIGN)
        self.assertEqual(net.parameters.parameter_count, 61001)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), path.read_bytes())
        self.assertTrue(is_mcts_net(path))
        with self.assertRaisesRegex(NetFileError, "policy line weights"):
            encode_mcts_net(replace(net.parameters, policy_line=None), net.metadata)
        with self.assertRaisesRegex(NetFileError, "all nine NNUE"):
            encode_mcts_net(replace(net.parameters, b3=None), net.metadata)
        with self.assertRaisesRegex(NetFileError, "line embeddings"):
            encode_mcts_net(
                replace(net.parameters,
                        line_emb=(V3_MAX_LINE_EMBEDDING + 1, *net.parameters.line_emb[1:])),
                net.metadata)
        with self.assertRaisesRegex(NetFileError, "w1_line"):
            encode_mcts_net(
                replace(net.parameters,
                        w1_line=(-(V3_MAX_W1_LINE + 1), *net.parameters.w1_line[1:])),
                net.metadata)
        with self.assertRaisesRegex(NetFileError, "hidden biases"):
            encode_mcts_net(
                replace(net.parameters, b3=(V3_MAX_HIDDEN_BIAS + 1,)), net.metadata)
        with self.assertRaisesRegex(NetFileError, "non-negative"):
            encode_mcts_net(replace(net.parameters, margin_slope=(-1,)), net.metadata)

    def test_v5_mixes_only_other_squares_sharing_a_line(self) -> None:
        for s, others in enumerate(policy_neighbors()):
            row, col = divmod(s, 7)
            expected = []
            for t in range(49):
                dr, dc = abs(t // 7 - row), abs(t % 7 - col)
                if t != s and (dr == 0 or dc == 0 or dr == dc):
                    expected.append(t)
            self.assertEqual(sorted(others), expected)

    def test_v5_extends_v4_and_checks_the_last_table(self) -> None:
        path = MCTS_FIXTURES / MCTS_V5_DESIGN / "reference.poe2net"
        net = read_mcts_net(path)
        v4 = read_mcts_net(MCTS_FIXTURES / MCTS_V4_DESIGN / "reference.poe2net")
        self.assertEqual(net.parameters.parameter_count, v4.parameters.parameter_count + 528)
        self.assertEqual(replace(net.parameters, policy_mix=None), v4.parameters)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), path.read_bytes())
        table = net.parameters.policy_mix
        assert table is not None
        for mix, reason in ((table[1:], "528 values"), ((-129, *table[1:]), "fit int8"),
                            ((*table[:511], 128, *table[512:]), "fit int8")):
            with self.assertRaisesRegex(NetFileError, reason):
                encode_mcts_net(replace(net.parameters, policy_mix=mix), net.metadata)
        with self.assertRaisesRegex(NetFileError, "rows and layer"):
            encode_mcts_net(replace(net.parameters, policy_layer=None), net.metadata)

    def test_v4_reference_net_round_trips_and_validates(self) -> None:
        path = MCTS_FIXTURES / MCTS_V4_DESIGN / "reference.poe2net"
        net = read_mcts_net(path)
        self.assertEqual(net.design, MCTS_V4_DESIGN)
        self.assertEqual(net.parameters.design, MCTS_V4_DESIGN)
        self.assertEqual(net.parameters.parameter_count, 61001 + 3573 * 32 + 4384)
        self.assertEqual(encode_mcts_net(net.parameters, net.metadata), path.read_bytes())
        self.assertTrue(is_mcts_net(path))
        v3_path = MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net"
        without = replace(net.parameters, policy_rows=None, policy_layer=None)
        self.assertEqual(encode_mcts_net(without, read_mcts_net(v3_path).metadata),
                         v3_path.read_bytes())
        layer = net.parameters.policy_layer
        assert layer is not None
        offsets = {}
        offset = 0
        for name, size in V4_LAYER_PARTS:
            offsets[name] = offset
            offset += size

        def with_layer(index: int, value: int) -> MctsNetParameters:
            return replace(net.parameters, policy_layer=(*layer[:index], value, *layer[index + 1:]))

        for parameters, reason in (
                (replace(net.parameters, policy_layer=None), "rows and layer"),
                (replace(net.parameters, b3=None), "all nine NNUE"),
                (replace(net.parameters, policy_rows=(-V4_MAX_ROW - 1,
                                                      *net.parameters.policy_rows[1:])),
                 "policy rows"),
                (with_layer(offsets["base"], V4_MAX_BASE + 1), "base weights"),
                (with_layer(offsets["own_gain"], V4_MAX_GAIN_WEIGHT + 1), "gain weights"),
                (with_layer(offsets["opponent_gain"], -V4_MAX_GAIN_WEIGHT - 1), "gain weights"),
                (with_layer(offsets["context"], 1 << 15), "fit int16")):
            with self.assertRaisesRegex(NetFileError, reason):
                encode_mcts_net(parameters, net.metadata)

    def test_v2_numbers_each_marked_line_pattern_with_its_reverse(self) -> None:
        tables = policy_line_classes()
        seen = np.zeros(POLICY_LINE_CLASS_COUNT, dtype=np.int64)
        for length, table in tables.items():
            for pattern in range(3 ** length):
                digits = [pattern // 3 ** place % 3 for place in range(length)]
                reversed_pattern = sum(digit * 3 ** place
                                       for place, digit in enumerate(reversed(digits)))
                for place in range(length):
                    if digits[place] != 0:
                        self.assertEqual(table[pattern, place], -1)
                        continue
                    seen[table[pattern, place]] += 1
                    self.assertEqual(table[reversed_pattern, length - 1 - place],
                                     table[pattern, place])
        self.assertTrue(set(seen.tolist()) <= {1, 2})
        # The empty two-square line, marked at either place, is the first class.
        self.assertEqual((tables[2][0, 0], tables[2][0, 1], tables[2][1, 1]), (0, 0, 1))

    def test_v2_policy_reads_every_line_through_a_square(self) -> None:
        empty = square_policy_line_classes(0, 0)
        lines_through = {square: sum(square in line for line in scoring_lines())
                         for square in range(CELL_COUNT)}
        self.assertEqual({square: len(classes) for square, classes in empty.items()},
                         lines_through)
        self.assertEqual(lines_through[0], 3)
        self.assertEqual(lines_through[24], 4)
        # A turned board marks the same classes on the turned squares.
        one, two = 1 << 0 | 1 << 1 | 1 << 24, 1 << 8 | 1 << 16
        classes = square_policy_line_classes(one, two)
        for symmetry in range(8):
            image = {square: symmetric_squares(square)[symmetry] for square in range(CELL_COUNT)}
            turned = square_policy_line_classes(
                *(sum(1 << image[square] for square in range(CELL_COUNT) if bits >> square & 1)
                  for bits in (one, two)))
            for square, square_classes_ in classes.items():
                self.assertEqual(sorted(turned[image[square]]), sorted(square_classes_))

    def test_v1_inputs_follow_the_board(self) -> None:
        # The empty board: every line is empty, and each player's 49 moves gain a point each.
        empty = position_inputs(0, 0)
        orbits = line_orbits(empty.own_stones, empty.opponent_stones)
        self.assertEqual(len(orbits), 36)
        self.assertEqual(input_gain_summaries(empty),
                         (1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0))
        # A turned or mirrored board reads the same orbits, and the stones' owners count from the
        # side to move.
        one, two = 1 << 0 | 1 << 1, 1 << 8 | 1 << 16
        inputs = position_inputs(one, two)
        turned = position_inputs(*(sum(1 << symmetric_squares(square)[3] for square in range(49)
                                       if bits >> square & 1) for bits in (one, two)))
        self.assertEqual(sorted(line_orbits(inputs.own_stones, inputs.opponent_stones)),
                         sorted(line_orbits(turned.own_stones, turned.opponent_stones)))
        self.assertEqual(input_gain_summaries(inputs), input_gain_summaries(turned))
        self.assertNotEqual(sorted(line_orbits(inputs.own_stones, inputs.opponent_stones)),
                            sorted(line_orbits(inputs.opponent_stones, inputs.own_stones)))


def stone_splits(records: np.ndarray) -> np.ndarray:
    """Split positions by their stones alone, as poe2_mcts_data does, so corpora agree on each."""
    key = (records["player_one"] ^ records["player_two"] * np.uint64(0x9E3779B97F4A7C15)) % 5
    return np.where(key < 3, key, 0).astype(np.uint8)


PLANTED = MctsNetParameters(
    square_class=tuple((index % 10) * 150 - 600 for index in range(70)),
    own_gain=(900,) * 7, opponent_gain=(500,) * 7,
    value_intercept=(-300,) * CELL_COUNT, value_slope=(80,) * CELL_COUNT)


class MctsTrainingTest(unittest.TestCase):
    def test_training_recovers_a_planted_net_and_writes_its_report(self) -> None:
        planted = PLANTED
        records = planted_records(planted, 1500, 7)
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            report = train(root / "features", root / "training", l2_grid=(1e-6, 1e-2),
                           max_iterations=300, threads=2)
            self.assertTrue((root / "training" / "COMPLETE").is_file())
            learned = parameters_from_report(report)
        self.assertNotIn("earlier_features", report)
        self.assertEqual(report["selected_l2"], 1e-6)
        self.assertEqual(report["clipped_parameters"], 0)
        self.assertLess(abs(learned.own_gain[3] - 900), 200)
        self.assertLess(abs(learned.opponent_gain[3] - 500), 200)
        # Each ply has its own slope from a few dozen positions, so only their median is close.
        self.assertLess(abs(float(np.median(learned.value_slope)) - 80), 25)
        validation = report["quantized"]["validation"]
        self.assertLess(validation["policy_cross_entropy"],
                        validation["policy_uniform_cross_entropy"])
        self.assertLess(validation["value_log_loss"], 0.6)

    def test_a_window_trains_on_earlier_train_splits_and_validates_on_its_own(self) -> None:
        own, earlier = planted_records(PLANTED, 600, 8), planted_records(PLANTED, 900, 9)
        for records in (own, earlier):
            records["split"] = stone_splits(records)
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "own", own)
            write_features(root / "earlier", earlier)
            features = open_mcts_features(root / "own")
            earlier_features = open_mcts_features(root / "earlier")
            expected = np.concatenate([own[own["split"] == 0], earlier[earlier["split"] == 0]])
            self.assertEqual(
                np.concatenate(list(window_train_splits(features, [earlier_features]))).tobytes(),
                expected.tobytes())
            report = train(root / "own", root / "training", l2_grid=(1e-6,), max_iterations=20,
                           threads=2, earlier_features=(root / "earlier",))
            held = own[own["split"] == 1][:1].copy()
            held["split"] = 0
            write_features(root / "leaky", np.concatenate([earlier, held]))
            with self.assertRaisesRegex(MctsDataError, "holds out"):
                list(window_train_splits(features, [open_mcts_features(root / "leaky")]))
        self.assertEqual(report["features"]["features_sha256"], features.features_sha256)
        [recorded] = report["earlier_features"]
        self.assertEqual(recorded["features_sha256"], earlier_features.features_sha256)
        self.assertEqual(recorded["manifest_sha256"], earlier_features.manifest_sha256)
        self.assertEqual(recorded["train_records"], int(np.count_nonzero(earlier["split"] == 0)))
        self.assertEqual(report["quantized"]["train"]["positions"], len(expected))
        self.assertEqual(report["quantized"]["validation"]["positions"],
                         int(np.count_nonzero(own["split"] == 1)))

    def test_chunks_fit_and_measure_as_one_batch_does(self) -> None:
        net = read_mcts_net(MCTS_FIXTURES / MCTS_V2_DESIGN / "reference.poe2net").parameters
        records = planted_records(net, 300, 13)
        for design in (MCTS_V0_DESIGN, MCTS_V1_DESIGN, MCTS_V2_DESIGN):
            whole = tensor_chunks(torch, [records], design)
            with mock.patch.object(mcts_training, "CHUNK_RECORDS", 64):
                chunks = tensor_chunks(torch, [records[:100], records[100:]], design)
            self.assertEqual([len(data.weight) for data in chunks], [64, 36, 64, 64, 64, 8])
            scaling = None
            if design != MCTS_V0_DESIGN:
                scaling = gain_scaling(torch, whole)
                chunked_scaling = gain_scaling(torch, chunks)
                self.assertTrue(torch.equal(scaling.center, chunked_scaling.center))
                self.assertTrue(torch.equal(scaling.scale, chunked_scaling.scale))
            (expected, expected_iterations), (fitted, iterations) = (
                fit(torch, data, 1e-4, 30, design, scaling) for data in (whole, chunks))
            self.assertEqual(iterations, expected_iterations)
            for name, value in expected.items():
                torch.testing.assert_close(fitted[name], value, rtol=0.0, atol=1e-9)
            expected_metrics, chunked_metrics = (metrics(torch, expected, data)
                                                 for data in (whole, chunks))
            self.assertEqual(chunked_metrics["positions"], len(records))
            for name, value in expected_metrics.items():
                self.assertAlmostEqual(chunked_metrics[name], value, places=12)

        # Also check mcts-v3 chunked policy fit and exact integer metrics.
        v3_net = read_mcts_net(MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net").parameters
        whole_v3 = tensor_chunks(torch, [records], MCTS_V3_DESIGN)
        with mock.patch.object(mcts_training, "CHUNK_RECORDS", 64):
            chunks_v3 = tensor_chunks(torch, [records[:100], records[100:]], MCTS_V3_DESIGN)
        (exp_p, exp_it), (fit_p, got_it) = (
            fit_policy_v3(torch, data, 1e-4, 30) for data in (whole_v3, chunks_v3))
        self.assertEqual(got_it, exp_it)
        for name, value in exp_p.items():
            torch.testing.assert_close(fit_p[name], value, rtol=0.0, atol=1e-9)
        v3_params = integer_parameters(torch, v3_net)
        m_whole = metrics(torch, v3_params, whole_v3)
        m_chunks = metrics(torch, v3_params, chunks_v3)
        for name, value in m_whole.items():
            self.assertAlmostEqual(m_chunks[name], value, places=12)

    def test_model_logits_are_the_engines_integers(self) -> None:
        net = read_mcts_net(REFERENCE_NET).parameters
        records = planted_records(net, 40, 3)
        data = tensors(torch, records)
        policy, value = logits(torch, integer_parameters(torch, net), data)
        for index, record in enumerate(records):
            expected_value, expected_policy = integer_outputs(
                net, position_inputs(int(record["player_one"]), int(record["player_two"])))
            self.assertEqual(round(float(value[index]) * LOGIT_SCALE), expected_value)
            for square, logit in expected_policy.items():
                self.assertEqual(round(float(policy[index, square]) * LOGIT_SCALE), logit)

    def test_v1_model_logits_are_the_engines_integers_within_its_rounding(self) -> None:
        net = read_mcts_net(MCTS_FIXTURES / MCTS_V1_DESIGN / "reference.poe2net").parameters
        records = planted_records(net, 60, 4)
        orbit_ids = line_orbit_ids(records)
        summaries = record_gain_summaries(records)
        data = tensors(torch, records, MCTS_V1_DESIGN)
        policy, value = logits(torch, integer_parameters(torch, net), data)
        for index, record in enumerate(records):
            inputs = record_inputs(record)
            self.assertEqual(tuple(orbit_ids[index]),
                             line_orbits(inputs.own_stones, inputs.opponent_stones))
            self.assertEqual(tuple(int(item) for item in summaries[index]),
                             input_gain_summaries(inputs))
            expected_value, expected_policy = integer_outputs(net, inputs)
            # The engine rounds the line part and the gain part once each.
            self.assertLessEqual(abs(float(value[index]) * LOGIT_SCALE - expected_value), 1.0)
            for square, logit in expected_policy.items():
                self.assertEqual(round(float(policy[index, square]) * LOGIT_SCALE), logit)

    def test_v2_model_logits_are_the_engines_integers_within_its_rounding(self) -> None:
        net = read_mcts_net(MCTS_FIXTURES / MCTS_V2_DESIGN / "reference.poe2net").parameters
        records = planted_records(net, 60, 5)
        ids = policy_line_ids(records)
        data = tensors(torch, records, MCTS_V2_DESIGN)
        policy, value = logits(torch, integer_parameters(torch, net), data)
        for index, record in enumerate(records):
            inputs = record_inputs(record)
            phase = min(inputs.ply // 7, PHASE_COUNT - 1)
            expected_ids = {square: sorted(phase * POLICY_LINE_CLASS_COUNT + item
                                           for item in classes)
                            for square, classes in square_policy_line_classes(
                                inputs.own_stones, inputs.opponent_stones).items()}
            for square in range(CELL_COUNT):
                self.assertEqual(sorted(int(item) for item in ids[index, square]
                                        if item != POLICY_LINE_PADDING),
                                 expected_ids.get(square, []))
            expected_value, expected_policy = integer_outputs(net, inputs)
            self.assertLessEqual(abs(float(value[index]) * LOGIT_SCALE - expected_value), 1.0)
            for square, logit in expected_policy.items():
                self.assertEqual(round(float(policy[index, square]) * LOGIT_SCALE), logit)

    def test_v3_model_logits_match_engines_integers_exactly(self) -> None:
        net = read_mcts_net(MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net").parameters
        records = planted_records(net, 60, 14)
        data = tensors(torch, records, MCTS_V3_DESIGN)
        policy, value = logits(torch, integer_parameters(torch, net), data)
        for index, record in enumerate(records):
            expected_value, expected_policy = integer_outputs(net, record_inputs(record))
            self.assertEqual(round(float(value[index]) * LOGIT_SCALE), expected_value)
            for square, logit in expected_policy.items():
                self.assertEqual(round(float(policy[index, square]) * LOGIT_SCALE), logit)

    def test_residual_logits_match_engines_integers_exactly(self) -> None:
        for design in (MCTS_V4_DESIGN, MCTS_V5_DESIGN):
            with self.subTest(design=design):
                self.check_residual_logits(design)

    def check_residual_logits(self, design: str) -> None:
        net = read_mcts_net(MCTS_FIXTURES / design / "reference.poe2net").parameters
        records = planted_records(net, 60, 16)
        data = tensors(torch, records, design)
        policy, value = logits(torch, integer_parameters(torch, net), data)
        for index, record in enumerate(records):
            expected_value, expected_policy = integer_outputs(net, record_inputs(record))
            self.assertEqual(round(float(value[index]) * LOGIT_SCALE), expected_value)
            for square, logit in expected_policy.items():
                self.assertEqual(round(float(policy[index, square]) * LOGIT_SCALE), logit)

    def test_residual_training_fits_and_exports_valid_net(self) -> None:
        for design in (MCTS_V4_DESIGN, MCTS_V5_DESIGN):
            with self.subTest(design=design):
                self.check_residual_training(design)

    def test_uniform_policy_training_preserves_value_targets_and_validation_counts(self) -> None:
        parent_path = MCTS_FIXTURES / MCTS_V4_DESIGN / "reference.poe2net"
        parent = read_mcts_net(parent_path)
        data = planted_records(parent.parameters, 150, 57)
        training = data["split"] == 0
        validation = data["split"] == 1
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "merged", data)
            single = data.copy()
            single["count"][training] = 1
            single["result_sum"][training] = 0
            write_features(root / "single", single)

            def fit_policy(source: str, weighting: str) -> dict:
                return train(root / source, root / (source + weighting), design=MCTS_V5_DESIGN,
                             threads=2, device="cpu", l2_grid=(1e-5,), max_iterations=10,
                             residual_epochs=2, residual_batch_size=32,
                             policy_weighting=weighting, frozen_value_net=parent_path)

            with mock.patch.object(mcts_training, "fit_value_v3", side_effect=AssertionError):
                report = fit_policy("merged", "uniform")
                control = fit_policy("single", "count")
                counted = fit_policy("merged", "count")
            self.assertEqual(report["parameters"], control["parameters"])
            self.assertNotEqual(report["parameters"], counted["parameters"])
            self.assertEqual(report["residual_fit"], control["residual_fit"])
            self.assertEqual(report["settings"]["frozen_value_sha256"], parent.sha256)
            self.assertEqual(report["settings"]["policy_weighting"], "uniform")
            self.assertNotIn("value_fits", report)
            self.assertEqual(report["fits"][0]["train"]["weight"], training.sum())
            self.assertEqual(report["quantized"]["validation"]["weight"],
                             data["count"][validation].sum())
            self.assertEqual(report["quantized"]["train"]["weight"], data["count"][training].sum())
            self.assertEqual(report["quantized"]["train"]["value_log_loss"],
                             counted["quantized"]["train"]["value_log_loss"])
            learned = parameters_from_report(report)
            for key in mcts_training.V3_VALUE_PARAMETER_SHAPES:
                self.assertEqual(getattr(learned, key), getattr(parent.parameters, key))

    def test_uniform_value_weights_preserve_scaling_targets_and_policy_weights(self) -> None:
        parent = read_mcts_net(MCTS_FIXTURES / MCTS_V4_DESIGN / "reference.poe2net")
        data = planted_records(parent.parameters, 150, 84)
        split = data["split"]
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", data)

            def fit(weighting: str) -> dict:
                return train(root / "features", root / weighting, threads=1, device="cpu",
                             design=MCTS_V5_DESIGN, l2_grid=(1e-4,), max_iterations=4,
                             value_epochs=2, value_batch_size=32, residual_epochs=1,
                             value_root_weight=0.5, value_weighting=weighting)

            with mock.patch.object(mcts_training, "fit_value_v3",
                                   wraps=mcts_training.fit_value_v3) as fit_value:
                counted = fit("count")
                uniform = fit("uniform")
            first, second = fit_value.call_args_list
            full, equal = first.args[1], second.args[1]
            for key in ("board_norm", "target", "orbits"):
                self.assertTrue(torch.equal(full[key], equal[key]))
            self.assertEqual(full["weight"].sum().item(), data["count"][split == 0].sum())
            self.assertTrue(torch.all(equal["weight"] == 1))
            self.assertTrue(torch.equal(first.args[2]["weight"], second.args[2]["weight"]))
            self.assertNotIn("value_weighting", counted["settings"])
            self.assertEqual(uniform["settings"]["value_weighting"], "uniform")
            self.assertEqual(uniform["fits"], counted["fits"])
            self.assertEqual(uniform["value_fits"][0]["train"]["weight"], (split == 0).sum())
            self.assertEqual(uniform["quantized"]["train"]["weight"], full["weight"].sum().item())
            self.assertNotEqual(uniform["parameters"]["w1_board"],
                                counted["parameters"]["w1_board"])

    def test_frozen_value_needs_nnue_and_excludes_value_training(self) -> None:
        args = dict(l2_grid=(1e-5,), max_iterations=1, threads=1, device="cpu")
        with self.assertRaisesRegex(MctsDataError, "NNUE net"):
            train(Path(), Path(), design=MCTS_V4_DESIGN, frozen_value_net=REFERENCE_NET, **args)
        with self.assertRaisesRegex(MctsDataError, "value fit"):
            train(Path(), Path(), design=MCTS_V4_DESIGN, value_root_weight=0.5,
                  frozen_value_net=MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net", **args)
        with self.assertRaisesRegex(MctsDataError, "residual policy"):
            train(Path(), Path(), design=MCTS_V3_DESIGN, policy_weighting="uniform", **args)
        with self.assertRaisesRegex(MctsDataError, "trainable NNUE"):
            train(Path(), Path(), design=MCTS_V5_DESIGN, value_weighting="uniform",
                  frozen_value_net=REFERENCE_NET, **args)
        with self.assertRaisesRegex(MctsDataError, "trainable NNUE"):
            train(Path(), Path(), design=MCTS_V2_DESIGN, value_weighting="uniform", **args)

    def check_residual_training(self, design: str) -> None:
        planted = read_mcts_net(MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net").parameters
        records = planted_records(planted, 1200, 17)
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            report = train(
                root / "features", root / "training", l2_grid=(1e-4,), max_iterations=40,
                threads=2, design=design, value_epochs=4, value_batch_size=256,
                value_lr=5e-3, value_weight_decay=(3e-4,), value_seed=1, device="cpu",
                residual_epochs=3, residual_batch_size=128, residual_seed=2)
            self.assertTrue((root / "training" / "COMPLETE").is_file())
            learned = parameters_from_report(report)
        self.assertEqual(report["design"], design)
        self.assertEqual(learned.design, design)
        if design == MCTS_V5_DESIGN:
            self.assertTrue(any(learned.policy_mix[-8:]))
        self.assertEqual(report["settings"]["residual_epochs"], 3)
        self.assertEqual([item["epoch"] for item in report["residual_fit"]["epochs"]], [1, 2, 3])
        self.assertIn(report["residual_fit"]["best_epoch"], (1, 2, 3))
        val = report["quantized"]["validation"]
        self.assertLess(val["policy_cross_entropy"], val["policy_uniform_cross_entropy"])
        self.assertEqual(decode_mcts_net(encode_mcts_net(learned, {"name": design})).parameters,
                         learned)

    def test_v3_training_fits_and_exports_valid_net(self) -> None:
        planted = read_mcts_net(MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net").parameters
        records = planted_records(planted, 1200, 15)
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            report = train(
                root / "features", root / "training", l2_grid=(1e-4,), max_iterations=40,
                threads=2, design=MCTS_V3_DESIGN, value_epochs=8, value_batch_size=256,
                value_lr=5e-3, value_weight_decay=(3e-4,), value_seed=1, device="cpu",
            )
            self.assertTrue((root / "training" / "COMPLETE").is_file())
            learned = parameters_from_report(report)
        self.assertEqual(report["design"], MCTS_V3_DESIGN)
        self.assertEqual(learned.design, MCTS_V3_DESIGN)
        self.assertEqual(report["clipped_parameters"], 0)
        self.assertIn("ranking_standardization", report["settings"])
        self.assertEqual(len(report["value_fits"]), 1)
        val = report["quantized"]["validation"]
        self.assertLess(val["policy_cross_entropy"], val["policy_uniform_cross_entropy"])
        self.assertLess(val["value_log_loss"], 0.65)
        # Encoded net round-trips cleanly.
        encoded = encode_mcts_net(learned, {"name": "test/v3"})
        self.assertEqual(decode_mcts_net(encoded).parameters, learned)

    def test_v2_fits_policy_line_patterns_that_v1_cannot(self) -> None:
        # Each class's weight is 600 times the side to move's stones two places from its mark less
        # the opponent's, at every phase: the gains read only the stones next to a square, so
        # mcts-v1's policy cannot express it.
        weights = np.zeros(POLICY_LINE_CLASS_COUNT, dtype=np.int64)
        for length, table in policy_line_classes().items():
            for pattern in range(3 ** length):
                digits = [pattern // 3 ** place % 3 for place in range(length)]
                for place in range(length):
                    if table[pattern, place] >= 0:
                        apart = [digits[other] for other in (place - 2, place + 2)
                                 if 0 <= other < length]
                        weights[table[pattern, place]] = 600 * (apart.count(1) - apart.count(2))
        planted = MctsNetParameters(
            square_class=(0,) * 70, own_gain=(0,) * 7, opponent_gain=(0,) * 7,
            value_intercept=(0,) * CELL_COUNT, value_slope=(0,) * CELL_COUNT,
            line=(0,) * (3 * LINE_ORBIT_COUNT), gain=(0,) * 95,
            policy_line=tuple(int(value) for value in np.tile(weights, PHASE_COUNT)))
        records = planted_records(planted, 2000, 12)
        reports = {}
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            for design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN):
                reports[design] = train(root / "features", root / design, l2_grid=(1e-6,),
                                        max_iterations=200, threads=2, design=design)
        v2 = reports[MCTS_V2_DESIGN]
        self.assertEqual(v2["design"], MCTS_V2_DESIGN)
        self.assertEqual(parameters_from_report(v2).design, MCTS_V2_DESIGN)
        self.assertEqual(v2["clipped_parameters"], 0)
        # 1,200 training positions are too few for 25,011 policy weights to generalize; the test
        # asks only that v2 can express what v1 cannot.
        train_loss = {design: report["fits"][0]["train"]["policy_cross_entropy"]
                      for design, report in reports.items()}
        self.assertLess(train_loss[MCTS_V2_DESIGN], train_loss[MCTS_V1_DESIGN] - 0.1)

    def test_v1_fits_line_patterns_that_v0_cannot(self) -> None:
        # Each orbit's weight is 400 times the side to move's stones in it less the opponent's.
        balance = np.zeros(LINE_ORBIT_COUNT, dtype=np.int64)
        for raw, orbit in enumerate(REVERSAL_ORBITS.raw_to_orbit):
            length = next(length for length, offset in zip(range(7, 1, -1),
                                                           REVERSAL_ORBITS.pattern_offsets[::-1])
                          if raw >= offset)
            code = raw - REVERSAL_ORBITS.pattern_offsets[length - 2]
            digits = [code // 3 ** place % 3 for place in range(length)]
            balance[orbit] = digits.count(1) - digits.count(2)
        planted = MctsNetParameters(
            square_class=tuple((index % 10) * 150 - 600 for index in range(70)),
            own_gain=(900,) * 7, opponent_gain=(500,) * 7,
            value_intercept=(-300,) * CELL_COUNT, value_slope=(0,) * CELL_COUNT,
            line=tuple(int(value) for value in np.tile(400 * balance, 3)),
            gain=(0,) * 95)
        records = planted_records(planted, 2500, 11)
        reports = {}
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            for design in (MCTS_V0_DESIGN, MCTS_V1_DESIGN):
                reports[design] = train(root / "features", root / design, l2_grid=(1e-6, 1e-2),
                                        max_iterations=300, threads=2, design=design)
        v1 = reports[MCTS_V1_DESIGN]
        self.assertEqual(v1["design"], MCTS_V1_DESIGN)
        self.assertEqual(parameters_from_report(v1).parameter_count, 5425)
        self.assertEqual(v1["clipped_parameters"], 0)
        self.assertIn("gain_standardization", v1["settings"])
        self.assertNotIn("gain_standardization", reports[MCTS_V0_DESIGN]["settings"])
        selected = next(item for item in v1["fits"] if item["l2"] == v1["selected_l2"])
        self.assertLess(abs(v1["quantized"]["validation"]["value_log_loss"] -
                            selected["validation"]["value_log_loss"]), 0.001)
        # 1,500 training positions are too few for 5,148 line weights to generalize; the test
        # asks only that v1 can express what v0 cannot.
        least = {design: next(item for item in report["fits"] if item["l2"] == 1e-6)
                 for design, report in reports.items()}
        self.assertLess(least[MCTS_V1_DESIGN]["train"]["value_log_loss"],
                        least[MCTS_V0_DESIGN]["train"]["value_log_loss"] - 0.1)

    def test_quantization_rounds_and_counts_clipping(self) -> None:
        parameters = {
            "square_class": torch.full((7, 10), 0.5),
            "own_gain": torch.full((7,), 40.0),
            "opponent_gain": torch.zeros(7),
            "value_intercept": torch.full((49,), -0.25),
            "value_slope": torch.full((49,), 1.0 / 2048),
        }
        integers, clipped = quantize(parameters)
        self.assertEqual(clipped, 7)
        self.assertEqual(integers.square_class[0], 512)
        self.assertEqual(integers.own_gain[0], 32767)
        self.assertEqual(integers.value_intercept[0], -256)

    def test_records_read_margins_against_the_handicap_their_games_were_played_to(self) -> None:
        # Player one's pair scores 2 points and player two's stone 1, so player two, to move, is
        # behind by 2 half-points before the handicap.
        one, two = 1 << 0 | 1 << 1, 1 << 8
        self.assertEqual(position_inputs(one, two).margin, 9)
        self.assertEqual(position_inputs(one, two, 14).margin, 12)
        self.assertEqual(position_inputs(one | 1 << 20, two, 14).margin, 2 * (3 - 1) - 14)
        records = planted_records(read_mcts_net(REFERENCE_NET).parameters, 4, 6)
        self.assertEqual(record_handicaps(records).tolist(), [11, 11, 11, 11])
        records["handicap_offset"] = [-11, 3, 9, 89]
        self.assertEqual(record_handicaps(records).tolist(), [0, 14, 20, 100])
        with repository_temporary_directory() as temporary:
            root = Path(temporary) / "features"
            records["reserved"][2] = 1
            write_features(root, records)
            with self.assertRaisesRegex(MctsDataError, "nonzero reserved byte"):
                open_mcts_features(root)

    def test_v3_value_root_weight_blends_outcome_with_root_value(self) -> None:
        net = read_mcts_net(MCTS_FIXTURES / MCTS_V3_DESIGN / "reference.poe2net").parameters
        records = planted_records(net, 120, 19)
        # Set game outcomes to 0 (all losses) and root values to 1.0 (all wins) so weight 1.0
        # must pull the trained value head strongly positive while weight 0.0 pulls it negative.
        records["count"] = 2
        records["result_sum"] = 0
        records["root_value_sum"] = 2.0
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            with self.assertRaisesRegex(MctsDataError, "between 0 and 1"):
                train(root / "features", root / "bad", l2_grid=(1e-4,), max_iterations=10,
                      threads=2, design=MCTS_V3_DESIGN, value_epochs=2, value_root_weight=1.5,
                      device="cpu")
            with self.assertRaisesRegex(MctsDataError, "only supported for mcts-v3"):
                train(root / "features", root / "v2", l2_grid=(1e-4,), max_iterations=10,
                      threads=2, design=MCTS_V2_DESIGN, value_root_weight=0.5)
            out_zero = train(root / "features", root / "zero", l2_grid=(1e-4,), max_iterations=10,
                             threads=2, design=MCTS_V3_DESIGN, value_epochs=12, value_batch_size=32,
                             value_lr=2e-2, value_weight_decay=(1e-3,), value_root_weight=0.0,
                             device="cpu")
            out_root = train(root / "features", root / "root", l2_grid=(1e-4,), max_iterations=10,
                             threads=2, design=MCTS_V3_DESIGN, value_epochs=12, value_batch_size=32,
                             value_lr=2e-2, value_weight_decay=(1e-3,), value_root_weight=1.0,
                             device="cpu")
        self.assertNotIn("value_root_weight", out_zero["settings"])
        self.assertEqual(out_root["settings"]["value_root_weight"], 1.0)
        val_chunks = tensor_chunks(torch, [records[records["split"] == 1]], MCTS_V3_DESIGN)
        _, zero_logits = logits(torch, integer_parameters(torch, parameters_from_report(out_zero)),
                                val_chunks[0])
        _, root_logits = logits(torch, integer_parameters(torch, parameters_from_report(out_root)),
                                val_chunks[0])
        self.assertLess(float(zero_logits.mean()), -0.5)
        self.assertGreater(float(root_logits.mean()), 0.5)

    def test_damaged_features_are_refused(self) -> None:
        records = planted_records(read_mcts_net(REFERENCE_NET).parameters, 10, 5)
        with repository_temporary_directory() as temporary:
            root = Path(temporary) / "features"
            write_features(root, records)
            self.assertEqual(len(open_mcts_features(root).records), 10)
            with (root / "features.bin").open("r+b") as features:
                features.seek(5)
                features.write(b"\x01")
            with self.assertRaisesRegex(MctsDataError, "does not match"):
                open_mcts_features(root)


if __name__ == "__main__":
    unittest.main()
