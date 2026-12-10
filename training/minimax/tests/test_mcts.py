from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fixture import REPOSITORY, repository_temporary_directory
from poe2_training.mcts_net import (
    CELL_COUNT,
    LOGIT_SCALE,
    MCTS_V0_DESIGN,
    MctsV0Parameters,
    decode_mcts_net,
    encode_mcts_net,
    integer_outputs,
    is_mcts_net,
    position_inputs,
    read_mcts_net,
    square_classes,
    symmetric_squares,
)
from poe2_training.mcts_training import (
    FEATURE_DTYPE,
    OCCUPIED_GAIN,
    MctsDataError,
    integer_parameters,
    logits,
    open_mcts_features,
    parameters_from_report,
    quantize,
    tensors,
    train,
)
from poe2_training.net_file import NetFileError, decode_net

FIXTURES = REPOSITORY / "tests" / "fixtures" / "mcts-nets" / MCTS_V0_DESIGN
REFERENCE_NET = FIXTURES / "reference.poe2net"
MINIMAX_NET = REPOSITORY / "tests" / "fixtures" / "nets" / "pattern-gain-v1" / "reference.poe2net"


def fixture_positions() -> list[tuple[int, int, list[int]]]:
    rows = []
    for line in (FIXTURES / "positions.txt").read_text().splitlines():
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


def planted_records(parameters: MctsV0Parameters, count: int, seed: int) -> np.ndarray:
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
        parameters = read_mcts_net(REFERENCE_NET).parameters
        for player_one, player_two, expected in fixture_positions()[::5]:
            value, policy = integer_outputs(parameters, position_inputs(player_one, player_two))
            self.assertEqual([value, *(policy[square] for square in sorted(policy))], expected)


class MctsTrainingTest(unittest.TestCase):
    def test_training_recovers_a_planted_net_and_writes_its_report(self) -> None:
        planted = MctsV0Parameters(
            square_class=tuple((index % 10) * 150 - 600 for index in range(70)),
            own_gain=(900,) * 7, opponent_gain=(500,) * 7,
            value_intercept=(-300,) * CELL_COUNT, value_slope=(80,) * CELL_COUNT)
        records = planted_records(planted, 1500, 7)
        with repository_temporary_directory() as temporary:
            root = Path(temporary)
            write_features(root / "features", records)
            report = train(root / "features", root / "training", l2_grid=(1e-6, 1e-2),
                           max_iterations=300, threads=2)
            self.assertTrue((root / "training" / "COMPLETE").is_file())
            learned = parameters_from_report(report)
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
