"""Export a trained MCTS net and check it against the engine before it plays."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .mcts_net import (
    CELL_COUNT,
    PLAYER_TWO_HANDICAP_HALF_POINTS,
    MctsNetParameters,
    encode_mcts_net,
    integer_outputs,
    position_inputs,
    read_mcts_net,
    symmetric_squares,
)
from .mcts_training import (
    OCCUPIED_GAIN,
    integer_parameters,
    metrics,
    open_mcts_features,
    parameters_from_report,
    record_handicaps,
    record_inputs,
    split_records,
    tensor_chunks,
)
from .net_file import net_metadata
from .shared import atomic_write_bytes, open_json_report

TRAINING_SCHEMA = "poe2-mcts-training"
SYMMETRY_COUNT = 8


class CandidateCheckError(ValueError):
    """Raised when an exported net disagrees with its training or the engine."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CandidateCheckError(message)


def export(training: Path, output: Path, *, name: str, teacher: str, created: str,
           parent: str | None) -> dict[str, Any]:
    """Write the net a training report selected, with its lineage, create-only."""
    report, digest = open_json_report(training, schema=TRAINING_SCHEMA)
    parameters = parameters_from_report(report)
    features = report["features"]
    data = encode_mcts_net(parameters, net_metadata(
        name=name, teacher=teacher, parent=parent, created=created,
        corpus=features["corpus"]["corpus_id"],
        corpus_digest=features["corpus"]["manifest_sha256"],
        feature_binary_sha256=features["features_sha256"], training_report_sha256=digest))
    atomic_write_bytes(output, data)
    net = read_mcts_net(output)
    return {"name": net.name, "net_id": net.net_id, "sha256": net.sha256,
            "training_report_sha256": digest}


def transformed(bits: int, symmetry: int) -> int:
    result = 0
    for square in range(CELL_COUNT):
        if bits >> square & 1:
            result |= 1 << symmetric_squares(square)[symmetry]
    return result


Position = tuple[int, int, int]


def _infer(binary: Path, net: Path, positions: list[Position],
           iterations: int | None = None) -> str:
    # A position at 5.5 points names no handicap, as every line did before records had one.
    text = "".join(f"{one:016x} {two:016x}\n" if handicap == PLAYER_TWO_HANDICAP_HALF_POINTS
                   else f"{one:016x} {two:016x} {handicap}\n"
                   for one, two, handicap in positions)
    command = [str(binary), "--net", str(net)]
    if iterations is not None:
        command += ["--iterations", str(iterations)]
    completed = subprocess.run(command, input=text, capture_output=True, text=True, check=False)
    _require(completed.returncode == 0,
             f"{binary} failed: {completed.stderr.strip() or completed.returncode}")
    return completed.stdout


def _engine_outputs(text: str, positions: list[Position]) -> list[list[int]]:
    lines = text.splitlines()
    _require(len(lines) == len(positions), "the inference tool printed the wrong number of lines")
    return [[int(item) for item in line.split()] for line in lines]


def _record_outputs(parameters: MctsNetParameters, record: np.void) -> list[int]:
    """The integer outputs of a feature record, computed from its gains as the engine does."""
    value, policy = integer_outputs(parameters, record_inputs(record))
    return [value, *(policy[square] for square in sorted(policy))]


def check(features_directory: Path, net_path: Path, inference_binary: Path, *, samples: int,
          benchmark_iterations: int) -> dict[str, Any]:
    """Compare the net's outputs in Python and in the engine, on test positions and every
    turn and mirror of them; audit the features against the rules; time inference; and return
    the net's sealed test metrics."""
    import torch

    net = read_mcts_net(net_path)
    features = open_mcts_features(features_directory)
    test = split_records(features.records, "test")
    _require(len(test) > 0, "the features have no test positions")
    generator = np.random.default_rng(0)
    chosen = test[np.sort(generator.choice(len(test), size=min(samples, len(test)),
                                           replace=False))]
    positions = [(int(record["player_one"]), int(record["player_two"]), int(handicap))
                 for record, handicap in zip(chosen, record_handicaps(chosen), strict=True)]
    engine = _engine_outputs(_infer(inference_binary, net_path, positions), positions)
    mismatches = sum(1 for record, outputs in zip(chosen, engine, strict=True)
                     if _record_outputs(net.parameters, record) != outputs)
    _require(mismatches == 0, f"{mismatches} of {len(positions)} positions differ between "
                              "Python and the inference tool")

    rule_mismatches = 0
    for record, (one, two, handicap) in zip(chosen, positions, strict=True):
        inputs = position_inputs(one, two, handicap)
        own = [OCCUPIED_GAIN if gain is None else gain for gain in inputs.own_gains]
        opponent = [OCCUPIED_GAIN if gain is None else gain for gain in inputs.opponent_gains]
        if (own != record["own_gains"].tolist() or opponent != record["opponent_gains"].tolist()
                or inputs.margin != int(record["margin"]) or inputs.ply != int(record["ply"])):
            rule_mismatches += 1
    _require(rule_mismatches == 0,
             f"{rule_mismatches} feature records differ from the rules (docs/rules.md)")

    symmetry_positions = positions[:max(1, min(len(positions), samples // SYMMETRY_COUNT))]
    turned = [(transformed(one, symmetry), transformed(two, symmetry), handicap)
              for one, two, handicap in symmetry_positions for symmetry in range(SYMMETRY_COUNT)]
    turned_outputs = _engine_outputs(_infer(inference_binary, net_path, turned), turned)
    for index, (one, two, _) in enumerate(symmetry_positions):
        base = turned_outputs[index * SYMMETRY_COUNT]
        legal = [square for square in range(CELL_COUNT) if not (one | two) >> square & 1]
        policy = dict(zip(legal, base[1:], strict=True))
        for symmetry in range(1, SYMMETRY_COUNT):
            outputs = turned_outputs[index * SYMMETRY_COUNT + symmetry]
            images = sorted((symmetric_squares(square)[symmetry], policy[square]) for square in legal)
            _require(outputs == [base[0], *(logit for _, logit in images)],
                     "a turned or mirrored position gives other outputs than the turned ones")

    started = time.perf_counter()
    _infer(inference_binary, net_path, positions, benchmark_iterations)
    seconds = time.perf_counter() - started
    test_metrics = metrics(torch, integer_parameters(torch, net.parameters),
                           tensor_chunks(torch, [test], net.design))
    return {
        "net_sha256": net.sha256, "parity_positions": len(positions),
        "symmetry_positions": len(symmetry_positions) * SYMMETRY_COUNT,
        "rule_audit_positions": len(positions),
        "benchmark": {"positions": len(positions), "iterations": benchmark_iterations,
                      "seconds": seconds,
                      "positions_per_second": len(positions) * benchmark_iterations / seconds},
        "test": test_metrics,
    }


def read_openings(path: Path, count: int) -> list[str]:
    """Return the book's first count openings, as move lists."""
    openings = []
    for line in path.read_text(encoding="utf-8").splitlines():
        moves = line.partition("#")[0].strip()
        if moves:
            openings.append(moves)
    _require(bool(openings), f"opening book has no positions: {path}")
    return openings[:count]


def _search_once(engine: Path, arguments: list[str], openings: list[str],
                 nodes: int) -> tuple[list[str], float]:
    script = ["poe2"]
    for opening in openings:
        script += ["newgame",
                   f"position startpos handicap {PLAYER_TWO_HANDICAP_HALF_POINTS} moves {opening}",
                   f"go nodes {nodes}"]
    script.append("quit")
    started = time.perf_counter()
    completed = subprocess.run([str(engine), *arguments], input="\n".join(script) + "\n",
                               capture_output=True, text=True, check=False)
    seconds = time.perf_counter() - started
    _require(completed.returncode == 0,
             f"{engine} failed: {completed.stderr.strip() or completed.returncode}")
    moves = [line.split()[1] for line in completed.stdout.splitlines()
             if line.startswith("bestmove ")]
    _require(len(moves) == len(openings), "the engine did not answer every search")
    return moves, seconds


def search(engine: Path, net: Path, opening_book: Path, *, positions: int, nodes: int,
           engine_arguments: list[str]) -> dict[str, Any]:
    """Search opening positions twice with the net and require the same legal moves."""
    openings = read_openings(opening_book, positions)
    arguments = [*engine_arguments, "--net", str(net)]
    first, seconds = _search_once(engine, arguments, openings, nodes)
    second, _ = _search_once(engine, arguments, openings, nodes)
    _require(first == second, "a search with a simulation limit gave two different moves")
    for opening, move in zip(openings, first, strict=True):
        _require(move not in opening.split(), f"the engine played the taken square {move}")
    return {"positions": len(openings), "simulations": nodes, "seconds": seconds,
            "simulations_per_second": len(openings) * nodes / seconds, "moves": first}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("--training", type=Path, required=True)
    exporter.add_argument("--output", type=Path, required=True)
    exporter.add_argument("--name", required=True)
    exporter.add_argument("--teacher", required=True)
    exporter.add_argument("--created", required=True)
    exporter.add_argument("--parent")
    checker = commands.add_parser("check")
    checker.add_argument("--features", type=Path, required=True)
    checker.add_argument("--net", type=Path, required=True)
    checker.add_argument("--inference-binary", type=Path, required=True)
    checker.add_argument("--samples", type=int, default=2048)
    checker.add_argument("--benchmark-iterations", type=int, default=100)
    searcher = commands.add_parser("search")
    searcher.add_argument("--engine", type=Path, required=True)
    searcher.add_argument("--net", type=Path, required=True)
    searcher.add_argument("--opening-book", type=Path, required=True)
    searcher.add_argument("--positions", type=int, default=16)
    searcher.add_argument("--nodes", type=int, default=2000)
    searcher.add_argument("engine_arguments", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    if arguments.command == "export":
        result = export(arguments.training, arguments.output, name=arguments.name,
                        teacher=arguments.teacher, created=arguments.created,
                        parent=arguments.parent)
    elif arguments.command == "search":
        result = search(arguments.engine, arguments.net, arguments.opening_book,
                        positions=arguments.positions, nodes=arguments.nodes,
                        engine_arguments=[item for item in arguments.engine_arguments
                                          if item != "--"])
    else:
        result = check(arguments.features, arguments.net, arguments.inference_binary,
                       samples=arguments.samples,
                       benchmark_iterations=arguments.benchmark_iterations)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
