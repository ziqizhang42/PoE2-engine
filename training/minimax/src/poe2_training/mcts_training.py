"""Train mcts-v0 nets on MCTS self-play features (docs/mcts-data.md)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mcts_net import (
    CELL_COUNT,
    LOGIT_SCALE,
    MAXIMUM_VALUE_INTERCEPT,
    MCTS_V0_DESIGN,
    PHASE_COUNT,
    PLIES_PER_PHASE,
    SQUARE_CLASS_COUNT,
    MctsV0Parameters,
    PositionInputs,
    square_classes,
    validate_parameters,
)
from .shared import (
    complete_json_report,
    git_provenance,
    reserve_report_directory,
    runtime_provenance,
    sha256_file,
    training_source_digest,
)
from .workflow_state import now_utc

FEATURES_SCHEMA = "poe2-mcts-features"
CORPUS_SCHEMA = "poe2-mcts-selfplay"
TRAINING_SCHEMA = "poe2-mcts-training"
TRAINING_SCHEMA_VERSION = 1
OCCUPIED_GAIN = -32768
SPLITS = ("train", "validation", "test")
DEFAULT_L2 = (1e-6, 1e-4, 1e-2)
DEFAULT_MAX_ITERATIONS = 500
DEFAULT_THREADS = 8
CALIBRATION_BINS = 10
MARGIN_SCALE = 32.0

# One feature record of docs/mcts-data.md, little-endian and packed.
FEATURE_DTYPE = np.dtype([
    ("player_one", "<u8"), ("player_two", "<u8"), ("count", "<u4"), ("result_sum", "<u4"),
    ("final_margin_sum", "<i4"), ("ply", "u1"), ("split", "u1"), ("reserved", "<u2"),
    ("root_value_sum", "<f8"), ("visits", "<u4", (CELL_COUNT,)),
    ("own_gains", "<i2", (CELL_COUNT,)), ("opponent_gains", "<i2", (CELL_COUNT,)),
    ("margin", "<i4"),
])
assert FEATURE_DTYPE.itemsize == 436


class MctsDataError(ValueError):
    """Raised when MCTS self-play data is missing, damaged, or not what it claims."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MctsDataError(message)


@dataclass(frozen=True)
class MctsFeatures:
    """An authenticated features artifact and its records."""

    directory: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    features_sha256: str
    records: np.ndarray


def open_mcts_features(directory: Path) -> MctsFeatures:
    """Authenticate a COMPLETE features artifact and return its records."""
    directory = Path(directory)
    complete = directory / "COMPLETE"
    manifest_path = directory / "manifest.json"
    features_path = directory / "features.bin"
    _require(directory.is_dir() and complete.is_file() and manifest_path.is_file() and
             features_path.is_file() and not (directory / "INCOMPLETE").exists(),
             f"MCTS features are not a completed artifact: {directory}")
    manifest_sha256 = sha256_file(manifest_path)
    _require(complete.read_text(encoding="utf-8") ==
             f"{FEATURES_SCHEMA}\nmanifest_sha256={manifest_sha256}\n",
             f"MCTS features manifest does not match its COMPLETE marker: {directory}")
    manifest = json.loads(manifest_path.read_bytes())
    _require(manifest.get("schema") == FEATURES_SCHEMA and manifest.get("schema_version") == 1,
             f"MCTS features schema is unsupported: {directory}")
    described = manifest.get("features", {})
    features_sha256 = sha256_file(features_path)
    _require(described.get("record_bytes") == FEATURE_DTYPE.itemsize and
             described.get("sha256") == features_sha256 and
             manifest.get("occupied_gain") == OCCUPIED_GAIN,
             f"MCTS features file does not match its manifest: {directory}")
    records = np.fromfile(features_path, dtype=FEATURE_DTYPE)
    _require(len(records) == manifest.get("records"),
             f"MCTS features hold {len(records)} records, not {manifest.get('records')}")
    counts = {name: int(np.count_nonzero(records["split"] == index))
              for index, name in enumerate(SPLITS)}
    _require(counts == manifest.get("splits"), f"MCTS features splits differ: {directory}")
    _require(bool(np.all(records["count"] > 0)) and
             bool(np.all(records["visits"].sum(axis=1, dtype=np.uint64) > 0)),
             f"MCTS features have a record without copies or visits: {directory}")
    return MctsFeatures(directory=directory, manifest=manifest, manifest_sha256=manifest_sha256,
                        features_sha256=features_sha256, records=records)


def record_inputs(record: np.void) -> PositionInputs:
    """Return what mcts-v0 reads from one feature record."""
    def gains(field: str) -> tuple[int | None, ...]:
        return tuple(None if gain == OCCUPIED_GAIN else int(gain) for gain in record[field])

    return PositionInputs(ply=int(record["ply"]), own_gains=gains("own_gains"),
                          opponent_gains=gains("opponent_gains"), margin=int(record["margin"]))


@dataclass(frozen=True)
class Tensors:
    """One split's records as the model reads them."""

    legal: Any
    own: Any
    opponent: Any
    target: Any
    phase: Any
    ply: Any
    margin: Any
    value_target: Any
    weight: Any


def tensors(torch: Any, records: np.ndarray) -> Tensors:
    """Return the inputs and targets of records; each counts as often as the games reached it."""
    legal = records["own_gains"] != OCCUPIED_GAIN
    visits = records["visits"].astype(np.float64)
    ply = records["ply"].astype(np.int64)
    float64 = torch.float64
    return Tensors(
        legal=torch.from_numpy(legal),
        own=torch.from_numpy(np.where(legal, records["own_gains"], 0).astype(np.float64)),
        opponent=torch.from_numpy(
            np.where(legal, records["opponent_gains"], 0).astype(np.float64)),
        target=torch.from_numpy(visits / visits.sum(axis=1, keepdims=True)),
        phase=torch.from_numpy(np.minimum(ply // PLIES_PER_PHASE, PHASE_COUNT - 1)),
        ply=torch.from_numpy(ply),
        margin=torch.from_numpy(records["margin"].astype(np.float64)),
        value_target=torch.from_numpy(
            records["result_sum"].astype(np.float64) / (2.0 * records["count"])),
        weight=torch.as_tensor(records["count"].astype(np.float64), dtype=float64),
    )


PARAMETER_SHAPES = {
    "square_class": (PHASE_COUNT, SQUARE_CLASS_COUNT),
    "own_gain": (PHASE_COUNT,),
    "opponent_gain": (PHASE_COUNT,),
    "value_intercept": (CELL_COUNT,),
    "value_slope": (CELL_COUNT,),
}


def logits(torch: Any, parameters: dict[str, Any], data: Tensors) -> tuple[Any, Any]:
    """Return natural-unit policy logits (illegal squares unspecified) and value logits."""
    classes = torch.tensor(square_classes(), dtype=torch.long)
    phase = data.phase
    policy = (parameters["square_class"][phase][:, classes] +
              parameters["own_gain"][phase, None] * data.own +
              parameters["opponent_gain"][phase, None] * data.opponent)
    value = parameters["value_intercept"][data.ply] + parameters["value_slope"][data.ply] * data.margin
    return policy, value


def _log_policy(torch: Any, policy: Any, legal: Any) -> Any:
    log_probabilities = torch.log_softmax(policy.masked_fill(~legal, -math.inf), dim=1)
    return torch.where(legal, log_probabilities, torch.zeros_like(log_probabilities))


def losses(torch: Any, policy: Any, value: Any, data: Tensors) -> tuple[Any, Any]:
    """Return the weighted mean policy cross-entropy and value log loss."""
    total = data.weight.sum()
    policy_loss = -(data.target * _log_policy(torch, policy, data.legal)).sum(dim=1)
    value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        value, data.value_target, reduction="none")
    return ((data.weight * policy_loss).sum() / total, (data.weight * value_loss).sum() / total)


def fit(torch: Any, data: Tensors, l2: float, max_iterations: int) -> tuple[dict[str, Any], int]:
    """Minimize the training loss, a convex function, by L-BFGS from zero."""
    # Margins run to tens of half-points, so the optimizer moves slopes in units of
    # MARGIN_SCALE per half-point, which keeps them on the scale of the other parameters.
    raw = {name: torch.zeros(shape, dtype=torch.float64, requires_grad=True)
           for name, shape in PARAMETER_SHAPES.items()}
    optimizer = torch.optim.LBFGS(
        list(raw.values()), lr=1.0, max_iter=max_iterations, history_size=50,
        tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")
    regularized = ("square_class", "own_gain", "opponent_gain", "value_slope")

    def model() -> dict[str, Any]:
        return {**raw, "value_slope": raw["value_slope"] / MARGIN_SCALE}

    def closure() -> Any:
        optimizer.zero_grad()
        parameters = model()
        policy, value = logits(torch, parameters, data)
        policy_loss, value_loss = losses(torch, policy, value, data)
        loss = policy_loss + value_loss + l2 * sum(
            (parameters[name] ** 2).sum() for name in regularized)
        loss.backward()
        return loss

    optimizer.step(closure)
    iterations = optimizer.state[optimizer._params[0]]["n_iter"]
    return {name: value.detach() for name, value in model().items()}, int(iterations)


def quantize(parameters: dict[str, Any]) -> tuple[MctsV0Parameters, int]:
    """Return the net's integers, logits in units of 2^-10, and how many were clipped."""
    clipped = 0

    def scaled(name: str, low: int, high: int) -> tuple[int, ...]:
        nonlocal clipped
        values = []
        for value in parameters[name].flatten().tolist():
            integer = round(value * LOGIT_SCALE)
            if integer < low or integer > high:
                clipped += 1
                integer = min(max(integer, low), high)
            values.append(integer)
        return tuple(values)

    weight = (-(1 << 15), (1 << 15) - 1)
    result = MctsV0Parameters(
        square_class=scaled("square_class", *weight),
        own_gain=scaled("own_gain", *weight),
        opponent_gain=scaled("opponent_gain", *weight),
        value_intercept=scaled("value_intercept", -MAXIMUM_VALUE_INTERCEPT,
                               MAXIMUM_VALUE_INTERCEPT),
        value_slope=scaled("value_slope", *weight),
    )
    validate_parameters(result)
    return result, clipped


def integer_parameters(torch: Any, parameters: MctsV0Parameters) -> dict[str, Any]:
    """Return a net's integers as the natural-unit tensors the model reads."""
    return {name: torch.tensor(getattr(parameters, name), dtype=torch.float64).reshape(shape) /
            LOGIT_SCALE for name, shape in PARAMETER_SHAPES.items()}


def metrics(torch: Any, parameters: dict[str, Any], data: Tensors) -> dict[str, float]:
    """Return a split's losses, move agreement, and calibration, each position counted as often
    as the games reached it."""
    with torch.no_grad():
        policy, value = logits(torch, parameters, data)
        policy_loss, value_loss = losses(torch, policy, value, data)
        total = data.weight.sum()
        legal_count = data.legal.sum(dim=1).to(torch.float64)
        target_entropy = -(data.target * torch.log(
            torch.where(data.target > 0, data.target, torch.ones_like(data.target)))).sum(dim=1)
        # The engine breaks ties by the lower square, as argmax does.
        chosen = policy.masked_fill(~data.legal, -math.inf).argmax(dim=1)
        visited = data.target.argmax(dim=1)
        agreement = (data.weight * (chosen == visited).to(torch.float64)).sum() / total
        chance = torch.sigmoid(value)
        brier = (data.weight * (chance - data.value_target) ** 2).sum() / total
        bins = torch.clamp((chance * CALIBRATION_BINS).to(torch.long), max=CALIBRATION_BINS - 1)
        calibration_error = torch.zeros((), dtype=torch.float64)
        for index in range(CALIBRATION_BINS):
            members = bins == index
            weight = data.weight[members].sum()
            if weight > 0:
                gap = ((data.weight[members] * (chance[members] - data.value_target[members])).sum()
                       / weight).abs()
                calibration_error += weight / total * gap
        return {
            "positions": int(data.weight.numel()),
            "weight": float(total),
            "policy_cross_entropy": float(policy_loss),
            "policy_target_entropy": float((data.weight * target_entropy).sum() / total),
            "policy_uniform_cross_entropy": float(
                (data.weight * torch.log(legal_count)).sum() / total),
            "top_move_agreement": float(agreement),
            "value_log_loss": float(value_loss),
            "value_brier": float(brier),
            "value_calibration_error": float(calibration_error),
            "value_target_mean": float((data.weight * data.value_target).sum() / total),
        }


def split_records(records: np.ndarray, split: str) -> np.ndarray:
    return records[records["split"] == SPLITS.index(split)]


def train(features_directory: Path, output_directory: Path, *, l2_grid: tuple[float, ...],
          max_iterations: int, threads: int) -> dict[str, Any]:
    """Train on the train split, pick L2 by validation loss, and write the training report."""
    import torch

    torch.set_num_threads(threads)
    features = open_mcts_features(features_directory)
    train_data = tensors(torch, split_records(features.records, "train"))
    validation_data = tensors(torch, split_records(features.records, "validation"))
    root = reserve_report_directory(output_directory, TRAINING_SCHEMA)
    fits = []
    best: tuple[float, float, dict[str, Any]] | None = None
    for l2 in l2_grid:
        parameters, iterations = fit(torch, train_data, l2, max_iterations)
        validation = metrics(torch, parameters, validation_data)
        fits.append({"l2": l2, "iterations": iterations,
                     "train": metrics(torch, parameters, train_data),
                     "validation": validation})
        loss = validation["policy_cross_entropy"] + validation["value_log_loss"]
        if best is None or loss < best[0]:
            best = (loss, l2, parameters)
    assert best is not None
    _, selected_l2, selected = best
    integers, clipped = quantize(selected)
    quantized = integer_parameters(torch, integers)
    report = {
        "schema": TRAINING_SCHEMA, "schema_version": TRAINING_SCHEMA_VERSION,
        "created_at_utc": now_utc(), "design": MCTS_V0_DESIGN,
        "git": git_provenance(), "training_source_sha256": training_source_digest(),
        "runtime": {**runtime_provenance(torch, torch.device("cpu")), "threads": threads},
        "settings": {"l2_grid": list(l2_grid), "max_iterations": max_iterations,
                     "weighting": "count", "selection": "validation policy cross-entropy plus "
                                                        "value log loss"},
        "features": {
            "directory": str(features.directory), "manifest_sha256": features.manifest_sha256,
            "features_sha256": features.features_sha256, "corpus": features.manifest["corpus"],
            "records": int(len(features.records)), "splits": features.manifest["splits"],
        },
        "fits": fits,
        "selected_l2": selected_l2,
        "float_parameters": {name: value.flatten().tolist() for name, value in selected.items()},
        "parameters": {name: list(getattr(integers, name)) for name in PARAMETER_SHAPES},
        "clipped_parameters": clipped,
        "quantized": {
            "train": metrics(torch, quantized, train_data),
            "validation": metrics(torch, quantized, validation_data),
        },
    }
    complete_json_report(root, TRAINING_SCHEMA, report)
    return report


def parameters_from_report(report: dict[str, Any]) -> MctsV0Parameters:
    """Return the integer net a training report selected."""
    tables = report.get("parameters")
    _require(isinstance(tables, dict) and set(tables) == set(PARAMETER_SHAPES),
             "MCTS training report has no net parameters")
    parameters = MctsV0Parameters(**{name: tuple(tables[name]) for name in PARAMETER_SHAPES})
    validate_parameters(parameters)
    return parameters


def _floats(text: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in text.split(",") if item.strip())
    if not values or not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise argparse.ArgumentTypeError("expected non-negative numbers separated by commas")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--l2", type=_floats, default=DEFAULT_L2)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    arguments = parser.parse_args(argv)
    report = train(arguments.features, arguments.output_dir, l2_grid=arguments.l2,
                   max_iterations=arguments.max_iterations, threads=arguments.threads)
    selected = next(item for item in report["fits"] if item["l2"] == report["selected_l2"])
    validation = report["quantized"]["validation"]
    print(f"mcts_training l2={report['selected_l2']} iterations={selected['iterations']} "
          f"validation_policy_cross_entropy={validation['policy_cross_entropy']:.6f} "
          f"validation_top_move_agreement={validation['top_move_agreement']:.6f} "
          f"validation_value_log_loss={validation['value_log_loss']:.6f} "
          f"clipped={report['clipped_parameters']} output_dir={arguments.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
