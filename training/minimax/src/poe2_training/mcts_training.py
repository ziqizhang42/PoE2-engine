"""Train MCTS nets on MCTS self-play features (docs/mcts-data.md)."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from .mcts_net import (
    CELL_COUNT,
    GAIN_KNOTS,
    GAIN_SUMMARY_COUNT,
    LINE_KNOTS,
    LINE_ORBIT_COUNT,
    LOGIT_SCALE,
    MAXIMUM_VALUE_INTERCEPT,
    MCTS_DESIGNS,
    MCTS_V0_DESIGN,
    MCTS_V1_DESIGN,
    MCTS_V2_DESIGN,
    MCTS_V3_DESIGN,
    MCTS_V4_DESIGN,
    MCTS_V5_DESIGN,
    NNUE_DESIGNS,
    PHASE_COUNT,
    PLAYER_TWO_HANDICAP_HALF_POINTS,
    PLIES_PER_PHASE,
    POLICY_LINE_CLASS_COUNT,
    RESIDUAL_DESIGNS,
    SQUARE_CLASS_COUNT,
    V3_ACT_SCALE,
    V3_BOARD_FEATURE_COUNT,
    V3_EMB_SCALE,
    V3_EMBEDDING_DIM,
    V3_H1_SCALE,
    V3_HIDDEN1,
    V3_HIDDEN2,
    V3_MAX_HIDDEN_BIAS,
    V3_MAX_LINE_EMBEDDING,
    V3_MAX_W1_LINE,
    V3_W1_BOARD_SCALE,
    V3_W1_LINE_SCALE,
    V3_W2_SCALE,
    V3_W3_SCALE,
    V4_CONTEXT_LIMIT,
    V4_GAIN_CAP,
    V4_LAYER_PARTS,
    V4_MAX_BASE,
    V4_MAX_GAIN_WEIGHT,
    V4_MAX_ROW,
    V4_OUT_SCALE,
    V4_POLICY_HIDDEN,
    V4_PRE_SCALE,
    V4_ROW_SCALE,
    V4_ROW_SHIFT,
    V5_HIDDEN,
    V5_INPUTS,
    V5_MATRIX_SIZE,
    V5_MIX_SCALE,
    V5_MIX_SIZE,
    V5_POOL_SCALE,
    MctsNetFile,
    MctsNetParameters,
    PositionInputs,
    policy_line_classes,
    policy_neighbors,
    read_mcts_net,
    scoring_lines,
    square_classes,
    validate_parameters,
)
from .patterns import REVERSAL_ORBITS
from .summaries import (
    Standardization,
    fit_standardization,
    gain_summaries,
    phase_interpolation,
    ranking_features,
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
DEFAULT_VALUE_EPOCHS = 25
DEFAULT_VALUE_BATCH_SIZE = 4096
DEFAULT_VALUE_LR = 3e-3
DEFAULT_VALUE_WEIGHT_DECAY = (3e-4,)
DEFAULT_VALUE_SEED = 0
DEFAULT_VALUE_ROOT_WEIGHT = 0.0
# mcts-v4's policy residual is trained after mcts-v3's tables, together with the linear policy it
# starts from, by AdamW with a one-cycle schedule, keeping the epoch of least validation loss.
DEFAULT_RESIDUAL_EPOCHS = 10
DEFAULT_RESIDUAL_BATCH_SIZE = 4096
DEFAULT_RESIDUAL_LR = 2e-3
DEFAULT_RESIDUAL_LINEAR_LR = 3e-4
DEFAULT_RESIDUAL_WEIGHT_DECAY = 1e-4
DEFAULT_RESIDUAL_SEED = 0
DEFAULT_DEVICE = "auto"
CALIBRATION_BINS = 10
MARGIN_SCALE = 32.0

# One feature record of docs/mcts-data.md, little-endian and packed.
FEATURE_DTYPE = np.dtype([
    ("player_one", "<u8"), ("player_two", "<u8"), ("count", "<u4"), ("result_sum", "<u4"),
    ("final_margin_sum", "<i4"), ("ply", "u1"), ("split", "u1"), ("handicap_offset", "i1"),
    ("reserved", "u1"),
    ("root_value_sum", "<f8"), ("visits", "<u4", (CELL_COUNT,)),
    ("own_gains", "<i2", (CELL_COUNT,)), ("opponent_gains", "<i2", (CELL_COUNT,)),
    ("margin", "<i4"),
])
assert FEATURE_DTYPE.itemsize == 436


def record_handicaps(records: np.ndarray) -> np.ndarray:
    """Return the handicap in half-points each feature record's games were played to."""
    return records["handicap_offset"].astype(np.int64) + PLAYER_TWO_HANDICAP_HALF_POINTS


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
    _require(not bool(np.any(records["reserved"])),
             f"MCTS features have a nonzero reserved byte: {directory}")
    _require(bool(np.all(records["count"] > 0)) and
             bool(np.all(records["visits"].sum(axis=1, dtype=np.uint64) > 0)),
             f"MCTS features have a record without copies or visits: {directory}")
    return MctsFeatures(directory=directory, manifest=manifest, manifest_sha256=manifest_sha256,
                        features_sha256=features_sha256, records=records)


def record_inputs(record: np.void) -> PositionInputs:
    """Return what an MCTS net reads from one feature record."""
    def gains(field: str) -> tuple[int | None, ...]:
        return tuple(None if gain == OCCUPIED_GAIN else int(gain) for gain in record[field])

    first = int(record["ply"]) % 2 == 0
    one, two = int(record["player_one"]), int(record["player_two"])
    return PositionInputs(ply=int(record["ply"]), own_gains=gains("own_gains"),
                          opponent_gains=gains("opponent_gains"), margin=int(record["margin"]),
                          own_stones=one if first else two, opponent_stones=two if first else one)


@dataclass(frozen=True)
class Tensors:
    """Records as the model reads them; design-specific inputs only for the designs that use them.
    Gains, visits, orbits, summaries, and rankings are integers kept as 16- or 32-bit numbers,
    which hold them exactly, and the model turns them into float64 as it reads them."""

    legal: Any
    own: Any
    opponent: Any
    visits: Any
    visit_total: Any
    phase: Any
    ply: Any
    margin: Any
    value_target: Any
    weight: Any
    orbits: Any = None
    line_phase: Any = None
    summaries: Any = None
    gain_phase: Any = None
    policy_lines: Any = None
    rankings: Any = None
    policy_line_ids: Any = None
    root_value: Any = None


# Training and metrics read records this many at a time: the float64 intermediates of the loss
# and its gradient, a few dozen values per record and square, then take about 100 MB however many
# records a window holds, and of the sizes from 2,048 to 65,536 records this one made every
# design's L-BFGS evaluations about the fastest (docs/mcts-training.md#memory).
CHUNK_RECORDS = 1 << 13


# A record's policy line inputs hold, for each square and each of the at most 4 scoring lines
# through it, the index of its mcts-v2 weight among all phases' (phase-major), or this index, one
# past the last weight, where the square is occupied or lies on fewer lines.
POLICY_LINE_PADDING = PHASE_COUNT * POLICY_LINE_CLASS_COUNT
MOST_LINES_THROUGH_A_SQUARE = 4


def policy_line_ids(records: np.ndarray) -> np.ndarray:
    """Return each record's mcts-v2 policy weight indices, shaped records x squares x 4."""
    first = records["ply"] % 2 == 0
    own = np.where(first, records["player_one"], records["player_two"])
    opponent = np.where(first, records["player_two"], records["player_one"])
    phase = np.minimum(records["ply"].astype(np.int64) // PLIES_PER_PHASE, PHASE_COUNT - 1)
    ids = np.full((len(records), CELL_COUNT, MOST_LINES_THROUGH_A_SQUARE), POLICY_LINE_PADDING,
                  dtype=np.int64)
    slots = np.zeros(CELL_COUNT, dtype=np.int64)
    for line in scoring_lines():
        pattern = np.zeros(len(records), dtype=np.int64)
        for place, square in enumerate(line):
            shift = np.uint64(square)
            digit = ((own >> shift) & np.uint64(1)) + 2 * ((opponent >> shift) & np.uint64(1))
            pattern += digit.astype(np.int64) * 3 ** place
        table = policy_line_classes()[len(line)]
        for place, square in enumerate(line):
            classes = table[pattern, place]
            ids[:, square, slots[square]] = np.where(
                classes >= 0, phase * POLICY_LINE_CLASS_COUNT + classes, POLICY_LINE_PADDING)
            slots[square] += 1
    return ids


@dataclass(frozen=True)
class PolicyLineMatrix:
    """Records' mcts-v2 policy weight indices as a sparse matrix from all phases' weights to
    each record's squares (row record x squares + square), and its transpose; an entry counts
    how often the weight applies to the square. Both hold 32-bit indices, with which a product
    took less than half the time it took with 64-bit ones."""

    matrix: Any
    transpose: Any


def policy_line_matrix(torch: Any, records: np.ndarray,
                       ids: np.ndarray | None = None) -> PolicyLineMatrix:
    """Return records' mcts-v2 policy inputs as the sparse product the model computes."""
    if ids is None:
        ids = policy_line_ids(records)
    rows = np.repeat(np.arange(len(records) * CELL_COUNT), MOST_LINES_THROUGH_A_SQUARE)
    columns = ids.reshape(-1)
    applies = columns != POLICY_LINE_PADDING
    rows = torch.from_numpy(rows[applies])
    columns = torch.from_numpy(columns[applies])
    ones = torch.ones(len(rows), dtype=torch.float64)

    def compressed(indices: Any, shape: tuple[int, int]) -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly")
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
            matrix = torch.sparse_coo_tensor(indices, ones, shape).coalesce().to_sparse_csr()
            # values() is a view that would keep the 64-bit matrix alive.
            return torch.sparse_csr_tensor(matrix.crow_indices().to(torch.int32),
                                           matrix.col_indices().to(torch.int32),
                                           matrix.values().clone(), shape)

    shape = (len(records) * CELL_COUNT, POLICY_LINE_PADDING)
    return PolicyLineMatrix(matrix=compressed(torch.stack([rows, columns]), shape),
                            transpose=compressed(torch.stack([columns, rows]), shape[::-1]))


@cache
def _sparse_product(torch: Any) -> Any:
    # A sparse matrix-vector product and its gradient. It replaces an embedding_bag lookup,
    # whose backward pass on the CPU took 30 times as long.
    class SparseProduct(torch.autograd.Function):
        @staticmethod
        def forward(context: Any, weights: Any, lines: PolicyLineMatrix) -> Any:
            context.lines = lines
            return torch.mv(lines.matrix, weights)

        @staticmethod
        def backward(context: Any, gradient: Any) -> tuple[Any, None]:
            return torch.mv(context.lines.transpose, gradient), None

    return SparseProduct.apply


def line_orbit_ids(records: np.ndarray) -> np.ndarray:
    """Return each record's 36 line-pattern orbits, from the side to move's point of view."""
    first = records["ply"] % 2 == 0
    own = np.where(first, records["player_one"], records["player_two"])
    opponent = np.where(first, records["player_two"], records["player_one"])
    ids = np.empty((len(records), len(scoring_lines())), dtype=np.int64)
    for index, line in enumerate(scoring_lines()):
        code = np.zeros(len(records), dtype=np.int64)
        for place, square in enumerate(line):
            shift = np.uint64(square)
            digit = ((own >> shift) & np.uint64(1)) + 2 * ((opponent >> shift) & np.uint64(1))
            code += digit.astype(np.int64) * 3 ** place
        offset = REVERSAL_ORBITS.pattern_offsets[len(line) - 2]
        ids[:, index] = REVERSAL_ORBITS.raw_to_orbit[offset + code]
    return ids


def record_gain_summaries(records: np.ndarray) -> np.ndarray:
    """Return each record's 19 gain summaries, as mcts-v1..v3 read them."""
    return gain_summaries(records["own_gains"], records["opponent_gains"])


def record_ranking_features(records: np.ndarray) -> np.ndarray:
    """Return each record's 12 ranking features, as mcts-v3 reads them."""
    return ranking_features(records["own_gains"], records["opponent_gains"])


def tensors(torch: Any, records: np.ndarray, design: str = MCTS_V0_DESIGN) -> Tensors:
    """Return the inputs and targets of records; each counts as often as the games reached it."""
    legal = records["own_gains"] != OCCUPIED_GAIN
    ply = records["ply"].astype(np.int64)
    patterns: dict[str, Any] = {}
    if design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN, *NNUE_DESIGNS):
        summaries = record_gain_summaries(records)
        compact_summaries = summaries.astype(np.float32)
        assert np.array_equal(compact_summaries, summaries)
        patterns["orbits"] = torch.from_numpy(line_orbit_ids(records).astype(np.int32))
        patterns["summaries"] = torch.from_numpy(compact_summaries)
    if design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN):
        plies = np.arange(CELL_COUNT)
        patterns["line_phase"] = torch.from_numpy(phase_interpolation(plies, LINE_KNOTS)[ply])
        patterns["gain_phase"] = torch.from_numpy(phase_interpolation(plies, GAIN_KNOTS)[ply])
    if design in (MCTS_V2_DESIGN, MCTS_V3_DESIGN):
        patterns["policy_lines"] = policy_line_matrix(torch, records)
    if design in RESIDUAL_DESIGNS:
        ids = policy_line_ids(records)
        patterns["policy_lines"] = policy_line_matrix(torch, records, ids)
        compact_ids = ids.astype(np.int16)
        assert np.array_equal(compact_ids, ids)
        patterns["policy_line_ids"] = torch.from_numpy(compact_ids)
    if design in NNUE_DESIGNS:
        ranks = record_ranking_features(records)
        compact_ranks = ranks.astype(np.float32)
        assert np.array_equal(compact_ranks, ranks)
        patterns["rankings"] = torch.from_numpy(compact_ranks)
        root_value = np.clip(
            records["root_value_sum"].astype(np.float64) / records["count"], 0.0, 1.0)
        patterns["root_value"] = torch.from_numpy(root_value.astype(np.float32))
    return Tensors(
        legal=torch.from_numpy(legal),
        own=torch.from_numpy(np.where(legal, records["own_gains"], 0).astype(np.int16)),
        opponent=torch.from_numpy(np.where(legal, records["opponent_gains"], 0).astype(np.int16)),
        visits=torch.from_numpy(np.ascontiguousarray(records["visits"])),
        visit_total=torch.from_numpy(records["visits"].sum(axis=1, dtype=np.uint64)
                                     .astype(np.float64)),
        phase=torch.from_numpy(np.minimum(ply // PLIES_PER_PHASE, PHASE_COUNT - 1)),
        ply=torch.from_numpy(ply),
        margin=torch.from_numpy(records["margin"].astype(np.float64)),
        value_target=torch.from_numpy(
            records["result_sum"].astype(np.float64) / (2.0 * records["count"])),
        weight=torch.from_numpy(records["count"].astype(np.float64)),
        **patterns,
    )


def tensor_chunks(torch: Any, parts: Iterable[np.ndarray],
                  design: str = MCTS_V0_DESIGN) -> tuple[Tensors, ...]:
    """Return the records of parts, in order, as tensors of at most CHUNK_RECORDS records."""
    return tuple(tensors(torch, records[begin:begin + CHUNK_RECORDS], design)
                 for records in parts for begin in range(0, len(records), CHUNK_RECORDS))


def policy_target(torch: Any, data: Tensors) -> Any:
    """Return each record's share of its root visits on each square."""
    return data.visits.to(torch.float64) / data.visit_total[:, None]


V0_PARAMETER_SHAPES = {
    "square_class": (PHASE_COUNT, SQUARE_CLASS_COUNT),
    "own_gain": (PHASE_COUNT,),
    "opponent_gain": (PHASE_COUNT,),
    "value_intercept": (CELL_COUNT,),
    "value_slope": (CELL_COUNT,),
}
V1_PARAMETER_SHAPES = {**V0_PARAMETER_SHAPES, "line": (len(LINE_KNOTS), LINE_ORBIT_COUNT),
                       "gain": (len(GAIN_KNOTS), GAIN_SUMMARY_COUNT)}
V3_POLICY_PARAMETER_SHAPES = {
    "square_class": (PHASE_COUNT, SQUARE_CLASS_COUNT),
    "own_gain": (PHASE_COUNT,),
    "opponent_gain": (PHASE_COUNT,),
    "policy_line": (PHASE_COUNT, POLICY_LINE_CLASS_COUNT),
}
V3_VALUE_PARAMETER_SHAPES = {
    "line_emb": (LINE_ORBIT_COUNT, V3_EMBEDDING_DIM),
    "w1_line": (V3_HIDDEN1, V3_EMBEDDING_DIM),
    "w1_board": (V3_HIDDEN1, V3_BOARD_FEATURE_COUNT),
    "b1_ply": (CELL_COUNT, V3_HIDDEN1),
    "w2": (V3_HIDDEN2, V3_HIDDEN1),
    "b2": (V3_HIDDEN2,),
    "w3": (V3_HIDDEN2,),
    "b3": (1,),
    "margin_slope": (1,),
}
V4_RESIDUAL_PARAMETER_SHAPES = {
    "policy_rows": (POLICY_LINE_CLASS_COUNT, V4_POLICY_HIDDEN),
    "policy_layer": (sum(size for _, size in V4_LAYER_PARTS),),
}
PARAMETER_SHAPES = {
    MCTS_V0_DESIGN: V0_PARAMETER_SHAPES,
    MCTS_V1_DESIGN: V1_PARAMETER_SHAPES,
    MCTS_V2_DESIGN: {**V1_PARAMETER_SHAPES, "policy_line": (PHASE_COUNT, POLICY_LINE_CLASS_COUNT)},
    MCTS_V3_DESIGN: {**V3_POLICY_PARAMETER_SHAPES, **V3_VALUE_PARAMETER_SHAPES},
    MCTS_V4_DESIGN: {**V3_POLICY_PARAMETER_SHAPES, **V3_VALUE_PARAMETER_SHAPES,
                     **V4_RESIDUAL_PARAMETER_SHAPES},
    MCTS_V5_DESIGN: {**V3_POLICY_PARAMETER_SHAPES, **V3_VALUE_PARAMETER_SHAPES,
                     **V4_RESIDUAL_PARAMETER_SHAPES, "policy_mix": (V5_MIX_SIZE,)},
}


def v3_integer_value_logits(parameters: dict[str, Any], data: Tensors) -> np.ndarray:
    """Evaluate quantized mcts-v3 NNUE value parameters with exact int32 arithmetic matching C++."""
    return v3_integer_layers(parameters, data)[1]


def v3_integer_layers(parameters: dict[str, Any], data: Tensors) -> tuple[np.ndarray, np.ndarray]:
    """Return quantized mcts-v3's first hidden layer (0 to 256) and value logits, exactly as the
    engine computes them."""
    emb = parameters["line_emb"].numpy().astype(np.int32)
    w1l = parameters["w1_line"].numpy().astype(np.int32)
    w1b = parameters["w1_board"].numpy().astype(np.int32)
    b1p = parameters["b1_ply"].numpy().astype(np.int32)
    w2 = parameters["w2"].numpy().astype(np.int32)
    b2 = parameters["b2"].numpy().astype(np.int32)
    w3 = parameters["w3"].numpy().astype(np.int32)
    b3 = int(parameters["b3"].item())
    slope = int(parameters["margin_slope"].item())

    orbits = data.orbits.numpy()
    acc = emb[orbits].sum(axis=1, dtype=np.int32)
    sums = data.summaries.numpy().astype(np.int32)
    ranks = data.rankings.numpy().astype(np.int32)
    margin = data.margin.numpy().astype(np.int32)
    ply = data.ply.numpy()
    mf = np.stack(
        [np.clip(margin, -16, 16), np.clip(margin, -48, 48), np.clip(margin, -128, 128)], axis=1
    ).astype(np.int32)
    bx = np.concatenate([sums, ranks, mf], axis=1)

    h1_line = ((acc @ w1l.T) + np.int32(64)) >> np.int32(7)
    h1_board = bx @ w1b.T
    h1_pre = h1_line + h1_board + b1p[ply]
    c1 = np.clip((h1_pre + np.int32(8)) >> np.int32(4), np.int32(0), np.int32(256))
    a1 = ((c1 * c1) + np.int32(128)) >> np.int32(8)

    h2_pre = (a1 @ w2.T) + b2[None, :]
    c2 = np.clip((h2_pre + np.int32(512)) >> np.int32(10), np.int32(0), np.int32(256))
    a2 = ((c2 * c2) + np.int32(128)) >> np.int32(8)

    out = (a2 @ w3) + np.int32(b3)
    logit_mlp = (out + np.int32(128)) >> np.int32(8)
    skip = ((margin * np.int32(slope)) + np.int32(16)) >> np.int32(5)
    return a1, logit_mlp + skip


def v4_layer_parts(layer: np.ndarray) -> dict[str, np.ndarray]:
    """Return mcts-v4's residual layer table split into its parts, shaped as the engine reads
    them: base by phase, class, and unit, and context by unit and input."""
    shapes = {"base": (PHASE_COUNT, SQUARE_CLASS_COUNT, V4_POLICY_HIDDEN),
              "context": (V4_POLICY_HIDDEN, V3_HIDDEN1)}
    parts = {}
    offset = 0
    for name, size in V4_LAYER_PARTS:
        parts[name] = layer[offset:offset + size].reshape(shapes.get(name, (size,)))
        offset += size
    return parts


def _policy_adjacency() -> np.ndarray:
    adjacency = np.zeros((CELL_COUNT, CELL_COUNT), dtype=np.int32)
    for square, others in enumerate(policy_neighbors()):
        adjacency[square, list(others)] = 1
    return adjacency


def _integer_policy_mix(mix: np.ndarray, hidden: np.ndarray, legal: np.ndarray) -> np.ndarray:
    weights = mix[:V5_MATRIX_SIZE].reshape(V5_HIDDEN, V5_INPUTS)
    bias = mix[V5_MATRIX_SIZE:V5_MATRIX_SIZE + V5_HIDDEN]
    out = mix[-V5_HIDDEN:]
    local = hidden @ weights[:, :V4_POLICY_HIDDEN].T
    other = hidden @ weights[:, V4_POLICY_HIDDEN:].T
    other[~legal] = 0
    scale = V5_MIX_SCALE * V5_POOL_SCALE
    total = local * V5_POOL_SCALE + _policy_adjacency() @ other
    c = np.clip((total + scale // 2) // scale + bias, 0, 255)
    return ((((c * c) >> 8) @ out) + 128) >> 8


def v4_integer_policy_residual(parameters: dict[str, Any], data: Tensors,
                               a1: np.ndarray) -> np.ndarray:
    """Return the residual and any line correction in units of 2^-10 (legal squares only)."""
    rows = np.concatenate([parameters["policy_rows"].numpy().astype(np.int32),
                           np.zeros((1, V4_POLICY_HIDDEN), dtype=np.int32)])
    parts = v4_layer_parts(parameters["policy_layer"].numpy().astype(np.int32))
    context = np.clip((a1.astype(np.int64) @ parts["context"].T.astype(np.int64) + 128) >> 8,
                      -V4_CONTEXT_LIMIT, V4_CONTEXT_LIMIT).astype(np.int32)
    ids = data.policy_line_ids.numpy().astype(np.int64)
    classes = np.where(ids == POLICY_LINE_PADDING, POLICY_LINE_CLASS_COUNT,
                       ids % POLICY_LINE_CLASS_COUNT)
    row_sum = (rows[classes[..., 0]] + rows[classes[..., 1]] + rows[classes[..., 2]] +
               rows[classes[..., 3]])
    own = np.minimum(data.own.numpy().astype(np.int32), V4_GAIN_CAP)
    opponent = np.minimum(data.opponent.numpy().astype(np.int32), V4_GAIN_CAP)
    pre = (parts["base"][data.phase.numpy()][:, np.array(square_classes())] +
           context[:, None, :] + (row_sum << V4_ROW_SHIFT) +
           parts["own_gain"] * own[..., None] + parts["opponent_gain"] * opponent[..., None])
    clamped = np.clip(pre, 0, 255)
    hidden = (clamped * clamped) >> 8
    total = (hidden * parts["out"]).sum(axis=2, dtype=np.int64)
    result = ((total + 128) >> 8).astype(np.int32)
    if "policy_mix" in parameters:
        result += _integer_policy_mix(parameters["policy_mix"].numpy(), hidden, data.legal.numpy())
    return result


def policy_logits(torch: Any, parameters: dict[str, Any], data: Tensors) -> Any:
    """Return natural-unit policy logits (illegal squares unspecified)."""
    float64 = torch.float64
    classes = torch.tensor(square_classes(), dtype=torch.long)
    phase = data.phase
    policy = (parameters["square_class"][phase][:, classes] +
              parameters["own_gain"][phase, None] * data.own.to(float64) +
              parameters["opponent_gain"][phase, None] * data.opponent.to(float64))
    if "policy_line" in parameters:
        policy = policy + _sparse_product(torch)(
            parameters["policy_line"].reshape(-1), data.policy_lines).reshape(policy.shape)
    if "policy_rows" in parameters:
        a1, _ = v3_integer_layers(parameters, data)
        residual = v4_integer_policy_residual(parameters, data, a1)
        policy = policy + torch.from_numpy(residual.astype(np.float64) / LOGIT_SCALE)
    return policy


def logits(torch: Any, parameters: dict[str, Any], data: Tensors) -> tuple[Any, Any]:
    """Return natural-unit policy logits (illegal squares unspecified) and value logits."""
    float64 = torch.float64
    policy = policy_logits(torch, parameters, data)
    if "line_emb" in parameters:
        value = torch.from_numpy(v3_integer_value_logits(parameters, data).astype(np.float64) /
                                 LOGIT_SCALE)
        return policy, value
    value = parameters["value_intercept"][data.ply] + parameters["value_slope"][data.ply] * data.margin
    if "line" in parameters:
        per_knot = torch.nn.functional.embedding_bag(data.orbits, parameters["line"].T, mode="sum")
        value = value + (per_knot * data.line_phase).sum(dim=1)
        value = value + ((data.summaries.to(float64) @ parameters["gain"].T) *
                         data.gain_phase).sum(dim=1)
    return policy, value


def _log_policy(torch: Any, policy: Any, legal: Any) -> Any:
    log_probabilities = torch.log_softmax(policy.masked_fill(~legal, -math.inf), dim=1)
    return torch.where(legal, log_probabilities, torch.zeros_like(log_probabilities))


def loss_sums(torch: Any, policy: Any, value: Any, data: Tensors) -> tuple[Any, Any]:
    """Return the count-weighted sums of the policy cross-entropy and value log loss."""
    policy_loss = -(policy_target(torch, data) *
                    _log_policy(torch, policy, data.legal)).sum(dim=1)
    value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        value, data.value_target, reduction="none")
    return (data.weight * policy_loss).sum(), (data.weight * value_loss).sum()


@dataclass(frozen=True)
class GainScaling:
    """The train split's count-weighted center and scale of each gain summary. The fit regularizes
    weights on standardized summaries, so that one L2 suits summaries of every range, and
    returns them as weights on the summaries themselves, with the centers moved into the
    intercepts."""

    center: Any
    scale: Any


def gain_scaling(torch: Any, chunks: Sequence[Tensors]) -> GainScaling:
    """Return the train split's standardization of the gain summaries."""
    standardization = fit_standardization(
        np.concatenate([data.summaries.numpy() for data in chunks]).astype(np.float64),
        weights=np.concatenate([data.weight.numpy() for data in chunks]))
    return GainScaling(center=torch.from_numpy(standardization.center),
                       scale=torch.from_numpy(standardization.scale))


def fit(torch: Any, chunks: Sequence[Tensors], l2: float, max_iterations: int,
        design: str = MCTS_V0_DESIGN,
        scaling: GainScaling | None = None) -> tuple[dict[str, Any], int]:
    """Minimize the training loss, a convex function, by L-BFGS from zero."""
    # Margins run to tens of half-points, so the optimizer moves slopes in units of
    # MARGIN_SCALE per half-point, which keeps them on the scale of the other parameters.
    raw = {name: torch.zeros(shape, dtype=torch.float64, requires_grad=True)
           for name, shape in PARAMETER_SHAPES[design].items()}
    optimizer = torch.optim.LBFGS(
        list(raw.values()), lr=1.0, max_iter=max_iterations, history_size=50,
        tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")
    regularized = ("square_class", "own_gain", "opponent_gain", "value_slope")
    if design == MCTS_V2_DESIGN:
        regularized = (*regularized, "policy_line")
    if design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN):
        assert scaling is not None
        regularized = (*regularized, "line", "gain")
        knots_by_ply = torch.from_numpy(phase_interpolation(np.arange(CELL_COUNT), GAIN_KNOTS))

    def model() -> dict[str, Any]:
        result = {**raw, "value_slope": raw["value_slope"] / MARGIN_SCALE}
        if design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN):
            centered = (raw["gain"] * (scaling.center / scaling.scale)).sum(dim=1)
            result["gain"] = raw["gain"] / scaling.scale
            result["value_intercept"] = raw["value_intercept"] - knots_by_ply @ centered
        return result

    total = sum(data.weight.sum() for data in chunks)

    # Each chunk's loss is differentiated with respect to a detached copy of the model's
    # parameters, whose gradients add up over the chunks, and the sum is carried back to the raw
    # parameters once, so a chunk's intermediates are freed before the next is read.
    def closure() -> Any:
        optimizer.zero_grad()
        parameters = model()
        leaves = {name: value.detach().requires_grad_() for name, value in parameters.items()}
        loss = torch.zeros((), dtype=torch.float64)
        for data in chunks:
            policy, value = logits(torch, leaves, data)
            policy_sum, value_sum = loss_sums(torch, policy, value, data)
            chunk_loss = policy_sum / total + value_sum / total
            chunk_loss.backward()
            loss += chunk_loss.detach()
        penalty = l2 * sum(
            (raw[name] ** 2).sum() if name == "gain" else (parameters[name] ** 2).sum()
            for name in regularized)
        gradients = (leaf.grad for leaf in leaves.values())
        torch.autograd.backward((penalty, *parameters.values()),
                                (torch.ones_like(penalty), *gradients))
        return loss + penalty.detach()

    optimizer.step(closure)
    iterations = optimizer.state[optimizer._params[0]]["n_iter"]
    return {name: value.detach() for name, value in model().items()}, int(iterations)


def quantize(parameters: dict[str, Any]) -> tuple[MctsNetParameters, int]:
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
    patterns = {}
    if "line" in parameters:
        patterns = {"line": scaled("line", *weight), "gain": scaled("gain", *weight)}
    if "policy_line" in parameters:
        patterns["policy_line"] = scaled("policy_line", *weight)
    result = MctsNetParameters(
        square_class=scaled("square_class", *weight),
        own_gain=scaled("own_gain", *weight),
        opponent_gain=scaled("opponent_gain", *weight),
        value_intercept=scaled("value_intercept", -MAXIMUM_VALUE_INTERCEPT,
                               MAXIMUM_VALUE_INTERCEPT),
        value_slope=scaled("value_slope", *weight),
        **patterns,
    )
    validate_parameters(result)
    return result, clipped


def integer_parameters(torch: Any, parameters: MctsNetParameters) -> dict[str, Any]:
    """Return a net's integers as the tensors the model reads."""
    if parameters.design in NNUE_DESIGNS:
        result: dict[str, Any] = {
            name: torch.tensor(getattr(parameters, name), dtype=torch.float64).reshape(shape) /
            LOGIT_SCALE for name, shape in V3_POLICY_PARAMETER_SHAPES.items()
        }
        integers = dict(V3_VALUE_PARAMETER_SHAPES)
        if parameters.design in RESIDUAL_DESIGNS:
            integers.update(V4_RESIDUAL_PARAMETER_SHAPES)
        if parameters.design == MCTS_V5_DESIGN:
            integers["policy_mix"] = (V5_MIX_SIZE,)
        for name, shape in integers.items():
            result[name] = torch.tensor(getattr(parameters, name), dtype=torch.int32).reshape(shape)
        return result
    return {name: torch.tensor(getattr(parameters, name), dtype=torch.float64).reshape(shape) /
            LOGIT_SCALE for name, shape in PARAMETER_SHAPES[parameters.design].items()}


def metrics(torch: Any, parameters: dict[str, Any],
            chunks: Sequence[Tensors]) -> dict[str, float]:
    """Return a split's losses, move agreement, and calibration, each position counted as often
    as the games reached it."""
    float64 = torch.float64
    sums = {name: torch.zeros((), dtype=float64) for name in (
        "weight", "policy_cross_entropy", "policy_target_entropy", "policy_uniform_cross_entropy",
        "top_move_agreement", "value_log_loss", "value_brier", "value_target_mean")}
    bin_weight = torch.zeros(CALIBRATION_BINS, dtype=float64)
    bin_gap = torch.zeros(CALIBRATION_BINS, dtype=float64)
    positions = 0
    with torch.no_grad():
        for data in chunks:
            policy, value = logits(torch, parameters, data)
            policy_loss, value_loss = loss_sums(torch, policy, value, data)
            target = policy_target(torch, data)
            target_entropy = -(target * torch.log(
                torch.where(target > 0, target, torch.ones_like(target)))).sum(dim=1)
            legal_count = data.legal.sum(dim=1).to(float64)
            # The engine breaks ties by the lower square, as argmax does.
            chosen = policy.masked_fill(~data.legal, -math.inf).argmax(dim=1)
            visited = target.argmax(dim=1)
            chance = torch.sigmoid(value)
            bins = torch.clamp((chance * CALIBRATION_BINS).to(torch.long), max=CALIBRATION_BINS - 1)
            weight = data.weight
            positions += int(weight.numel())
            sums["weight"] += weight.sum()
            sums["policy_cross_entropy"] += policy_loss
            sums["policy_target_entropy"] += (weight * target_entropy).sum()
            sums["policy_uniform_cross_entropy"] += (weight * torch.log(legal_count)).sum()
            sums["top_move_agreement"] += (weight * (chosen == visited).to(float64)).sum()
            sums["value_log_loss"] += value_loss
            sums["value_brier"] += (weight * (chance - data.value_target) ** 2).sum()
            sums["value_target_mean"] += (weight * data.value_target).sum()
            bin_weight += torch.bincount(bins, weights=weight, minlength=CALIBRATION_BINS)
            bin_gap += torch.bincount(bins, weights=weight * (chance - data.value_target),
                                      minlength=CALIBRATION_BINS)
    total = sums["weight"]
    filled = bin_weight > 0
    calibration_error = (bin_weight[filled] / total *
                         (bin_gap[filled] / bin_weight[filled]).abs()).sum()
    mean = {name: float(value / total) for name, value in sums.items()}
    return {
        "positions": positions,
        "weight": float(total),
        "policy_cross_entropy": mean["policy_cross_entropy"],
        "policy_target_entropy": mean["policy_target_entropy"],
        "policy_uniform_cross_entropy": mean["policy_uniform_cross_entropy"],
        "top_move_agreement": mean["top_move_agreement"],
        "value_log_loss": mean["value_log_loss"],
        "value_brier": mean["value_brier"],
        "value_calibration_error": float(calibration_error),
        "value_target_mean": mean["value_target_mean"],
    }


def split_records(records: np.ndarray, split: str) -> np.ndarray:
    return records[records["split"] == SPLITS.index(split)]


def _position_keys(records: np.ndarray) -> np.ndarray:
    stones = np.column_stack([records["player_one"], records["player_two"]])
    return np.ascontiguousarray(stones).view(np.dtype((np.void, 16))).ravel()


def window_train_splits(features: MctsFeatures,
                        earlier: Iterable[MctsFeatures]) -> Iterator[np.ndarray]:
    """Yield the train split of a corpus, then those of earlier ones, one corpus at a time.

    The data tool splits positions by their stones alone, so no earlier train position is one the
    corpus holds out; a window that breaks that is refused rather than trimmed.
    """
    yield split_records(features.records, "train")
    held_out = _position_keys(features.records[features.records["split"] != SPLITS.index("train")])
    for item in earlier:
        records = split_records(item.records, "train")
        _require(not bool(np.any(np.isin(_position_keys(records), held_out))),
                 f"earlier features train on positions that {features.directory} holds out: "
                 f"{item.directory}")
        yield records


def _described(features: MctsFeatures) -> dict[str, Any]:
    return {"directory": str(features.directory), "manifest_sha256": features.manifest_sha256,
            "features_sha256": features.features_sha256, "corpus": features.manifest["corpus"],
            "records": int(len(features.records))}


def _policy_metrics(torch: Any, parameters: dict[str, Any],
                    chunks: Sequence[Tensors]) -> dict[str, float]:
    float64 = torch.float64
    sums = {name: torch.zeros((), dtype=float64) for name in (
        "weight", "policy_cross_entropy", "policy_target_entropy", "policy_uniform_cross_entropy",
        "top_move_agreement")}
    positions = 0
    with torch.no_grad():
        for data in chunks:
            policy = policy_logits(torch, parameters, data)
            target = policy_target(torch, data)
            policy_loss = -(target * _log_policy(torch, policy, data.legal)).sum(dim=1)
            target_entropy = -(target * torch.log(
                torch.where(target > 0, target, torch.ones_like(target)))).sum(dim=1)
            legal_count = data.legal.sum(dim=1).to(float64)
            chosen = policy.masked_fill(~data.legal, -math.inf).argmax(dim=1)
            visited = target.argmax(dim=1)
            weight = data.weight
            positions += int(weight.numel())
            sums["weight"] += weight.sum()
            sums["policy_cross_entropy"] += (weight * policy_loss).sum()
            sums["policy_target_entropy"] += (weight * target_entropy).sum()
            sums["policy_uniform_cross_entropy"] += (weight * torch.log(legal_count)).sum()
            sums["top_move_agreement"] += (weight * (chosen == visited).to(float64)).sum()
    total = sums["weight"]
    mean = {name: float(value / total) for name, value in sums.items()}
    return {
        "positions": positions,
        "weight": float(total),
        "policy_cross_entropy": mean["policy_cross_entropy"],
        "policy_target_entropy": mean["policy_target_entropy"],
        "policy_uniform_cross_entropy": mean["policy_uniform_cross_entropy"],
        "top_move_agreement": mean["top_move_agreement"],
    }


def _value_metrics_from_logits(logits_np: np.ndarray, targets_np: np.ndarray,
                               weights_np: np.ndarray) -> dict[str, float]:
    x = logits_np.astype(np.float64)
    y = targets_np.astype(np.float64)
    w = weights_np.astype(np.float64)
    total = float(w.sum())
    bce = np.maximum(x, 0.0) - x * y + np.log1p(np.exp(-np.abs(x)))
    p = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
    brier = (p - y) ** 2
    bins = np.minimum((p * CALIBRATION_BINS).astype(np.int64), CALIBRATION_BINS - 1)
    ece = 0.0
    for b in range(CALIBRATION_BINS):
        mask = bins == b
        if np.any(mask):
            gap = float((w[mask] * (p[mask] - y[mask])).sum())
            ece += abs(gap) / total
    return {
        "positions": int(len(w)),
        "weight": total,
        "value_log_loss": float((w * bce).sum() / total),
        "value_brier": float((w * brier).sum() / total),
        "value_calibration_error": float(ece),
        "value_target_mean": float((w * y).sum() / total),
    }


def fit_policy_v3(torch: Any, chunks: Sequence[Tensors], l2: float,
                  max_iterations: int) -> tuple[dict[str, Any], int]:
    """Minimize mcts-v3's convex policy loss by chunked L-BFGS from zero."""
    raw = {name: torch.zeros(shape, dtype=torch.float64, requires_grad=True)
           for name, shape in V3_POLICY_PARAMETER_SHAPES.items()}
    optimizer = torch.optim.LBFGS(
        list(raw.values()), lr=1.0, max_iter=max_iterations, history_size=50,
        tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")
    total = sum(data.weight.sum() for data in chunks)

    def closure() -> Any:
        optimizer.zero_grad()
        leaves = {name: value.detach().requires_grad_() for name, value in raw.items()}
        loss = torch.zeros((), dtype=torch.float64)
        for data in chunks:
            policy = policy_logits(torch, leaves, data)
            policy_loss = -(policy_target(torch, data) *
                            _log_policy(torch, policy, data.legal)).sum(dim=1)
            chunk_loss = (data.weight * policy_loss).sum() / total
            chunk_loss.backward()
            loss += chunk_loss.detach()
        penalty = l2 * sum((raw[name] ** 2).sum() for name in V3_POLICY_PARAMETER_SHAPES)
        gradients = (leaf.grad for leaf in leaves.values())
        torch.autograd.backward((penalty, *raw.values()),
                                (torch.ones_like(penalty), *gradients))
        return loss + penalty.detach()

    optimizer.step(closure)
    iterations = optimizer.state[optimizer._params[0]]["n_iter"]
    return {name: value.detach() for name, value in raw.items()}, int(iterations)


def _build_v3_value_net(torch: Any) -> Any:
    nn = torch.nn
    F = torch.nn.functional

    class MctsV3ValueNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.line_emb = nn.Embedding(LINE_ORBIT_COUNT, V3_EMBEDDING_DIM)
            nn.init.normal_(self.line_emb.weight, std=0.05)
            self.ply_emb = nn.Embedding(CELL_COUNT, 8)
            nn.init.normal_(self.ply_emb.weight, std=0.05)
            self.ply_proj = nn.Linear(8, V3_HIDDEN1, bias=False)
            self.fc1_line = nn.Linear(V3_EMBEDDING_DIM, V3_HIDDEN1, bias=False)
            self.fc1_board = nn.Linear(V3_BOARD_FEATURE_COUNT, V3_HIDDEN1, bias=True)
            self.fc2 = nn.Linear(V3_HIDDEN1, V3_HIDDEN2)
            self.fc3 = nn.Linear(V3_HIDDEN2, 1)
            self.raw_margin_slope = nn.Parameter(torch.tensor(0.5))

        def forward(self, orbits: Any, board_norm: Any, ply: Any, margin: Any) -> Any:
            acc = self.line_emb(orbits).sum(dim=1) * (1.0 / 6.0)
            m = margin * (1.0 / MARGIN_SCALE)
            m_feats = torch.stack([
                torch.clamp(m, -0.5, 0.5),
                torch.clamp(m, -1.5, 1.5),
                torch.clamp(m, -4.0, 4.0),
            ], dim=1)
            board_x = torch.cat([board_norm, m_feats], dim=1)
            h1_pre = (self.fc1_line(acc) + self.fc1_board(board_x) +
                      self.ply_proj(self.ply_emb(ply)))
            c1 = torch.clamp(h1_pre, 0.0, 1.0)
            h1 = c1 * c1
            c2 = torch.clamp(self.fc2(h1), 0.0, 1.0)
            h2 = c2 * c2
            return self.fc3(h2).squeeze(-1) + F.softplus(self.raw_margin_slope) * m

    return MctsV3ValueNet()


def _resolve_v3_device(torch: Any, requested: str) -> Any:
    _require(requested in ("auto", "cpu", "cuda"),
             f"unsupported device {requested!r}; expected auto, cpu, or cuda")
    if requested == "cuda":
        _require(torch.cuda.is_available(), "CUDA/ROCm GPU requested but unavailable")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _v3_value_pack(torch: Any, chunks: Sequence[Tensors], sum_std: Standardization,
                   rank_std: Standardization, device: Any,
                   value_root_weight: float = DEFAULT_VALUE_ROOT_WEIGHT) -> dict[str, Any]:
    orbits = np.concatenate([c.orbits.numpy() for c in chunks]).astype(np.int32, copy=False)
    sums = np.concatenate([c.summaries.numpy() for c in chunks]).astype(np.float64)
    ranks = np.concatenate([c.rankings.numpy() for c in chunks]).astype(np.float64)
    board_norm = np.concatenate([sum_std.transform(sums), rank_std.transform(ranks)],
                                axis=1).astype(np.float32)
    ply = np.concatenate([c.ply.numpy() for c in chunks]).astype(np.int64, copy=False)
    margin = np.concatenate([c.margin.numpy() for c in chunks]).astype(np.float32)
    outcome = np.concatenate([c.value_target.numpy() for c in chunks]).astype(np.float64)
    if value_root_weight > 0.0:
        root_value = np.concatenate([c.root_value.numpy() for c in chunks]).astype(np.float64)
        target = ((1.0 - value_root_weight) * outcome + value_root_weight * root_value).astype(
            np.float32)
    else:
        target = outcome.astype(np.float32)
    weight = np.concatenate([c.weight.numpy() for c in chunks]).astype(np.float32)
    return {
        "orbits": torch.from_numpy(orbits).to(device),
        "board_norm": torch.from_numpy(board_norm).to(device),
        "ply": torch.from_numpy(ply).to(device),
        "margin": torch.from_numpy(margin).to(device),
        "target": torch.from_numpy(target).to(device),
        "weight": torch.from_numpy(weight).to(device),
        "target_np": target,
        "weight_np": weight,
    }


def _v3_eval_model(torch: Any, model: Any, pack: dict[str, Any],
                   batch_size: int = 16384) -> np.ndarray:
    model.eval()
    n = int(pack["ply"].shape[0])
    out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for begin in range(0, n, batch_size):
            end = min(begin + batch_size, n)
            logits_b = model(pack["orbits"][begin:end], pack["board_norm"][begin:end],
                             pack["ply"][begin:end], pack["margin"][begin:end])
            out[begin:end] = logits_b.cpu().numpy()
    return out


def fold_and_quantize_v3(torch: Any, model: Any, sum_std: Standardization,
                         rank_std: Standardization) -> tuple[dict[str, tuple[int, ...]], int]:
    """Fold standardization and ply embeddings into raw-integer-input tables and quantize."""
    model.eval()
    with torch.no_grad():
        emb_f = model.line_emb.weight.detach().cpu().numpy().astype(np.float64) / 6.0
        w1_line_f = model.fc1_line.weight.detach().cpu().numpy().astype(np.float64)
        w1_board_n = model.fc1_board.weight.detach().cpu().numpy().astype(np.float64)
        b1_base = model.fc1_board.bias.detach().cpu().numpy().astype(np.float64)
        scales = np.concatenate([sum_std.scale, rank_std.scale,
                                 np.array([MARGIN_SCALE] * 3, dtype=np.float64)])
        means = np.concatenate([sum_std.center, rank_std.center,
                                np.zeros(3, dtype=np.float64)])
        w1_board_f = w1_board_n / scales[None, :]
        b1_shifted = b1_base - (w1_board_f @ means)
        ply_w = model.ply_proj(model.ply_emb.weight).detach().cpu().numpy().astype(np.float64)
        b1_ply_f = b1_shifted[None, :] + ply_w
        w2_f = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b2_f = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
        w3_f = model.fc3.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)
        b3_f = float(model.fc3.bias.detach().cpu().numpy().astype(np.float64)[0])
        slope_f = float(torch.nn.functional.softplus(model.raw_margin_slope).detach().cpu().item())

    clipped = 0

    def q_array(values: np.ndarray, scale: float, low: int, high: int) -> tuple[int, ...]:
        nonlocal clipped
        rounded = np.rint(values * scale).astype(np.int64)
        clipped += int(np.count_nonzero((rounded < low) | (rounded > high)))
        clamped = np.clip(rounded, low, high)
        return tuple(int(v) for v in clamped.reshape(-1).tolist())

    def q_scalar(value: float, scale: float, low: int, high: int) -> tuple[int, ...]:
        nonlocal clipped
        rounded = round(value * scale)
        if rounded < low or rounded > high:
            clipped += 1
            rounded = min(max(rounded, low), high)
        return (int(rounded),)

    i16_lo, i16_hi = -(1 << 15), (1 << 15) - 1
    result = {
        "line_emb": q_array(emb_f, V3_EMB_SCALE, -V3_MAX_LINE_EMBEDDING, V3_MAX_LINE_EMBEDDING),
        "w1_line": q_array(w1_line_f, V3_W1_LINE_SCALE, -V3_MAX_W1_LINE, V3_MAX_W1_LINE),
        "w1_board": q_array(w1_board_f, V3_W1_BOARD_SCALE, i16_lo, i16_hi),
        "b1_ply": q_array(b1_ply_f, V3_H1_SCALE, -MAXIMUM_VALUE_INTERCEPT, MAXIMUM_VALUE_INTERCEPT),
        "w2": q_array(w2_f, V3_W2_SCALE, i16_lo, i16_hi),
        "b2": q_array(b2_f, V3_ACT_SCALE * V3_W2_SCALE, -V3_MAX_HIDDEN_BIAS, V3_MAX_HIDDEN_BIAS),
        "w3": q_array(w3_f, V3_W3_SCALE, i16_lo, i16_hi),
        "b3": q_scalar(b3_f, V3_ACT_SCALE * V3_W3_SCALE, -V3_MAX_HIDDEN_BIAS, V3_MAX_HIDDEN_BIAS),
        "margin_slope": q_scalar(slope_f, LOGIT_SCALE, 0, i16_hi),
    }
    return result, clipped


def fit_value_v3(torch: Any, train_pack: dict[str, Any], val_pack: dict[str, Any], *,
                 weight_decay: float, epochs: int, batch_size: int, lr: float,
                 seed: int) -> tuple[Any, int, dict[str, float], dict[str, float]]:
    """Train mcts-v3's NNUE value head with mini-batch AdamW and return the best validation epoch."""
    F = torch.nn.functional
    device = train_pack["ply"].device
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = _build_v3_value_net(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    n = int(train_pack["ply"].shape[0])
    best_val_loss = math.inf
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for begin in range(0, n, batch_size):
            idx = perm[begin:begin + batch_size]
            optimizer.zero_grad(set_to_none=True)
            out = model(train_pack["orbits"][idx], train_pack["board_norm"][idx],
                        train_pack["ply"][idx], train_pack["margin"][idx])
            losses = F.binary_cross_entropy_with_logits(out, train_pack["target"][idx],
                                                        reduction="none")
            w = train_pack["weight"][idx]
            loss = (losses * w).sum() / w.sum()
            loss.backward()
            optimizer.step()
        scheduler.step()
        val_logits = _v3_eval_model(torch, model, val_pack)
        val_loss = _value_metrics_from_logits(
            val_logits, val_pack["target_np"], val_pack["weight_np"])["value_log_loss"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    train_metrics = _value_metrics_from_logits(
        _v3_eval_model(torch, model, train_pack), train_pack["target_np"], train_pack["weight_np"])
    val_metrics = _value_metrics_from_logits(
        _v3_eval_model(torch, model, val_pack), val_pack["target_np"], val_pack["weight_np"])
    return model, best_epoch, train_metrics, val_metrics


@dataclass(frozen=True)
class V3Fit:
    """mcts-v3's tables as its training chose them: the linear policy in floats and in integers,
    the value in integers, and what the report records of how they were chosen."""

    fits: list[dict[str, Any]]
    selected_l2: float
    selected_policy: dict[str, Any]
    policy_int: dict[str, tuple[int, ...]]
    value_fits: list[dict[str, Any]]
    selected_value_weight_decay: float | None
    value_int: dict[str, tuple[int, ...]]
    clipped_policy: int
    clipped_value: int
    settings: dict[str, Any]
    device: Any


def _fit_v3(torch: Any, train_data: Sequence[Tensors], validation_data: Sequence[Tensors], *,
            l2_grid: tuple[float, ...], max_iterations: int, value_epochs: int,
            value_batch_size: int, value_lr: float, value_weight_decay: tuple[float, ...],
            value_seed: int, device: str,
            value_root_weight: float = DEFAULT_VALUE_ROOT_WEIGHT,
            value_weighting: str = "count",
            policy_data: Sequence[Tensors] | None = None,
            frozen_value: MctsNetFile | None = None) -> V3Fit:
    if policy_data is None:
        policy_data = train_data
    fits = []
    best_policy: tuple[float, float, dict[str, Any]] | None = None
    for l2 in l2_grid:
        policy_params, iterations = fit_policy_v3(torch, policy_data, l2, max_iterations)
        validation = _policy_metrics(torch, policy_params, validation_data)
        fits.append({"l2": l2, "iterations": iterations,
                     "train": _policy_metrics(torch, policy_params, policy_data),
                     "validation": validation})
        loss = validation["policy_cross_entropy"]
        if best_policy is None or loss < best_policy[0]:
            best_policy = (loss, l2, policy_params)
    assert best_policy is not None
    _, selected_l2, selected_policy = best_policy

    clipped_policy = 0
    i16_lo, i16_hi = -(1 << 15), (1 << 15) - 1
    policy_int: dict[str, tuple[int, ...]] = {}
    for name in V3_POLICY_PARAMETER_SHAPES:
        vals = []
        for value in selected_policy[name].flatten().tolist():
            integer = round(value * LOGIT_SCALE)
            if integer < i16_lo or integer > i16_hi:
                clipped_policy += 1
                integer = min(max(integer, i16_lo), i16_hi)
            vals.append(integer)
        policy_int[name] = tuple(vals)

    value_device = _resolve_v3_device(torch, device)
    if frozen_value is not None:
        value_int = {name: getattr(frozen_value.parameters, name)
                     for name in V3_VALUE_PARAMETER_SHAPES}
        return V3Fit(
            fits=fits, selected_l2=selected_l2, selected_policy=selected_policy,
            policy_int=policy_int, value_fits=[], selected_value_weight_decay=None,
            value_int=value_int, clipped_policy=clipped_policy, clipped_value=0,
            device=value_device, settings={
                "l2_grid": list(l2_grid), "max_iterations": max_iterations, "weighting": "count",
                "selection": "validation policy cross-entropy",
                "frozen_value_sha256": frozen_value.sha256,
            })

    weights_np = np.concatenate([c.weight.numpy() for c in train_data]).astype(np.float64)
    sum_std = fit_standardization(
        np.concatenate([c.summaries.numpy() for c in train_data]).astype(np.float64),
        weights=weights_np)
    rank_std = fit_standardization(
        np.concatenate([c.rankings.numpy() for c in train_data]).astype(np.float64),
        weights=weights_np)
    train_pack = _v3_value_pack(torch, train_data, sum_std, rank_std, value_device,
                                value_root_weight=value_root_weight)
    # Keep scaling, target averages and validation on the original occurrence counts.
    if value_weighting == "uniform":
        train_pack["weight"] = torch.ones_like(train_pack["weight"])
        train_pack["weight_np"] = np.ones_like(train_pack["weight_np"])
    val_pack = _v3_value_pack(torch, validation_data, sum_std, rank_std, value_device,
                              value_root_weight=value_root_weight)

    value_fits = []
    best_value: tuple[float, float, Any] | None = None
    for wd in value_weight_decay:
        model, best_epoch, tr_m, va_m = fit_value_v3(
            torch, train_pack, val_pack, weight_decay=wd, epochs=value_epochs,
            batch_size=value_batch_size, lr=value_lr, seed=value_seed)
        value_fits.append({"weight_decay": wd, "best_epoch": best_epoch, "epochs": value_epochs,
                           "train": tr_m, "validation": va_m})
        loss = va_m["value_log_loss"]
        if best_value is None or loss < best_value[0]:
            best_value = (loss, wd, model)
    assert best_value is not None
    _, selected_wd, selected_value_model = best_value

    value_int, clipped_value = fold_and_quantize_v3(torch, selected_value_model, sum_std, rank_std)
    settings = {
        "l2_grid": list(l2_grid),
        "max_iterations": max_iterations,
        "weighting": "count",
        "selection": "validation policy cross-entropy for policy, validation value log loss for "
                     "value",
        "value_epochs": value_epochs,
        "value_batch_size": value_batch_size,
        "value_lr": value_lr,
        "value_weight_decay": list(value_weight_decay),
        "value_seed": value_seed,
        **({"value_weighting": value_weighting} if value_weighting != "count" else {}),
        **({"value_root_weight": value_root_weight} if value_root_weight > 0.0 else {}),
        "gain_standardization": {"center": sum_std.center.tolist(),
                                 "scale": sum_std.scale.tolist()},
        "ranking_standardization": {"center": rank_std.center.tolist(),
                                    "scale": rank_std.scale.tolist()},
    }
    return V3Fit(fits=fits, selected_l2=selected_l2, selected_policy=selected_policy,
                 policy_int=policy_int, value_fits=value_fits, selected_value_weight_decay=selected_wd,
                 value_int=value_int, clipped_policy=clipped_policy, clipped_value=clipped_value,
                 settings=settings, device=value_device)


def _v3_report(torch: Any, design: str, fitted: V3Fit, integers: MctsNetParameters,
               clipped: int, settings: dict[str, Any], train_data: Sequence[Tensors],
               validation_data: Sequence[Tensors], described: dict[str, Any],
               earlier: list[dict[str, Any]], threads: int) -> dict[str, Any]:
    validate_parameters(integers)
    quantized = integer_parameters(torch, integers)
    return {
        "schema": TRAINING_SCHEMA, "schema_version": TRAINING_SCHEMA_VERSION,
        "created_at_utc": now_utc(), "design": design,
        "git": git_provenance(), "training_source_sha256": training_source_digest(),
        "runtime": {**runtime_provenance(torch, fitted.device), "threads": threads},
        "settings": settings,
        "features": described,
        **({"earlier_features": earlier} if earlier else {}),
        "fits": fitted.fits,
        "selected_l2": fitted.selected_l2,
        **({"value_fits": fitted.value_fits,
            "selected_value_weight_decay": fitted.selected_value_weight_decay}
           if fitted.selected_value_weight_decay is not None else {}),
        "parameters": {name: list(getattr(integers, name)) for name in PARAMETER_SHAPES[design]},
        "clipped_parameters": clipped,
        "quantized": {
            "train": metrics(torch, quantized, train_data),
            "validation": metrics(torch, quantized, validation_data),
        },
    }


def _train_v3(torch: Any, root: Path, train_data: Sequence[Tensors],
              validation_data: Sequence[Tensors], described: dict[str, Any],
              earlier: list[dict[str, Any]], *, l2_grid: tuple[float, ...],
              max_iterations: int, threads: int, value_epochs: int, value_batch_size: int,
              value_lr: float, value_weight_decay: tuple[float, ...], value_seed: int,
              device: str, value_root_weight: float = DEFAULT_VALUE_ROOT_WEIGHT,
              value_weighting: str = "count") -> dict[str, Any]:
    fitted = _fit_v3(torch, train_data, validation_data, l2_grid=l2_grid,
                     max_iterations=max_iterations, value_epochs=value_epochs,
                     value_batch_size=value_batch_size, value_lr=value_lr,
                     value_weight_decay=value_weight_decay, value_seed=value_seed, device=device,
                     value_root_weight=value_root_weight, value_weighting=value_weighting)
    integers = MctsNetParameters(**fitted.policy_int, **fitted.value_int)
    report = _v3_report(torch, MCTS_V3_DESIGN, fitted, integers,
                        fitted.clipped_policy + fitted.clipped_value, fitted.settings, train_data,
                        validation_data, described, earlier, threads)
    complete_json_report(root, TRAINING_SCHEMA, report)
    return report


def _v4_pack(torch: Any, chunks: Sequence[Tensors], value_int: dict[str, tuple[int, ...]],
             device: Any) -> dict[str, Any]:
    """Return what the residual's training reads of records, on the device: the inputs of the
    linear policy and the residual, the value's integer first layer, and the targets."""
    value = {name: torch.tensor(value_int[name], dtype=torch.int32).reshape(shape)
             for name, shape in V3_VALUE_PARAMETER_SHAPES.items()}
    parts: dict[str, list[Any]] = {name: [] for name in (
        "ids", "legal", "own", "opponent", "phase", "a1", "target", "weight")}
    for data in chunks:
        a1, _ = v3_integer_layers(value, data)
        parts["ids"].append(data.policy_line_ids)
        parts["legal"].append(data.legal)
        parts["own"].append(data.own)
        parts["opponent"].append(data.opponent)
        parts["phase"].append(data.phase.to(torch.int8))
        parts["a1"].append(torch.from_numpy(a1.astype(np.int16)))
        parts["target"].append(policy_target(torch, data).to(torch.float32))
        parts["weight"].append(data.weight.to(torch.float32))
    return {name: torch.cat(values).to(device) for name, values in parts.items()}


def _build_v4_policy_net(torch: Any, linear: dict[str, Any], gain_scale: float,
                         design: str = MCTS_V4_DESIGN) -> Any:
    nn = torch.nn
    padding = POLICY_LINE_CLASS_COUNT

    class ResidualPolicy(nn.Module):
        """The linear policy and the per-move residual before folding the marked-line rows.

        The first layer reads the summed line embeddings, both gains, the square class, a
        phase bias and the value context. In v5 its activations also feed the line correction.
        """

        def __init__(self) -> None:
            super().__init__()
            self.square_class = nn.Parameter(linear["square_class"].clone())
            self.own_gain = nn.Parameter(linear["own_gain"].clone())
            self.opponent_gain = nn.Parameter(linear["opponent_gain"].clone())
            self.policy_line = nn.Parameter(linear["policy_line"].reshape(-1).clone())
            self.embedding = nn.Embedding(padding + 1, V4_POLICY_HIDDEN, padding_idx=padding)
            nn.init.normal_(self.embedding.weight, std=0.1)
            with torch.no_grad():
                self.embedding.weight[padding].zero_()
            self.w1 = nn.Linear(V4_POLICY_HIDDEN + 2 + SQUARE_CLASS_COUNT, V4_POLICY_HIDDEN)
            self.phase_bias = nn.Embedding(PHASE_COUNT, V4_POLICY_HIDDEN)
            nn.init.zeros_(self.phase_bias.weight)
            self.context = nn.Linear(V3_HIDDEN1, V4_POLICY_HIDDEN, bias=False)
            self.w2 = nn.Linear(V4_POLICY_HIDDEN, 1)
            nn.init.zeros_(self.w2.weight)
            nn.init.zeros_(self.w2.bias)
            self.gain_scale = gain_scale
            self.register_buffer("classes", torch.tensor(square_classes(), dtype=torch.long))
            if design == MCTS_V5_DESIGN:
                self.mix = nn.Linear(V5_INPUTS, V5_HIDDEN)
                self.readout = nn.Linear(V5_HIDDEN, 1, bias=False)
                nn.init.constant_(self.mix.bias, 0.35)
                nn.init.zeros_(self.readout.weight)
                self.register_buffer("adjacency", torch.from_numpy(_policy_adjacency()).float())

        def correction(self, hidden: Any, legal: Any) -> Any:
            pooled = self.adjacency @ (hidden * legal[..., None]) / V5_POOL_SCALE
            mixed = self.mix(torch.cat([hidden, pooled], dim=2))
            return self.readout(torch.clamp(mixed, 0.0, 1.0).square()).squeeze(-1)

        def linear_logits(self, batch: dict[str, Any]) -> Any:
            phase = batch["phase"].long()
            padded = torch.cat([self.policy_line, self.policy_line.new_zeros(1)])
            return (self.square_class[phase][:, self.classes] +
                    self.own_gain[phase, None] * batch["own"].float() +
                    self.opponent_gain[phase, None] * batch["opponent"].float() +
                    padded[batch["ids"].long()].sum(dim=2))

        def forward(self, batch: dict[str, Any]) -> Any:
            ids = batch["ids"].long()
            classes = torch.where(ids == POLICY_LINE_PADDING, padding, ids % padding)
            count = ids.shape[0]
            own = torch.clamp(batch["own"].float(), max=V4_GAIN_CAP) / self.gain_scale
            opponent = torch.clamp(batch["opponent"].float(), max=V4_GAIN_CAP) / self.gain_scale
            one_hot = torch.nn.functional.one_hot(self.classes, SQUARE_CLASS_COUNT).float()
            inputs = torch.cat([self.embedding(classes).sum(dim=2), own[..., None],
                                opponent[..., None], one_hot[None].expand(count, -1, -1)], dim=2)
            pre = (self.w1(inputs) + self.phase_bias(batch["phase"].long())[:, None, :] +
                   self.context(batch["a1"].float() / 256.0)[:, None, :])
            activation = torch.clamp(pre, 0.0, 1.0)
            hidden = activation * activation
            logits = self.linear_logits(batch) + self.w2(hidden).squeeze(-1)
            if design == MCTS_V5_DESIGN:
                logits = logits + self.correction(hidden, batch["legal"])
            return logits

    return ResidualPolicy()


def _v4_policy_loss(torch: Any, logits: Any, batch: dict[str, Any]) -> Any:
    legal = batch["legal"]
    log_policy = torch.log_softmax(logits.masked_fill(~legal, -math.inf), dim=1)
    log_policy = torch.where(legal, log_policy, torch.zeros_like(log_policy))
    return -(batch["target"] * log_policy).sum(dim=1)


def _v4_validation_loss(torch: Any, model: Any, pack: dict[str, Any],
                        batch_size: int = 16384) -> float:
    model.eval()
    total = weight = 0.0
    with torch.no_grad():
        for begin in range(0, int(pack["weight"].shape[0]), batch_size):
            batch = {name: value[begin:begin + batch_size] for name, value in pack.items()}
            losses = _v4_policy_loss(torch, model(batch).double(), batch)
            total += float((batch["weight"].double() * losses).sum())
            weight += float(batch["weight"].double().sum())
    return total / weight


def fit_policy_residual(
    torch: Any, train_pack: dict[str, Any], validation_pack: dict[str, Any],
    linear: dict[str, Any], *, epochs: int, batch_size: int, lr: float,
    linear_lr: float, weight_decay: float, seed: int, design: str = MCTS_V4_DESIGN,
) -> tuple[Any, float, list[dict[str, Any]]]:
    """Train the residual together with the linear policy it starts from and return the
    model at the epoch of least validation loss, the gain scale, and each epoch's loss."""
    device = train_pack["weight"].device
    legal_own = train_pack["own"][train_pack["legal"]].float()
    gain_scale = max(float(legal_own.std()), 1.0)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    initial = {name: value.to(device=device, dtype=torch.float32) for name, value in linear.items()}
    model = _build_v4_policy_net(torch, initial, gain_scale, design).to(device)
    linear_names = ("square_class", "own_gain", "opponent_gain", "policy_line")
    groups = [
        {"params": [getattr(model, name) for name in linear_names], "lr": linear_lr,
         "weight_decay": 0.0},
        {"params": [parameter for name, parameter in model.named_parameters()
                    if name not in linear_names], "lr": lr, "weight_decay": weight_decay},
    ]
    optimizer = torch.optim.AdamW(groups)
    count = int(train_pack["weight"].shape[0])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[group["lr"] for group in groups],
        total_steps=epochs * math.ceil(count / batch_size), pct_start=0.1)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    epoch_losses = []
    best: tuple[float, dict[str, Any]] | None = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(count, device=device, generator=generator)
        for begin in range(0, count, batch_size):
            batch = {name: value[order[begin:begin + batch_size]]
                     for name, value in train_pack.items()}
            losses = _v4_policy_loss(torch, model(batch), batch)
            loss = (batch["weight"] * losses).sum() / batch["weight"].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        validation = _v4_validation_loss(torch, model, validation_pack)
        epoch_losses.append({"epoch": epoch, "validation_policy_cross_entropy": validation})
        if best is None or validation < best[0]:
            best = (validation, {name: value.detach().clone()
                                 for name, value in model.state_dict().items()})
    assert best is not None
    model.load_state_dict(best[1])
    return model, gain_scale, epoch_losses


def fold_and_quantize_v4(torch: Any, model: Any) -> tuple[dict[str, tuple[int, ...]], int]:
    """Fold the residual's first layer into its rows, base, and gain weights, and return the
    integers of the linear policy and the residual and how many were clipped. The output's bias is
    the same for every move of a position, so the softmax drops it."""
    with torch.no_grad():
        def array(value: Any) -> np.ndarray:
            return value.detach().double().cpu().numpy()

        w1 = array(model.w1.weight)
        hidden = V4_POLICY_HIDDEN
        rows = array(model.embedding.weight)[:POLICY_LINE_CLASS_COUNT] @ w1[:, :hidden].T
        base = (array(model.w1.bias)[None, None, :] + array(model.phase_bias.weight)[:, None, :] +
                w1[:, hidden + 2:].T[None, :, :])
        own = w1[:, hidden] / model.gain_scale
        opponent = w1[:, hidden + 1] / model.gain_scale
        linear = {name: array(getattr(model, name)) for name in V3_POLICY_PARAMETER_SHAPES}
        context = array(model.context.weight)
        out = array(model.w2.weight)[0]

    clipped = 0

    def integers(values: np.ndarray, scale: float, bound: int,
                 low: int | None = None) -> tuple[int, ...]:
        nonlocal clipped
        rounded = np.rint(values * scale).astype(np.int64)
        lowest = -bound if low is None else low
        clipped += int(np.count_nonzero((rounded < lowest) | (rounded > bound)))
        return tuple(int(value) for value in np.clip(rounded, lowest, bound).reshape(-1))

    int16 = (1 << 15) - 1
    result = {name: integers(value, LOGIT_SCALE, int16, -(1 << 15))
              for name, value in linear.items()}
    result["policy_rows"] = integers(rows, V4_ROW_SCALE, V4_MAX_ROW)
    result["policy_layer"] = (integers(base, V4_PRE_SCALE, V4_MAX_BASE) +
                              integers(own, V4_PRE_SCALE, V4_MAX_GAIN_WEIGHT) +
                              integers(opponent, V4_PRE_SCALE, V4_MAX_GAIN_WEIGHT) +
                              integers(context, V4_PRE_SCALE, int16, -(1 << 15)) +
                              integers(out, V4_OUT_SCALE, int16, -(1 << 15)))
    if hasattr(model, "mix"):
        result["policy_mix"] = (
            integers(array(model.mix.weight), V5_MIX_SCALE, 127, -128) +
            integers(array(model.mix.bias), V4_PRE_SCALE, int16, -(1 << 15)) +
            integers(array(model.readout.weight), V4_OUT_SCALE, int16, -(1 << 15)))
    return result, clipped


def _train_residual(
    torch: Any, root: Path, design: str, train_data: Sequence[Tensors],
    validation_data: Sequence[Tensors], described: dict[str, Any],
    earlier: list[dict[str, Any]], *, l2_grid: tuple[float, ...],
    max_iterations: int, threads: int, value_epochs: int, value_batch_size: int,
    value_lr: float, value_weight_decay: tuple[float, ...], value_seed: int,
    device: str, value_root_weight: float = DEFAULT_VALUE_ROOT_WEIGHT,
    residual_epochs: int, residual_batch_size: int, residual_lr: float,
    residual_linear_lr: float, residual_weight_decay: float, residual_seed: int,
    policy_weighting: str, value_weighting: str, frozen_value: MctsNetFile | None,
) -> dict[str, Any]:
    # Keep merged visit shares, outcome targets and all evaluation weights intact.
    policy_data = (tuple(replace(chunk, weight=torch.ones_like(chunk.weight))
                         for chunk in train_data) if policy_weighting == "uniform" else train_data)
    fitted = _fit_v3(torch, train_data, validation_data, l2_grid=l2_grid,
                     max_iterations=max_iterations, value_epochs=value_epochs,
                     value_batch_size=value_batch_size, value_lr=value_lr,
                     value_weight_decay=value_weight_decay, value_seed=value_seed, device=device,
                     value_root_weight=value_root_weight, value_weighting=value_weighting,
                     policy_data=policy_data,
                     frozen_value=frozen_value)
    train_pack = _v4_pack(torch, policy_data, fitted.value_int, fitted.device)
    validation_pack = _v4_pack(torch, validation_data, fitted.value_int, fitted.device)
    model, gain_scale, epoch_losses = fit_policy_residual(
        torch, train_pack, validation_pack, fitted.selected_policy, epochs=residual_epochs,
        batch_size=residual_batch_size, lr=residual_lr, linear_lr=residual_linear_lr,
        weight_decay=residual_weight_decay, seed=residual_seed, design=design)
    del train_pack, validation_pack
    policy_int, clipped_policy = fold_and_quantize_v4(torch, model)
    integers = MctsNetParameters(**policy_int, **fitted.value_int)
    settings = {
        **fitted.settings,
        **({"policy_weighting": policy_weighting} if policy_weighting != "count" else {}),
        "residual_epochs": residual_epochs,
        "residual_batch_size": residual_batch_size,
        "residual_lr": residual_lr,
        "residual_linear_lr": residual_linear_lr,
        "residual_weight_decay": residual_weight_decay,
        "residual_seed": residual_seed,
        "residual_gain_scale": gain_scale,
    }
    report = _v3_report(torch, design, fitted, integers,
                        clipped_policy + fitted.clipped_value, settings, train_data,
                        validation_data, described, earlier, threads)
    best = min(epoch_losses, key=lambda item: item["validation_policy_cross_entropy"])
    report["residual_fit"] = {"best_epoch": best["epoch"], "epochs": epoch_losses}
    complete_json_report(root, TRAINING_SCHEMA, report)
    return report


def train(features_directory: Path, output_directory: Path, *, l2_grid: tuple[float, ...],
          max_iterations: int, threads: int, design: str = MCTS_V0_DESIGN,
          earlier_features: tuple[Path, ...] = (),
          value_epochs: int = DEFAULT_VALUE_EPOCHS,
          value_batch_size: int = DEFAULT_VALUE_BATCH_SIZE,
          value_lr: float = DEFAULT_VALUE_LR,
          value_weight_decay: tuple[float, ...] = DEFAULT_VALUE_WEIGHT_DECAY,
          value_seed: int = DEFAULT_VALUE_SEED,
          value_root_weight: float = DEFAULT_VALUE_ROOT_WEIGHT,
          device: str = DEFAULT_DEVICE,
          residual_epochs: int = DEFAULT_RESIDUAL_EPOCHS,
          residual_batch_size: int = DEFAULT_RESIDUAL_BATCH_SIZE,
          residual_lr: float = DEFAULT_RESIDUAL_LR,
          residual_linear_lr: float = DEFAULT_RESIDUAL_LINEAR_LR,
          residual_weight_decay: float = DEFAULT_RESIDUAL_WEIGHT_DECAY,
          residual_seed: int = DEFAULT_RESIDUAL_SEED, policy_weighting: str = "count",
          value_weighting: str = "count", frozen_value_net: Path | None = None) -> dict[str, Any]:
    """Train on the train split, and those of earlier features if any, pick L2 by validation loss
    on the features' own validation split, and write the training report."""
    import torch

    _require(design in MCTS_DESIGNS, f"unknown MCTS net design: {design}")
    _require(policy_weighting in ("count", "uniform"), "unknown MCTS policy weighting")
    _require(value_weighting in ("count", "uniform"), "unknown MCTS value weighting")
    _require(value_weighting == "count" or
             (design in NNUE_DESIGNS and frozen_value_net is None),
             "uniform value weighting needs a trainable NNUE value")
    _require(design in RESIDUAL_DESIGNS or
             (policy_weighting == "count" and frozen_value_net is None),
             "uniform policy weighting and frozen value need a residual policy")
    frozen_value = None if frozen_value_net is None else read_mcts_net(frozen_value_net)
    if frozen_value is not None:
        _require(frozen_value.design in NNUE_DESIGNS, "frozen value needs an NNUE net")
        _require((value_epochs, value_batch_size, value_lr, value_weight_decay,
                  value_seed, value_root_weight) ==
                 (DEFAULT_VALUE_EPOCHS, DEFAULT_VALUE_BATCH_SIZE, DEFAULT_VALUE_LR,
                  DEFAULT_VALUE_WEIGHT_DECAY, DEFAULT_VALUE_SEED, DEFAULT_VALUE_ROOT_WEIGHT),
                 "frozen value cannot use value fit settings")
    _require(math.isfinite(value_root_weight) and 0.0 <= value_root_weight <= 1.0,
             f"value_root_weight must be between 0 and 1, got {value_root_weight}")
    _require(value_root_weight == 0.0 or design in NNUE_DESIGNS,
             "value_root_weight is only supported for mcts-v3, mcts-v4 and mcts-v5")
    torch.set_num_threads(threads)
    features = open_mcts_features(features_directory)
    earlier: list[dict[str, Any]] = []

    # Earlier corpora are read one at a time, and no records are kept once they are tensors.
    def opened_earlier() -> Iterator[MctsFeatures]:
        for path in earlier_features:
            item = open_mcts_features(path)
            earlier.append({**_described(item), "train_records": int(
                np.count_nonzero(item.records["split"] == SPLITS.index("train")))})
            yield item

    train_data = tensor_chunks(torch, window_train_splits(features, opened_earlier()), design)
    validation_data = tensor_chunks(torch, [split_records(features.records, "validation")], design)
    described = {**_described(features), "splits": features.manifest["splits"]}
    del features
    root = reserve_report_directory(output_directory, TRAINING_SCHEMA)
    if design == MCTS_V3_DESIGN:
        return _train_v3(
            torch, root, train_data, validation_data, described, earlier,
            l2_grid=l2_grid, max_iterations=max_iterations, threads=threads,
            value_epochs=value_epochs, value_batch_size=value_batch_size, value_lr=value_lr,
            value_weight_decay=value_weight_decay, value_seed=value_seed, device=device,
            value_root_weight=value_root_weight, value_weighting=value_weighting)
    if design in RESIDUAL_DESIGNS:
        return _train_residual(
            torch, root, design, train_data, validation_data, described, earlier,
            l2_grid=l2_grid, max_iterations=max_iterations, threads=threads,
            value_epochs=value_epochs, value_batch_size=value_batch_size, value_lr=value_lr,
            value_weight_decay=value_weight_decay, value_seed=value_seed, device=device,
            value_root_weight=value_root_weight,
            residual_epochs=residual_epochs, residual_batch_size=residual_batch_size,
            residual_lr=residual_lr, residual_linear_lr=residual_linear_lr,
            residual_weight_decay=residual_weight_decay, residual_seed=residual_seed,
            policy_weighting=policy_weighting, value_weighting=value_weighting,
            frozen_value=frozen_value)
    scaling = (gain_scaling(torch, train_data) if design in (MCTS_V1_DESIGN, MCTS_V2_DESIGN)
               else None)
    fits = []
    best: tuple[float, float, dict[str, Any]] | None = None
    for l2 in l2_grid:
        parameters, iterations = fit(torch, train_data, l2, max_iterations, design, scaling)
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
    settings = {"l2_grid": list(l2_grid), "max_iterations": max_iterations,
                "weighting": "count", "selection": "validation policy cross-entropy plus "
                                                   "value log loss"}
    if scaling is not None:
        settings["gain_standardization"] = {"center": scaling.center.tolist(),
                                            "scale": scaling.scale.tolist()}
    report = {
        "schema": TRAINING_SCHEMA, "schema_version": TRAINING_SCHEMA_VERSION,
        "created_at_utc": now_utc(), "design": design,
        "git": git_provenance(), "training_source_sha256": training_source_digest(),
        "runtime": {**runtime_provenance(torch, torch.device("cpu")), "threads": threads},
        "settings": settings,
        "features": described,
        **({"earlier_features": earlier} if earlier else {}),
        "fits": fits,
        "selected_l2": selected_l2,
        "float_parameters": {name: value.flatten().tolist() for name, value in selected.items()},
        "parameters": {name: list(getattr(integers, name)) for name in PARAMETER_SHAPES[design]},
        "clipped_parameters": clipped,
        "quantized": {
            "train": metrics(torch, quantized, train_data),
            "validation": metrics(torch, quantized, validation_data),
        },
    }
    complete_json_report(root, TRAINING_SCHEMA, report)
    return report


def parameters_from_report(report: dict[str, Any]) -> MctsNetParameters:
    """Return the integer net a training report selected."""
    design = report.get("design")
    tables = report.get("parameters")
    _require(design in MCTS_DESIGNS and isinstance(tables, dict) and
             set(tables) == set(PARAMETER_SHAPES[design]),
             "MCTS training report has no net parameters")
    parameters = MctsNetParameters(**{name: tuple(tables[name])
                                      for name in PARAMETER_SHAPES[design]})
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
    parser.add_argument("--design", choices=MCTS_DESIGNS, default=MCTS_V0_DESIGN)
    parser.add_argument("--earlier-features", type=Path, action="append", default=[],
                        help="features of an earlier generation whose train split is added, "
                             "newest first")
    parser.add_argument("--value-epochs", type=int, default=DEFAULT_VALUE_EPOCHS)
    parser.add_argument("--value-batch-size", type=int, default=DEFAULT_VALUE_BATCH_SIZE)
    parser.add_argument("--value-lr", type=float, default=DEFAULT_VALUE_LR)
    parser.add_argument("--value-weight-decay", type=_floats, default=DEFAULT_VALUE_WEIGHT_DECAY)
    parser.add_argument("--value-seed", type=int, default=DEFAULT_VALUE_SEED)
    parser.add_argument("--value-root-weight", type=float, default=DEFAULT_VALUE_ROOT_WEIGHT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=DEFAULT_DEVICE)
    parser.add_argument("--residual-epochs", type=int, default=DEFAULT_RESIDUAL_EPOCHS)
    parser.add_argument("--residual-batch-size", type=int, default=DEFAULT_RESIDUAL_BATCH_SIZE)
    parser.add_argument("--residual-lr", type=float, default=DEFAULT_RESIDUAL_LR)
    parser.add_argument("--residual-linear-lr", type=float, default=DEFAULT_RESIDUAL_LINEAR_LR)
    parser.add_argument("--residual-weight-decay", type=float,
                        default=DEFAULT_RESIDUAL_WEIGHT_DECAY)
    parser.add_argument("--residual-seed", type=int, default=DEFAULT_RESIDUAL_SEED)
    parser.add_argument("--policy-weighting", choices=("count", "uniform"), default="count")
    parser.add_argument("--value-weighting", choices=("count", "uniform"), default="count")
    parser.add_argument("--frozen-value-net", type=Path)
    arguments = parser.parse_args(argv)
    report = train(arguments.features, arguments.output_dir, l2_grid=arguments.l2,
                   max_iterations=arguments.max_iterations, threads=arguments.threads,
                   design=arguments.design, earlier_features=tuple(arguments.earlier_features),
                   value_epochs=arguments.value_epochs, value_batch_size=arguments.value_batch_size,
                   value_lr=arguments.value_lr, value_weight_decay=arguments.value_weight_decay,
                   value_seed=arguments.value_seed, value_root_weight=arguments.value_root_weight,
                   device=arguments.device,
                   residual_epochs=arguments.residual_epochs,
                   residual_batch_size=arguments.residual_batch_size,
                   residual_lr=arguments.residual_lr,
                   residual_linear_lr=arguments.residual_linear_lr,
                   residual_weight_decay=arguments.residual_weight_decay,
                   residual_seed=arguments.residual_seed,
                   policy_weighting=arguments.policy_weighting,
                   value_weighting=arguments.value_weighting,
                   frozen_value_net=arguments.frozen_value_net)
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
