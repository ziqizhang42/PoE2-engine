"""Read and write MCTS nets of designs mcts-v0 through mcts-v5, and compute their outputs
from the rules."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .net_file import (
    CONTAINER_VERSION,
    DESIGN_BYTES,
    FIXED_HEADER_BYTES,
    MAGIC,
    TRAILER_BYTES,
    NetFileError,
    decode_metadata,
    encode_metadata,
)
from .patterns import REVERSAL_ORBIT_COUNT, REVERSAL_ORBITS
from .summaries import (
    GAIN_SUMMARY_NAMES,
    OCCUPIED_GAIN,
    RANKING_FEATURE_NAMES,
    gain_summaries,
    ranking_features,
)

MCTS_V0_DESIGN = "mcts-v0"
# mcts-v0 plus a value that reads the patterns of stones on the scoring lines and summaries of
# the gains.
MCTS_V1_DESIGN = "mcts-v1"
# mcts-v1 plus a policy that reads, for each empty square, the pattern of stones on each scoring
# line through it and the square's place on that line.
MCTS_V2_DESIGN = "mcts-v2"
# mcts-v2's policy plus an exact-integer NNUE value head (16-dim line-pattern embeddings summed
# over the 36 scoring lines, 19 gain summaries, 12 ranking features, 3 clamped margin bands, a
# 50 -> 64 -> 32 -> 1 SCReLU MLP with per-ply first-layer bias, and a non-negative linear margin
# skip).
MCTS_V3_DESIGN = "mcts-v3"
# mcts-v3 plus a policy residual: for each empty square, 32 SCReLU units read a learned row for each
# scoring line through it (by its marked pattern), its class and phase, its gains, and the value's
# first hidden layer, and add a learned sum of them to its policy logit.
MCTS_V4_DESIGN = "mcts-v4"
MCTS_V5_DESIGN = "mcts-v5"
NNUE_DESIGNS = (MCTS_V3_DESIGN, MCTS_V4_DESIGN, MCTS_V5_DESIGN)
RESIDUAL_DESIGNS = (MCTS_V4_DESIGN, MCTS_V5_DESIGN)
MCTS_DESIGNS = (MCTS_V0_DESIGN, MCTS_V1_DESIGN, MCTS_V2_DESIGN, *NNUE_DESIGNS)
# Logits count 2^-10.
FRACTIONAL_BITS = 10
LOGIT_SCALE = 1 << FRACTIONAL_BITS
BOARD_SIZE = 7
CELL_COUNT = BOARD_SIZE * BOARD_SIZE
PHASE_COUNT = 7
PLIES_PER_PHASE = 7
SQUARE_CLASS_COUNT = 10
# The handicap of a self-play corpus that names none, 5.5 points (kSelfPlayHandicapHalfPoints in
# engines/mcts/include/poe2/mcts/selfplay.hpp): every corpus made before self-play drew handicaps
# was played to it. A record stores its game's handicap less this.
PLAYER_TWO_HANDICAP_HALF_POINTS = 11
LARGEST_SELFPLAY_HANDICAP_HALF_POINTS = 100
MAXIMUM_VALUE_INTERCEPT = 1 << 24
LINE_KNOTS = (0, 28, 49)
GAIN_KNOTS = (0, 12, 24, 36, 49)
LINE_ORBIT_COUNT = REVERSAL_ORBIT_COUNT
GAIN_SUMMARY_COUNT = len(GAIN_SUMMARY_NAMES)
# Patterns of a scoring line with one empty square marked, a marked pattern and its reverse as one
# (policy_line_classes).
POLICY_LINE_CLASS_COUNT = 3573
# mcts-v3 NNUE value head dimensions, fixed-point scales, and validation bounds.
V3_EMBEDDING_DIM = 16
V3_RANKING_FEATURE_COUNT = len(RANKING_FEATURE_NAMES)
V3_MARGIN_BAND_COUNT = 3
V3_BOARD_FEATURE_COUNT = GAIN_SUMMARY_COUNT + V3_RANKING_FEATURE_COUNT + V3_MARGIN_BAND_COUNT
V3_HIDDEN1 = 64
V3_HIDDEN2 = 32
V3_MAX_LINE_EMBEDDING = 900
V3_MAX_W1_LINE = 4096
V3_MAX_HIDDEN_BIAS = 1 << 26
V3_EMB_SCALE = 1 << 10
V3_W1_LINE_SCALE = 1 << 9
V3_W1_BOARD_SCALE = 1 << 12
V3_H1_SCALE = 1 << 12
V3_ACT_SCALE = 1 << 8
V3_W2_SCALE = 1 << 10
V3_W3_SCALE = 1 << 10
# mcts-v4's policy residual: pre-activations at 2^8, rows at 2^5 (shifted by V4_ROW_SHIFT), base,
# gain, and context weights at 2^8, output weights at 2^10, and the bounds that keep every
# pre-activation within 16 bits (engines/mcts/src/net.cpp).
V4_POLICY_HIDDEN = 32
V4_ROW_SHIFT = 3
V4_PRE_SCALE = 1 << 8
V4_ROW_SCALE = V4_PRE_SCALE >> V4_ROW_SHIFT
V4_OUT_SCALE = 1 << 10
V4_MAX_ROW = 127
V4_MAX_BASE = 4096
V4_MAX_GAIN_WEIGHT = 128
V4_GAIN_CAP = 64
V4_CONTEXT_LIMIT = 8192
# Eight units each read a square's 32 activations and a sum over other playable squares
# on its scoring lines. The last table holds the matrix, the biases, then the readout.
V5_HIDDEN = 8
V5_INPUTS = 2 * V4_POLICY_HIDDEN
V5_MATRIX_SIZE = V5_HIDDEN * V5_INPUTS
V5_MIX_SIZE = V5_MATRIX_SIZE + 2 * V5_HIDDEN
V5_MIX_SCALE = 64
V5_POOL_SCALE = 8
# The parts of mcts-v4's int16 layer table, in order, and their sizes.
V4_LAYER_PARTS = (
    ("base", PHASE_COUNT * SQUARE_CLASS_COUNT * V4_POLICY_HIDDEN),
    ("own_gain", V4_POLICY_HIDDEN),
    ("opponent_gain", V4_POLICY_HIDDEN),
    ("context", V4_POLICY_HIDDEN * V3_HIDDEN1),
    ("out", V4_POLICY_HIDDEN),
)
# Square-class weights (i16, phase-major), own-gain and opponent-gain weights (i16, by phase),
# value intercepts (i32, by ply), and value slopes (i16, by ply); mcts-v1 adds line weights and
# gain weights (i16, knot-major), and mcts-v2 policy line weights (i16, phase-major).
# mcts-v3 stores mcts-v2's four policy tables followed by the nine NNUE value tables.
V0_TABLE_SIZES = (PHASE_COUNT * SQUARE_CLASS_COUNT, PHASE_COUNT, PHASE_COUNT, CELL_COUNT,
                  CELL_COUNT)
V1_TABLE_SIZES = V0_TABLE_SIZES + (len(LINE_KNOTS) * LINE_ORBIT_COUNT,
                                   len(GAIN_KNOTS) * GAIN_SUMMARY_COUNT)
V2_TABLE_SIZES = V1_TABLE_SIZES + (PHASE_COUNT * POLICY_LINE_CLASS_COUNT,)
V3_TABLE_SIZES = (
    PHASE_COUNT * SQUARE_CLASS_COUNT,
    PHASE_COUNT,
    PHASE_COUNT,
    PHASE_COUNT * POLICY_LINE_CLASS_COUNT,
    LINE_ORBIT_COUNT * V3_EMBEDDING_DIM,
    V3_HIDDEN1 * V3_EMBEDDING_DIM,
    V3_HIDDEN1 * V3_BOARD_FEATURE_COUNT,
    CELL_COUNT * V3_HIDDEN1,
    V3_HIDDEN2 * V3_HIDDEN1,
    V3_HIDDEN2,
    V3_HIDDEN2,
    1,
    1,
)
# mcts-v4 stores mcts-v3's tables, then the residual's rows (i8, class-major) and its int16 layer
# table (V4_LAYER_PARTS).
V4_TABLE_SIZES = V3_TABLE_SIZES + (POLICY_LINE_CLASS_COUNT * V4_POLICY_HIDDEN,
                                   sum(size for _, size in V4_LAYER_PARTS))
TABLE_SIZES = {MCTS_V0_DESIGN: V0_TABLE_SIZES, MCTS_V1_DESIGN: V1_TABLE_SIZES,
               MCTS_V2_DESIGN: V2_TABLE_SIZES, MCTS_V3_DESIGN: V3_TABLE_SIZES,
               MCTS_V4_DESIGN: V4_TABLE_SIZES,
               MCTS_V5_DESIGN: (*V4_TABLE_SIZES, V5_MIX_SIZE)}
_V0_TO_V2_CODES = "hhhihhhh"
_V3_TABLE_CODES = "hhhhhhhihihih"
_TABLE_CODES_BY_DESIGN = {
    MCTS_V0_DESIGN: _V0_TO_V2_CODES[:len(V0_TABLE_SIZES)],
    MCTS_V1_DESIGN: _V0_TO_V2_CODES[:len(V1_TABLE_SIZES)],
    MCTS_V2_DESIGN: _V0_TO_V2_CODES[:len(V2_TABLE_SIZES)],
    MCTS_V3_DESIGN: _V3_TABLE_CODES,
    MCTS_V4_DESIGN: _V3_TABLE_CODES + "bh",
    MCTS_V5_DESIGN: _V3_TABLE_CODES + "bhh",
}
_V0_TO_V2_LABELS = ("square-class weights", "own-gain weights", "opponent-gain weights",
                    "value intercepts", "value slopes", "line weights", "gain weights",
                    "policy line weights")
_V3_TABLE_LABELS = ("square-class weights", "own-gain weights", "opponent-gain weights",
                    "policy line weights", "line embeddings", "w1_line weights", "w1_board weights",
                    "b1_ply biases", "w2 weights", "b2 biases", "w3 weights", "b3 bias",
                    "margin slope")
_TABLE_LABELS_BY_DESIGN = {
    MCTS_V0_DESIGN: _V0_TO_V2_LABELS[:len(V0_TABLE_SIZES)],
    MCTS_V1_DESIGN: _V0_TO_V2_LABELS[:len(V1_TABLE_SIZES)],
    MCTS_V2_DESIGN: _V0_TO_V2_LABELS[:len(V2_TABLE_SIZES)],
    MCTS_V3_DESIGN: _V3_TABLE_LABELS,
    MCTS_V4_DESIGN: (*_V3_TABLE_LABELS, "policy residual rows", "policy residual layer"),
    MCTS_V5_DESIGN: (*_V3_TABLE_LABELS, "policy residual rows", "policy residual layer",
                     "policy mix"),
}
V3_TABLE_NAMES = ("square_class", "own_gain", "opponent_gain", "policy_line", "line_emb",
                  "w1_line", "w1_board", "b1_ply", "w2", "b2", "w3", "b3", "margin_slope")
V4_TABLE_NAMES = (*V3_TABLE_NAMES, "policy_rows", "policy_layer")
_TABLE_NAMES_BY_DESIGN = {MCTS_V3_DESIGN: V3_TABLE_NAMES, MCTS_V4_DESIGN: V4_TABLE_NAMES,
                          MCTS_V5_DESIGN: (*V4_TABLE_NAMES, "policy_mix")}
_V3_NNUE_FIELDS = ("line_emb", "w1_line", "w1_board", "b1_ply", "w2", "b2", "w3", "b3",
                   "margin_slope")
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass(frozen=True)
class MctsNetParameters:
    """Integer parameters of one MCTS net. The design determines which tables are present."""

    square_class: tuple[int, ...]
    own_gain: tuple[int, ...]
    opponent_gain: tuple[int, ...]
    value_intercept: tuple[int, ...] = (0,) * CELL_COUNT
    value_slope: tuple[int, ...] = (0,) * CELL_COUNT
    line: tuple[int, ...] | None = None
    gain: tuple[int, ...] | None = None
    policy_line: tuple[int, ...] | None = None
    line_emb: tuple[int, ...] | None = None
    w1_line: tuple[int, ...] | None = None
    w1_board: tuple[int, ...] | None = None
    b1_ply: tuple[int, ...] | None = None
    w2: tuple[int, ...] | None = None
    b2: tuple[int, ...] | None = None
    w3: tuple[int, ...] | None = None
    b3: tuple[int, ...] | None = None
    margin_slope: tuple[int, ...] | None = None
    policy_rows: tuple[int, ...] | None = None
    policy_layer: tuple[int, ...] | None = None
    policy_mix: tuple[int, ...] | None = None

    @property
    def _has_any_v3(self) -> bool:
        return any(getattr(self, field) is not None for field in _V3_NNUE_FIELDS)

    @property
    def _has_any_v4(self) -> bool:
        return (self.policy_rows is not None or self.policy_layer is not None or
                self.policy_mix is not None)

    @property
    def design(self) -> str:
        if self.policy_mix is not None:
            return MCTS_V5_DESIGN
        if self._has_any_v4:
            return MCTS_V4_DESIGN
        if self._has_any_v3:
            return MCTS_V3_DESIGN
        if self.policy_line is not None:
            return MCTS_V2_DESIGN
        return MCTS_V0_DESIGN if self.line is None else MCTS_V1_DESIGN

    @property
    def parameter_count(self) -> int:
        return sum(TABLE_SIZES[self.design])

    def tables(self) -> tuple[tuple[int, ...], ...]:
        if self._has_any_v3 or self._has_any_v4:
            assert self.policy_line is not None
            return tuple(getattr(self, name) for name in _TABLE_NAMES_BY_DESIGN[self.design])
        tables = (self.square_class, self.own_gain, self.opponent_gain, self.value_intercept,
                  self.value_slope)
        if self.line is None or self.gain is None:
            return tables
        if self.policy_line is None:
            return (*tables, self.line, self.gain)
        return (*tables, self.line, self.gain, self.policy_line)


@dataclass(frozen=True)
class MctsNetFile:
    """One decoded MCTS net file and its identity."""

    design: str
    parameters: MctsNetParameters
    metadata: dict[str, str]
    sha256: str

    @property
    def name(self) -> str:
        return self.metadata["name"]

    @property
    def net_id(self) -> str:
        return self.sha256[:12]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NetFileError(message)


def symmetric_squares(square: int) -> tuple[int, ...]:
    """Return the square's images under the board's 8 turns and mirrors."""
    row, column = divmod(square, BOARD_SIZE)
    last = BOARD_SIZE - 1
    images = ((row, column), (column, last - row), (last - row, last - column),
              (last - column, row), (last - row, column), (row, last - column), (column, row),
              (last - column, last - row))
    return tuple(image_row * BOARD_SIZE + image_column for image_row, image_column in images)


@cache
def square_classes() -> tuple[int, ...]:
    """Return each square's class, numbered in the order classes first appear by square index."""
    numbers: dict[int, int] = {}
    classes = []
    for square in range(CELL_COUNT):
        orbit = min(symmetric_squares(square))
        classes.append(numbers.setdefault(orbit, len(numbers)))
    return tuple(classes)


def phase_of_ply(ply: int) -> int:
    return min(ply // PLIES_PER_PHASE, PHASE_COUNT - 1)


def policy_residual_parts(parameters: MctsNetParameters) -> dict[str, tuple[int, ...]]:
    """Return mcts-v4's residual layer table split into its parts (V4_LAYER_PARTS)."""
    assert parameters.policy_layer is not None
    parts = {}
    offset = 0
    for name, size in V4_LAYER_PARTS:
        parts[name] = parameters.policy_layer[offset:offset + size]
        offset += size
    return parts


def _validate_policy_residual(parameters: MctsNetParameters) -> None:
    assert parameters.policy_rows is not None
    _require(all(-V4_MAX_ROW <= value <= V4_MAX_ROW for value in parameters.policy_rows),
             "mcts-v4 policy rows must lie within +/-127")
    parts = policy_residual_parts(parameters)
    _require(all(-V4_MAX_BASE <= value <= V4_MAX_BASE for value in parts["base"]),
             "mcts-v4 policy base weights must lie within +/-4096")
    _require(all(-V4_MAX_GAIN_WEIGHT <= value <= V4_MAX_GAIN_WEIGHT
                 for value in parts["own_gain"] + parts["opponent_gain"]),
             "mcts-v4 policy gain weights must lie within +/-128")


def validate_parameters(parameters: MctsNetParameters) -> None:
    if parameters._has_any_v3 or parameters._has_any_v4:
        design = parameters.design
        if design in RESIDUAL_DESIGNS:
            _require(parameters.policy_rows is not None and parameters.policy_layer is not None,
                     f"an {design} net needs the policy residual's rows and layer")
            _require(parameters._has_any_v3, f"an {design} net needs mcts-v3's NNUE value weights")
        _require(all(getattr(parameters, field) is not None for field in _V3_NNUE_FIELDS),
                 "an mcts-v3 net needs all nine NNUE value tables")
        _require(parameters.line is None and parameters.gain is None,
                 "an mcts-v3 net cannot also carry mcts-v1's line and gain weights")
        _require(parameters.policy_line is not None,
                 "an mcts-v3 net needs mcts-v2's policy line weights")
        _require(parameters.value_intercept == (0,) * CELL_COUNT and
                 parameters.value_slope == (0,) * CELL_COUNT,
                 "an mcts-v3 net must leave value_intercept and value_slope at zero")
        tables = parameters.tables()
        codes = _TABLE_CODES_BY_DESIGN[design]
        labels = _TABLE_LABELS_BY_DESIGN[design]
        for values, size, label, code in zip(tables, TABLE_SIZES[design], labels, codes,
                                             strict=True):
            _require(len(values) == size, f"net {label} must contain {size} values")
            _require(all(isinstance(value, int) and not isinstance(value, bool) for value in values),
                     f"net {label} must be integers")
            if code == "h":
                _require(all(-(1 << 15) <= value < (1 << 15) for value in values),
                         "net weights must fit int16")
            if code == "b":
                _require(all(-(1 << 7) <= value < (1 << 7) for value in values),
                         "net weights must fit int8")
        assert parameters.line_emb is not None and parameters.w1_line is not None
        assert parameters.b1_ply is not None and parameters.b2 is not None
        assert parameters.b3 is not None and parameters.margin_slope is not None
        _require(all(-V3_MAX_LINE_EMBEDDING <= v <= V3_MAX_LINE_EMBEDDING
                     for v in parameters.line_emb),
                 "mcts-v3 line embeddings must lie within +/-900")
        _require(all(-V3_MAX_W1_LINE <= v <= V3_MAX_W1_LINE for v in parameters.w1_line),
                 "mcts-v3 w1_line weights must lie within +/-4096")
        _require(all(-MAXIMUM_VALUE_INTERCEPT <= v <= MAXIMUM_VALUE_INTERCEPT
                     for v in parameters.b1_ply),
                 "mcts-v3 b1_ply biases must lie within +/-2^24")
        _require(all(-V3_MAX_HIDDEN_BIAS <= v <= V3_MAX_HIDDEN_BIAS for v in parameters.b2) and
                 -V3_MAX_HIDDEN_BIAS <= parameters.b3[0] <= V3_MAX_HIDDEN_BIAS,
                 "mcts-v3 hidden biases must lie within +/-2^26")
        _require(parameters.margin_slope[0] >= 0, "mcts-v3 margin_slope must be non-negative")
        if design in RESIDUAL_DESIGNS:
            _validate_policy_residual(parameters)
        if parameters.policy_mix is not None:
            _require(all(-128 <= v <= 127 for v in parameters.policy_mix[:V5_MATRIX_SIZE]),
                     "mcts-v5 policy mix matrix must fit int8")
        return

    _require((parameters.line is None) == (parameters.gain is None),
             "an mcts-v1 net has both line and gain weights")
    _require(parameters.policy_line is None or parameters.line is not None,
             "an mcts-v2 net has mcts-v1's line and gain weights")
    design = parameters.design
    tables = parameters.tables()
    for values, size, label in zip(tables, TABLE_SIZES[design], _TABLE_LABELS_BY_DESIGN[design],
                                   strict=True):
        _require(len(values) == size, f"net {label} must contain {size} values")
        _require(all(isinstance(value, int) and not isinstance(value, bool) for value in values),
                 f"net {label} must be integers")
    _require(all(-(1 << 15) <= value < (1 << 15) for index, table in enumerate(tables)
                 if index != 3 for value in table), "net weights must fit int16")
    _require(all(-MAXIMUM_VALUE_INTERCEPT <= value <= MAXIMUM_VALUE_INTERCEPT
                 for value in parameters.value_intercept),
             "net value intercepts must lie within +/-2^24")


def encode_mcts_net(parameters: MctsNetParameters, metadata: Mapping[str, str]) -> bytes:
    """Return the canonical bytes of an MCTS net file of the parameters' design."""
    validate_parameters(parameters)
    design_name = parameters.design
    sizes = TABLE_SIZES[design_name]
    codes = _TABLE_CODES_BY_DESIGN[design_name]
    metadata_bytes = encode_metadata(metadata)
    design = design_name.encode()
    header = (MAGIC + struct.pack("<II", CONTAINER_VERSION,
                                  FIXED_HEADER_BYTES + 4 * len(sizes) + 4) +
              design + bytes(DESIGN_BYTES - len(design)) +
              struct.pack("<II", FRACTIONAL_BITS, len(sizes)) +
              struct.pack(f"<{len(sizes)}I", *sizes) +
              struct.pack("<I", len(metadata_bytes)))
    tables = b"".join(struct.pack(f"<{len(table)}{code}", *table)
                      for table, code in zip(parameters.tables(), codes, strict=True))
    body = header + tables + metadata_bytes
    return body + hashlib.sha256(body).digest()


def decode_mcts_net(data: bytes) -> MctsNetFile:
    """Decode and validate one MCTS net file, as the engine does."""
    _require(data[:len(MAGIC)] == MAGIC, "not a PoE2 net file")
    _require(len(data) >= FIXED_HEADER_BYTES + TRAILER_BYTES, "net file is truncated")
    version, header_bytes = struct.unpack_from("<II", data, 8)
    _require(version == CONTAINER_VERSION,
             f"net file uses container format {version}; this reader reads format "
             f"{CONTAINER_VERSION}")
    _require(len(data) >= header_bytes + TRAILER_BYTES, "net file is truncated")
    body = data[:-TRAILER_BYTES]
    _require(hashlib.sha256(body).digest() == data[-TRAILER_BYTES:],
             "net file is damaged: its integrity check does not match its contents")
    design = data[16:16 + DESIGN_BYTES].rstrip(b"\0").decode("ascii", errors="replace")
    _require(design in MCTS_DESIGNS,
             f"net design {design!r} is not an MCTS design (supported: {', '.join(MCTS_DESIGNS)})")
    fractional_bits, table_count = struct.unpack_from("<II", data, 48)
    _require(header_bytes == FIXED_HEADER_BYTES + 4 * table_count + 4,
             "net file header is malformed")
    sizes = struct.unpack_from(f"<{table_count}I", data, 56)
    (metadata_size,) = struct.unpack_from("<I", data, 56 + 4 * table_count)
    _require(fractional_bits == FRACTIONAL_BITS,
             f"net design {design} requires {FRACTIONAL_BITS} fractional bits")
    _require(tuple(sizes) == TABLE_SIZES[design], f"net table sizes do not match design {design}")
    offset = header_bytes
    tables = []
    for size, code in zip(sizes, _TABLE_CODES_BY_DESIGN[design], strict=True):
        width = struct.calcsize(code)
        _require(offset + size * width <= len(body), "net file is truncated")
        tables.append(tuple(struct.unpack_from(f"<{size}{code}", body, offset)))
        offset += size * width
    _require(offset + metadata_size == len(body), "net file size does not match its header")
    if design in _TABLE_NAMES_BY_DESIGN:
        parameters = MctsNetParameters(**dict(zip(_TABLE_NAMES_BY_DESIGN[design], tables,
                                                  strict=True)))
    else:
        parameters = MctsNetParameters(*tables)
    validate_parameters(parameters)
    return MctsNetFile(design=design, parameters=parameters,
                       metadata=decode_metadata(body[offset:]),
                       sha256=hashlib.sha256(data).hexdigest())


def read_mcts_net(path: Path) -> MctsNetFile:
    """Read and validate one MCTS net file."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise NetFileError(f"could not read net file {path}: {error}") from error
    try:
        return decode_mcts_net(data)
    except NetFileError as error:
        raise NetFileError(f"net file {path}: {error}") from error
    except struct.error as error:
        raise NetFileError(f"net file {path} is truncated") from error


def is_mcts_net(path: Path) -> bool:
    """Return whether a readable file names an MCTS design in its header."""
    try:
        with path.open("rb") as source:
            header = source.read(16 + DESIGN_BYTES)
    except OSError:
        return False
    return (header[:len(MAGIC)] == MAGIC and
            header[16:].rstrip(b"\0").decode("ascii", errors="replace") in MCTS_DESIGNS)


def _cells(bits: int) -> set[tuple[int, int]]:
    return {divmod(square, BOARD_SIZE) for square in range(CELL_COUNT) if bits >> square & 1}


def score(cells: set[tuple[int, int]]) -> int:
    """Return a player's points (docs/rules.md): 2^(length - 1) for each maximal line of two or
    more stones in each direction, and 1 for each stone in no such line."""
    total = 0
    in_line: set[tuple[int, int]] = set()
    for row_step, column_step in _DIRECTIONS:
        for row, column in cells:
            if (row - row_step, column - column_step) in cells:
                continue
            run = []
            next_row, next_column = row, column
            while (next_row, next_column) in cells:
                run.append((next_row, next_column))
                next_row += row_step
                next_column += column_step
            if len(run) >= 2:
                total += 2 ** (len(run) - 1)
                in_line.update(run)
    return total + sum(1 for cell in cells if cell not in in_line)


@dataclass(frozen=True)
class PositionInputs:
    """What an MCTS net reads from a position, from the side to move's point of view."""

    ply: int
    own_gains: tuple[int | None, ...]
    opponent_gains: tuple[int | None, ...]
    margin: int
    own_stones: int
    opponent_stones: int


def position_inputs(player_one: int, player_two: int,
                    handicap_half_points: int = PLAYER_TWO_HANDICAP_HALF_POINTS) -> PositionInputs:
    """Return a position's gains and margin after the handicap from the rules alone; None marks an
    occupied square."""
    one, two = _cells(player_one), _cells(player_two)
    ply = len(one) + len(two)
    first = ply % 2 == 0
    one_score, two_score = score(one), score(two)
    player_one_margin = 2 * (one_score - two_score) - handicap_half_points
    own: list[int | None] = []
    opponent: list[int | None] = []
    for square in range(CELL_COUNT):
        cell = divmod(square, BOARD_SIZE)
        if cell in one or cell in two:
            own.append(None)
            opponent.append(None)
            continue
        one_gain = score(one | {cell}) - one_score
        two_gain = score(two | {cell}) - two_score
        own.append(one_gain if first else two_gain)
        opponent.append(two_gain if first else one_gain)
    return PositionInputs(ply=ply, own_gains=tuple(own), opponent_gains=tuple(opponent),
                          margin=player_one_margin if first else -player_one_margin,
                          own_stones=player_one if first else player_two,
                          opponent_stones=player_two if first else player_one)


@cache
def scoring_lines() -> tuple[tuple[int, ...], ...]:
    """Return the squares of every line of two or more squares in the four directions."""
    lines = []
    for row_step, column_step in _DIRECTIONS:
        for row in range(BOARD_SIZE):
            for column in range(BOARD_SIZE):
                previous = (row - row_step, column - column_step)
                if 0 <= previous[0] < BOARD_SIZE and 0 <= previous[1] < BOARD_SIZE:
                    continue
                line = []
                next_row, next_column = row, column
                while 0 <= next_row < BOARD_SIZE and 0 <= next_column < BOARD_SIZE:
                    line.append(next_row * BOARD_SIZE + next_column)
                    next_row += row_step
                    next_column += column_step
                if len(line) >= 2:
                    lines.append(tuple(line))
    return tuple(lines)


def line_orbits(own_stones: int, opponent_stones: int) -> tuple[int, ...]:
    """Return each scoring line's pattern orbit: a base-3 digit per square along the line, 1 for
    the side to move's stone and 2 for the opponent's, after the patterns of shorter lines."""
    orbits = []
    for line in scoring_lines():
        code = 0
        for place, square in enumerate(line):
            digit = 1 if own_stones >> square & 1 else 2 if opponent_stones >> square & 1 else 0
            code += digit * 3 ** place
        offset = REVERSAL_ORBITS.pattern_offsets[len(line) - 2]
        orbits.append(int(REVERSAL_ORBITS.raw_to_orbit[offset + code]))
    return tuple(orbits)


def input_gain_summaries(inputs: PositionInputs) -> tuple[int, ...]:
    """Return the 19 gain summaries mcts-v1..v3 read, as integers."""
    def row(gains: tuple[int | None, ...]) -> np.ndarray:
        return np.array([[OCCUPIED_GAIN if gain is None else gain for gain in gains]],
                        dtype=np.int16)

    summaries = gain_summaries(row(inputs.own_gains), row(inputs.opponent_gains))[0]
    return tuple(int(value) for value in summaries)


def input_ranking_features(inputs: PositionInputs) -> tuple[int, ...]:
    """Return the 12 ranking features mcts-v3 reads, as integers."""
    def row(gains: tuple[int | None, ...]) -> np.ndarray:
        return np.array([[OCCUPIED_GAIN if gain is None else gain for gain in gains]],
                        dtype=np.int16)

    ranks = ranking_features(row(inputs.own_gains), row(inputs.opponent_gains))[0]
    return tuple(int(value) for value in ranks)


def v3_value_logit(parameters: MctsNetParameters, inputs: PositionInputs) -> int:
    """Return mcts-v3's exact integer value logit (units of 2^-10), matching the engine."""
    return v3_value_and_first_layer(parameters, inputs)[0]


def v3_value_and_first_layer(parameters: MctsNetParameters,
                             inputs: PositionInputs) -> tuple[int, list[int]]:
    """Return mcts-v3's exact integer value logit and its first hidden layer (0 to 256)."""
    assert parameters.line_emb is not None and parameters.w1_line is not None
    assert parameters.w1_board is not None and parameters.b1_ply is not None
    assert parameters.w2 is not None and parameters.b2 is not None
    assert parameters.w3 is not None and parameters.b3 is not None
    assert parameters.margin_slope is not None
    acc = [0] * V3_EMBEDDING_DIM
    for orbit in line_orbits(inputs.own_stones, inputs.opponent_stones):
        base = orbit * V3_EMBEDDING_DIM
        for d in range(V3_EMBEDDING_DIM):
            acc[d] += parameters.line_emb[base + d]
    m = inputs.margin
    board = (
        *input_gain_summaries(inputs),
        *input_ranking_features(inputs),
        max(-16, min(16, m)),
        max(-48, min(48, m)),
        max(-128, min(128, m)),
    )
    b1_base = inputs.ply * V3_HIDDEN1
    a1 = [0] * V3_HIDDEN1
    for u in range(V3_HIDDEN1):
        wl_base = u * V3_EMBEDDING_DIM
        hl = sum(acc[d] * parameters.w1_line[wl_base + d] for d in range(V3_EMBEDDING_DIM))
        wb_base = u * V3_BOARD_FEATURE_COUNT
        hb = sum(board[f] * parameters.w1_board[wb_base + f] for f in range(V3_BOARD_FEATURE_COUNT))
        pre = ((hl + 64) >> 7) + hb + parameters.b1_ply[b1_base + u]
        c = max(0, min(256, (pre + 8) >> 4))
        a1[u] = (c * c + 128) >> 8
    a2 = [0] * V3_HIDDEN2
    for u in range(V3_HIDDEN2):
        w2_base = u * V3_HIDDEN1
        pre = parameters.b2[u] + sum(a1[k] * parameters.w2[w2_base + k] for k in range(V3_HIDDEN1))
        c = max(0, min(256, (pre + 512) >> 10))
        a2[u] = (c * c + 128) >> 8
    out = parameters.b3[0] + sum(a2[k] * parameters.w3[k] for k in range(V3_HIDDEN2))
    logit_mlp = (out + 128) >> 8
    skip = (m * parameters.margin_slope[0] + 16) >> 5
    return logit_mlp + skip, a1


@cache
def policy_neighbors() -> tuple[tuple[int, ...], ...]:
    """Return every other square on a scoring line with each square, once each."""
    return tuple(tuple(t for line in scoring_lines() if s in line for t in line if s != t)
                 for s in range(CELL_COUNT))


def _mix_policy(mix: tuple[int, ...], hidden: dict[int, list[int]]) -> dict[int, int]:
    """Compute mcts-v5's correction directly from the neighboring legal squares."""
    bias = mix[V5_MATRIX_SIZE:V5_MATRIX_SIZE + V5_HIDDEN]
    out = mix[-V5_HIDDEN:]
    result = {}
    scale = V5_MIX_SCALE * V5_POOL_SCALE
    for s, local in hidden.items():
        neighbors = [hidden[t] for t in policy_neighbors()[s] if t in hidden]
        inputs = [x * V5_POOL_SCALE for x in local]
        inputs.extend(sum(row[k] for row in neighbors) for k in range(V4_POLICY_HIDDEN))
        total = 0
        for u in range(V5_HIDDEN):
            dot = sum(x * mix[u * V5_INPUTS + k] for k, x in enumerate(inputs))
            c = max(0, min(255, bias[u] + (dot + scale // 2) // scale))
            total += ((c * c) >> 8) * out[u]
        result[s] = (total + 128) >> 8
    return result


def v4_policy_residual(parameters: MctsNetParameters, inputs: PositionInputs,
                       a1: list[int]) -> dict[int, int]:
    """Return the residual and any line correction in integer logit units."""
    assert parameters.policy_rows is not None
    parts = policy_residual_parts(parameters)
    base, context_weights, out = parts["base"], parts["context"], parts["out"]
    context = []
    for u in range(V4_POLICY_HIDDEN):
        dot = sum(a1[k] * context_weights[u * V3_HIDDEN1 + k] for k in range(V3_HIDDEN1))
        context.append(max(-V4_CONTEXT_LIMIT, min(V4_CONTEXT_LIMIT, (dot + 128) >> 8)))
    phase = phase_of_ply(inputs.ply)
    classes = square_classes()
    line_classes = square_policy_line_classes(inputs.own_stones, inputs.opponent_stones)
    residual = {}
    hidden: dict[int, list[int]] = {}
    for square, (own, opponent) in enumerate(zip(inputs.own_gains, inputs.opponent_gains,
                                                 strict=True)):
        if own is None or opponent is None:
            continue
        base_offset = (phase * SQUARE_CLASS_COUNT + classes[square]) * V4_POLICY_HIDDEN
        units = []
        for u in range(V4_POLICY_HIDDEN):
            rows = sum(parameters.policy_rows[item * V4_POLICY_HIDDEN + u]
                       for item in line_classes[square])
            pre = (base[base_offset + u] + context[u] + (rows << V4_ROW_SHIFT) +
                   parts["own_gain"][u] * min(own, V4_GAIN_CAP) +
                   parts["opponent_gain"][u] * min(opponent, V4_GAIN_CAP))
            c = max(0, min(255, pre))
            units.append((c * c) >> 8)
        hidden[square] = units
        total = sum(x * w for x, w in zip(units, out, strict=True))
        residual[square] = (total + 128) >> 8
    if parameters.policy_mix is not None:
        for square, delta in _mix_policy(parameters.policy_mix, hidden).items():
            residual[square] += delta
    return residual


def knot_bracket(knots: tuple[int, ...], ply: int) -> tuple[int, int, int, int]:
    """Return the lower knot's index, the ply's distances to the upper and from the lower knot,
    and the knots' distance."""
    upper = 1
    while ply > knots[upper]:
        upper += 1
    return upper - 1, knots[upper] - ply, ply - knots[upper - 1], knots[upper] - knots[upper - 1]


def rounded_divide(numerator: int, denominator: int) -> int:
    """Divide and round to the nearest integer, ties away from zero."""
    magnitude = (abs(numerator) + denominator // 2) // denominator
    return -magnitude if numerator < 0 else magnitude


def pattern_value(parameters: MctsNetParameters, inputs: PositionInputs) -> int:
    """Return what mcts-v1's line and gain weights add to the value logit."""
    if parameters.line is None or parameters.gain is None:
        return 0
    lower, to_upper, from_lower, span = knot_bracket(LINE_KNOTS, inputs.ply)
    line_sum = sum(to_upper * parameters.line[lower * LINE_ORBIT_COUNT + orbit] +
                   from_lower * parameters.line[(lower + 1) * LINE_ORBIT_COUNT + orbit]
                   for orbit in line_orbits(inputs.own_stones, inputs.opponent_stones))
    value = rounded_divide(line_sum, span)
    lower, to_upper, from_lower, span = knot_bracket(GAIN_KNOTS, inputs.ply)
    gain_sum = sum(summary * (to_upper * parameters.gain[lower * GAIN_SUMMARY_COUNT + index] +
                              from_lower * parameters.gain[(lower + 1) * GAIN_SUMMARY_COUNT + index])
                   for index, summary in enumerate(input_gain_summaries(inputs)))
    return value + rounded_divide(gain_sum, span)


@cache
def policy_line_classes() -> dict[int, np.ndarray]:
    """Return, for each line length, the class of each pattern with one empty place marked, at
    [pattern, place], and -1 where the place is occupied. A pattern counts the side to move's stones
    as 1 and the opponent's as 2, a base-3 digit per place along the line. Classes are numbered by
    line length, then pattern, then place, a marked pattern and its reverse sharing the number the
    first of them gets."""
    tables = {}
    next_class = 0
    for length in range(2, BOARD_SIZE + 1):
        count = 3 ** length
        powers = 3 ** np.arange(length)
        digits = (np.arange(count)[:, None] // powers) % 3
        reversed_patterns = (digits[:, ::-1] * powers).sum(axis=1)
        table = np.full((count, length), -1, dtype=np.int64)
        for pattern in range(count):
            for place in range(length):
                if digits[pattern, place] != 0 or table[pattern, place] >= 0:
                    continue
                table[pattern, place] = next_class
                table[reversed_patterns[pattern], length - 1 - place] = next_class
                next_class += 1
        table.setflags(write=False)
        tables[length] = table
    assert next_class == POLICY_LINE_CLASS_COUNT
    return tables


def square_policy_line_classes(own_stones: int, opponent_stones: int) -> dict[int, list[int]]:
    """Return the policy line classes of each empty square: one for each scoring line through it."""
    classes: dict[int, list[int]] = {}
    for line in scoring_lines():
        pattern = 0
        for place, square in enumerate(line):
            digit = 1 if own_stones >> square & 1 else 2 if opponent_stones >> square & 1 else 0
            pattern += digit * 3 ** place
        table = policy_line_classes()[len(line)]
        for place, square in enumerate(line):
            if table[pattern, place] >= 0:
                classes.setdefault(square, []).append(int(table[pattern, place]))
    return classes


def integer_outputs(parameters: MctsNetParameters,
                    inputs: PositionInputs) -> tuple[int, dict[int, int]]:
    """Return the value logit and each legal square's policy logit, as the engine computes them."""
    phase = phase_of_ply(inputs.ply)
    classes = square_classes()
    line_classes = ({} if parameters.policy_line is None else
                    square_policy_line_classes(inputs.own_stones, inputs.opponent_stones))
    policy = {}
    for square, (own, opponent) in enumerate(zip(inputs.own_gains, inputs.opponent_gains,
                                                 strict=True)):
        if own is None or opponent is None:
            continue
        policy[square] = (parameters.square_class[phase * SQUARE_CLASS_COUNT + classes[square]] +
                          parameters.own_gain[phase] * own +
                          parameters.opponent_gain[phase] * opponent)
        if parameters.policy_line is not None:
            policy[square] += sum(parameters.policy_line[phase * POLICY_LINE_CLASS_COUNT + item]
                                  for item in line_classes[square])
    if parameters.design in RESIDUAL_DESIGNS:
        value, a1 = v3_value_and_first_layer(parameters, inputs)
        for square, residual in v4_policy_residual(parameters, inputs, a1).items():
            policy[square] += residual
    elif parameters.design == MCTS_V3_DESIGN:
        value = v3_value_logit(parameters, inputs)
    else:
        value = (parameters.value_intercept[inputs.ply] +
                 parameters.value_slope[inputs.ply] * inputs.margin +
                 pattern_value(parameters, inputs))
    return value, policy
