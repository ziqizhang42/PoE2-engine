"""Read and write MCTS nets of design mcts-v0, and compute their outputs from the rules."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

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

MCTS_V0_DESIGN = "mcts-v0"
MCTS_DESIGNS = (MCTS_V0_DESIGN,)
# Logits count 2^-10.
FRACTIONAL_BITS = 10
LOGIT_SCALE = 1 << FRACTIONAL_BITS
BOARD_SIZE = 7
CELL_COUNT = BOARD_SIZE * BOARD_SIZE
PHASE_COUNT = 7
PLIES_PER_PHASE = 7
SQUARE_CLASS_COUNT = 10
PLAYER_TWO_HANDICAP_HALF_POINTS = 11
MAXIMUM_VALUE_INTERCEPT = 1 << 24
# Square-class weights (i16, phase-major), own-gain and opponent-gain weights (i16, by phase),
# value intercepts (i32, by ply), and value slopes (i16, by ply).
TABLE_SIZES = (PHASE_COUNT * SQUARE_CLASS_COUNT, PHASE_COUNT, PHASE_COUNT, CELL_COUNT, CELL_COUNT)
_TABLE_CODES = "hhhih"
PARAMETER_COUNT = sum(TABLE_SIZES)
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass(frozen=True)
class MctsV0Parameters:
    """Integer parameters of one mcts-v0 net, in file order."""

    square_class: tuple[int, ...]
    own_gain: tuple[int, ...]
    opponent_gain: tuple[int, ...]
    value_intercept: tuple[int, ...]
    value_slope: tuple[int, ...]

    def tables(self) -> tuple[tuple[int, ...], ...]:
        return (self.square_class, self.own_gain, self.opponent_gain, self.value_intercept,
                self.value_slope)


@dataclass(frozen=True)
class MctsNetFile:
    """One decoded MCTS net file and its identity."""

    design: str
    parameters: MctsV0Parameters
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


def validate_parameters(parameters: MctsV0Parameters) -> None:
    labels = ("square-class weights", "own-gain weights", "opponent-gain weights",
              "value intercepts", "value slopes")
    for values, size, label in zip(parameters.tables(), TABLE_SIZES, labels, strict=True):
        _require(len(values) == size, f"net {label} must contain {size} values")
        _require(all(isinstance(value, int) and not isinstance(value, bool) for value in values),
                 f"net {label} must be integers")
    _require(all(-(1 << 15) <= value < (1 << 15) for table in (
        parameters.square_class, parameters.own_gain, parameters.opponent_gain,
        parameters.value_slope) for value in table), "net weights must fit int16")
    _require(all(-MAXIMUM_VALUE_INTERCEPT <= value <= MAXIMUM_VALUE_INTERCEPT
                 for value in parameters.value_intercept),
             "net value intercepts must lie within +/-2^24")


def encode_mcts_net(parameters: MctsV0Parameters, metadata: Mapping[str, str]) -> bytes:
    """Return the canonical bytes of an mcts-v0 net file."""
    validate_parameters(parameters)
    metadata_bytes = encode_metadata(metadata)
    design = MCTS_V0_DESIGN.encode()
    header = (MAGIC + struct.pack("<II", CONTAINER_VERSION,
                                  FIXED_HEADER_BYTES + 4 * len(TABLE_SIZES) + 4) +
              design + bytes(DESIGN_BYTES - len(design)) +
              struct.pack("<II", FRACTIONAL_BITS, len(TABLE_SIZES)) +
              struct.pack(f"<{len(TABLE_SIZES)}I", *TABLE_SIZES) +
              struct.pack("<I", len(metadata_bytes)))
    tables = b"".join(struct.pack(f"<{len(table)}{code}", *table)
                      for table, code in zip(parameters.tables(), _TABLE_CODES, strict=True))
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
    _require(tuple(sizes) == TABLE_SIZES, f"net table sizes do not match design {design}")
    offset = header_bytes
    tables = []
    for size, code in zip(sizes, _TABLE_CODES, strict=True):
        width = struct.calcsize(code)
        _require(offset + size * width <= len(body), "net file is truncated")
        tables.append(tuple(struct.unpack_from(f"<{size}{code}", body, offset)))
        offset += size * width
    _require(offset + metadata_size == len(body), "net file size does not match its header")
    parameters = MctsV0Parameters(*tables)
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
    """What mcts-v0 reads from a position, from the side to move's point of view."""

    ply: int
    own_gains: tuple[int | None, ...]
    opponent_gains: tuple[int | None, ...]
    margin: int


def position_inputs(player_one: int, player_two: int) -> PositionInputs:
    """Return a position's gains and margin from the rules alone; None marks an occupied square."""
    one, two = _cells(player_one), _cells(player_two)
    ply = len(one) + len(two)
    first = ply % 2 == 0
    one_score, two_score = score(one), score(two)
    player_one_margin = 2 * (one_score - two_score) - PLAYER_TWO_HANDICAP_HALF_POINTS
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
                          margin=player_one_margin if first else -player_one_margin)


def integer_outputs(parameters: MctsV0Parameters,
                    inputs: PositionInputs) -> tuple[int, dict[int, int]]:
    """Return the value logit and each legal square's policy logit, as the engine computes them."""
    phase = phase_of_ply(inputs.ply)
    classes = square_classes()
    policy = {}
    for square, (own, opponent) in enumerate(zip(inputs.own_gains, inputs.opponent_gains,
                                                 strict=True)):
        if own is None or opponent is None:
            continue
        policy[square] = (parameters.square_class[phase * SQUARE_CLASS_COUNT + classes[square]] +
                          parameters.own_gain[phase] * own +
                          parameters.opponent_gain[phase] * opponent)
    value = (parameters.value_intercept[inputs.ply] +
             parameters.value_slope[inputs.ply] * inputs.margin)
    return value, policy
