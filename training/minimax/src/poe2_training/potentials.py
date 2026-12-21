"""Rank empty squares using the same open windows as minimax move ordering."""

from functools import cache

import numpy as np

from .dataset import NumpyFeatureBatch
from .net_file import POTENTIAL_FEATURE_COUNT
from .patterns import BOARD_SIZE, LINE_LENGTHS, RAW_PATTERN_COUNT, scoring_lines
from .summaries import CELL_COUNT, OCCUPIED_GAIN, RANKING_FEATURE_NAMES, rank_squares

POTENTIAL_NAMES = [*(f"potential_{name}" for name in RANKING_FEATURE_NAMES),
                   *(f"potential_{side}_gain_rank_{rank}"
                     for side in ("own", "opponent") for rank in (1, 2))]


@cache
def _potential_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map square and direction to line and offset, and line pattern to both players' bonuses."""
    squares: list[list[tuple[int, int]]] = [[] for _ in range(CELL_COUNT)]
    for line, cells in enumerate(scoring_lines()):
        for offset, square in enumerate(cells):
            squares[square].append((line, offset))
    # A missing diagonal reads a zero pair at offset seven of any pattern.
    indices = np.array([row + [(0, BOARD_SIZE)] * (4 - len(row)) for row in squares])
    lookup = np.zeros((RAW_PATTERN_COUNT, BOARD_SIZE + 1, 2), dtype=np.int16)
    base = 0
    for length in LINE_LENGTHS:
        words = (np.arange(3**length)[:, None] // 3**np.arange(length)) % 3
        for size in (2, 4, 5, 6):
            for start in range(length + 1 - size):
                window = words[:, start:start + size]
                for side in (1, 2):
                    unblocked = ~(window == 3 - side).any(axis=1)
                    stones = (window == side).sum(axis=1)
                    # Quarter points, discounting each other empty cell by half.
                    value = (4 if size == 2 else 1) << stones
                    rows = lookup[base:base + len(words), start:start + size, side - 1]
                    rows += (window == 0) * (unblocked * value)[:, None]
        base += len(words)
    assert lookup.sum(axis=2).max() <= 160
    lookup.flags.writeable = indices.flags.writeable = False
    return indices[:, :, 0], indices[:, :, 1], lookup


def potential_features(batch: NumpyFeatureBatch) -> np.ndarray:
    """Return the blended ranking followed by the two largest gains for each side."""
    lines, offsets, lookup = _potential_table()
    result = np.empty((len(batch.line_patterns), POTENTIAL_FEATURE_COUNT), dtype=np.float64)
    # Bound temporaries when replay spans many generations.
    for start in range(0, len(result), 4096):
        part = slice(start, start + 4096)
        patterns = batch.line_patterns[part]
        potential = np.zeros((len(patterns), CELL_COUNT, 2), dtype=np.int16)
        for direction in range(4):
            potential += lookup[patterns[:, lines[:, direction]], offsets[:, direction]]
        gains = np.stack((batch.own_gains[part], batch.opponent_gains[part]), axis=2)
        blended = np.where(gains == OCCUPIED_GAIN, 0, gains + (3 * potential + 2) // 4)
        own, opponent = blended.astype(np.int32).transpose(2, 0, 1)
        result[part] = np.column_stack((rank_squares(own, opponent, gain_bits=10),
                                       np.sort(own, axis=1)[:, :-3:-1],
                                       np.sort(opponent, axis=1)[:, :-3:-1]))
    return result
