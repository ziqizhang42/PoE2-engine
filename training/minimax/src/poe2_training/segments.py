"""Features for the pattern-gain-v3 layer. Rows are in side-to-move order."""

from functools import cache

import numpy as np

from .dataset import NumpyFeatureBatch
from .net_file import SEGMENT_FEATURE_COUNT

BUCKETS = [(length, stones) for length in range(2, 8) for stones in range(1, length + 1)]
SEGMENT_NAMES = [f"{side}_span_{length}_stones_{stones}"
                 for side in ("own", "opponent") for length, stones in BUCKETS]


@cache
def _segment_table() -> np.ndarray:
    """Count maximal segments delimited by the opponent or the ends of a scoring line."""
    assert len(SEGMENT_NAMES) == SEGMENT_FEATURE_COUNT
    counts = np.zeros((sum(3**n for n in range(2, 8)), SEGMENT_FEATURE_COUNT), dtype=np.uint8)
    base = 0
    for length in range(2, 8):
        for code in range(3**length):
            word = "".join(str(code // 3**j % 3) for j in range(length))
            for offset, own, block in ((0, "1", "2"), (len(BUCKETS), "2", "1")):
                for part in word.split(block):
                    if len(part) >= 2 and own in part:
                        bucket = BUCKETS.index((len(part), part.count(own)))
                        counts[base + code, offset + bucket] += 1
        base += 3**length
    assert base == len(counts)
    assert counts.max() <= 2
    counts.flags.writeable = False
    return counts


def segment_counts(batch: NumpyFeatureBatch) -> np.ndarray:
    """Sum per-line histograms over a batch of boards."""
    patterns = batch.line_patterns
    result = np.empty((len(patterns), len(SEGMENT_NAMES)), dtype=np.float64)
    lookup = _segment_table()
    # Bound the temporary per-line counts to 31 MiB even for large replay windows.
    for start in range(0, len(patterns), 16384):
        part = slice(start, start + 16384)
        result[part] = lookup[patterns[part]].sum(1, dtype=np.uint16)
    return result
