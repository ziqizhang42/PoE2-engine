#!/usr/bin/env python3
"""Tests for how a label corpus treats repeated positions whose labels differ."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace


def label(value: int, completed_depth: int, terminal_depth: int = 30) -> SimpleNamespace:
    return SimpleNamespace(value=value, completed_depth=completed_depth,
                           terminal_depth=terminal_depth)


def main() -> int:
    source_root = Path(sys.argv[1])
    sys.path.insert(0, str(source_root / "tools"))
    import minimax_corpus

    unfinished = [label(7, 13), label(6, 13), label(6, 13)]
    assert minimax_corpus.same_depth_values_differ(unfinished)
    assert not minimax_corpus.exact_values_differ(unfinished)

    deeper = [label(7, 13), label(6, 14)]
    assert not minimax_corpus.same_depth_values_differ(deeper)
    assert not minimax_corpus.exact_values_differ(deeper)

    exact_and_unfinished = [label(4, 30), label(4, 30), label(9, 12)]
    assert not minimax_corpus.same_depth_values_differ(exact_and_unfinished)
    assert not minimax_corpus.exact_values_differ(exact_and_unfinished)

    contradiction = [label(4, 30), label(5, 30), label(4, 12)]
    assert minimax_corpus.same_depth_values_differ(contradiction)
    assert minimax_corpus.exact_values_differ(contradiction)

    print("minimax_corpus_duplicates_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
