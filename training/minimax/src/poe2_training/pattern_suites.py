"""Central registry of supported pattern-experiment model suites."""

from __future__ import annotations

from collections.abc import Callable


SUITE_NAMES = ("default", "frozen-pattern-gain", "line-pattern-audit", "pattern-gain-v2", "pattern-gain-v3", "pattern-gain-v4")
# Suites whose one model the engine has a design for, so a net can be exported and gated.
ENGINE_SUITE_NAMES = ("frozen-pattern-gain", "pattern-gain-v2", "pattern-gain-v3", "pattern-gain-v4")


def pattern_suite(name: str):
    """Resolve a suite lazily to avoid a module import cycle."""
    from .pattern_experiment import (
        default_suite,
        frozen_pattern_gain_suite,
        line_pattern_audit_suite,
        pattern_gain_layer_suite,
        pattern_gain_segment_suite,
        pattern_gain_potential_suite,
    )
    registry: dict[str, Callable] = {
        "default": default_suite,
        "frozen-pattern-gain": frozen_pattern_gain_suite,
        "line-pattern-audit": line_pattern_audit_suite,
        "pattern-gain-v2": pattern_gain_layer_suite,
        "pattern-gain-v3": pattern_gain_segment_suite,
        "pattern-gain-v4": pattern_gain_potential_suite,
    }
    try:
        return registry[name]()
    except KeyError as error:
        raise ValueError(f"unknown pattern suite: {name}") from error

