from __future__ import annotations

import io
import unittest
from unittest import mock

from fixture import REPOSITORY
from test_workflow_comparisons import COMPARISONS
from test_workflow_generations import CHAIN, DEFAULTS, ChainFixture
from poe2_training.workflow import print_plan
from poe2_training.workflow_adapters import match_command
from poe2_training.workflow_config import (
    WorkflowConfigError,
    balanced_book_handicap,
    book_handicap_mismatch,
    match_settings,
    recorded_gate_settings,
    stage_fingerprints,
)


SEVEN_POINTS = 'handicap_half_points = 14\nopening_book = "eval/openings/holdout-v3.txt"'


def _gate_defaults(settings: str) -> str:
    return DEFAULTS + settings + "\n"


class RecipeHandicapTest(ChainFixture):
    def test_a_recipe_naming_five_and_a_half_points_is_the_recipe_naming_none(self) -> None:
        plain = self._chain(CHAIN + COMPARISONS)
        named = self._chain(CHAIN + COMPARISONS, name="named.toml",
                            defaults=_gate_defaults("handicap_half_points = 11"))
        self.assertEqual(stage_fingerprints(named), stage_fingerprints(plain))
        for match in (*(item.engine_gate for item in plain.iterations), *plain.comparisons):
            self.assertEqual(match.handicap_half_points, 11)
            self.assertNotIn("handicap_half_points", match_settings(match))
        self.assertNotIn("handicap_half_points",
                         recorded_gate_settings(plain.iteration("g001").engine_gate))

    def test_another_handicap_is_recorded_passed_and_planned(self) -> None:
        plain = self._chain(CHAIN + COMPARISONS)
        config = self._chain(CHAIN + COMPARISONS, name="seven.toml",
                             defaults=_gate_defaults(SEVEN_POINTS))
        gate = config.iteration("g001").engine_gate
        self.assertEqual(gate.handicap_half_points, 14)
        self.assertEqual(recorded_gate_settings(gate)["handicap_half_points"], 14)
        self.assertEqual(config.comparison("latest").handicap_half_points, 14)
        changed = {stage for stage, value in stage_fingerprints(config).items()
                   if stage_fingerprints(plain)[stage] != value}
        self.assertIn("iteration:g001:engine-gate", changed)
        self.assertIn("comparison:latest:match", changed)
        self.assertNotIn("iteration:g001:training", changed)

        for settings, expected in ((gate, "14"), (plain.iteration("g001").engine_gate, "11")):
            command = match_command(config, settings, runner=config.repository / "runner",
                                    new_build=config.repository / "build", base="base",
                                    kind="training-gate", root=config.output_directory)
            index = command.index("--handicap-half-points")
            self.assertEqual(command[index + 1], expected)

        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            print_plan(config)
        self.assertEqual(output.getvalue().splitlines().count("  handicap: 7 points"), 6)
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            print_plan(plain)
        self.assertNotIn("handicap:", output.getvalue())

    def test_a_book_balanced_for_another_handicap_is_refused_when_the_recipe_loads(self) -> None:
        for index, (settings, balanced_for) in enumerate((
                ("handicap_half_points = 14", 11),
                ('opening_book = "eval/openings/holdout-v3.txt"', 14))):
            with self.subTest(settings=settings), self.assertRaisesRegex(
                    WorkflowConfigError, f"holdout-v[23].txt is balanced for {balanced_for} "
                    "half-points"):
                self._chain(CHAIN + COMPARISONS, name=f"mismatch-{index}.toml",
                            defaults=_gate_defaults(settings))
        unbalanced = self._chain(CHAIN + COMPARISONS, name="unbalanced.toml", defaults=_gate_defaults(
            'handicap_half_points = 14\nopening_book = "eval/openings/holdout.txt"'))
        self.assertEqual(unbalanced.iteration("g001").engine_gate.handicap_half_points, 14)

    def test_a_balanced_book_names_its_handicap_and_a_book_without_the_line_is_5_5_points(
            self) -> None:
        books = REPOSITORY / "eval" / "openings"
        self.assertEqual(balanced_book_handicap(books / "holdout-v3.txt"), 14)
        self.assertEqual(balanced_book_handicap(books / "development-v3.txt"), 14)
        self.assertEqual(balanced_book_handicap(books / "holdout-v2.txt"), 11)
        self.assertIsNone(balanced_book_handicap(books / "holdout.txt"))
        self.assertIsNone(book_handicap_mismatch(books / "holdout.txt", 40))

    def test_a_handicap_is_checked(self) -> None:
        for index, settings in enumerate(("handicap_half_points = -1",
                                          "handicap_half_points = 1001",
                                          'handicap_half_points = "14"')):
            with self.subTest(settings=settings), self.assertRaises(WorkflowConfigError):
                self._chain(name=f"bad-{index}.toml", defaults=_gate_defaults(settings))


if __name__ == "__main__":
    unittest.main()
