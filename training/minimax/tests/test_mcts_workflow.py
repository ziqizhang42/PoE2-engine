from __future__ import annotations

import io
import json
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from fixture import REPOSITORY, repository_temporary_directory
from poe2_training import mcts_workflow
from poe2_training.mcts_workflow import (
    INDEX_HEADER,
    MctsWorkflowError,
    blocked_generations,
    engine_arguments,
    is_mcts_recipe,
    load_mcts_config,
    stage_fingerprints,
)
from poe2_training.workflow_config import WorkflowConfigError

RECIPES = REPOSITORY / "training/minimax/recipes"
CHAIN = """
    schema_version = 1

    [run]
    engine = "mcts"
    name = "fixture"
    output_dir = "{output}"

    [defaults.selfplay]
    games = 30
    simulations = 100
    chunk_games = 20

    [defaults.search]
    puct = 1.5

    [[generations]]
    name = "g000"
    parent = "playouts"
    seed = 1

    [[generations]]
    name = "g001"
    parent = "g000"
    seed = 2
"""


class MctsRecipeFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = repository_temporary_directory()
        self.root = Path(self._temporary.name)
        self.addCleanup(self._temporary.cleanup)

    def recipe(self, body: str = CHAIN, name: str = "recipe.toml") -> Path:
        path = self.root / name
        output = (self.root / "run").relative_to(REPOSITORY).as_posix()
        path.write_text(textwrap.dedent(body).format(output=output), encoding="utf-8")
        return path

    def chain(self, body: str = CHAIN):
        return load_mcts_config(self.recipe(body))


class MctsRecipeTest(MctsRecipeFixture):
    def test_only_recipes_naming_the_mcts_engine_are_mcts_recipes(self) -> None:
        self.assertTrue(is_mcts_recipe(RECIPES / "mcts1.toml"))
        self.assertTrue(is_mcts_recipe(RECIPES / "mcts-smoke.toml"))
        for name in ("pilot.toml", "run1.toml", "run2.toml"):
            self.assertFalse(is_mcts_recipe(RECIPES / name), name)

    def test_gates_play_the_parent_and_playouts_by_its_settings(self) -> None:
        config = self.chain()
        first, second = config.generations
        self.assertEqual(first.gate.new_engine_args, "--selection puct --value net --puct 1.5")
        self.assertEqual(first.gate.base_engine_args, "--selection ucb1 --value playout")
        self.assertEqual(second.gate.base_engine_args, second.gate.new_engine_args)
        self.assertEqual(first.gate.workers, 6)
        self.assertEqual(first.gate.opening_book, REPOSITORY / "eval/openings/holdout-v2.txt")
        self.assertEqual(first.chunk_ranges(), [(0, 20), (20, 30)])

    def test_self_play_uses_the_parents_net_by_puct(self) -> None:
        config = self.chain()
        first, second = config.generations
        self.assertEqual(engine_arguments(first, None), ["--tree-mb", "64"])
        net = Path("parent.poe2net")
        self.assertEqual(engine_arguments(second, net), [
            "--selection", "puct", "--value", "net", "--puct", "1.5", "--net", "parent.poe2net",
            "--tree-mb", "64"])

    def test_ucb1_searches_with_the_parents_value(self) -> None:
        config = self.chain(CHAIN.replace("puct = 1.5", 'selection = "ucb1"\nexploration = 0.25'))
        first, second = config.generations
        self.assertEqual(first.gate.new_engine_args,
                         "--selection ucb1 --value net --exploration 0.25")
        self.assertEqual(first.gate.base_engine_args, "--selection ucb1 --value playout")
        self.assertEqual(engine_arguments(second, Path("parent.poe2net")), [
            "--selection", "ucb1", "--value", "net", "--exploration", "0.25", "--net",
            "parent.poe2net", "--tree-mb", "64"])

    def test_gates_recorded_while_playouts_was_the_default_keep_no_arguments(self) -> None:
        for recipe in ("mcts1.toml", "mcts2.toml"):
            config = load_mcts_config(RECIPES / recipe)
            self.assertEqual(config.generation("g000").gate.base_engine_args, "", recipe)
        named = self.chain(CHAIN.replace('name = "fixture"', 'name = "mcts2"') +
                           '\n[[generations]]\nname = "g009"\nparent = "playouts"\nseed = 9\n')
        self.assertEqual(named.generation("g000").gate.base_engine_args, "")
        self.assertEqual(named.generation("g009").gate.base_engine_args,
                         "--selection ucb1 --value playout")

    def test_recipe_errors_are_refused(self) -> None:
        cases = {
            "an earlier generation": CHAIN.replace('parent = "g000"', 'parent = "g009"'),
            "other than playouts": CHAIN.replace('name = "g000"', 'name = "playouts"').replace(
                'parent = "g000"', 'parent = "playouts"'),
            "unknown keys": CHAIN.replace("chunk_games = 20", "chunk_games = 20\nnodes = 3"),
            "games must be even": CHAIN + "\n[defaults.engine_gate]\ngames = 21\n",
            "non-negative integer": CHAIN.replace("games = 30", "games = -1"),
            "selection ucb1 does not use": CHAIN.replace("puct = 1.5",
                                                         'puct = 1.5\nselection = "ucb1"'),
            "selection puct does not use": CHAIN.replace("puct = 1.5",
                                                         "puct = 1.5\nexploration = 1.0"),
            "must be puct or ucb1": CHAIN.replace("puct = 1.5", 'selection = "uct"'),
            "design must be one of": CHAIN + '\n[defaults.training]\ndesign = "mcts-v9"\n',
        }
        for message, body in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(
                    (MctsWorkflowError, WorkflowConfigError), message):
                self.chain(body)

    def test_adding_a_generation_or_changing_workers_keeps_fingerprints(self) -> None:
        before = stage_fingerprints(self.chain())
        longer = CHAIN + '\n[[generations]]\nname = "g002"\nparent = "g001"\nseed = 3\n'
        after = stage_fingerprints(self.chain(longer))
        self.assertEqual({stage: after[stage] for stage in before}, before)
        self.assertIn("iteration:g002:engine-gate", after)
        workers = stage_fingerprints(self.chain(CHAIN.replace(
            "chunk_games = 20", "chunk_games = 20\nworkers = 3")))
        self.assertEqual(workers, before)

    def test_later_settings_at_their_defaults_keep_fingerprints(self) -> None:
        before = stage_fingerprints(self.chain())
        named = CHAIN.replace("puct = 1.5", 'puct = 1.5\nselection = "puct"\nexploration = 0.5')
        named += '\n[defaults.training]\ndesign = "mcts-v0"\n'
        self.assertEqual(stage_fingerprints(self.chain(named)), before)

    def test_a_gate_handicap_other_than_five_and_a_half_points_moves_only_the_gates(self) -> None:
        before = stage_fingerprints(self.chain())
        self.assertEqual(stage_fingerprints(self.chain(
            CHAIN + "\n[defaults.engine_gate]\nhandicap_half_points = 11\n")), before)
        seven = ('\n[defaults.engine_gate]\nhandicap_half_points = 14\n'
                 'opening_book = "eval/openings/holdout-v3.txt"\n')
        config = self.chain(CHAIN + seven)
        self.assertEqual(config.generation("g001").gate.handicap_half_points, 14)
        after = stage_fingerprints(config)
        self.assertEqual({stage for stage in before if before[stage] != after[stage]},
                         {stage for stage in before if stage.endswith(":engine-gate")})
        with self.assertRaisesRegex(MctsWorkflowError, "integer from 0 through 1000"):
            self.chain(CHAIN + "\n[defaults.engine_gate]\nhandicap_half_points = 1001\n")
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            mcts_workflow.print_plan(config)
        self.assertEqual(output.getvalue().splitlines().count("  gate handicap: 7 points"), 2)
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            mcts_workflow.print_plan(self.chain())
        self.assertNotIn("handicap", output.getvalue())

    def test_a_gate_book_balanced_for_another_handicap_is_refused(self) -> None:
        with self.assertRaisesRegex(MctsWorkflowError,
                                    "holdout-v2.txt is balanced for 11 half-points"):
            self.chain(CHAIN + "\n[defaults.engine_gate]\nhandicap_half_points = 14\n")
        with self.assertRaisesRegex(MctsWorkflowError,
                                    "holdout-v3.txt is balanced for 14 half-points"):
            self.chain(CHAIN + '\n[defaults.engine_gate]\n'
                       'opening_book = "eval/openings/holdout-v3.txt"\n')
        with self.assertRaisesRegex(MctsWorkflowError, "opening_book is not a file"):
            self.chain(CHAIN + '\n[defaults.engine_gate]\nopening_book = "eval/openings/none.txt"\n')

    def test_a_self_play_handicap_range_moves_only_the_self_play_stages(self) -> None:
        before = stage_fingerprints(self.chain())
        fixed = CHAIN.replace("chunk_games = 20", "chunk_games = 20\n"
                              "handicap_min_half_points = 11\nhandicap_max_half_points = 11")
        self.assertEqual(stage_fingerprints(self.chain(fixed)), before)
        config = self.chain(CHAIN.replace("chunk_games = 20", "chunk_games = 20\n"
                                          "handicap_min_half_points = 8\n"
                                          "handicap_max_half_points = 20"))
        after = stage_fingerprints(config)
        self.assertEqual({stage for stage in before if before[stage] != after[stage]},
                         {stage for stage in before if stage.startswith("selfplay:") and
                          not stage.endswith(":features")})
        arguments = mcts_workflow.selfplay_arguments(config, config.generation("g001"))
        self.assertEqual(arguments[-4:], ["--handicap-min-half-points", "8",
                                          "--handicap-max-half-points", "20"])
        self.assertNotIn("--handicap-min-half-points", mcts_workflow.selfplay_arguments(
            self.chain(fixed), self.chain(fixed).generation("g001")))
        for body in ("handicap_min_half_points = 21\nhandicap_max_half_points = 20",
                     "handicap_max_half_points = 101"):
            with self.subTest(body=body), self.assertRaisesRegex(
                    MctsWorkflowError, "handicaps must be at most 100 half-points"):
                self.chain(CHAIN.replace("chunk_games = 20", f"chunk_games = 20\n{body}"))

    def test_the_design_moves_only_the_training_stages(self) -> None:
        before = stage_fingerprints(self.chain())
        after = stage_fingerprints(self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v1"\n'))
        changed = {stage for stage in before if before[stage] != after[stage]}
        self.assertEqual(changed, {"iteration:g000:training", "iteration:g001:training"})

    def test_the_puct_constant_moves_only_the_stages_that_search_with_a_net(self) -> None:
        before = stage_fingerprints(self.chain())
        after = stage_fingerprints(self.chain(CHAIN.replace("puct = 1.5", "puct = 2.0")))
        changed = {stage for stage in before if before[stage] != after[stage]}
        self.assertEqual(changed, {
            "iteration:g000:candidate", "iteration:g000:engine-gate",
            "selfplay:g001:chunk:000000000-000000020", "selfplay:g001:chunk:000000020-000000030",
            "selfplay:g001:corpus", "iteration:g001:candidate", "iteration:g001:engine-gate"})


class MctsChainTest(MctsRecipeFixture):
    def write_gate(self, directory: Path, decision: str) -> None:
        directory.mkdir(parents=True)
        (directory / "report.json").write_text(json.dumps({"sequential_decision": decision}))
        (directory / "COMPLETE").write_text("poe2-mcts-engine-gate\n")

    def test_a_lost_gate_stops_every_descendant(self) -> None:
        body = CHAIN + '\n[[generations]]\nname = "g002"\nparent = "g001"\nseed = 3\n'
        config = self.chain(body)
        self.assertEqual(blocked_generations(config), {})
        self.write_gate(config.generation("g000").gate_directory, "accept_null")
        blocked = blocked_generations(config)
        self.assertEqual(sorted(blocked), ["g001", "g002"])
        self.assertEqual(blocked["g002"].loser, "g000")
        self.assertIn("accept_null", blocked["g002"].reason)

    def test_an_accepted_gate_lets_the_child_start(self) -> None:
        config = self.chain()
        self.write_gate(config.generation("g000").gate_directory, "accept_alt")
        self.assertEqual(blocked_generations(config), {})


class MctsHandoffTest(unittest.TestCase):
    def refusal(self, **changes: object) -> str | None:
        values: dict[str, object] = {
            "decision": "accept_alt", "recorded": True, "installed_sha256": None,
            "candidate_sha256": "c" * 64, "beaten_sha256": None}
        values.update(changes)
        return mcts_workflow.handoff_refusal(**values)  # type: ignore[arg-type]

    def test_a_recorded_winner_of_its_gate_is_installed(self) -> None:
        self.assertIsNone(self.refusal())
        self.assertIsNone(self.refusal(installed_sha256="b" * 64, beaten_sha256="b" * 64))
        self.assertIsNone(self.refusal(installed_sha256="c" * 64))

    def test_a_loser_an_unrecorded_gate_and_a_net_that_did_not_play_the_built_in_are_refused(
            self) -> None:
        self.assertIn("accept_null", self.refusal(decision="accept_null") or "")
        self.assertIn("promote-gate", self.refusal(recorded=False) or "")
        self.assertIn("did not play the built-in net",
                      self.refusal(installed_sha256="b" * 64) or "")
        self.assertIn("did not play the built-in net",
                      self.refusal(installed_sha256="b" * 64, beaten_sha256="a" * 64) or "")


class MctsIndexTest(MctsRecipeFixture):
    def test_index_rows_are_written_once_and_conflicts_refused(self) -> None:
        index = self.root / "mcts-index.csv"
        row = [str(number) for number in range(len(INDEX_HEADER))]
        row[INDEX_HEADER.index("opening_book")] = "a, b"
        self.assertFalse(mcts_workflow._index_has_row(index, row))
        mcts_workflow._append_index_row(index, row)
        mcts_workflow._append_index_row(index, row)
        lines = index.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], ",".join(INDEX_HEADER))
        self.assertEqual(len(lines), 2)
        self.assertIn('"a, b"', lines[1])
        self.assertTrue(mcts_workflow._index_has_row(index, row))
        changed = [*row[:-1], "other"]
        with self.assertRaisesRegex(MctsWorkflowError, "other values"):
            mcts_workflow._append_index_row(index, changed)

    def test_an_index_from_before_handicaps_gains_the_column_at_5_5_points(self) -> None:
        index = self.root / "mcts-index.csv"
        earlier = [str(number) for number in range(len(INDEX_HEADER) - 1)]
        index.write_text(",".join(INDEX_HEADER[:-1]) + "\n" + ",".join(earlier) + "\n",
                         encoding="utf-8")
        self.assertTrue(mcts_workflow._index_has_row(index, [*earlier, "11"]))
        row = [f"new {number}" for number in range(len(INDEX_HEADER))]
        mcts_workflow._append_index_row(index, row)
        self.assertEqual(index.read_text(encoding="utf-8").splitlines(), [
            ",".join(INDEX_HEADER), ",".join([*earlier, "11"]), ",".join(row)])


if __name__ == "__main__":
    unittest.main()
