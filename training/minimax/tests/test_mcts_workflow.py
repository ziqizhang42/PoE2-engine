from __future__ import annotations

import hashlib
import io
import json
import shutil
import textwrap
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fixture import REPOSITORY, repository_temporary_directory
from poe2_training import mcts_workflow
from poe2_training.mcts_workflow import (
    INDEX_HEADER,
    MctsWorkflowError,
    authenticate_corpus,
    authenticate_training,
    blocked_generations,
    earlier_generations,
    engine_arguments,
    is_mcts_recipe,
    load_mcts_config,
    stage_fingerprints,
)
from poe2_training.shared import complete_json_report, reserve_report_directory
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


# Every self-play setting of mcts6 for g001, whose parent has a net.
EXPLORED_SELFPLAY = """
    [generations.selfplay]
    start_plies = 12
    start_mix = "engines"
    handicap_min_half_points = 8
    handicap_max_half_points = 20
    handicap_core_min_half_points = 12
    handicap_core_max_half_points = 16
    handicap_core_percent = 80
    fast_simulations = 50
    fast_temperature = 0.5
    root_noise_weight = 0.25
    forced_playouts = 2.0
    root_first_play_reduction = 0.0
"""
# mcts7's settings added to mcts6's: the start mix and moves widened.
WIDENED_SELFPLAY = (EXPLORED_SELFPLAY + """\
    full_search_percent_decided = 20
    start_source_weights = [625, 150, 100, 100, 25]
    start_search_temperature = 2.0
    start_search_noise_weight = 0.25
    start_search_first_play_reduction = 0.0
    move_visits = "raw"
    late_temperature = 0.25
    late_temperature_halflife = 3.0
""").replace("fast_temperature = 0.5", "fast_temperature = 1.0")
RUN2_G000_SHA256 = "167376a49b9fd585f6bc5211b118aefac0a321eb6f7f7663af7d73a14d5a91f6"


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

    def plan(self, config) -> list[str]:
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            mcts_workflow.print_plan(config)
        return output.getvalue().splitlines()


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
        named = named.replace("chunk_games = 20", "chunk_games = 20\nstart_plies = 0")
        named += ('\n[defaults.training]\ndesign = "mcts-v0"\nwindow = 1\n'
                  'freeze_parent_value = false\npolicy_weighting = "count"\n'
                  'value_weighting = "count"\n')
        self.assertEqual(stage_fingerprints(self.chain(named)), before)

    def test_play_settings_change_candidates_and_gates_but_leave_the_teacher_alone(self) -> None:
        baseline = CHAIN.replace("puct = 1.5", "puct = 1.5\nfirst_play_reduction = 0.2")
        both = baseline.replace("puct = 1.5", "puct = 1.5\nmatch_first_play_reduction = 0.3\n"
                                "match_policy_temperature = 1.25")
        config = self.chain(both)
        child = config.generation("g001")
        self.assertEqual(child.gate.new_engine_args, "--selection puct --value net --puct 1.5 "
                         "--first-play-reduction 0.3 --policy-temperature 1.25")
        self.assertEqual(child.gate.base_engine_args, child.gate.new_engine_args)
        self.assertEqual(engine_arguments(child, Path("parent")), [
            "--selection", "puct", "--value", "net", "--puct", "1.5",
            "--first-play-reduction", "0.2", "--net", "parent", "--tree-mb", "64"])
        before, after = stage_fingerprints(self.chain(baseline)), stage_fingerprints(config)
        self.assertEqual({key for key in before if before[key] != after[key]},
                         {key for key in before if key.endswith((":candidate", ":engine-gate"))})
        explicit = self.chain(both.replace("0.3", "0.0").replace("1.25", "1.0")).generation("g001")
        self.assertEqual(explicit.gate.new_engine_args, "--selection puct --value net --puct 1.5 "
                         "--first-play-reduction 0.0 --policy-temperature 1.0")
        for invalid in ("match_first_play_reduction = 1.1", "match_policy_temperature = 0",
                        "match_policy_temperature = nan",
                        'selection = "ucb1"\nmatch_first_play_reduction = 0.0'):
            with self.subTest(invalid=invalid), self.assertRaises(MctsWorkflowError):
                self.chain(CHAIN.replace("puct = 1.5", invalid))

    def test_freezing_value_and_weighting_affect_only_policy_training(self) -> None:
        base = CHAIN + '\n[defaults.training]\ndesign = "mcts-v4"\n'
        child = base + '\n[generations.training]\n'
        frozen = child + 'freeze_parent_value = true\n'
        change = 'policy_weighting = "uniform"\n'
        for first, second in ((base, frozen), (base, child + change), (frozen, frozen + change)):
            before = stage_fingerprints(self.chain(first))
            after = stage_fingerprints(self.chain(second))
            self.assertEqual({key for key in before if before[key] != after[key]},
                             {"iteration:g001:training"})
        before = stage_fingerprints(self.chain(base))
        after = stage_fingerprints(self.chain(base + change))
        self.assertEqual({key for key in before if before[key] != after[key]},
                         {"iteration:g000:training", "iteration:g001:training"})
        for body in (base + 'freeze_parent_value = true\n', base + 'policy_weighting = "bad"\n',
                     frozen + 'value_epochs = 2\n', frozen.replace('mcts-v4', 'mcts-v2'),
                     CHAIN + '\n[generations.training]\ndesign = "mcts-v5"\n'
                     'freeze_parent_value = true\n'):
            with self.subTest(body=body), self.assertRaises(MctsWorkflowError):
                self.chain(body)

    def test_uniform_value_weights_affect_only_nnue_training(self) -> None:
        child = CHAIN + '\n[generations.training]\n'
        change = 'value_weighting = "uniform"\n'
        for version in (3, 4, 5):
            base = child + f'design = "mcts-v{version}"\n'
            before = stage_fingerprints(self.chain(base))
            after = stage_fingerprints(self.chain(base + change))
            self.assertEqual({key for key in before if before[key] != after[key]},
                             {"iteration:g001:training"})
        for body in (child + change, child + 'design = "mcts-v3"\nvalue_weighting = "other"\n',
                     CHAIN + '\n[defaults.training]\ndesign = "mcts-v5"\n'
                     '\n[generations.training]\nfreeze_parent_value = true\n' + change):
            with self.subTest(body=body), self.assertRaises(MctsWorkflowError):
                self.chain(body)

    def test_training_must_keep_the_exact_parent_value_and_the_specified_weighting(self) -> None:
        from poe2_training.mcts_net import read_mcts_net
        from poe2_training.mcts_training import V3_VALUE_PARAMETER_SHAPES
        cfg = self.chain(CHAIN + '\n[defaults.training]\ndesign = "mcts-v4"\n'
                         '\n[generations.training]\ndesign = "mcts-v5"\n'
                         'freeze_parent_value = true\npolicy_weighting = "uniform"\n')
        child = cfg.generation("g001")
        teacher = REPOSITORY / "tests/fixtures/mcts-nets/mcts-v4/reference.poe2net"
        net = read_mcts_net(teacher)
        params = {key: list(getattr(net.parameters, key)) for key in V3_VALUE_PARAMETER_SHAPES}
        settings = {"l2_grid": list(child.training.l2), "max_iterations": 500,
                    "policy_weighting": "uniform", "frozen_value_sha256": net.sha256}
        report = {"design": "mcts-v5", "features": FEATURES, "selected_l2": 1e-6,
                  "settings": settings, "parameters": params, "quantized": {"validation": {}}}
        with mock.patch.object(mcts_workflow, "open_json_report", return_value=(report, "hash")):
            authenticate_training(child, FEATURES, [], teacher)
            settings["policy_weighting"] = "count"
            with self.assertRaisesRegex(MctsWorkflowError, "training settings"):
                authenticate_training(child, FEATURES, [], teacher)
            settings["policy_weighting"] = "uniform"
            settings["value_weighting"] = "uniform"
            with self.assertRaisesRegex(MctsWorkflowError, "training settings"):
                authenticate_training(child, FEATURES, [], teacher)
            del settings["value_weighting"]
            settings["frozen_value_sha256"] = "0" * 64
            with self.assertRaisesRegex(MctsWorkflowError, "parent's value"):
                authenticate_training(child, FEATURES, [], teacher)
            settings["frozen_value_sha256"] = net.sha256
            params["line_emb"][0] += 1
            with self.assertRaisesRegex(MctsWorkflowError, "parent's value"):
                authenticate_training(child, FEATURES, [], teacher)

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

    def test_start_plies_move_only_the_self_play_stages(self) -> None:
        before = stage_fingerprints(self.chain())
        config = self.chain(CHAIN.replace("chunk_games = 20", "chunk_games = 20\nstart_plies = 46"))
        after = stage_fingerprints(config)
        self.assertEqual({stage for stage in before if before[stage] != after[stage]},
                         {stage for stage in before if stage.startswith("selfplay:") and
                          not stage.endswith(":features")})
        arguments = mcts_workflow.selfplay_arguments(config, config.generation("g001"))
        self.assertEqual(arguments[-2:], ["--start-plies", "46"])
        plain = self.chain()
        self.assertNotIn("--start-plies",
                         mcts_workflow.selfplay_arguments(plain, plain.generation("g001")))
        starts = ("  self-play starts: 0 to 46 unrecorded plies, drawn for each game, by "
                  "minimax's position-source mix")
        self.assertEqual(self.plan(config).count(starts), 2)
        self.assertFalse(any("starts" in line for line in self.plan(plain)))
        with self.assertRaisesRegex(MctsWorkflowError, "start_plies must be 0 to 48"):
            self.chain(CHAIN.replace("chunk_games = 20", "chunk_games = 20\nstart_plies = 49"))

    def write_corpus(self, config, **settings: str) -> None:
        directory = config.generation("g000").corpus_directory
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
        (directory / "records.bin").write_bytes(b"records")
        manifest = json.dumps({
            "corpus_id": "fixture-g000", "settings": {
                "seed": "1", "games": "30", "simulations": "100", "temperature_plies": "12",
                "tree_bytes": str(64 << 20), "selection": "ucb1", "value": "playout",
                **settings},
            "records": {"sha256": hashlib.sha256(b"records").hexdigest()}, "positions": 1,
            "game_records": 49, "splits": {"train": 1}, "games_build": {}}).encode()
        (directory / "manifest.json").write_bytes(manifest)
        (directory / "COMPLETE").write_text(
            f"poe2-mcts-selfplay\nmanifest_sha256={hashlib.sha256(manifest).hexdigest()}\n")

    def test_a_corpus_must_have_the_recipes_start_plies(self) -> None:
        plain = self.chain()
        started = self.chain(CHAIN.replace("chunk_games = 20",
                                           "chunk_games = 20\nstart_plies = 46"))
        for corpus_settings, accepted, refused in (({}, plain, started),
                                                   ({"start_plies": "46"}, started, plain)):
            self.write_corpus(plain, **corpus_settings)
            self.assertEqual(authenticate_corpus(accepted, accepted.generation("g000"),
                                                 None)["positions"], 1)
            with self.assertRaisesRegex(MctsWorkflowError, "settings differ from the recipe"):
                authenticate_corpus(refused, refused.generation("g000"), None)

    def test_later_self_play_settings_at_their_defaults_keep_fingerprints(self) -> None:
        plain = self.chain()
        named = self.chain(CHAIN.replace("chunk_games = 20", "chunk_games = 20\n" + textwrap.dedent("""\
            start_mix = "position-sources"
            handicap_core_min_half_points = 0
            handicap_core_max_half_points = 0
            handicap_core_percent = 0
            fast_simulations = 0
            full_search_percent_close = 50
            full_search_percent_decided = 10
            decided_root_value = 0.15
            fast_temperature = 1.0
            root_noise_weight = 0.0
            root_noise_alpha = 10.83
            forced_playouts = 0.0
            start_source_weights = [800, 75, 50, 50, 25]
            start_search_simulations = 200
            start_search_temperature = 1.2
            start_search_noise_weight = 0.0
            move_visits = "target"
            late_temperature = 0.0
            late_temperature_halflife = 0.0""")))
        self.assertEqual(stage_fingerprints(named), stage_fingerprints(plain))
        self.assertEqual(mcts_workflow.selfplay_arguments(named, named.generation("g001")),
                         mcts_workflow.selfplay_arguments(plain, plain.generation("g001")))
        self.assertEqual(self.plan(named), self.plan(plain))

    def test_explored_self_play_moves_only_its_generations_self_play_stages(self) -> None:
        before = stage_fingerprints(self.chain())
        config = self.chain(CHAIN + EXPLORED_SELFPLAY)
        after = stage_fingerprints(config)
        self.assertEqual({stage for stage in before if before[stage] != after[stage]},
                         {stage for stage in before if stage.startswith("selfplay:g001:") and
                          not stage.endswith(":features")})
        arguments = mcts_workflow.selfplay_arguments(config, config.generation("g001"))
        self.assertEqual(arguments[arguments.index("--start-plies"):], [
            "--start-plies", "12", "--handicap-min-half-points", "8",
            "--handicap-max-half-points", "20", "--start-mix", "engines",
            "--handicap-core-percent", "80", "--handicap-core-min-half-points", "12",
            "--handicap-core-max-half-points", "16", "--fast-simulations", "50",
            "--full-search-percent-close", "50", "--full-search-percent-decided", "10",
            "--decided-root-value", "0.15", "--fast-temperature", "0.5",
            "--root-noise-weight", "0.25", "--root-noise-alpha", "10.83",
            "--forced-playouts", "2.0", "--root-first-play-reduction", "0.0"])
        self.assertNotIn("--start-mix", mcts_workflow.selfplay_arguments(
            config, config.generation("g000")))
        plan = self.plan(config)
        for line in (
                "  self-play handicap core: 12 to 16 half-points for 80% of games",
                "  self-play starts: 0 to 12 unrecorded plies, drawn for each game, by the "
                "engines' mix (80% fast MCTS, 7.5% minimax, 5% pattern-gain, 5% random "
                "playouts, 2.5% random moves)",
                "  self-play playout cap: a recorded full search for 50% of close and 10% of "
                "decided moves (root value within 0.15 of a result), otherwise an unrecorded "
                "search of 50 simulations at temperature 0.5",
                "  self-play root exploration: Dirichlet noise 0.25 (alpha 10.83 over the moves), "
                "forced playouts 2.0 with policy target pruning, first-play reduction 0.0"):
            with self.subTest(line=line):
                self.assertEqual(plan.count(line), 1)

    def test_widened_self_play_moves_only_its_generations_self_play_stages(self) -> None:
        explored = stage_fingerprints(self.chain(CHAIN + EXPLORED_SELFPLAY))
        config = self.chain(CHAIN + WIDENED_SELFPLAY)
        after = stage_fingerprints(config)
        self.assertEqual({stage for stage in explored if explored[stage] != after[stage]},
                         {stage for stage in explored if stage.startswith("selfplay:g001:") and
                          not stage.endswith(":features")})
        arguments = mcts_workflow.selfplay_arguments(config, config.generation("g001"))
        self.assertEqual(arguments[arguments.index("--root-noise-weight"):], [
            "--root-noise-weight", "0.25", "--root-noise-alpha", "10.83",
            "--forced-playouts", "2.0", "--root-first-play-reduction", "0.0",
            "--start-source-weights", "625,150,100,100,25", "--start-search-temperature", "2.0",
            "--start-search-noise-weight", "0.25", "--start-search-first-play-reduction", "0.0",
            "--move-visits", "raw", "--late-temperature", "0.25",
            "--late-temperature-halflife", "3.0"])
        self.assertIn("--full-search-percent-decided", arguments)
        self.assertEqual(arguments[arguments.index("--full-search-percent-decided") + 1], "20")
        plan = self.plan(config)
        for line in (
                "  self-play starts: 0 to 12 unrecorded plies, drawn for each game, by the "
                "engines' mix (62.5% fast MCTS, 15% minimax, 10% pattern-gain, 10% random "
                "playouts, 2.5% random moves); fast MCTS 200 simulations at temperature 2.0, "
                "Dirichlet noise 0.25, root first-play reduction 0.0",
                "  self-play moves: full searches' moves drawn from their raw visits",
                "  self-play late temperature: 0.25 from ply 12, decaying from 1 with a "
                "half-life of 3.0 plies"):
            with self.subTest(line=line):
                self.assertEqual(plan.count(line), 1)
        self.assertFalse(any("by the engines' mix (80%" in line for line in plan))

        policy = self.chain(CHAIN + WIDENED_SELFPLAY.replace(
            "start_search_noise_weight = 0.25\n    start_search_first_play_reduction = 0.0",
            "start_search_simulations = 0").replace("start_search_temperature = 2.0",
                                                    "start_search_temperature = 1.4"))
        arguments = mcts_workflow.selfplay_arguments(policy, policy.generation("g001"))
        self.assertEqual(arguments[arguments.index("--start-search-simulations"):][:4],
                         ["--start-search-simulations", "0", "--start-search-temperature", "1.4"])
        self.assertTrue(any(line.endswith("fast MCTS moves from its policy at temperature 1.4")
                            for line in self.plan(policy)))

    def test_widened_self_play_setting_errors_are_refused(self) -> None:
        def widened(old: str, new: str) -> str:
            changed = WIDENED_SELFPLAY.replace(old, new)
            self.assertNotEqual(changed, WIDENED_SELFPLAY)
            return CHAIN + changed

        def selfplay(body: str) -> str:
            return CHAIN.replace("chunk_games = 20", f"chunk_games = 20\n{body}")

        cases = {
            "must be a list of 5 non-negative integers":
                widened("[625, 150, 100, 100, 25]", "[625, 150, 100, 100]"),
            "start_source_weights must sum to 1 to 1000000":
                widened("[625, 150, 100, 100, 25]", "[0, 0, 0, 0, 0]"),
            "start source and start search settings need start_mix engines":
                widened('start_mix = "engines"', 'start_mix = "position-sources"'),
            "start search settings are out of range":
                widened("start_search_noise_weight = 0.25", "start_search_noise_weight = 1.5"),
            "start moves drawn from the policy take no start search exploration":
                widened("start_search_temperature = 2.0", "start_search_simulations = 0"),
            "move_visits must be one of": widened('move_visits = "raw"', 'move_visits = "all"'),
            "sets late_temperature_halflife without late_temperature":
                widened("late_temperature = 0.25", "late_temperature = 0.0"),
            "late_temperature_positions must be one of":
                CHAIN + WIDENED_SELFPLAY + '\nlate_temperature_positions = "decided"',
            "sets late_temperature_positions without late_temperature":
                selfplay('late_temperature_positions = "close"'),
            "start search explores its root or reads the policy":
                selfplay('start_plies = 12\nstart_mix = "engines"\n'
                         "start_search_noise_weight = 0.25"),
        }
        for message, body in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(
                    (MctsWorkflowError, WorkflowConfigError), message):
                self.chain(body)

    def test_a_corpus_must_have_the_recipes_widened_self_play_settings(self) -> None:
        selfplay = self.chain(CHAIN + WIDENED_SELFPLAY).generation("g001").selfplay
        written = {
            "start_mix": "engines", "start_net": RUN2_G000_SHA256,
            "handicap_core_min_half_points": "12", "handicap_core_max_half_points": "16",
            "handicap_core_percent": "80", "fast_simulations": "50",
            "full_search_percent_close": "50", "full_search_percent_decided": "20",
            "decided_root_value": "0.15", "fast_temperature": "1", "root_noise_weight": "0.25",
            "root_noise_alpha": "10.83", "forced_playouts": "2", "root_first_play_reduction": "0",
            "start_source_weights": "625,150,100,100,25", "start_search_temperature": "2",
            "start_search_noise_weight": "0.25", "start_search_first_play_reduction": "0",
            "move_visits": "raw", "late_temperature": "0.25", "late_temperature_halflife": "3"}
        match = mcts_workflow._optional_settings_match
        self.assertTrue(match(written, selfplay))
        for key, text in (("start_source_weights", "625,150,100,25,100"), ("move_visits", "target"),
                          ("late_temperature_halflife", "4"), ("start_search_temperature", "1.2")):
            with self.subTest(key=key):
                self.assertFalse(match({**written, key: text}, selfplay))
        self.assertFalse(match({key: text for key, text in written.items()
                                if key != "start_source_weights"}, selfplay))

        start_noise_only = replace(selfplay, root_noise_weight=0.0, forced_playouts=0.0,
                                   root_first_play_reduction=None)
        without_root = {key: text for key, text in written.items()
                        if key not in ("root_noise_weight", "forced_playouts",
                                       "root_first_play_reduction")}
        self.assertTrue(match(without_root, start_noise_only))
        self.assertFalse(match({key: text for key, text in without_root.items()
                                if key != "root_noise_alpha"}, start_noise_only))

        close_only = replace(selfplay, late_temperature_positions="close")
        with_close = {**written, "late_temperature_positions": "close"}
        self.assertTrue(match(with_close, close_only))
        self.assertFalse(match(written, close_only))
        self.assertFalse(match(with_close, selfplay))
        close_recipe = self.chain(CHAIN + WIDENED_SELFPLAY +
                                  '\nlate_temperature_positions = "close"')
        args = mcts_workflow.selfplay_arguments(close_recipe, close_recipe.generation("g001"))
        self.assertEqual(args[args.index("--late-temperature-positions"):][:2],
                         ["--late-temperature-positions", "close"])
        self.assertTrue(any("in close positions only" in line for line in self.plan(close_recipe)))

    def test_later_self_play_setting_errors_are_refused(self) -> None:
        def selfplay(body: str) -> str:
            return CHAIN.replace("chunk_games = 20", f"chunk_games = 20\n{body}")

        cases = {
            "sets full_search_percent_close without fast_simulations":
                selfplay("full_search_percent_close = 40"),
            "sets handicap_core_min_half_points, handicap_core_max_half_points without "
            "handicap_core_percent":
                selfplay("handicap_min_half_points = 8\nhandicap_max_half_points = 20\n"
                         "handicap_core_min_half_points = 12\nhandicap_core_max_half_points = 16"),
            "sets root_noise_alpha without root_noise_weight": selfplay("root_noise_alpha = 3.0"),
            "start_mix must be one of": selfplay('start_plies = 12\nstart_mix = "greedy"'),
            "start_mix engines needs start_plies": selfplay('start_mix = "engines"'),
            "handicap core must be a range within the handicaps":
                selfplay("handicap_min_half_points = 8\nhandicap_max_half_points = 20\n"
                         "handicap_core_min_half_points = 7\nhandicap_core_max_half_points = 16\n"
                         "handicap_core_percent = 80"),
            "playout cap settings are out of range":
                selfplay("fast_simulations = 50\nfast_temperature = 0.0"),
            "root exploration settings are out of range":
                CHAIN + EXPLORED_SELFPLAY.replace("root_noise_weight = 0.25",
                                                  "root_noise_weight = 1.5"),
            "must be a non-negative number": selfplay("root_first_play_reduction = -1.0"),
            "explores the root, which only PUCT with a net does": selfplay("forced_playouts = 2.0"),
        }
        for message, body in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(
                    (MctsWorkflowError, WorkflowConfigError), message):
                self.chain(body)

    def test_a_corpus_must_have_the_recipes_later_self_play_settings(self) -> None:
        settings = textwrap.dedent("""\
            start_plies = 12
            start_mix = "engines"
            handicap_min_half_points = 8
            handicap_max_half_points = 20
            handicap_core_min_half_points = 12
            handicap_core_max_half_points = 16
            handicap_core_percent = 80
            fast_simulations = 50
            fast_temperature = 0.5""")
        capped = self.chain(CHAIN.replace("chunk_games = 20", f"chunk_games = 20\n{settings}"))
        written = {
            "start_plies": "12", "start_mix": "engines", "start_net": RUN2_G000_SHA256,
            "handicap_min_half_points": "8", "handicap_max_half_points": "20",
            "handicap_core_min_half_points": "12", "handicap_core_max_half_points": "16",
            "handicap_core_percent": "80", "fast_simulations": "50",
            "full_search_percent_close": "50", "full_search_percent_decided": "10",
            "decided_root_value": "0.15", "fast_temperature": "0.5"}
        self.write_corpus(capped, **written)
        self.assertEqual(authenticate_corpus(capped, capped.generation("g000"), None)["positions"],
                         1)
        for key in ("handicap_core_percent", "fast_temperature"):
            with self.subTest(key=key):
                self.write_corpus(capped, **{**written, key: "1"})
                with self.assertRaisesRegex(MctsWorkflowError, "settings differ from the recipe"):
                    authenticate_corpus(capped, capped.generation("g000"), None)
        uncapped = self.chain(CHAIN.replace(
            "chunk_games = 20", f"chunk_games = 20\n{settings.split(chr(10) + 'fast_')[0]}"))
        self.write_corpus(capped, **written)
        with self.assertRaisesRegex(MctsWorkflowError, "settings differ from the recipe"):
            authenticate_corpus(uncapped, uncapped.generation("g000"), None)

    def test_the_design_moves_only_the_training_stages(self) -> None:
        before = stage_fingerprints(self.chain())
        after = stage_fingerprints(self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v1"\n'))
        changed = {stage for stage in before if before[stage] != after[stage]}
        self.assertEqual(changed, {"iteration:g000:training", "iteration:g001:training"})

        v3_default = self.chain(CHAIN + '\n[defaults.training]\ndesign = "mcts-v3"\n')
        v3_custom = self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v3"\nvalue_epochs = 30\n')
        fp_default = stage_fingerprints(v3_default)
        fp_custom = stage_fingerprints(v3_custom)
        self.assertEqual(
            {stage for stage in fp_default if fp_default[stage] != fp_custom[stage]},
            {"iteration:g000:training", "iteration:g001:training"},
        )
        with self.assertRaisesRegex(MctsWorkflowError, "does not use"):
            self.chain(CHAIN + '\n[defaults.training]\ndesign = "mcts-v2"\nvalue_epochs = 10\n')
        # mcts-v4 trains mcts-v3's value with the same settings.
        fp_v4 = stage_fingerprints(self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v4"\nvalue_epochs = 30\n'))
        self.assertEqual(
            {stage for stage in fp_custom if fp_custom[stage] != fp_v4[stage]},
            {"iteration:g000:training", "iteration:g001:training"},
        )
        v4_blended = self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v4"\nvalue_epochs = 30\n'
            "value_root_weight = 0.5\n")
        fp_blended = stage_fingerprints(v4_blended)
        self.assertEqual(
            {stage for stage in fp_v4 if fp_v4[stage] != fp_blended[stage]},
            {"iteration:g000:training", "iteration:g001:training"},
        )
        self.assertTrue(any("value target 50% root value" in line for line in self.plan(v4_blended)))
        v5 = self.chain(
            CHAIN + '\n[defaults.training]\ndesign = "mcts-v5"\nvalue_epochs = 30\n'
            "value_root_weight = 0.5\n")
        fp_v5 = stage_fingerprints(v5)
        self.assertEqual(
            {stage for stage in fp_blended if fp_blended[stage] != fp_v5[stage]},
            {"iteration:g000:training", "iteration:g001:training"},
        )
        self.assertTrue(any("value target 50% root value" in line for line in self.plan(v5)))
        with self.assertRaisesRegex(MctsWorkflowError, "value settings are out of range"):
            self.chain(CHAIN + '\n[defaults.training]\ndesign = "mcts-v4"\n'
                       "value_root_weight = 1.2\n")
        with self.assertRaisesRegex(MctsWorkflowError, "does not use"):
            self.chain(CHAIN + '\n[defaults.training]\ndesign = "mcts-v2"\n'
                       "value_root_weight = 0.5\n")

    def test_the_puct_constant_moves_only_the_stages_that_search_with_a_net(self) -> None:
        before = stage_fingerprints(self.chain())
        after = stage_fingerprints(self.chain(CHAIN.replace("puct = 1.5", "puct = 2.0")))
        changed = {stage for stage in before if before[stage] != after[stage]}
        self.assertEqual(changed, {
            "iteration:g000:candidate", "iteration:g000:engine-gate",
            "selfplay:g001:chunk:000000000-000000020", "selfplay:g001:chunk:000000020-000000030",
            "selfplay:g001:corpus", "iteration:g001:candidate", "iteration:g001:engine-gate"})


MCTS2_G000 = "candidate-sha256-d88c80ac0089b6872d029b157ef290c3b58201fd27466c3317ea8b1c8d4e9aa0"
MCTS2_G001 = "candidate-sha256-9770185dff6828384ea80a8396a5bd97055b8bbe822c91f47fa8b51af8217fc6"
RUN2_G000 = "candidate-sha256-167376a49b9fd585f6bc5211b118aefac0a321eb6f7f7663af7d73a14d5a91f6"
ARCHIVED_CHAIN = CHAIN.replace('parent = "playouts"', 'parent = "mcts2-g000"').replace(
    "[[generations]]", f'[models]\nmcts2-g000 = "{MCTS2_G000}"\n\n[[generations]]', 1)


class MctsArchivedParentTest(MctsRecipeFixture):
    def test_an_archived_parent_teaches_and_is_the_gate_base(self) -> None:
        config = self.chain(ARCHIVED_CHAIN)
        first, second = config.generations
        archived = REPOSITORY / "models" / f"{MCTS2_G000}.poe2net"
        self.assertEqual(mcts_workflow.parent_net(config, first), archived)
        self.assertEqual(mcts_workflow.parent_net(config, second), first.net_path)
        self.assertEqual(mcts_workflow._teacher_name(config, first), "mcts2/g000")
        self.assertEqual(mcts_workflow._parent_label(first), "mcts2/g000")
        self.assertEqual(mcts_workflow._parent_label(second), "g000")
        self.assertEqual(first.gate.base_engine_args, first.gate.new_engine_args)
        self.assertEqual(engine_arguments(first, archived)[-4:],
                         ["--net", str(archived), "--tree-mb", "64"])
        self.assertEqual(blocked_generations(config), {})
        output = io.StringIO()
        with mock.patch("sys.stdout", output):
            mcts_workflow.print_plan(config)
        lines = output.getvalue().splitlines()
        self.assertIn("generation g000: parent=mcts2-g000", lines)
        self.assertIn(f"  parent net: mcts2/g000, archived as models/{MCTS2_G000}.poe2net", lines)
        self.assertTrue(any(line.endswith("teacher mcts2/g000 by PUCT, c=1.5") for line in lines))

    def test_the_archived_net_and_not_its_recipe_name_enters_fingerprints(self) -> None:
        before = stage_fingerprints(self.chain(ARCHIVED_CHAIN))
        renamed = ARCHIVED_CHAIN.replace("mcts2-g000", "earlier")
        self.assertEqual(stage_fingerprints(self.chain(renamed)), before)
        other = stage_fingerprints(self.chain(ARCHIVED_CHAIN.replace(MCTS2_G000, MCTS2_G001)))
        self.assertEqual({stage for stage in before if before[stage] != other[stage]},
                         {stage for stage in before if stage.startswith("selfplay:g000:")
                          and not stage.endswith(":features")} |
                         {"iteration:g000:candidate", "iteration:g000:engine-gate"})
        unused = CHAIN.replace("[[generations]]", f'[models]\nold = "{MCTS2_G000}"\n\n'
                               "[[generations]]", 1)
        self.assertEqual(stage_fingerprints(self.chain(unused)), stage_fingerprints(self.chain()))

    def test_archived_parent_errors_are_refused(self) -> None:
        missing = "candidate-sha256-" + "0" * 64
        cases = {
            "or a net in \\[models\\]": ARCHIVED_CHAIN.replace('parent = "mcts2-g000"',
                                                                 'parent = "mcts2-g009"'),
            "is not archived under models/": ARCHIVED_CHAIN.replace(MCTS2_G000, missing),
            "must be an archived model ID": ARCHIVED_CHAIN.replace(MCTS2_G000, "mcts2/g000"),
            "unusable|not an archived MCTS net": ARCHIVED_CHAIN.replace(MCTS2_G000, RUN2_G000),
            "also names a net in \\[models\\]": ARCHIVED_CHAIN.replace(
                'name = "g001"', 'name = "mcts2-g000"'),
            "other than playouts": ARCHIVED_CHAIN.replace("mcts2-g000 =", "playouts ="),
        }
        for message, body in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(
                    (MctsWorkflowError, WorkflowConfigError), message):
                self.chain(body)

    def test_an_archived_net_that_does_not_match_its_model_id_is_refused(self) -> None:
        repository = self.root / "repository"
        (repository / ".git").mkdir(parents=True)
        (repository / "eval/openings").mkdir(parents=True)
        for book in ("development-v2.txt", "holdout-v2.txt"):
            (repository / "eval/openings" / book).write_bytes(
                (REPOSITORY / "eval/openings" / book).read_bytes())
        (repository / "models").mkdir()
        for suffix in (".poe2net", ".json"):
            (repository / "models" / f"{MCTS2_G000}{suffix}").write_bytes(
                (REPOSITORY / "models" / f"{MCTS2_G000}{suffix}").read_bytes())
        recipe = repository / "recipe.toml"
        recipe.write_text(textwrap.dedent(ARCHIVED_CHAIN).format(output="run"),
                          encoding="utf-8")
        config = load_mcts_config(recipe)
        archived = repository / "models" / f"{MCTS2_G000}.poe2net"
        other = (REPOSITORY / "models" / f"{MCTS2_G001}.poe2net").read_bytes()
        archived.write_bytes(other)
        with self.assertRaisesRegex(MctsWorkflowError, "archived net changed"):
            mcts_workflow.parent_net(config, config.generation("g000"))
        with self.assertRaisesRegex(MctsWorkflowError, "does not match its model ID"):
            load_mcts_config(recipe)


BRANCHES = CHAIN + """
    [[generations]]
    name = "g002"
    parent = "g001"
    seed = 3

    [[generations]]
    name = "g003"
    parent = "g002"
    seed = 4

    [[generations]]
    name = "g004"
    parent = "g001"
    seed = 5
"""


class MctsWindowTest(MctsRecipeFixture):
    def earlier(self, config) -> dict[str, list[str]]:
        return {generation.name: [item.name for item in earlier_generations(config, generation)]
                for generation in config.generations}

    def test_a_window_adds_ancestors_this_recipe_trained(self) -> None:
        self.assertEqual(self.earlier(self.chain(BRANCHES)),
                         {"g000": [], "g001": [], "g002": [], "g003": [], "g004": []})
        windowed = self.chain(BRANCHES + "\n[defaults.training]\nwindow = 3\n")
        self.assertEqual(self.earlier(windowed), {
            "g000": [], "g001": ["g000"], "g002": ["g001", "g000"], "g003": ["g002", "g001"],
            "g004": ["g001", "g000"]})
        archived = self.chain(ARCHIVED_CHAIN + "\n[defaults.training]\nwindow = 5\n")
        self.assertEqual(self.earlier(archived), {"g000": [], "g001": ["g000"]})
        lines = self.plan(windowed)
        self.assertIn("  training: mcts-v0, l2 1e-06, 0.0001, 0.01, with the train splits of "
                      "g002, g001", lines)
        self.assertIn("  training: mcts-v0, l2 1e-06, 0.0001, 0.01", lines)
        with self.assertRaisesRegex(MctsWorkflowError, "training is out of range"):
            self.chain(CHAIN + "\n[defaults.training]\nwindow = 0\n")

    def test_a_window_moves_only_the_training_stages_whose_data_it_changes(self) -> None:
        before = stage_fingerprints(self.chain(BRANCHES))
        after = stage_fingerprints(self.chain(BRANCHES + "\n[defaults.training]\nwindow = 3\n"))
        self.assertEqual({stage for stage in before if before[stage] != after[stage]}, {
            f"iteration:{name}:training" for name in ("g001", "g002", "g003", "g004")})
        own = BRANCHES.replace("seed = 4\n",
                               "seed = 4\n    [generations.training]\n    window = 2\n")
        after = stage_fingerprints(self.chain(own))
        self.assertEqual({stage for stage in before if before[stage] != after[stage]},
                         {"iteration:g003:training"})
        wider = stage_fingerprints(self.chain(own.replace("window = 2", "window = 3")))
        self.assertNotEqual(wider["iteration:g003:training"], after["iteration:g003:training"])
        self.assertEqual(stage_fingerprints(self.chain(own.replace("window = 2", "window = 1"))),
                         before)

    def write_training(self, generation, earlier: list[dict[str, str]]) -> None:
        root = reserve_report_directory(generation.training_directory,
                                        mcts_workflow.TRAINING_SCHEMA)
        report = {"schema": mcts_workflow.TRAINING_SCHEMA, "schema_version": 1,
                  "design": "mcts-v0", "features": FEATURES,
                  "settings": {"l2_grid": [1e-6, 1e-4, 1e-2], "max_iterations": 500},
                  "selected_l2": 1e-6, "quantized": {"validation": {}}}
        if earlier:
            report["earlier_features"] = earlier
        complete_json_report(root, mcts_workflow.TRAINING_SCHEMA, report)

    def test_a_training_must_have_read_its_windows_features(self) -> None:
        generation = self.chain().generation("g001")
        earlier = [{"generation": "g000", "manifest_sha256": "c" * 64,
                    "features_sha256": "d" * 64}]
        self.write_training(generation, [])
        authenticate_training(generation, FEATURES, [])
        with self.assertRaisesRegex(MctsWorkflowError, "other earlier generations' features"):
            authenticate_training(generation, FEATURES, earlier)
        shutil.rmtree(generation.training_directory)
        self.write_training(generation, earlier)
        authenticate_training(generation, FEATURES, earlier)
        for other in ([], [{**earlier[0], "features_sha256": "e" * 64}]):
            with self.subTest(other=other), self.assertRaisesRegex(
                    MctsWorkflowError, "other earlier generations' features"):
                authenticate_training(generation, FEATURES, other)


FEATURES = {"manifest_sha256": "a" * 64, "features_sha256": "b" * 64}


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
