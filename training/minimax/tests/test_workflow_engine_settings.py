from __future__ import annotations

import io
import os
import unittest
from unittest import mock

from test_workflow_comparisons import COMPARISONS
from test_workflow_generations import CHAIN, DEFAULTS, ChainFixture
from poe2_training.workflow import (
    WorkflowError,
    print_plan,
    run_workflow,
    validate_existing,
)
from poe2_training.workflow_config import (
    CANDIDATE_ENGINE_ARGS,
    WorkflowConfigError,
    stage_fingerprints,
    table_bytes,
)


def _gate_defaults(settings: str) -> str:
    """Return the chain's defaults with settings added to its [defaults.engine_gate]."""
    return DEFAULTS + settings + "\n"


class EngineSettingsConfigTest(ChainFixture):
    def test_a_recipe_naming_the_defaults_is_the_recipe_naming_neither(self) -> None:
        plain = self._chain(CHAIN + COMPARISONS)
        named = self._chain(CHAIN + COMPARISONS, name="named.toml",
                            defaults=_gate_defaults("engine_threads = 1\nengine_hash_mb = 64"))
        self.assertEqual(stage_fingerprints(named), stage_fingerprints(plain))
        self.assertEqual(named.iterations, plain.iterations)
        self.assertEqual(named.comparisons, plain.comparisons)
        for match in (*(item.engine_gate for item in plain.iterations), *plain.comparisons):
            self.assertEqual((match.new_engine_args, match.base_engine_args),
                             (CANDIDATE_ENGINE_ARGS, CANDIDATE_ENGINE_ARGS))
            self.assertEqual((match.engine_threads, match.engine_hash_mb), (1, 64))

    def test_settings_become_arguments_of_both_engines_in_gates_and_comparisons(self) -> None:
        body = CHAIN.replace(
            "[generations.source]\nsearch_weight = 60",
            "[generations.source]\nsearch_weight = 60\n[generations.engine_gate]\nengine_threads = 2")
        config = self._chain(body + COMPARISONS,
                             defaults=_gate_defaults("engine_threads = 4\nengine_hash_mb = 256"))
        expected = {
            "g001": "--evaluator pattern-gain --threads 4 --hash-mb 256",
            "g002": "--evaluator pattern-gain --threads 2 --hash-mb 256",
        }
        for name, arguments in expected.items():
            gate = config.iteration(name).engine_gate
            self.assertEqual((gate.new_engine_args, gate.base_engine_args), (arguments, arguments))
        self.assertEqual(config.iteration("g002").engine_gate.engine_threads, 2)
        comparison = config.comparison("latest")
        self.assertEqual((comparison.engine_threads, comparison.engine_hash_mb), (4, 256))
        self.assertEqual(comparison.base_engine_args, expected["g001"])

        # A child's stages name its parent's gate fingerprint, so they change with it; the first
        # generation's stages before its gate do not.
        plain = stage_fingerprints(self._chain(CHAIN + COMPARISONS, name="plain.toml"))
        changed = {stage for stage, value in stage_fingerprints(config).items()
                   if plain[stage] != value}
        self.assertLessEqual({
            *(f"iteration:{name}:engine-gate" for name in ("g001", "g002", "g003")),
            *(f"comparison:{name}:match" for name in ("g002-vs-g000", "g001-vs-g000", "latest")),
        }, changed)
        self.assertFalse({stage for stage in changed if stage.startswith(
            ("dataset:g001:", "iteration:g001:training", "iteration:g001:sealed",
             "iteration:g001:candidate"))})

    def test_a_setting_that_differs_alone_is_the_only_argument_added(self) -> None:
        for settings, arguments in (("engine_threads = 2", "--evaluator pattern-gain --threads 2"),
                                    ("engine_hash_mb = 128",
                                     "--evaluator pattern-gain --hash-mb 128")):
            with self.subTest(settings=settings):
                config = self._chain(name=f"{settings.split()[0]}.toml",
                                     defaults=_gate_defaults(settings))
                self.assertEqual(config.iteration("g001").engine_gate.new_engine_args, arguments)

    def test_engine_settings_are_checked(self) -> None:
        cases = [
            ("engine_threads = 0", "engine_threads is outside 1..256"),
            ("engine_threads = 257", "engine_threads is outside 1..256"),
            ('engine_threads = "2"', "engine_threads must be an integer"),
            ("engine_hash_mb = 0", "engine_hash_mb is outside 1..max"),
            ('base_engine_args = "--evaluator pattern-gain --threads 2"',
             "base_engine_args cannot pass --threads; set engine_threads"),
            ('base_engine_args = "--hash-mb 16"',
             "base_engine_args cannot pass --hash-mb; set engine_hash_mb"),
        ]
        for index, (settings, message) in enumerate(cases):
            with self.subTest(settings=settings), \
                    self.assertRaisesRegex(WorkflowConfigError, message):
                self._chain(name=f"bad-{index}.toml", defaults=_gate_defaults(settings))
        with self.assertRaisesRegex(WorkflowConfigError, "engine_threads is outside 1..256"):
            self._chain(CHAIN + '[[comparisons]]\nnew = "g001"\nbase = "g000"\n'
                        'engine_threads = 257\n', name="bad-comparison.toml")

    def test_table_bytes_are_the_largest_power_of_two_of_buckets_within_the_size(self) -> None:
        self.assertEqual(table_bytes(64), 64 << 20)
        self.assertEqual(table_bytes(100), 64 << 20)
        self.assertEqual(table_bytes(1), 1 << 20)

    def test_plan_names_the_engine_settings_only_when_they_differ(self) -> None:
        def plan(config) -> str:
            output = io.StringIO()
            with mock.patch("sys.stdout", output):
                print_plan(config)
            return output.getvalue()

        self.assertNotIn("engines:", plan(self._chain(CHAIN + COMPARISONS)))
        lines = plan(self._chain(CHAIN + COMPARISONS, name="threads.toml",
                                 defaults=_gate_defaults("engine_threads = 4"))).splitlines()
        self.assertEqual(lines.count("  engines: 4 threads and a 64 MiB table each"), 6)


class MatchResourceTest(ChainFixture):
    def test_validate_and_run_refuse_more_threads_than_logical_processors(self) -> None:
        config = self._chain(CHAIN + COMPARISONS,
                             defaults=_gate_defaults("workers = 6\nengine_threads = 2"))
        message = (r"iteration g001's engine gate searches on 12 threads at once \(6 workers x "
                   r"engine_threads 2\), but this machine has 8 logical processors")
        with mock.patch("poe2_training.workflow.os.cpu_count", return_value=8):
            with self.assertRaisesRegex(WorkflowError, message):
                validate_existing(config)
            with self.assertRaisesRegex(WorkflowError, message):
                run_workflow(config)
        self.assertFalse(config.output_directory.exists())
        with mock.patch("poe2_training.workflow.os.cpu_count", return_value=12):
            self.assertEqual(validate_existing(config), {})

    def test_a_comparison_is_checked_with_its_own_settings(self) -> None:
        config = self._chain(CHAIN + '[[comparisons]]\nnew = "g001"\nbase = "g000"\n'
                             "workers = 3\nengine_threads = 4\n")
        with mock.patch("poe2_training.workflow.os.cpu_count", return_value=8), \
                self.assertRaisesRegex(WorkflowError,
                                       "comparison g001-vs-g000 searches on 12 threads"):
            run_workflow(config, comparison_name="g001-vs-g000", with_dependencies=True)

    def test_validate_and_run_refuse_tables_beyond_the_memory_limit(self) -> None:
        config = self._chain(CHAIN, defaults=_gate_defaults("workers = 2\nengine_hash_mb = 512"))
        message = (r"iteration g001's engine gate keeps 2.0 GiB of tables \(2 engines x 2 workers "
                   r"x engine_hash_mb 512\), more than the workflow's memory limit of 1.5 GiB")
        with mock.patch.dict(os.environ, {"POE2_TRAINING_MEMORY_LIMIT": "1536M"}):
            with self.assertRaisesRegex(WorkflowError, message):
                validate_existing(config)
            with self.assertRaisesRegex(WorkflowError, message):
                run_workflow(config)
        with mock.patch.dict(os.environ, {"POE2_TRAINING_MEMORY_LIMIT": "2G"}):
            self.assertEqual(validate_existing(config), {})
        with mock.patch.dict(os.environ, {"POE2_TRAINING_MEMORY_LIMIT": "off"}):
            self.assertEqual(validate_existing(config), {})


if __name__ == "__main__":
    unittest.main()
