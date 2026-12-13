"""Command-line interface for consolidated PoE2 training runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .workflow import (
    Blocked,
    WorkflowError,
    blocked_work,
    describe_not_started,
    handoff_candidate,
    print_plan,
    print_status,
    promote_gate,
    record_comparison,
    run_workflow,
    crash_leftovers,
    validate_existing,
)
from .workflow_config import WorkflowConfigError, load_workflow_config
from . import mcts_workflow
from .workflow_state import StateError
from .workflow_ui import format_duration, is_interactive, paint


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "recipes" / "pilot.toml"


def _human_or_plain(human: str, plain: str, *, stream=sys.stdout) -> None:
    print(human if is_interactive(stream) else plain, file=stream)


def _print_not_started(blocked: list[Blocked]) -> None:
    for line in describe_not_started(blocked):
        _human_or_plain(f"  {paint('■', 'yellow')} {line}", f"training_not_started {line}")


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path,
        default=Path(os.environ.get("TRAIN_CONFIG", DEFAULT_CONFIG)),
        help="strict workflow TOML (default: repository lightweight recipe)",
    )


def _iteration_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", help="configured iteration name")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="poe2-train", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("plan", "print the derived read-only plan"),
        ("validate", "strictly parse and authenticate outputs without writing"),
        ("status", "show read-only run status"),
        ("run", "execute every configured iteration"),
    ):
        command = subparsers.add_parser(name, help=help_text)
        _config_argument(command)
    status = subparsers.choices["status"]
    status.add_argument("--json", action="store_true", help="emit machine-readable status")

    iteration = subparsers.add_parser("iteration", help="execute one named iteration")
    _config_argument(iteration)
    _iteration_argument(iteration)
    iteration.add_argument(
        "--with-dependencies", action="store_true",
        help="execute incomplete earlier iteration dependencies first",
    )

    comparison = subparsers.add_parser("comparison", help="play one named comparison")
    _config_argument(comparison)
    comparison.add_argument("name", help="configured comparison name")
    comparison.add_argument(
        "--with-dependencies", action="store_true",
        help="first execute the iterations that train its models",
    )

    handoff = subparsers.add_parser(
        "handoff", help="preview or install a recorded gate winner as the built-in net")
    _config_argument(handoff)
    _iteration_argument(handoff)
    handoff.add_argument("--apply", action="store_true",
                         help="replace the built-in net file and bump the patch version")

    promote = subparsers.add_parser(
        "promote-gate",
        help="preview or record a local gate in eval/results.csv and archive its model")
    _config_argument(promote)
    _iteration_argument(promote)
    promote.add_argument("--apply", action="store_true",
                         help="append the authenticated ledger row and archive the model")

    record = subparsers.add_parser(
        "record-comparison",
        help="preview or record a finished comparison in eval/results.csv")
    _config_argument(record)
    record.add_argument("name", help="configured comparison name")
    record.add_argument("--apply", action="store_true",
                        help="append the authenticated ledger and comparison-index rows")
    return parser


def _main_mcts(arguments: argparse.Namespace) -> None:
    """Run a command on an MCTS recipe, whose stages and records are its own."""
    config = mcts_workflow.load_mcts_config(arguments.config)
    if arguments.command == "plan":
        mcts_workflow.print_plan(config)
    elif arguments.command == "validate":
        artifacts = mcts_workflow.validate_existing(config)
        _human_or_plain(
            f"{paint('✓', 'green')} config valid  run={config.name}  "
            f"authenticated={len(artifacts)}  path={config.path}",
            f"training_config_valid run={config.name} "
            f"authenticated_artifacts={len(artifacts)} config={config.path}",
        )
        _print_not_started(list(mcts_workflow.blocked_generations(config).values()))
        for leftover in crash_leftovers(config):  # type: ignore[arg-type]
            print(f"unfinished {leftover} from a stopped run; the next run removes it")
    elif arguments.command == "status":
        mcts_workflow.print_status(config, json_output=arguments.json)
    elif arguments.command == "run":
        started = time.perf_counter()
        not_started = mcts_workflow.run_mcts(config)
        elapsed = format_duration(time.perf_counter() - started)
        outcome = "stopped" if not_started else "complete"
        _human_or_plain(
            f"{paint('■', 'yellow') if not_started else paint('✓', 'green')} run "
            f"{outcome}  run={config.name}  elapsed={elapsed}  "
            f"output={config.output_directory}",
            f"training_run_{outcome} run={config.name} elapsed={elapsed} "
            f"output={config.output_directory}",
        )
        _print_not_started(not_started)
    elif arguments.command == "promote-gate":
        result = mcts_workflow.promote_gate(config, arguments.name, apply=arguments.apply)
        print(json.dumps(result, indent=2, sort_keys=True))
    elif arguments.command == "handoff":
        result = mcts_workflow.handoff(config, arguments.name, apply=arguments.apply)
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        raise mcts_workflow.MctsWorkflowError(
            f"an MCTS recipe has no {arguments.command} command: it runs its generations in "
            "order with run, records each gate with promote-gate, and installs a gate winner "
            "with handoff")


def main() -> int:
    parser = build_parser()
    arguments = parser.parse_args()
    try:
        if mcts_workflow.is_mcts_recipe(arguments.config):
            _main_mcts(arguments)
            return 0
        config = load_workflow_config(arguments.config)
        if arguments.command == "plan":
            print_plan(config)
        elif arguments.command == "validate":
            artifacts = validate_existing(config)
            _human_or_plain(
                f"{paint('✓', 'green')} config valid  run={config.name}  "
                f"authenticated={len(artifacts)}  path={config.path}",
                f"training_config_valid run={config.name} "
                f"authenticated_artifacts={len(artifacts)} config={config.path}",
            )
            _print_not_started(blocked_work(config))
            for leftover in crash_leftovers(config):
                print(f"unfinished {leftover} from a stopped run; the next run removes it")
        elif arguments.command == "status":
            print_status(config, json_output=arguments.json)
        elif arguments.command == "run":
            started = time.perf_counter()
            not_started = run_workflow(config)
            elapsed = format_duration(time.perf_counter() - started)
            outcome = "stopped" if not_started else "complete"
            _human_or_plain(
                f"{paint('■', 'yellow') if not_started else paint('✓', 'green')} run "
                f"{outcome}  run={config.name}  elapsed={elapsed}  "
                f"output={config.output_directory}",
                f"training_run_{outcome} run={config.name} elapsed={elapsed} "
                f"output={config.output_directory}",
            )
            _print_not_started(not_started)
        elif arguments.command == "iteration":
            started = time.perf_counter()
            run_workflow(config, iteration_name=arguments.name,
                         with_dependencies=arguments.with_dependencies)
            elapsed = format_duration(time.perf_counter() - started)
            _human_or_plain(
                f"{paint('✓', 'green')} iteration complete  run={config.name}  "
                f"iteration={arguments.name}  elapsed={elapsed}",
                f"training_iteration_complete run={config.name} "
                f"iteration={arguments.name} elapsed={elapsed}",
            )
        elif arguments.command == "comparison":
            started = time.perf_counter()
            run_workflow(config, comparison_name=arguments.name,
                         with_dependencies=arguments.with_dependencies)
            elapsed = format_duration(time.perf_counter() - started)
            _human_or_plain(
                f"{paint('✓', 'green')} comparison complete  run={config.name}  "
                f"comparison={arguments.name}  elapsed={elapsed}",
                f"training_comparison_complete run={config.name} "
                f"comparison={arguments.name} elapsed={elapsed}",
            )
        elif arguments.command == "record-comparison":
            result = record_comparison(config, arguments.name, apply=arguments.apply)
            print(json.dumps(result, indent=2, sort_keys=True))
        elif arguments.command == "handoff":
            result = handoff_candidate(config, arguments.name, apply=arguments.apply)
            print(json.dumps(result, indent=2, sort_keys=True))
        elif arguments.command == "promote-gate":
            result = promote_gate(config, arguments.name, apply=arguments.apply)
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            parser.error(f"unknown command: {arguments.command}")
    except (WorkflowConfigError, WorkflowError, StateError,
            OSError, RuntimeError, ValueError) as error:
        _human_or_plain(
            f"{paint('✗', 'red', stream=sys.stderr)} poe2-train "
            f"{arguments.command} failed: {error}",
            f"poe2-train {arguments.command} failed: {error}", stream=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
