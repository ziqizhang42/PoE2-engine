"""MCTS training runs: self-play, training, candidate checks, gates, and promotion.

A recipe whose [run] names engine = "mcts" is an MCTS run (docs/mcts-training.md). Its
generations each play self-play games with their parent, train an mcts-v0 net on them, check it,
and gate it against the parent. The commands, the run folder's state, crash recovery, and the
ledger are those of minimax's runs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .mcts_net import (
    CELL_COUNT,
    LARGEST_SELFPLAY_HANDICAP_HALF_POINTS,
    MCTS_DESIGNS,
    MCTS_V0_DESIGN,
    NNUE_DESIGNS,
    PLAYER_TWO_HANDICAP_HALF_POINTS,
    RESIDUAL_DESIGNS,
    MctsNetFile,
    decode_mcts_net,
    read_mcts_net,
)
from .net_file import FILE_SUFFIX, NetFileError
from .packaged_nets import (
    MCTS_NET_SEARCHES_PATH,
    MCTS_PACKAGED_NETS_PATH,
    PackagedNetsError,
    mcts_packaged_row,
    net_search_moves,
    packaged_nets,
    recorded_net_search,
    search_mcts_net,
    with_net_search,
    with_packaged_row,
)
from .shared import (
    atomic_write_bytes,
    complete_json_report,
    find_repository_root,
    open_json_report,
    reserve_report_directory,
    sha256_file,
)
from .workflow import (
    EARLIER_LEDGER_HANDICAP_HALF_POINTS,
    LEDGER_HANDICAP_COLUMN,
    PROJECT_FILE,
    Blocked,
    WorkflowError,
    WorkflowRunner,
    _append_ledger_row,
    _engine_at_commit,
    _evaluator_run,
    _games_and_score,
    _interruptions_as_keyboard,
    _master_ledger_has_run,
    _master_ledger_path,
    _next_patch_version,
    _path_state,
    _preview_ledger_row,
    _read_tracked_text,
    _run_artifacts,
    _verified_ledger_row,
    recover_after_crash,
    require_clean_committed,
    run_lock,
)
from .workflow_adapters import (
    _authenticate_build_artifacts,
    _authenticate_match_run,
    _authenticate_shared_build,
    data_build_directory,
    match_command,
)
from .workflow_config import (
    LARGEST_HANDICAP_HALF_POINTS,
    MODEL_ARCHIVE_DIRECTORY,
    MODEL_ID_PATTERN,
    RECIPE_HANDICAP_HALF_POINTS,
    MatchConfig,
    WorkflowConfigError,
    fingerprint,
    book_handicap_mismatch,
    match_settings,
    rendered_paths,
)
from .workflow_state import RunState, StateError, now_utc

ENGINE = "mcts"
MCTS_BINARY = "mcts/poe2_mcts"
PLAYOUTS = "playouts"
# How a gate plays the playouts parent: poe2_mcts searches with its built-in net by default.
PLAYOUTS_ENGINE_ARGUMENTS = "--selection ucb1 --value playout"
# Gates recorded while random playouts were still poe2_mcts's default, which passed it no
# arguments; their records keep that.
_PLAYOUTS_GATES_WITHOUT_ARGUMENTS = frozenset({("mcts1", "g000"), ("mcts2", "g000")})
BUILT_IN_NET_PATH = Path("engines/mcts/nets/default.poe2net")
GATE_KIND = "mcts-training-gate"
CANDIDATE_SCHEMA = "poe2-mcts-candidate"
GATE_SCHEMA = "poe2-mcts-engine-gate"
TRAINING_SCHEMA = "poe2-mcts-training"
ARCHIVE_SCHEMA = "poe2-archived-mcts-model"
INDEX_PATH = MODEL_ARCHIVE_DIRECTORY / "mcts-index.csv"
INDEX_HEADER = (
    "created_at_utc", "run", "generation", "net_id", "base", "base_net_id",
    "sequential_decision", "games", "score_percent", "normalized_elo", "test_policy_cross_entropy",
    "test_top_move_agreement", "test_value_log_loss", "gate_run_id", "net_sha256", "teacher",
    "selfplay_games", "simulations", "puct", "opening_book", "handicap_half_points",
)
# Rows recorded before matches had handicaps lack the last column; they were played to 5.5 points.
EARLIER_INDEX_HEADER = INDEX_HEADER[:-1]
CHUNK_TYPE = "poe2-mcts-selfplay-chunk"
CORPUS_TYPE = "poe2-mcts-selfplay"
FEATURES_TYPE = "poe2-mcts-features"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


class MctsWorkflowError(WorkflowError):
    """Raised when an MCTS recipe or run is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MctsWorkflowError(message)


# Who plays self-play's start plies: minimax's position-source mix, the default, or engines.
START_MIXES = ("position-sources", "engines")
_START_MIX_DESCRIPTIONS = {
    "position-sources": "minimax's position-source mix",
    "engines": "the engines' mix (80% fast MCTS, 7.5% minimax, 5% pattern-gain, 5% random "
               "playouts, 2.5% random moves)",
}
_START_SOURCES = ("fast MCTS", "minimax", "pattern-gain", "random playouts", "random moves")
DEFAULT_START_SOURCE_WEIGHTS = (800, 75, 50, 50, 25)
LARGEST_START_SOURCE_WEIGHT_SUM = 1_000_000
# The visits a full search's move is drawn from: the recorded target, or all of them.
MOVE_VISITS = ("target", "raw")
# Which positions from temperature_plies on draw their move with late_temperature.
LATE_TEMPERATURE_POSITIONS = ("all", "close")


@dataclass(frozen=True)
class SelfplaySettings:
    games: int = 10000
    simulations: int = 2000
    temperature_plies: int = 12
    workers: int = 6
    chunk_games: int = 1000
    tree_mb: int = 64
    # Each game's handicap, drawn uniformly from this range of half-points for the game.
    handicap_min_half_points: int = PLAYER_TWO_HANDICAP_HALF_POINTS
    handicap_max_half_points: int = PLAYER_TWO_HANDICAP_HALF_POINTS
    # Each game first plays unrecorded moves, as many as a draw from 0 through this gives, by a
    # player of the start mix (docs/mcts-data.md, Games).
    start_plies: int = 0
    # Who plays the start plies: minimax's position sources, or engines.
    start_mix: str = START_MIXES[0]
    # With a percent above 0, that share of games draws its handicap from the core, a range within
    # the one above, and the rest from the handicaps outside it.
    handicap_core_min_half_points: int = 0
    handicap_core_max_half_points: int = 0
    handicap_core_percent: int = 0
    # Playout cap randomization: with fast_simulations above 0, a move is a recorded full search of
    # `simulations` with the chance for a close or a decided position, and otherwise an unrecorded
    # fast search (docs/mcts-data.md, Playout caps).
    fast_simulations: int = 0
    full_search_percent_close: int = 50
    full_search_percent_decided: int = 10
    decided_root_value: float = 0.15
    fast_temperature: float = 1.0
    # Root exploration of full searches (docs/mcts-data.md, Root exploration); each off at 0, or
    # unset.
    root_noise_weight: float = 0.0
    root_noise_alpha: float = 10.83
    forced_playouts: float = 0.0
    root_first_play_reduction: float | None = None
    # The engines' start mix: the weights of its sources, and the fast search's simulations (0
    # draws its moves from the net's policy), temperature, root noise, and root first-play
    # reduction (docs/mcts-data.md, Games).
    start_source_weights: tuple[int, ...] = DEFAULT_START_SOURCE_WEIGHTS
    start_search_simulations: int = 200
    start_search_temperature: float = 1.2
    start_search_noise_weight: float = 0.0
    start_search_first_play_reduction: float | None = None
    # Full searches' moves from their raw visits, and a temperature, decaying with a half-life,
    # for every move from temperature_plies on (docs/mcts-data.md, Temperature).
    move_visits: str = MOVE_VISITS[0]
    late_temperature: float = 0.0
    late_temperature_halflife: float = 0.0
    late_temperature_positions: str = LATE_TEMPERATURE_POSITIONS[0]

    @property
    def draws_handicaps(self) -> bool:
        """Whether the games are played to other handicaps than 5.5 points, as no corpus was
        before self-play drew handicaps."""
        return (self.handicap_min_half_points, self.handicap_max_half_points) != (
            PLAYER_TWO_HANDICAP_HALF_POINTS, PLAYER_TWO_HANDICAP_HALF_POINTS)

    def optional_groups(self) -> tuple[tuple[tuple[str, ...], bool], ...]:
        """Return the settings added after start plies, in groups led by the setting that turns
        the group on, each with whether it is on. A group that is off is absent from records,
        fingerprints, commands, and corpora."""
        return (
            (("start_mix",), self.start_mix != START_MIXES[0]),
            (("handicap_core_percent", "handicap_core_min_half_points",
              "handicap_core_max_half_points"), self.handicap_core_percent > 0),
            (("fast_simulations", "full_search_percent_close",
              "full_search_percent_decided"), self.fast_simulations > 0),
            (("decided_root_value",), self.fast_simulations > 0 or
             self.late_temperature_positions != LATE_TEMPERATURE_POSITIONS[0]),
            (("fast_temperature",), self.fast_simulations > 0),
            (("root_noise_weight",), self.root_noise_weight > 0.0),
            (("root_noise_alpha",), self.root_noise_weight > 0.0 or
             self.start_search_noise_weight > 0.0),
            (("forced_playouts",), self.forced_playouts > 0.0),
            (("root_first_play_reduction",), self.root_first_play_reduction is not None),
            (("start_source_weights",),
             self.start_source_weights != DEFAULT_START_SOURCE_WEIGHTS),
            (("start_search_simulations",), self.start_search_simulations != 200),
            (("start_search_temperature",), self.start_search_temperature != 1.2),
            (("start_search_noise_weight",), self.start_search_noise_weight > 0.0),
            (("start_search_first_play_reduction",),
             self.start_search_first_play_reduction is not None),
            (("move_visits",), self.move_visits != MOVE_VISITS[0]),
            (("late_temperature",), self.late_temperature > 0.0),
            (("late_temperature_halflife",), self.late_temperature_halflife > 0.0),
            (("late_temperature_positions",),
             self.late_temperature_positions != LATE_TEMPERATURE_POSITIONS[0]),
        )

    @property
    def explores_root(self) -> bool:
        """Whether full searches explore their root."""
        return (self.root_noise_weight > 0.0 or self.forced_playouts > 0.0 or
                self.root_first_play_reduction is not None)

    @property
    def start_search_needs_net(self) -> bool:
        """Whether the start mix's fast search explores its root or reads the net's policy."""
        return (self.start_search_noise_weight > 0.0 or
                self.start_search_first_play_reduction is not None or
                self.start_search_simulations == 0)

    @property
    def changes_start_mix(self) -> bool:
        """Whether the engines' start mix differs from its defaults."""
        return (self.start_source_weights != DEFAULT_START_SOURCE_WEIGHTS or
                self.start_search_simulations != 200 or self.start_search_temperature != 1.2 or
                self.start_search_noise_weight > 0.0 or
                self.start_search_first_play_reduction is not None)


@dataclass(frozen=True)
class SearchSettings:
    """How a net searches, in self-play and in gates: PUCT with the net's priors and values, or
    UCB1 with the net's values."""

    puct: float = 1.0
    first_play_reduction: float = 0.0
    selection: str = "puct"
    exploration: float = 0.5
    match_first_play_reduction: float | None = None
    match_policy_temperature: float | None = None

    def for_selfplay(self) -> SearchSettings:
        """Keep the teacher independent of the settings used to play and check candidates."""
        return replace(self, match_first_play_reduction=None, match_policy_temperature=None)


@dataclass(frozen=True)
class TrainingSettings:
    l2: tuple[float, ...] = (1e-6, 1e-4, 1e-2)
    max_iterations: int = 500
    threads: int = 8
    design: str = MCTS_V0_DESIGN
    # The generation's own games and those of up to window - 1 ancestors this recipe trained.
    window: int = 1
    # NNUE value training settings (mcts-v3 onward).
    value_epochs: int = 25
    value_batch_size: int = 4096
    value_lr: float = 3e-3
    value_weight_decay: tuple[float, ...] = (3e-4,)
    value_seed: int = 0
    value_root_weight: float = 0.0
    value_weighting: str = "count"
    device: str = "auto"
    policy_weighting: str = "count"
    freeze_parent_value: bool = False


# Settings added after the first run. Records and fingerprints hold one only when it differs from
# its default, so that a recipe that names none keeps its fingerprints and commands.
_LATER_SEARCH_SETTINGS = ("selection", "exploration", "match_first_play_reduction",
                          "match_policy_temperature")
_V3_TRAINING_SETTINGS = ("value_epochs", "value_batch_size", "value_lr", "value_weight_decay",
                         "value_seed", "value_root_weight", "value_weighting", "device")
_LATER_TRAINING_SETTINGS = ("design", *_V3_TRAINING_SETTINGS, "policy_weighting",
                            "freeze_parent_value")


def _recorded(settings: Any, later: tuple[str, ...]) -> dict[str, Any]:
    defaults = type(settings)()
    return {key: value for key, value in asdict(settings).items()
            if key not in later or value != getattr(defaults, key)}


def selfplay_record(selfplay: SelfplaySettings) -> dict[str, Any]:
    """Return self-play's settings as fingerprints and records hold them; the handicap range only
    when it is not 5.5 points and start plies only when there are some, so that a recipe that
    names neither keeps its fingerprints."""
    record = asdict(selfplay)
    if not selfplay.draws_handicaps:
        del record["handicap_min_half_points"], record["handicap_max_half_points"]
    if not selfplay.start_plies:
        del record["start_plies"]
    for keys, enabled in selfplay.optional_groups():
        if not enabled:
            for key in keys:
                del record[key]
    return record


def search_record(search: SearchSettings) -> dict[str, Any]:
    """Return a search's settings as fingerprints and records hold them."""
    return _recorded(search, _LATER_SEARCH_SETTINGS)


def training_record(training: TrainingSettings) -> dict[str, Any]:
    """Return a training's settings as fingerprints and records hold them, without the window:
    the training stage names the generations it adds instead, so a window that adds none, as for
    a generation taught by playouts or an archived net, keeps its fingerprint."""
    record = _recorded(training, _LATER_TRAINING_SETTINGS)
    del record["window"]
    return record


@dataclass(frozen=True)
class CandidateSettings:
    samples: int = 2048
    benchmark_iterations: int = 100
    search_positions: int = 16
    search_nodes: int = 2000
    opening_book: Path = Path("eval/openings/development-v2.txt")


@dataclass(frozen=True)
class ArchivedNet:
    """An MCTS net archived under models/ that a recipe names in [models], to be a parent."""

    name: str
    model_id: str
    path: Path
    sha256: str
    net_name: str
    design: str


@dataclass(frozen=True)
class Generation:
    name: str
    parent: str
    seed: int
    selfplay: SelfplaySettings
    search: SearchSettings
    training: TrainingSettings
    candidate: CandidateSettings
    gate: MatchConfig
    dataset_root: Path
    root: Path
    archived_parent: ArchivedNet | None = None

    @property
    def taught_by_playouts(self) -> bool:
        return self.parent == PLAYOUTS

    @property
    def chunks_directory(self) -> Path:
        return self.dataset_root / "chunks"

    @property
    def corpus_directory(self) -> Path:
        return self.dataset_root / "corpus"

    @property
    def features_directory(self) -> Path:
        return self.dataset_root / "features"

    @property
    def training_directory(self) -> Path:
        return self.root / "training"

    @property
    def candidate_directory(self) -> Path:
        return self.root / "candidate"

    @property
    def gate_directory(self) -> Path:
        return self.root / "engine-gate"

    @property
    def net_path(self) -> Path:
        return self.candidate_directory / f"net{FILE_SUFFIX}"

    def chunk_ranges(self) -> list[tuple[int, int]]:
        step = self.selfplay.chunk_games
        return [(begin, min(begin + step, self.selfplay.games))
                for begin in range(0, self.selfplay.games, step)]

    def chunk_path(self, begin: int, end: int) -> Path:
        return self.chunks_directory / f"chunk-{begin:09d}-{end:09d}"


@dataclass(frozen=True)
class MctsConfig:
    path: Path
    contents: bytes
    digest: str
    repository: Path
    name: str
    output_directory: Path
    build_preset: str
    generations: tuple[Generation, ...]
    # Minimax's shared helpers look for these; an MCTS run has no comparisons.
    comparisons: tuple[Any, ...] = field(default=())
    label_concurrency: int | None = None

    @property
    def iterations(self) -> tuple[Generation, ...]:
        return self.generations

    def recorded_path(self, path: Path) -> str:
        try:
            return path.relative_to(self.repository).as_posix()
        except ValueError:
            return str(path)

    def generation(self, name: str) -> Generation:
        for generation in self.generations:
            if generation.name == name:
                return generation
        raise MctsWorkflowError(f"unknown generation: {name}")


def is_mcts_recipe(path: Path) -> bool:
    """Return whether a recipe's [run] table names the MCTS engine."""
    try:
        document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    run = document.get("run")
    return isinstance(run, dict) and run.get("engine") == ENGINE


def _table(value: Any, field_name: str) -> dict[str, Any]:
    _require(isinstance(value, dict), f"{field_name} must be a table")
    return value


def _settings(cls: type, table: dict[str, Any], field_name: str) -> Any:
    """Build a settings dataclass from a table, checking each key's type against the default."""
    defaults = cls()
    known = {item for item in asdict(defaults)}
    unknown = sorted(set(table) - known)
    _require(not unknown, f"{field_name} has unknown keys: {', '.join(unknown)}")
    values: dict[str, Any] = {}
    for name, value in table.items():
        default = getattr(defaults, name)
        label = f"{field_name}.{name}"
        if isinstance(default, bool):
            _require(isinstance(value, bool), f"{label} must be a boolean")
        elif isinstance(default, int):
            _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                     f"{label} must be a non-negative integer")
        elif isinstance(default, float):
            _require(isinstance(value, (int, float)) and not isinstance(value, bool) and
                     math.isfinite(float(value)) and float(value) >= 0.0,
                     f"{label} must be a non-negative number")
            value = float(value)
        elif isinstance(default, tuple) and all(isinstance(item, int) for item in default):
            _require(isinstance(value, list) and len(value) == len(default) and all(
                isinstance(item, int) and not isinstance(item, bool) and item >= 0
                for item in value),
                f"{label} must be a list of {len(default)} non-negative integers")
            value = tuple(value)
        elif isinstance(default, str):
            _require(isinstance(value, str), f"{label} must be a string")
        elif isinstance(default, tuple):
            _require(isinstance(value, list) and value and all(
                isinstance(item, (int, float)) and not isinstance(item, bool) and
                math.isfinite(float(item)) and float(item) >= 0.0 for item in value),
                f"{label} must be a list of non-negative numbers")
            value = tuple(float(item) for item in value)
        elif isinstance(default, Path):
            _require(isinstance(value, str) and bool(value), f"{label} must be a path")
            value = Path(value)
        elif default is None:
            _require(isinstance(value, (int, float)) and not isinstance(value, bool) and
                     math.isfinite(float(value)) and float(value) >= 0.0,
                     f"{label} must be a non-negative number")
            value = float(value)
        values[name] = value
    return replace(defaults, **values)


def _check_optional_selfplay(selfplay: SelfplaySettings, label: str) -> None:
    defaults = SelfplaySettings()
    _require(selfplay.decided_root_value == defaults.decided_root_value or
             selfplay.fast_simulations > 0 or
             selfplay.late_temperature_positions != LATE_TEMPERATURE_POSITIONS[0],
             f"{label} sets decided_root_value without fast_simulations or "
             "late_temperature_positions")
    _require(selfplay.root_noise_alpha == defaults.root_noise_alpha or
             selfplay.root_noise_weight > 0.0 or selfplay.start_search_noise_weight > 0.0,
             f"{label} sets root_noise_alpha without root_noise_weight or "
             "start_search_noise_weight")
    for keys, enabled in selfplay.optional_groups():
        unused = [key for key in keys if getattr(selfplay, key) != getattr(defaults, key)]
        _require(enabled or not unused, f"{label} sets {', '.join(unused)} without {keys[0]}")
    _require(selfplay.start_mix in START_MIXES,
             f"{label}.start_mix must be one of {', '.join(START_MIXES)}")
    _require(selfplay.start_mix == START_MIXES[0] or selfplay.start_plies > 0,
             f"{label}.start_mix {selfplay.start_mix} needs start_plies")
    if selfplay.handicap_core_percent:
        core = (selfplay.handicap_core_min_half_points, selfplay.handicap_core_max_half_points)
        whole = (selfplay.handicap_min_half_points, selfplay.handicap_max_half_points)
        _require(selfplay.handicap_core_percent <= 100 and
                 whole[0] <= core[0] <= core[1] <= whole[1] and
                 (selfplay.handicap_core_percent == 100 or core != whole),
                 f"{label} handicap core must be a range within the handicaps, drawn for 1 to 100 "
                 "percent of games, with handicaps outside it for the rest")
    _require(selfplay.full_search_percent_close <= 100 and
             selfplay.full_search_percent_decided <= 100 and
             selfplay.decided_root_value <= 0.5 and selfplay.fast_temperature > 0.0 and
             selfplay.fast_simulations < 1 << 32,
             f"{label} playout cap settings are out of range")
    _require(selfplay.root_noise_weight <= 1.0 and selfplay.root_noise_alpha > 0.0 and
             (selfplay.root_first_play_reduction or 0.0) <= 1.0,
             f"{label} root exploration settings are out of range")
    _require(selfplay.start_mix == "engines" or not selfplay.changes_start_mix,
             f"{label} start source and start search settings need start_mix engines")
    _require(0 < sum(selfplay.start_source_weights) <= LARGEST_START_SOURCE_WEIGHT_SUM,
             f"{label}.start_source_weights must sum to 1 to {LARGEST_START_SOURCE_WEIGHT_SUM}")
    _require(selfplay.start_search_simulations < 1 << 32 and
             selfplay.start_search_temperature > 0.0 and
             selfplay.start_search_noise_weight <= 1.0 and
             (selfplay.start_search_first_play_reduction or 0.0) <= 1.0,
             f"{label} start search settings are out of range")
    _require(selfplay.start_search_simulations > 0 or (
                 selfplay.start_search_noise_weight == 0.0 and
                 selfplay.start_search_first_play_reduction is None),
             f"{label} start moves drawn from the policy take no start search exploration")
    _require(selfplay.move_visits in MOVE_VISITS,
             f"{label}.move_visits must be one of {', '.join(MOVE_VISITS)}")
    _require(selfplay.late_temperature_halflife == 0.0 or selfplay.late_temperature > 0.0,
             f"{label} sets late_temperature_halflife without late_temperature")
    _require(selfplay.late_temperature_positions in LATE_TEMPERATURE_POSITIONS,
             f"{label}.late_temperature_positions must be one of "
             f"{', '.join(LATE_TEMPERATURE_POSITIONS)}")
    _require(selfplay.late_temperature_positions == LATE_TEMPERATURE_POSITIONS[0] or
             selfplay.late_temperature > 0.0,
             f"{label} sets late_temperature_positions without late_temperature")


def _merged(defaults: dict[str, Any], generation: dict[str, Any], name: str) -> dict[str, Any]:
    merged = dict(_table(defaults.get(name, {}), f"defaults.{name}"))
    merged.update(_table(generation.get(name, {}), f"generations.{name}"))
    return merged


def _repository_path(repository: Path, value: Path, label: str) -> Path:
    resolved = (value if value.is_absolute() else repository / value).resolve()
    _require(resolved.is_file(), f"{label} is not a file: {resolved}")
    return resolved


def _engine_arguments(search: SearchSettings) -> str:
    if search.selection == "ucb1":
        return f"--selection ucb1 --value net --exploration {search.exploration!r}"
    arguments = f"--selection puct --value net --puct {search.puct!r}"
    if search.match_first_play_reduction is not None:
        arguments += f" --first-play-reduction {search.match_first_play_reduction!r}"
    elif search.first_play_reduction:
        arguments += f" --first-play-reduction {search.first_play_reduction!r}"
    if search.match_policy_temperature is not None:
        arguments += f" --policy-temperature {search.match_policy_temperature!r}"
    return arguments


_GATE_KEYS = {"opening_book", "games", "workers", "timeout_ms", "go_movetime_ms", "opening_seed",
              "sequential_stop", "sequential_null", "sequential_alt", "sequential_alpha",
              "sequential_beta", "handicap_half_points"}


def _playouts_engine_arguments(run: str, generation: str) -> str:
    if (run, generation) in _PLAYOUTS_GATES_WITHOUT_ARGUMENTS:
        return ""
    return PLAYOUTS_ENGINE_ARGUMENTS


def _gate(repository: Path, table: dict[str, Any], search: SearchSettings, parent: str,
          field_name: str, playouts_arguments: str) -> MatchConfig:
    unknown = sorted(set(table) - _GATE_KEYS)
    _require(not unknown, f"{field_name} has unknown keys: {', '.join(unknown)}")
    values: dict[str, Any] = {}
    for name, value in table.items():
        if name == "opening_book":
            _require(isinstance(value, str), f"{field_name}.opening_book must be a path")
            values[name] = _repository_path(repository, Path(value), f"{field_name}.opening_book")
        elif name == "sequential_stop":
            _require(isinstance(value, bool), f"{field_name}.{name} must be a boolean")
            values[name] = value
        elif name == "handicap_half_points":
            _require(isinstance(value, int) and not isinstance(value, bool) and
                     0 <= value <= LARGEST_HANDICAP_HALF_POINTS,
                     f"{field_name}.{name} must be an integer from 0 through "
                     f"{LARGEST_HANDICAP_HALF_POINTS}")
            values[name] = value
        elif name.startswith("sequential_"):
            _require(isinstance(value, (int, float)) and not isinstance(value, bool),
                     f"{field_name}.{name} must be a number")
            values[name] = float(value)
        else:
            _require(isinstance(value, int) and not isinstance(value, bool) and value > 0,
                     f"{field_name}.{name} must be a positive integer")
            values[name] = value
    # The owner's gate settings for MCTS (2026-12-09): 6 workers, on the holdout book.
    values.setdefault("workers", 6)
    values.setdefault("opening_book", _repository_path(
        repository, Path("eval/openings/holdout-v2.txt"), f"{field_name}.opening_book"))
    _require(values["opening_book"].is_file(),
             f"{field_name}.opening_book is not a file: {values['opening_book']}")
    mismatch = book_handicap_mismatch(
        values["opening_book"], values.get("handicap_half_points", RECIPE_HANDICAP_HALF_POINTS))
    _require(mismatch is None, f"{field_name}.{mismatch}")
    arguments = _engine_arguments(search)
    return MatchConfig(new_engine=MCTS_BINARY, base_engine=MCTS_BINARY, new_engine_args=arguments,
                       base_engine_args=playouts_arguments if parent == PLAYOUTS else arguments,
                       **values)


def load_mcts_config(path: Path | str) -> MctsConfig:
    """Parse and check an MCTS recipe."""
    path = Path(path).resolve()
    contents = path.read_bytes()
    try:
        document = tomllib.loads(contents.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise WorkflowConfigError(f"could not parse {path}: {error}") from error
    repository = find_repository_root(path.parent)
    _require(repository is not None, f"recipe is not inside a repository: {path}")
    assert repository is not None
    _require(document.get("schema_version") == 1, "schema_version must be 1")
    unknown = sorted(set(document) - {"schema_version", "run", "defaults", "models",
                                      "generations"})
    _require(not unknown, f"an MCTS recipe has no {', '.join(unknown)}")
    run = _table(document.get("run"), "run")
    _require(set(run) <= {"engine", "name", "output_dir", "build_preset"} and
             run.get("engine") == ENGINE, "run must name engine = \"mcts\", name, output_dir, "
                                         "and build_preset only")
    name = run.get("name")
    _require(isinstance(name, str) and _NAME.fullmatch(name) is not None,
             "run.name must be a lowercase name")
    output = run.get("output_dir")
    _require(isinstance(output, str) and bool(output), "run.output_dir must be a path")
    output_directory = (repository / output).resolve()
    _require(repository in output_directory.parents,
             "run.output_dir must lie inside the repository")
    preset = run.get("build_preset", "release")
    _require(preset in {"debug", "release"}, "run.build_preset must be debug or release")
    defaults = _table(document.get("defaults", {}), "defaults")
    unknown = sorted(set(defaults) - {"selfplay", "search", "training", "candidate_validation",
                                      "engine_gate"})
    _require(not unknown, f"defaults has unknown tables: {', '.join(unknown)}")
    archived = _archived_nets(repository, document.get("models", {}))
    raw_generations = document.get("generations")
    _require(isinstance(raw_generations, list) and bool(raw_generations),
             "an MCTS recipe needs [[generations]]")

    generations: list[Generation] = []
    for index, raw in enumerate(raw_generations):
        label = f"generations[{index}]"
        table = _table(raw, label)
        unknown = sorted(set(table) - {"name", "parent", "seed", "selfplay", "search", "training",
                                       "candidate_validation", "engine_gate"})
        _require(not unknown, f"{label} has unknown keys: {', '.join(unknown)}")
        generation_name = table.get("name")
        _require(isinstance(generation_name, str) and
                 _NAME.fullmatch(generation_name) is not None and generation_name != PLAYOUTS,
                 f"{label}.name must be a lowercase name other than {PLAYOUTS}")
        _require(generation_name not in archived,
                 f"{label}.name {generation_name} also names a net in [models]")
        parent = table.get("parent")
        earlier = [item.name for item in generations]
        _require(parent == PLAYOUTS or parent in earlier or parent in archived,
                 f"{label}.parent must be {PLAYOUTS}, an earlier generation, or a net in "
                 "[models]")
        _require(generation_name not in earlier, f"generation {generation_name} appears twice")
        seed = table.get("seed")
        _require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0,
                 f"{label}.seed must be a non-negative integer")
        selfplay = _settings(SelfplaySettings, _merged(defaults, table, "selfplay"),
                             f"{label}.selfplay")
        _require(selfplay.games > 0 and selfplay.simulations > 1 and selfplay.workers > 0 and
                 selfplay.chunk_games > 0 and selfplay.tree_mb > 0 and
                 selfplay.temperature_plies <= 49, f"{label}.selfplay is out of range")
        _require(selfplay.handicap_min_half_points <= selfplay.handicap_max_half_points <=
                 LARGEST_SELFPLAY_HANDICAP_HALF_POINTS,
                 f"{label}.selfplay handicaps must be at most "
                 f"{LARGEST_SELFPLAY_HANDICAP_HALF_POINTS} half-points, the smallest no larger "
                 "than the largest")
        _require(selfplay.start_plies < CELL_COUNT,
                 f"{label}.selfplay.start_plies must be 0 to {CELL_COUNT - 1}")
        _check_optional_selfplay(selfplay, f"{label}.selfplay")
        search = _settings(SearchSettings, _merged(defaults, table, "search"), f"{label}.search")
        _require(search.puct > 0.0 and search.first_play_reduction <= 1.0 and
                 search.exploration >= 0.0, f"{label}.search is out of range")
        _require(search.match_first_play_reduction is None or
                 search.match_first_play_reduction <= 1.0,
                 f"{label}.search.match_first_play_reduction must be between 0 and 1")
        _require(search.match_policy_temperature is None or search.match_policy_temperature > 0.0,
                 f"{label}.search.match_policy_temperature must be positive")
        _require(search.selection in ("puct", "ucb1"),
                 f"{label}.search.selection must be puct or ucb1")
        unused = (("puct", "first_play_reduction", "match_first_play_reduction",
                   "match_policy_temperature") if search.selection == "ucb1" else
                  ("exploration",))
        _require(all(getattr(search, key) == getattr(SearchSettings(), key) for key in unused),
                 f"{label}.search sets {' and '.join(unused)}, which selection "
                 f"{search.selection} does not use")
        _require(not selfplay.explores_root or (parent != PLAYOUTS and search.selection == "puct"),
                 f"{label}.selfplay explores the root, which only PUCT with a net does")
        _require(not selfplay.start_search_needs_net or
                 (parent != PLAYOUTS and search.selection == "puct"),
                 f"{label}.selfplay's start search explores its root or reads the policy, which "
                 "only PUCT with a net does")
        training = _settings(TrainingSettings, _merged(defaults, table, "training"),
                             f"{label}.training")
        _require(training.max_iterations > 0 and training.threads > 0 and training.window > 0,
                 f"{label}.training is out of range")
        _require(training.design in MCTS_DESIGNS,
                 f"{label}.training.design must be one of {', '.join(MCTS_DESIGNS)}")
        _require(training.policy_weighting in ("count", "uniform"),
                 f"{label}.training.policy_weighting must be count or uniform")
        _require(training.value_weighting in ("count", "uniform"),
                 f"{label}.training.value_weighting must be count or uniform")
        _require(training.design in RESIDUAL_DESIGNS or
                 (training.policy_weighting == "count" and not training.freeze_parent_value),
                 f"{label}.training needs a residual policy for uniform weights or frozen value")
        if training.freeze_parent_value:
            _require(parent != PLAYOUTS, f"{label}.training cannot freeze the value of playouts")
            design = (archived[parent].design if parent in archived else
                      generations[earlier.index(parent)].training.design)
            _require(design in NNUE_DESIGNS, f"{label}.training needs a parent with an NNUE value")
            _require(not any(key.startswith("value_") for key in training_record(training)),
                     f"{label}.training cannot set value fit settings with freeze_parent_value")
        _require(training.value_epochs > 0 and training.value_batch_size > 0 and
                 training.value_lr > 0.0 and math.isfinite(training.value_root_weight) and
                 0.0 <= training.value_root_weight <= 1.0,
                 f"{label}.training value settings are out of range")
        _require(training.device in ("auto", "cpu", "cuda"),
                 f"{label}.training.device must be auto, cpu, or cuda")
        if training.design not in NNUE_DESIGNS:
            default_training = TrainingSettings()
            set_v3 = [key for key in _V3_TRAINING_SETTINGS
                      if getattr(training, key) != getattr(default_training, key)]
            _require(not set_v3,
                     f"{label}.training sets {', '.join(set_v3)}, which design {training.design} "
                     "does not use")
        candidate = _settings(CandidateSettings, _merged(defaults, table, "candidate_validation"),
                              f"{label}.candidate_validation")
        candidate = replace(candidate, opening_book=_repository_path(
            repository, candidate.opening_book, f"{label}.candidate_validation.opening_book"))
        _require(candidate.samples > 0 and candidate.search_positions > 0 and
                 candidate.search_nodes > 1 and candidate.benchmark_iterations > 0,
                 f"{label}.candidate_validation is out of range")
        gate = _gate(repository, _merged(defaults, table, "engine_gate"), search, parent,
                     f"{label}.engine_gate", _playouts_engine_arguments(name, generation_name))
        _require(gate.games % 2 == 0, f"{label}.engine_gate.games must be even")
        generations.append(Generation(
            name=generation_name, parent=parent, seed=seed, selfplay=selfplay, search=search,
            training=training, candidate=candidate, gate=gate,
            dataset_root=output_directory / "datasets" / generation_name,
            root=output_directory / "iterations" / generation_name,
            archived_parent=archived.get(parent)))
    return MctsConfig(path=path, contents=contents, digest=hashlib.sha256(contents).hexdigest(),
                      repository=repository, name=name, output_directory=output_directory,
                      build_preset=preset, generations=tuple(generations))


def _archived_nets(repository: Path, value: Any) -> dict[str, ArchivedNet]:
    """Return the recipe's [models]: MCTS nets that promote-gate archived, by recipe name."""
    table = _table(value, "models")
    directory = repository / MODEL_ARCHIVE_DIRECTORY
    result: dict[str, ArchivedNet] = {}
    for name, model_id in table.items():
        field_name = f"models.{name}"
        _require(_NAME.fullmatch(name) is not None and name != PLAYOUTS,
                 f"{field_name} must be a lowercase name other than {PLAYOUTS}")
        match = MODEL_ID_PATTERN.fullmatch(model_id) if isinstance(model_id, str) else None
        _require(match is not None,
                 f"{field_name} must be an archived model ID: candidate-sha256-<digest>")
        path = directory / f"{model_id}{FILE_SUFFIX}"
        record_path = directory / f"{model_id}.json"
        _require(path.is_file() and record_path.is_file(),
                 f"{field_name} is not archived under {MODEL_ARCHIVE_DIRECTORY}/: {model_id}")
        try:
            record = json.loads(record_path.read_bytes())
            net = read_mcts_net(path)
        except (OSError, json.JSONDecodeError, NetFileError) as error:
            raise MctsWorkflowError(f"{field_name} is unusable: {error}") from error
        _require(isinstance(record, dict) and record.get("schema") == ARCHIVE_SCHEMA and
                 record.get("model_id") == model_id,
                 f"{field_name} is not an archived MCTS net: {record_path}")
        _require(net.sha256 == match.group(1),
                 f"{field_name} archived net does not match its model ID: {path}")
        result[name] = ArchivedNet(name=name, model_id=model_id, path=path, sha256=net.sha256,
                                   net_name=net.name, design=net.design)
    return result


def parent_net(config: MctsConfig, generation: Generation) -> Path | None:
    """Return the net that plays a generation's self-play and its gate's base, or None for
    random playouts."""
    if generation.taught_by_playouts:
        return None
    if (archived := generation.archived_parent) is not None:
        _require(sha256_file(archived.path) == archived.sha256,
                 f"archived net changed: {archived.path}")
        return archived.path
    return config.generation(generation.parent).net_path


def _parent_label(generation: Generation) -> str:
    """Return how records name a generation's parent: playouts, a generation of the same run,
    or an archived net's own name, which holds its run."""
    archived = generation.archived_parent
    return generation.parent if archived is None else archived.net_name


def _parent_identity(generation: Generation) -> str:
    archived = generation.archived_parent
    return generation.parent if archived is None else archived.model_id


def earlier_generations(config: MctsConfig, generation: Generation) -> list[Generation]:
    """Return the generations whose games a generation's training adds to its own, newest first:
    up to window - 1 ancestors along its parent chain, which ends at playouts or an archived net,
    since only the recipe's own generations have games here."""
    result: list[Generation] = []
    ancestor = generation
    while (len(result) < generation.training.window - 1 and not ancestor.taught_by_playouts and
           ancestor.archived_parent is None):
        ancestor = config.generation(ancestor.parent)
        result.append(ancestor)
    return result


def corpus_id(config: MctsConfig, generation: Generation) -> str:
    return f"{config.name}-{generation.name}"


def net_name(config: MctsConfig, generation: Generation) -> str:
    return f"{config.name}/{generation.name}"


def _teacher_name(config: MctsConfig, generation: Generation) -> str:
    if generation.taught_by_playouts:
        return PLAYOUTS
    if generation.archived_parent is not None:
        return generation.archived_parent.net_name
    return f"{config.name}/{generation.parent}"


def stage_definitions(config: MctsConfig) -> dict[str, Any]:
    """Return what each stage's configuration fingerprint covers, by stage name, in run order."""
    result: dict[str, Any] = {}
    for generation in config.generations:
        selfplay = {
            "corpus_id": corpus_id(config, generation), "seed": generation.seed,
            "teacher": _parent_identity(generation),
            **{key: value for key, value in selfplay_record(generation.selfplay).items()
               if key != "workers"},
            "search": (None if generation.taught_by_playouts else
                       search_record(generation.search.for_selfplay())),
        }
        for begin, end in generation.chunk_ranges():
            result[chunk_stage(generation, begin, end)] = {"selfplay": selfplay,
                                                            "games": [begin, end]}
        result[f"selfplay:{generation.name}:corpus"] = {"selfplay": selfplay}
        result[f"selfplay:{generation.name}:features"] = {"corpus": generation.name}
        earlier = [item.name for item in earlier_generations(config, generation)]
        result[f"iteration:{generation.name}:training"] = {
            "dataset": generation.name, **training_record(generation.training),
            **({"value_parent": _parent_identity(generation)}
               if generation.training.freeze_parent_value else {}),
            **({"earlier_datasets": earlier} if earlier else {})}
        result[f"iteration:{generation.name}:candidate"] = {
            **asdict(generation.candidate), "net_name": net_name(config, generation),
            "teacher": _teacher_name(config, generation),
            "search": search_record(generation.search)}
        result[f"iteration:{generation.name}:engine-gate"] = {
            **match_settings(generation.gate), "parent": _parent_identity(generation)}
    return result


def chunk_stage(generation: Generation, begin: int, end: int) -> str:
    return f"selfplay:{generation.name}:chunk:{begin:09d}-{end:09d}"


def stage_fingerprints(config: MctsConfig) -> dict[str, str]:
    return {stage: fingerprint(rendered_paths(value, config.recorded_path))
            for stage, value in stage_definitions(config).items()}


class MctsRunState(RunState):
    """A run's event log, checked against an MCTS recipe's stages."""

    def validate_evolution(self) -> None:
        current = stage_fingerprints(self.config)
        for stage, locked in self.started_fingerprints().items():
            if stage not in current:
                raise StateError(
                    f"configuration removes started stage {stage}; restore it in {self.config.path}")
            if current[stage] != locked:
                raise StateError(
                    f"configuration changes started stage {stage}; use its accepted snapshot under "
                    f"{self.snapshots_directory}")


def tools_build(config: MctsConfig) -> Path:
    return data_build_directory(config)  # type: ignore[arg-type]


def data_tool(config: MctsConfig) -> Path:
    return tools_build(config) / "runner" / "poe2_mcts_data"


def _argument_text(value: Any) -> str:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, tuple):
        return ",".join(str(item) for item in value)
    return str(value)


def selfplay_arguments(config: MctsConfig, generation: Generation) -> list[str]:
    settings = generation.selfplay
    arguments = ["--corpus-id", corpus_id(config, generation), "--seed", str(generation.seed),
                 "--games", str(settings.games), "--simulations", str(settings.simulations),
                 "--temperature-plies", str(settings.temperature_plies)]
    if settings.start_plies:
        arguments += ["--start-plies", str(settings.start_plies)]
    if settings.draws_handicaps:
        arguments += ["--handicap-min-half-points", str(settings.handicap_min_half_points),
                      "--handicap-max-half-points", str(settings.handicap_max_half_points)]
    for keys, enabled in settings.optional_groups():
        if enabled:
            for key in keys:
                arguments += [f"--{key.replace('_', '-')}",
                              _argument_text(getattr(settings, key))]
    return arguments


def engine_arguments(generation: Generation, teacher_net: Path | None) -> list[str]:
    """Return the search that plays a generation's self-play games."""
    arguments = ["--tree-mb", str(generation.selfplay.tree_mb)]
    if teacher_net is None:
        return arguments
    return [*_engine_arguments(generation.search.for_selfplay()).split(), "--net",
            str(teacher_net), *arguments]


def _marker_digest(directory: Path, artifact_type: str, key: str) -> str:
    try:
        lines = (directory / "COMPLETE").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise MctsWorkflowError(f"could not read {directory / 'COMPLETE'}: {error}") from error
    _require(len(lines) == 2 and lines[0] == artifact_type and lines[1].startswith(f"{key}="),
             f"{directory} has a malformed COMPLETE marker")
    return lines[1].split("=", 1)[1]


def chunk_commit(path: Path) -> str:
    """Return the build commit a COMPLETE chunk names, after checking its digest."""
    digest = _marker_digest(path, CHUNK_TYPE, "sha256")
    _require(sha256_file(path / "chunk.bin") == digest, f"self-play chunk changed: {path}")
    with (path / "chunk.bin").open("rb") as source:
        header = source.read(256).decode("ascii", errors="replace").splitlines()
    _require(len(header) > 2 and header[1].startswith("git_commit="),
             f"self-play chunk has no build commit: {path}")
    return header[1].split("=", 1)[1]


def _manifest(directory: Path, artifact_type: str) -> tuple[dict[str, Any], str]:
    digest = _marker_digest(directory, artifact_type, "manifest_sha256")
    manifest_path = directory / "manifest.json"
    _require(manifest_path.is_file() and sha256_file(manifest_path) == digest,
             f"{directory} manifest does not match its COMPLETE marker")
    return json.loads(manifest_path.read_bytes()), digest


def _optional_settings_match(settings: dict[str, Any], selfplay: SelfplaySettings) -> bool:
    """Whether a corpus names the recipe's settings added after start plies, and no others."""
    record = selfplay_record(selfplay)
    for keys, _enabled in selfplay.optional_groups():
        for key in keys:
            text = settings.get(key)
            if key not in record:
                if text is not None:
                    return False
                continue
            value = record[key]
            try:
                matches = (float(text) == value if isinstance(value, float) else
                           text == _argument_text(value))
            except (TypeError, ValueError):
                matches = False
            if not matches:
                return False
    return True


def authenticate_corpus(config: MctsConfig, generation: Generation,
                        teacher_sha256: str | None) -> dict[str, Any]:
    manifest, digest = _manifest(generation.corpus_directory, CORPUS_TYPE)
    records = manifest.get("records", {})
    _require(sha256_file(generation.corpus_directory / "records.bin") == records.get("sha256"),
             "self-play corpus records changed")
    settings = manifest.get("settings", {})
    _require(manifest.get("corpus_id") == corpus_id(config, generation) and
             settings.get("seed") == str(generation.seed) and
             settings.get("games") == str(generation.selfplay.games) and
             settings.get("simulations") == str(generation.selfplay.simulations) and
             settings.get("temperature_plies") == str(generation.selfplay.temperature_plies) and
             settings.get("start_plies", "0") == str(generation.selfplay.start_plies) and
             settings.get("handicap_min_half_points", str(PLAYER_TWO_HANDICAP_HALF_POINTS)) ==
             str(generation.selfplay.handicap_min_half_points) and
             settings.get("handicap_max_half_points", str(PLAYER_TWO_HANDICAP_HALF_POINTS)) ==
             str(generation.selfplay.handicap_max_half_points) and
             settings.get("tree_bytes") == str(generation.selfplay.tree_mb << 20) and
             _optional_settings_match(settings, generation.selfplay),
             "self-play corpus settings differ from the recipe")
    if teacher_sha256 is None:
        _require(settings.get("selection") == "ucb1" and settings.get("value") == "playout",
                 "self-play corpus was not played by random playouts")
    elif generation.search.selection == "ucb1":
        _require(settings.get("selection") == "ucb1" and settings.get("value") == "net" and
                 settings.get("mcts_net") == teacher_sha256 and
                 float(settings.get("exploration", "nan")) == generation.search.exploration,
                 "self-play corpus was not played by the parent's net")
    else:
        _require(settings.get("selection") == "puct" and
                 settings.get("mcts_net") == teacher_sha256 and
                 float(settings.get("puct", "nan")) == generation.search.puct and
                 float(settings.get("first_play_reduction", "nan")) ==
                 generation.search.first_play_reduction,
                 "self-play corpus was not played by the parent's net")
    return {"manifest_sha256": digest, "positions": manifest["positions"],
            "game_records": manifest["game_records"], "splits": manifest["splits"],
            "games_build": manifest["games_build"]}


def authenticate_features(generation: Generation, corpus_manifest_sha256: str) -> dict[str, Any]:
    manifest, digest = _manifest(generation.features_directory, FEATURES_TYPE)
    features = manifest.get("features", {})
    _require(sha256_file(generation.features_directory / "features.bin") == features.get("sha256"),
             "MCTS features changed")
    _require(manifest.get("corpus", {}).get("manifest_sha256") == corpus_manifest_sha256,
             "MCTS features come from another corpus")
    return {"manifest_sha256": digest, "features_sha256": features["sha256"],
            "records": manifest["records"], "splits": manifest["splits"]}


def earlier_features(config: MctsConfig, generation: Generation) -> list[dict[str, Any]]:
    """Authenticate the features of the generations whose games a generation's training adds,
    newest first."""
    result = []
    for ancestor in earlier_generations(config, generation):
        teacher = parent_net(config, ancestor)
        corpus = authenticate_corpus(config, ancestor,
                                     None if teacher is None else sha256_file(teacher))
        result.append({"generation": ancestor.name,
                       **authenticate_features(ancestor, corpus["manifest_sha256"])})
    return result


def _feature_digests(items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(item["manifest_sha256"], item["features_sha256"]) for item in items]


def _frozen_value(teacher: Path | None) -> tuple[str, dict[str, tuple[int, ...]]]:
    from .mcts_training import V3_VALUE_PARAMETER_SHAPES
    if teacher is None:
        raise MctsWorkflowError("MCTS training lacks the frozen value's parent")
    try:
        parent = read_mcts_net(teacher)
    except NetFileError as error:
        raise MctsWorkflowError(str(error)) from error
    _require(parent.design in NNUE_DESIGNS, "the frozen value needs an NNUE parent")
    tables = {key: getattr(parent.parameters, key) for key in V3_VALUE_PARAMETER_SHAPES}
    return parent.sha256, tables


def authenticate_training(generation: Generation, features: dict[str, Any],
                          earlier: list[dict[str, Any]],
                          teacher: Path | None = None) -> dict[str, Any]:
    report, digest = open_json_report(generation.training_directory, schema=TRAINING_SCHEMA,
                                      error_type=MctsWorkflowError)
    _require(report["features"]["manifest_sha256"] == features["manifest_sha256"] and
             report["features"]["features_sha256"] == features["features_sha256"],
             "MCTS training read other features")
    _require(_feature_digests(report.get("earlier_features", [])) == _feature_digests(earlier),
             "MCTS training read other earlier generations' features than its window's")
    settings = report["settings"]
    _require(settings["l2_grid"] == list(generation.training.l2) and
             settings["max_iterations"] == generation.training.max_iterations and
             settings.get("policy_weighting", "count") == generation.training.policy_weighting and
             settings.get("value_weighting", "count") == generation.training.value_weighting and
             report["design"] == generation.training.design,
             "MCTS training settings differ from the recipe")
    _require(("frozen_value_sha256" in settings) == generation.training.freeze_parent_value,
             "MCTS training freeze_parent_value differs from the recipe")
    if generation.training.freeze_parent_value:
        parent_sha256, value = _frozen_value(teacher)
        _require(settings["frozen_value_sha256"] == parent_sha256 and
                 all(report["parameters"].get(key) == list(table) for key, table in value.items()),
                 "MCTS training did not keep the parent's value")
    elif generation.training.design in NNUE_DESIGNS:
        _require(settings.get("value_epochs") == generation.training.value_epochs and
                 settings.get("value_batch_size") == generation.training.value_batch_size and
                 settings.get("value_lr") == generation.training.value_lr and
                 settings.get("value_weight_decay") == list(generation.training.value_weight_decay) and
                 settings.get("value_seed") == generation.training.value_seed and
                 settings.get("value_root_weight", 0.0) == generation.training.value_root_weight,
                 "MCTS v3 training settings differ from the recipe")
    return {"report_sha256": digest, "selected_l2": report["selected_l2"],
            "validation": report["quantized"]["validation"]}


def authenticate_candidate(config: MctsConfig, generation: Generation,
                           training: dict[str, Any]) -> dict[str, Any]:
    report, digest = open_json_report(generation.candidate_directory, schema=CANDIDATE_SCHEMA,
                                      error_type=MctsWorkflowError)
    _require(report["training_report_sha256"] == training["report_sha256"],
             "MCTS candidate exported another training")
    try:
        net = read_mcts_net(generation.net_path)
    except NetFileError as error:
        raise MctsWorkflowError(str(error)) from error
    _require(net.sha256 == report["net"]["sha256"] and net.name == net_name(config, generation),
             "MCTS candidate net changed")
    _require(net.metadata.get("teacher") == _teacher_name(config, generation),
             "MCTS candidate names another teacher")
    if generation.training.freeze_parent_value:
        _, value = _frozen_value(parent_net(config, generation))
        _require(all(getattr(net.parameters, key) == table for key, table in value.items()),
                 "MCTS candidate did not keep the parent's value")
    return {"report_sha256": digest, "net_sha256": net.sha256, "net_id": net.net_id,
            "model_id": f"candidate-sha256-{net.sha256}", "test": report["check"]["test"],
            "created_at_utc": report["created_at_utc"], "git_commit": report["git_commit"]}


def authenticate_gate(config: MctsConfig, generation: Generation, candidate: dict[str, Any],
                      parent_net: Path | None) -> dict[str, Any]:
    root = generation.gate_directory
    report, digest = open_json_report(root, schema=GATE_SCHEMA, error_type=MctsWorkflowError)
    names = {path.name for path in root.iterdir()}
    _require(names == {"COMPLETE", "report.json", "builds", "runs"},
             f"MCTS gate has unexpected files: {root}")
    _require(report.get("candidate_report_sha256") == candidate["report_sha256"],
             "MCTS gate played another candidate")
    build_id, build = _authenticate_shared_build(root, report, config.build_preset, "MCTS gate")
    relative = build.relative_to(root)
    paths = _authenticate_build_artifacts(root, report, {
        "engine_binary": (relative / "engines" / MCTS_BINARY).as_posix(),
        "runner_binary": (relative / "runner" / "poe2_runner").as_posix(),
    }, "MCTS gate")
    match = _authenticate_match_run(
        config, root, report, generation.gate, match_settings(generation.gate),  # type: ignore[arg-type]
        label="MCTS gate", kind=GATE_KIND, new_id=build_id, base_id=build_id,
        new_engine_path=paths["engine_binary"], base_engine_path=paths["engine_binary"],
        nets={"new": generation.net_path, "base": parent_net})
    _require(report.get("sequential_decision") == match["sequential_decision"],
             "MCTS gate report names another decision than its match")
    return {"report_sha256": digest, "new_id": build_id, **match}


def _decision(root: Path) -> str | None:
    if _path_state(root) != "complete":
        return None
    try:
        return json.loads((root / "report.json").read_bytes()).get("sequential_decision")
    except (OSError, json.JSONDecodeError):
        return None


def blocked_generations(config: MctsConfig) -> dict[str, Blocked]:
    """Return each generation that cannot start because an ancestor's gate did not accept it."""
    result: dict[str, Blocked] = {}
    for generation in config.generations:
        if generation.taught_by_playouts or generation.archived_parent is not None:
            continue
        if generation.parent in result:
            ancestor = result[generation.parent]
            result[generation.name] = Blocked(generation.name, ancestor.loser, ancestor.decision)
            continue
        decision = _decision(config.generation(generation.parent).gate_directory)
        if decision is not None and decision != "accept_alt":
            result[generation.name] = Blocked(generation.name, generation.parent, decision)
    return result


class MctsRunner(WorkflowRunner):
    """Run an MCTS recipe's stages with minimax's artifact bookkeeping."""

    def _snapshot(self) -> dict[str, Any]:
        return mcts_snapshot(self.config)  # type: ignore[arg-type]

    def _begin(self, stage: str, action: str, input_value: Any) -> int:
        input_fingerprint = fingerprint(rendered_paths(input_value, self.config.recorded_path))
        locked = self.state.started_input_fingerprint(stage)
        if locked not in {None, input_fingerprint}:
            raise MctsWorkflowError(
                f"inputs to started stage {stage} changed; restore the authenticated upstream "
                "artifacts recorded by its first attempt")
        attempt = self.state.attempt_count(stage) + 1
        self.state.append("stage_started", stage=stage, attempt=attempt, action=action,
                          config_fingerprint=stage_fingerprints(self.config)[stage],
                          input_fingerprint=input_fingerprint, git_commit=self.commit)
        self.state.write_summary(self._snapshot())
        print(f"mcts_stage_started stage={stage} action={action} attempt={attempt}", flush=True)
        return attempt

    def _complete(self, stage: str, stats: dict[str, Any], *, creation: float,
                  authentication: float, import_seconds: float = 0.0) -> None:
        self.state.append("stage_completed", stage=stage, statistics=stats,
                          timing={"creation_seconds": creation,
                                  "authentication_seconds": authentication,
                                  "import_seconds": import_seconds})
        self.state.write_summary(self._snapshot())
        print(f"mcts_stage_completed stage={stage} created={creation > 0.0}", flush=True)

    def _fail(self, stage: str, error: BaseException, started: float) -> None:
        message = str(error)
        if isinstance(error, KeyboardInterrupt):
            message = f"interrupted{': ' + message if message else ''}"
        self.state.append("stage_failed", stage=stage,
                          wall_seconds=time.perf_counter() - started, error=message)
        self.state.write_summary(self._snapshot())

    def _python(self) -> str:
        return sys.executable

    def ensure_tools(self, stage: str, attempt: int) -> None:
        """Build the run's data, inference, and engine tools at this commit, once a run."""
        if getattr(self, "_tools_ready", False):
            return
        build = tools_build(self.config)
        self._start_artifact(build)
        self._configure(stage, "configure", build, [], attempt)
        self._command(stage, "build-tools", [
            "cmake", "--build", str(build), "--target", "poe2_mcts_data", "poe2_mcts_infer",
            "poe2_mcts"], attempt=attempt)
        if self.commit.encode() not in data_tool(self.config).read_bytes():
            raise MctsWorkflowError(f"the data tool does not contain commit {self.commit}")
        self._finish_artifact(build)
        self._tools_ready = True

    def parent_net(self, generation: Generation) -> Path | None:
        if not generation.taught_by_playouts and generation.archived_parent is None:
            parent = self.config.generation(generation.parent)
            if _decision(parent.gate_directory) != "accept_alt":
                raise MctsWorkflowError(
                    f"{generation.name}'s parent {parent.name} was not accepted")
        return parent_net(self.config, generation)

    def run_generation(self, generation: Generation) -> str | None:
        teacher = self.parent_net(generation)
        teacher_sha256 = None if teacher is None else sha256_file(teacher)
        chunks = [self._chunk(generation, begin, end, teacher, teacher_sha256)
                  for begin, end in generation.chunk_ranges()]
        corpus = self._corpus(generation, teacher, teacher_sha256, chunks)
        features = self._features(generation, corpus)
        training = self._training(generation, features, teacher)
        candidate = self._candidate(generation, features, training)
        gate = self._gate(generation, candidate, teacher)
        return gate["sequential_decision"]

    def _chunk(self, generation: Generation, begin: int, end: int, teacher: Path | None,
               teacher_sha256: str | None) -> dict[str, Any]:
        path = generation.chunk_path(begin, end)
        stage = chunk_stage(generation, begin, end)

        def create(attempt: int) -> None:
            for earlier in generation.chunk_ranges():
                done = generation.chunk_path(*earlier)
                if _path_state(done) == "complete" and chunk_commit(done) != self.commit:
                    raise MctsWorkflowError(
                        f"{generation.name}'s finished chunks were played at commit "
                        f"{chunk_commit(done)}; resume this generation at that commit")
            self.ensure_tools(stage, attempt)
            self._command(stage, "selfplay", [
                str(data_tool(self.config)), "selfplay-chunk", *selfplay_arguments(
                    self.config, generation), "--game-begin", str(begin), "--game-end", str(end),
                "--workers", str(generation.selfplay.workers), "--output-dir", str(path), "--",
                *engine_arguments(generation, teacher)], attempt=attempt)

        def authenticate(_attempt: int) -> dict[str, Any]:
            return {"commit": chunk_commit(path), "games": [begin, end]}

        return self._run_simple(stage, path, "self-play chunk",
                                {"teacher": teacher_sha256, "games": [begin, end]},
                                create, authenticate)

    def _corpus(self, generation: Generation, teacher: Path | None, teacher_sha256: str | None,
                chunks: list[dict[str, Any]]) -> dict[str, Any]:
        stage = f"selfplay:{generation.name}:corpus"

        def create(attempt: int) -> None:
            self.ensure_tools(stage, attempt)
            self._command(stage, "assemble", [
                str(data_tool(self.config)), "selfplay-assemble",
                *selfplay_arguments(self.config, generation), "--chunks",
                str(generation.chunks_directory), "--output-dir",
                str(generation.corpus_directory), "--",
                *engine_arguments(generation, teacher)], attempt=attempt)

        return self._run_simple(
            stage, generation.corpus_directory, "self-play corpus",
            {"chunks": chunks, "teacher": teacher_sha256}, create,
            lambda _attempt: authenticate_corpus(self.config, generation, teacher_sha256))

    def _features(self, generation: Generation, corpus: dict[str, Any]) -> dict[str, Any]:
        stage = f"selfplay:{generation.name}:features"

        def create(attempt: int) -> None:
            self.ensure_tools(stage, attempt)
            self._command(stage, "features", [
                str(data_tool(self.config)), "features", "--corpus",
                str(generation.corpus_directory), "--output-dir",
                str(generation.features_directory)], attempt=attempt)

        return self._run_simple(
            stage, generation.features_directory, "MCTS features", corpus, create,
            lambda _attempt: authenticate_features(generation, corpus["manifest_sha256"]))

    def _training(self, generation: Generation, features: dict[str, Any],
                  teacher: Path | None) -> dict[str, Any]:
        stage = f"iteration:{generation.name}:training"
        settings = generation.training
        earlier = earlier_features(self.config, generation)

        def create(attempt: int) -> None:
            design = ([] if settings.design == MCTS_V0_DESIGN else
                      ["--design", settings.design])
            v3_args: list[str] = []
            if settings.policy_weighting != "count":
                v3_args += ["--policy-weighting", settings.policy_weighting]
            if settings.value_weighting != "count":
                v3_args += ["--value-weighting", settings.value_weighting]
            if settings.freeze_parent_value:
                v3_args += ["--frozen-value-net", str(teacher)]
            if settings.design in NNUE_DESIGNS:
                defaults = TrainingSettings()
                if settings.value_epochs != defaults.value_epochs:
                    v3_args += ["--value-epochs", str(settings.value_epochs)]
                if settings.value_batch_size != defaults.value_batch_size:
                    v3_args += ["--value-batch-size", str(settings.value_batch_size)]
                if settings.value_lr != defaults.value_lr:
                    v3_args += ["--value-lr", repr(settings.value_lr)]
                if settings.value_weight_decay != defaults.value_weight_decay:
                    v3_args += ["--value-weight-decay",
                                ",".join(repr(v) for v in settings.value_weight_decay)]
                if settings.value_seed != defaults.value_seed:
                    v3_args += ["--value-seed", str(settings.value_seed)]
                if settings.value_root_weight != defaults.value_root_weight:
                    v3_args += ["--value-root-weight", repr(settings.value_root_weight)]
                if settings.device != defaults.device:
                    v3_args += ["--device", settings.device]
            window = [argument for item in earlier for argument in (
                "--earlier-features",
                str(self.config.generation(item["generation"]).features_directory))]
            self._command(stage, "train", [
                self._python(), "-m", "poe2_training.mcts_training", "--features",
                str(generation.features_directory), "--output-dir",
                str(generation.training_directory), "--l2",
                ",".join(repr(value) for value in settings.l2), "--max-iterations",
                str(settings.max_iterations), "--threads", str(settings.threads), *design,
                *v3_args, *window], attempt=attempt)

        input_value = features if not earlier else {"features": features, "earlier": earlier}
        if settings.freeze_parent_value:
            if teacher is None:
                raise MctsWorkflowError("cannot freeze the value of playouts")
            input_value = {**input_value, "frozen_value_sha256": sha256_file(teacher)}
        return self._run_simple(stage, generation.training_directory, "MCTS training",
                                input_value, create,
                                lambda _attempt: authenticate_training(generation, features,
                                                                       earlier, teacher))

    def _candidate(self, generation: Generation, features: dict[str, Any],
                   training: dict[str, Any]) -> dict[str, Any]:
        stage = f"iteration:{generation.name}:candidate"
        settings = generation.candidate
        root = generation.candidate_directory

        def json_output(result: Any) -> dict[str, Any]:
            lines = [line for line in result.output.splitlines() if line.startswith("{")]
            _require(len(lines) == 1, f"{stage} printed no single result: {result.log_path}")
            return json.loads(lines[0])

        def create(attempt: int) -> None:
            self.ensure_tools(stage, attempt)
            reserve_report_directory(root, CANDIDATE_SCHEMA, error_type=MctsWorkflowError)
            created = self.state.first_completion_date(f"iteration:{generation.name}:training")
            _require(created is not None, f"{generation.name} has no completed training")
            export_command = [
                self._python(), "-m", "poe2_training.mcts_candidate", "export", "--training",
                str(generation.training_directory), "--output", str(generation.net_path),
                "--name", net_name(self.config, generation), "--teacher",
                _teacher_name(self.config, generation), "--created", str(created)]
            if not generation.taught_by_playouts:
                export_command += ["--parent", _teacher_name(self.config, generation)]
            exported = json_output(self._command(stage, "export", export_command, attempt=attempt))
            build = tools_build(self.config)
            check = json_output(self._command(stage, "check", [
                self._python(), "-m", "poe2_training.mcts_candidate", "check", "--features",
                str(generation.features_directory), "--net", str(generation.net_path),
                "--inference-binary", str(build / "engines" / "mcts" / "poe2_mcts_infer"),
                "--samples", str(settings.samples), "--benchmark-iterations",
                str(settings.benchmark_iterations)], attempt=attempt))
            search = json_output(self._command(stage, "search", [
                self._python(), "-m", "poe2_training.mcts_candidate", "search", "--engine",
                str(build / "engines" / MCTS_BINARY), "--net", str(generation.net_path),
                "--opening-book", str(settings.opening_book), "--positions",
                str(settings.search_positions), "--nodes", str(settings.search_nodes), "--",
                *_engine_arguments(generation.search).split()], attempt=attempt))
            complete_json_report(root, CANDIDATE_SCHEMA, {
                "schema": CANDIDATE_SCHEMA, "schema_version": 1, "created_at_utc": now_utc(),
                "git_commit": self.commit, "design": generation.training.design,
                "training_report_sha256": training["report_sha256"],
                "features": features, "net": exported, "check": check, "search": search,
            }, error_type=MctsWorkflowError)

        return self._run_simple(stage, root, "MCTS candidate", training, create,
                                lambda _attempt: authenticate_candidate(self.config, generation,
                                                                        training))

    def _gate(self, generation: Generation, candidate: dict[str, Any],
              parent_net: Path | None) -> dict[str, Any]:
        stage = f"iteration:{generation.name}:engine-gate"
        root = generation.gate_directory
        gate = generation.gate

        def create(attempt: int) -> None:
            reserve_report_directory(root, GATE_SCHEMA, error_type=MctsWorkflowError)
            build_id = self._engine_build_id()
            build = root / "builds" / build_id / self.config.build_preset
            self._configure(stage, "configure", build, [], attempt)
            self._command(stage, "build", ["cmake", "--build", str(build)], attempt=attempt)
            self._command(stage, "test", ["ctest", "--test-dir", str(build),
                                          "--output-on-failure"], attempt=attempt)
            runner = build / "runner" / "poe2_runner"
            result = self._command(stage, "evaluate", match_command(
                self.config, gate, runner=runner, new_build=build,  # type: ignore[arg-type]
                base=self.config.recorded_path(build), kind=GATE_KIND, root=root,
                new_net=generation.net_path, base_net=parent_net), attempt=attempt)
            run_path = _evaluator_run(self.config, result, root, "MCTS gate")  # type: ignore[arg-type]
            manifest = json.loads((run_path / "manifest.json").read_bytes())
            binaries = {"engine_binary": build / "engines" / MCTS_BINARY,
                        "runner_binary": runner}
            complete_json_report(root, GATE_SCHEMA, {
                "schema": GATE_SCHEMA, "schema_version": 1, "created_at_utc": now_utc(),
                "git_commit": self.commit,
                "settings": {**match_settings(gate),
                             "opening_book": self.config.recorded_path(gate.opening_book)},
                "opening_book_sha256": sha256_file(gate.opening_book),
                "run_id": manifest.get("run_id"),
                "run_directory": run_path.relative_to(root).as_posix(),
                "sequential_decision": manifest.get("sequential_decision"),
                "candidate_report_sha256": candidate["report_sha256"],
                "engine_build_id": build_id,
                "build_directory": build.relative_to(root).as_posix(),
                "new_net": {"path": self.config.recorded_path(generation.net_path),
                            "sha256": candidate["net_sha256"]},
                "base_net": None if parent_net is None else {
                    "path": self.config.recorded_path(parent_net),
                    "sha256": sha256_file(parent_net)},
                "build_artifacts": {name: {"path": path.relative_to(root).as_posix(),
                                           "sha256": sha256_file(path)}
                                    for name, path in binaries.items()},
                "artifacts": _run_artifacts(run_path),
            }, error_type=MctsWorkflowError)

        input_value = {"candidate": candidate["report_sha256"],
                       "parent_net": None if parent_net is None else sha256_file(parent_net),
                       "opening_book_sha256": sha256_file(gate.opening_book)}
        return self._run_simple(stage, root, "MCTS gate", input_value, create,
                                lambda _attempt: authenticate_gate(self.config, generation,
                                                                   candidate, parent_net))


def mcts_snapshot(config: MctsConfig) -> dict[str, Any]:
    """Return each generation's artifacts and gate decision as the run folder holds them."""
    generations = []
    for generation in config.generations:
        chunks = [_path_state(generation.chunk_path(*item)) for item in generation.chunk_ranges()]
        generations.append({
            "name": generation.name, "parent": generation.parent,
            "chunks_complete": chunks.count("complete"), "chunks": len(chunks),
            "corpus": _path_state(generation.corpus_directory),
            "features": _path_state(generation.features_directory),
            "training": _path_state(generation.training_directory),
            "candidate": _path_state(generation.candidate_directory),
            "engine_gate": _path_state(generation.gate_directory),
            "gate_decision": _decision(generation.gate_directory),
        })
    return {"engine": ENGINE, "generations": generations}


def run_mcts(config: MctsConfig) -> list[Blocked]:
    """Run every generation that can start, in order; return the ones that could not."""
    commit = require_clean_committed(config)  # type: ignore[arg-type]
    with run_lock(config) as descriptor:  # type: ignore[arg-type]
        state = MctsRunState(config)  # type: ignore[arg-type]
        recover_after_crash(config, state)  # type: ignore[arg-type]
        state.validate_evolution()
        state.recover_running_stages()
        state.accept_config()
        state.append("run_started", git_commit=commit, config_digest=config.digest,
                     command="run", iteration=None, comparison=None)
        state.write_summary(mcts_snapshot(config))
        runner = MctsRunner(config, state, commit)  # type: ignore[arg-type]
        runner.commands.lock_descriptors = (descriptor,)
        if (warning := runner.commands.limit_memory()) is not None:
            state.append("memory_limit_unavailable", warning=warning)
            print(f"warning: {warning}", file=sys.stderr)
        not_started: list[Blocked] = []
        try:
            with _interruptions_as_keyboard():
                for generation in config.generations:
                    blocked = blocked_generations(config).get(generation.name)
                    if blocked is not None:
                        not_started.append(blocked)
                        state.append("iteration_not_started", iteration=generation.name,
                                     reason=blocked.reason)
                        continue
                    decision = runner.run_generation(generation)
                    state.append("iteration_completed", iteration=generation.name,
                                 decision=decision)
                    state.write_summary(mcts_snapshot(config))
                state.append("run_completed", command="run", iteration=None, comparison=None,
                             not_started=[item.label for item in not_started])
                state.write_summary(mcts_snapshot(config))
        except KeyboardInterrupt as error:
            runner.commands.terminate_all()
            removed = runner.discard_interrupted_artifacts()
            state.append("run_interrupted", error="keyboard interrupt",
                         removed=[str(path) for path in removed])
            state.write_summary(mcts_snapshot(config))
            raise MctsWorkflowError(
                "workflow interrupted; completed artifacts were preserved and the same command "
                "resumes") from error
        except BaseException as error:
            runner.commands.terminate_all()
            failed = runner.keep_failed_artifacts()
            state.append("run_failed", error=str(error), kept=[str(path) for path in failed])
            state.write_summary(mcts_snapshot(config))
            raise
    return not_started


def print_plan(config: MctsConfig) -> None:
    print(f"run {config.name} (MCTS)")
    print(f"  output: {config.recorded_path(config.output_directory)}")
    print(f"  preset: {config.build_preset}")
    for generation in config.generations:
        settings = generation.selfplay
        search = generation.search
        teacher_name = _teacher_name(config, generation)
        teacher = (f"{PLAYOUTS} (UCB1, random playouts)" if generation.taught_by_playouts else
                   f"{teacher_name} by UCB1 with its value, c={search.exploration!r}"
                   if search.selection == "ucb1" else
                   f"{teacher_name} by PUCT, c={search.puct!r}")
        print(f"generation {generation.name}: parent={generation.parent}")
        if (archived := generation.archived_parent) is not None:
            print(f"  parent net: {archived.net_name}, archived as "
                  f"{config.recorded_path(archived.path)}")
        print(f"  self-play: {settings.games} games of {settings.simulations} simulations, "
              f"temperature for {settings.temperature_plies} plies, "
              f"{len(generation.chunk_ranges())} chunks, teacher {teacher}")
        if settings.draws_handicaps:
            print(f"  self-play handicaps: {settings.handicap_min_half_points} to "
                  f"{settings.handicap_max_half_points} half-points, drawn for each game")
        if settings.handicap_core_percent:
            print(f"  self-play handicap core: {settings.handicap_core_min_half_points} to "
                  f"{settings.handicap_core_max_half_points} half-points for "
                  f"{settings.handicap_core_percent}% of games")
        if settings.start_plies and not settings.changes_start_mix:
            print(f"  self-play starts: 0 to {settings.start_plies} unrecorded plies, drawn for "
                  f"each game, by {_START_MIX_DESCRIPTIONS[settings.start_mix]}")
        if settings.changes_start_mix:
            total = sum(settings.start_source_weights)
            shares = ", ".join(f"{100 * weight / total:g}% {source}" for weight, source in
                               zip(settings.start_source_weights, _START_SOURCES, strict=True))
            fast = (f"moves from its policy at temperature {settings.start_search_temperature!r}"
                    if settings.start_search_simulations == 0 else
                    f"{settings.start_search_simulations} simulations at temperature "
                    f"{settings.start_search_temperature!r}")
            start_exploration = []
            if settings.start_search_noise_weight:
                start_exploration.append(f"Dirichlet noise {settings.start_search_noise_weight!r}")
            if settings.start_search_first_play_reduction is not None:
                start_exploration.append(
                    f"root first-play reduction {settings.start_search_first_play_reduction!r}")
            explored = f", {', '.join(start_exploration)}" if start_exploration else ""
            print(f"  self-play starts: 0 to {settings.start_plies} unrecorded plies, drawn for "
                  f"each game, by the engines' mix ({shares}); fast MCTS {fast}{explored}")
        if settings.fast_simulations:
            print(f"  self-play playout cap: a recorded full search for "
                  f"{settings.full_search_percent_close}% of close and "
                  f"{settings.full_search_percent_decided}% of decided moves (root value within "
                  f"{settings.decided_root_value!r} of a result), otherwise an unrecorded search "
                  f"of {settings.fast_simulations} simulations at temperature "
                  f"{settings.fast_temperature!r}")
        if settings.explores_root:
            exploration = []
            if settings.root_noise_weight:
                exploration.append(f"Dirichlet noise {settings.root_noise_weight!r} "
                                   f"(alpha {settings.root_noise_alpha!r} over the moves)")
            if settings.forced_playouts:
                exploration.append(f"forced playouts {settings.forced_playouts!r} with policy "
                                   "target pruning")
            if settings.root_first_play_reduction is not None:
                exploration.append(f"first-play reduction {settings.root_first_play_reduction!r}")
            print(f"  self-play root exploration: {', '.join(exploration)}")
        if settings.move_visits != MOVE_VISITS[0]:
            print("  self-play moves: full searches' moves drawn from their raw visits")
        if settings.late_temperature:
            decay = (f", decaying from 1 with a half-life of "
                     f"{settings.late_temperature_halflife!r} plies"
                     if settings.late_temperature_halflife else "")
            scope = (f" in close positions only (decided below {settings.decided_root_value!r})"
                     if settings.late_temperature_positions != LATE_TEMPERATURE_POSITIONS[0] else "")
            print(f"  self-play late temperature: {settings.late_temperature!r} from ply "
                  f"{settings.temperature_plies}{decay}{scope}")
        earlier = earlier_generations(config, generation)
        window = (f", with the train splits of {', '.join(item.name for item in earlier)}"
                  if earlier else "")
        root_blend = (f", value target {generation.training.value_root_weight * 100:g}% root value"
                      if generation.training.value_root_weight > 0.0 else "")
        print(f"  training: {generation.training.design}, "
              f"l2 {', '.join(repr(value) for value in generation.training.l2)}{root_blend}{window}")
        if generation.training.policy_weighting == "uniform":
            print("  policy training: one vote per merged position in each corpus")
        if generation.training.value_weighting == "uniform":
            print("  value training: one vote per merged position in each corpus")
        if generation.training.freeze_parent_value:
            print(f"  frozen value: {teacher_name}")
        print(f"  candidate: {config.recorded_path(generation.net_path)} named "
              f"{net_name(config, generation)}")
        gate = generation.gate
        print(f"  engine gate: {gate.games} games on {config.recorded_path(gate.opening_book)}, "
              f"{gate.go_movetime_ms} ms a move, {gate.workers} workers, alternative "
              f"{gate.sequential_alt!r} nElo; new={MCTS_BINARY} {gate.new_engine_args} "
              f"base={MCTS_BINARY} {gate.base_engine_args or '(UCB1, random playouts)'}")
        if gate.handicap_half_points != RECIPE_HANDICAP_HALF_POINTS:
            print(f"  gate handicap: {gate.handicap_half_points / 2:g} points")


def validate_existing(config: MctsConfig) -> list[str]:
    """Authenticate every complete artifact without writing; return their stage names."""
    authenticated: list[str] = []
    for generation in config.generations:
        if _path_state(generation.corpus_directory) != "complete":
            continue
        teacher = parent_net(config, generation)
        teacher_sha256 = None if teacher is None else sha256_file(teacher)
        corpus = authenticate_corpus(config, generation, teacher_sha256)
        authenticated.append(f"selfplay:{generation.name}:corpus")
        if _path_state(generation.features_directory) != "complete":
            continue
        features = authenticate_features(generation, corpus["manifest_sha256"])
        authenticated.append(f"selfplay:{generation.name}:features")
        if _path_state(generation.training_directory) != "complete":
            continue
        training = authenticate_training(generation, features,
                                         earlier_features(config, generation), teacher)
        authenticated.append(f"iteration:{generation.name}:training")
        if _path_state(generation.candidate_directory) != "complete":
            continue
        candidate = authenticate_candidate(config, generation, training)
        authenticated.append(f"iteration:{generation.name}:candidate")
        if _path_state(generation.gate_directory) != "complete":
            continue
        authenticate_gate(config, generation, candidate, teacher)
        authenticated.append(f"iteration:{generation.name}:engine-gate")
    return authenticated


def print_status(config: MctsConfig, *, json_output: bool = False) -> None:
    snapshot = mcts_snapshot(config)
    if json_output:
        print(json.dumps(snapshot, indent=2, sort_keys=True))
        return
    print(f"run {config.name} (MCTS)")
    blocked = blocked_generations(config)
    for item in snapshot["generations"]:
        decision = item["gate_decision"] or "-"
        note = (f"  not started: {blocked[item['name']].reason}" if item["name"] in blocked
                else "")
        print(f"  {item['name']}: chunks={item['chunks_complete']}/{item['chunks']} "
              f"corpus={item['corpus']} features={item['features']} training={item['training']} "
              f"candidate={item['candidate']} engine_gate={item['engine_gate']} "
              f"gate_decision={decision}{note}")


def _archive_record(config: MctsConfig, generation: Generation, candidate: dict[str, Any],
                    gate: dict[str, Any]) -> bytes:
    net = read_mcts_net(generation.net_path)
    report = json.loads((generation.candidate_directory / "report.json").read_bytes())
    training = json.loads((generation.training_directory / "report.json").read_bytes())
    record = {
        "schema": ARCHIVE_SCHEMA, "schema_version": 1, "model_id": candidate["model_id"],
        "net": {"name": net.name, "id": net.net_id, "sha256": net.sha256, "design": net.design,
                "parameters": net.parameters.parameter_count, "file": f"{candidate['model_id']}{FILE_SUFFIX}"},
        "lineage": {"parent": net.metadata.get("parent"), "teacher": net.metadata["teacher"]},
        "recipe": {"path": config.recorded_path(config.path), "run": config.name,
                   "iteration": generation.name},
        "git_commit": candidate["git_commit"], "validated_at_utc": candidate["created_at_utc"],
        "selfplay": {**selfplay_record(generation.selfplay), "seed": generation.seed,
                     "corpus_id": corpus_id(config, generation),
                     "search": (None if generation.taught_by_playouts else
                                search_record(generation.search.for_selfplay())),
                     "positions": report["features"]["records"]},
        "search": search_record(generation.search),
        "training": {
            "selected_l2": training["selected_l2"],
            **{key: training["settings"][key]
               for key in ("policy_weighting", "value_weighting", "frozen_value_sha256")
               if key in training["settings"]},
            "fits": [{key: item[key] for key in ("l2", "iterations", "validation")}
                     for item in training["fits"]]},
        "metrics": {"validation": training["quantized"]["validation"],
                    "test": report["check"]["test"]},
        **({"earlier_features": [
            {key: item[key] for key in ("corpus", "manifest_sha256", "features_sha256",
                                        "train_records")}
            for item in training["earlier_features"]]} if "earlier_features" in training else {}),
        "provenance": {"training_report_sha256": report["training_report_sha256"],
                       "candidate_report_sha256": candidate["report_sha256"],
                       "features_manifest_sha256": report["features"]["manifest_sha256"]},
        "benchmarks": {"inference": report["check"]["benchmark"],
                       "search": {key: report["search"][key] for key in
                                  ("positions", "simulations", "simulations_per_second")}},
    }
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def _authenticated_gate(config: MctsConfig, generation: Generation,
                        teacher: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Authenticate a generation's stages again, and return its candidate and its gate."""
    corpus = authenticate_corpus(config, generation,
                                 None if teacher is None else sha256_file(teacher))
    features = authenticate_features(generation, corpus["manifest_sha256"])
    training = authenticate_training(generation, features, earlier_features(config, generation),
                                     teacher)
    candidate = authenticate_candidate(config, generation, training)
    return candidate, authenticate_gate(config, generation, candidate, teacher)


def promote_gate(config: MctsConfig, name: str, *, apply: bool = False) -> dict[str, Any]:
    """Preview or record one MCTS gate: ledger row, archived net and record, and index row."""
    generation = config.generation(name)
    teacher = parent_net(config, generation)
    if teacher is not None:
        parent_id = f"candidate-sha256-{sha256_file(teacher)}"
        _require((config.repository / MODEL_ARCHIVE_DIRECTORY / f"{parent_id}.json").is_file(),
                 f"promote {generation.parent} first: {name} uses its net")
    candidate, gate = _authenticated_gate(config, generation, teacher)
    saved = _verified_ledger_row(config, gate, generation.gate,  # type: ignore[arg-type]
                                 kind=GATE_KIND, new_id=gate["new_id"], label="MCTS gate")
    directory = config.repository / MODEL_ARCHIVE_DIRECTORY
    model_id = candidate["model_id"]
    net_path = directory / f"{model_id}{FILE_SUFFIX}"
    record_path = directory / f"{model_id}.json"
    record = _archive_record(config, generation, candidate, gate)
    net_bytes = generation.net_path.read_bytes()
    games, score = _games_and_score(saved.values)
    test = candidate["test"]
    index_row = [
        saved.values["created_at_utc"], config.name, generation.name, candidate["net_id"],
        _parent_label(generation), "" if teacher is None else sha256_file(teacher)[:12],
        gate["sequential_decision"], str(games), score, saved.values.get("normalized_elo", ""),
        f"{test['policy_cross_entropy']:.4f}", f"{test['top_move_agreement']:.4f}",
        f"{test['value_log_loss']:.4f}", gate["run_id"], candidate["net_sha256"],
        _teacher_name(config, generation), str(generation.selfplay.games),
        str(generation.selfplay.simulations),
        repr(generation.search.puct) if generation.search.selection == "puct" else "",
        saved.values["opening_book"], saved.values[LEDGER_HANDICAP_COLUMN],
    ]
    for path, data in ((net_path, net_bytes), (record_path, record)):
        _require(not path.exists() or path.read_bytes() == data,
                 f"archived file differs from the candidate: {path}")
    index = config.repository / INDEX_PATH
    preview = {"generation": name, "run_id": saved.run_id, "model_id": model_id,
               "sequential_decision": gate["sequential_decision"],
               "ledger": str(_master_ledger_path(config)),  # type: ignore[arg-type]
               "archived_net": str(net_path), "archived_record": str(record_path),
               "index": str(index), "index_row": dict(zip(INDEX_HEADER, index_row, strict=True)),
               "indexed": _index_has_row(index, index_row), "applied": False}
    if not apply:
        _preview_ledger_row(config, saved)  # type: ignore[arg-type]
        return preview

    def record_first() -> None:
        for path, data in ((net_path, net_bytes), (record_path, record)):
            if not path.exists():
                atomic_write_bytes(path, data)
        _append_index_row(index, index_row)
        preview["indexed"] = True

    with run_lock(config):  # type: ignore[arg-type]
        _append_ledger_row(config, saved, record_first)  # type: ignore[arg-type]
    preview["applied"] = True
    return preview


def handoff_refusal(*, decision: str, recorded: bool, installed_sha256: str | None,
                    candidate_sha256: str, beaten_sha256: str | None) -> str | None:
    """Return why a generation's net may not become the built-in net, or None.

    Only a recorded gate winner is installed, and only over the net its gate beat, so each
    built-in net won a gate against the one before it.
    """
    if decision != "accept_alt":
        return f"its gate decided {decision}; only a gate winner can become the built-in net"
    if not recorded:
        return "record its gate first: run promote-gate --apply and commit what it writes"
    if installed_sha256 not in {None, candidate_sha256, beaten_sha256}:
        return (f"its gate did not play the built-in net ({installed_sha256[:12]}); only a net "
                "that beat the built-in net can replace it")
    return None


def handoff(config: MctsConfig, name: str, *, apply: bool = False) -> dict[str, Any]:
    """Preview or install one recorded gate winner as poe2_mcts's built-in net, listed in the
    browser package with its search."""
    generation = config.generation(name)
    teacher = parent_net(config, generation)
    candidate, gate = _authenticated_gate(config, generation, teacher)
    directory = config.repository / MODEL_ARCHIVE_DIRECTORY
    archived_net = directory / f"{candidate['model_id']}{FILE_SUFFIX}"
    archived_record = directory / f"{candidate['model_id']}.json"
    net_bytes = generation.net_path.read_bytes()
    recorded = (archived_net.is_file() and archived_net.read_bytes() == net_bytes and
                archived_record.is_file() and
                _index_has_gate(config.repository / INDEX_PATH, gate["run_id"]) and
                _master_ledger_has_run(config, gate["run_id"]))  # type: ignore[arg-type]
    target = config.repository / BUILT_IN_NET_PATH
    installed = sha256_file(target) if target.is_file() else None
    project_path = config.repository / PROJECT_FILE
    project = project_path.read_bytes()
    version, next_version, bumped_project = _next_patch_version(project)
    different = installed != candidate["net_sha256"]
    refusal = handoff_refusal(
        decision=gate["sequential_decision"], recorded=recorded, installed_sha256=installed,
        candidate_sha256=candidate["net_sha256"],
        beaten_sha256=None if teacher is None else sha256_file(teacher))
    net = decode_mcts_net(net_bytes)
    package = _package_plan(config, net, gate["run_id"])
    preview = {
        "generation": name, "net_name": net_name(config, generation),
        "net_id": candidate["net_id"], "net_sha256": candidate["net_sha256"],
        "archived_net": str(archived_net), "recorded": recorded,
        "gate_decision": gate["sequential_decision"], "base": _parent_label(generation),
        "tracked_net": str(target), "tracked_sha256": installed, "different": different,
        "project_version": version,
        "installed_project_version": next_version if different else version,
        "refusal": refusal, "applied": False,
        "package_row": package["row"], "package_problem": package["problem"],
        "package_search_recorded": package["search_recorded"],
        "package_row_added": False, "package_search_added": None,
    }
    if not apply:
        return preview
    _require(refusal is None, f"{net_name(config, generation)} cannot be installed: {refusal}")
    _require(package["problem"] is None,
             f"{net_name(config, generation)} cannot be listed in the browser package: "
             f"{package['problem']}")
    commit = require_clean_committed(config)  # type: ignore[arg-type]
    if not different and package["row"] is None and package["search_recorded"]:
        return preview
    with run_lock(config) as descriptor:  # type: ignore[arg-type]
        searches = _read_tracked_text(config, MCTS_NET_SEARCHES_PATH)  # type: ignore[arg-type]
        search = None
        if not package["search_recorded"]:
            # The search is the engine's at this commit; installing the net as the built-in one
            # changes no search that names its net.
            engine = _engine_at_commit(config, commit, name,  # type: ignore[arg-type]
                                       (descriptor,), "mcts")
            try:
                search = search_mcts_net(engine, archived_net, net.name,
                                         net_search_moves(searches, MCTS_NET_SEARCHES_PATH))
            except PackagedNetsError as error:
                raise MctsWorkflowError(str(error)) from error
        _require(archived_net.read_bytes() == net_bytes,
                 f"archived net changed during handoff: {archived_net}")
        if different:
            # A release that changes only a built-in net bumps only the patch version, so every
            # engine version names one built-in net of each engine.
            atomic_write_bytes(project_path, bumped_project, replace=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(target, net_bytes, replace=True)
            preview["applied"] = True
        if package["row"] is not None:
            listed = with_packaged_row(
                _read_tracked_text(config, MCTS_PACKAGED_NETS_PATH),  # type: ignore[arg-type]
                package["row"], MCTS_PACKAGED_NETS_PATH)
            atomic_write_bytes(config.repository / MCTS_PACKAGED_NETS_PATH, listed.encode(),
                               replace=True)
            preview["package_row_added"] = True
        if search is not None:
            atomic_write_bytes(config.repository / MCTS_NET_SEARCHES_PATH,
                               with_net_search(searches, search, MCTS_NET_SEARCHES_PATH).encode(),
                               replace=True)
            preview["package_search_added"] = search
    return preview


def _package_plan(config: MctsConfig, net: MctsNetFile, run_id: str) -> dict[str, Any]:
    """Return what handoff adds to the browser package's lists of MCTS nets and their searches.

    The installed net must be listed, as every built-in net is, and have its search recorded.
    """
    listed = _read_tracked_text(config, MCTS_PACKAGED_NETS_PATH)  # type: ignore[arg-type]
    searches = _read_tracked_text(config, MCTS_NET_SEARCHES_PATH)  # type: ignore[arg-type]
    plan: dict[str, Any] = {"row": None, "problem": None,
                            "search_recorded": recorded_net_search(searches, net.name) is not None}
    try:
        if any(row["sha256"] == net.sha256
               for row in packaged_nets(listed, MCTS_PACKAGED_NETS_PATH)):
            return plan
        index_row = _index_gate_row(config.repository / INDEX_PATH, run_id)
        if index_row is None:
            # handoff_refusal asks for the gate to be recorded first.
            return plan
        plan["row"] = mcts_packaged_row(net, index_row)
        # Refuses a row that would not keep the list strongest first.
        with_packaged_row(listed, plan["row"], MCTS_PACKAGED_NETS_PATH)
    except PackagedNetsError as error:
        plan["problem"] = str(error)
    return plan


def _index_gate_row(path: Path, run_id: str) -> dict[str, str] | None:
    key = INDEX_HEADER.index("gate_run_id")
    return next((dict(zip(INDEX_HEADER, row, strict=True)) for row in _index_rows(path)
                 if row[key] == run_id), None)


def _index_has_gate(path: Path, run_id: str) -> bool:
    key = INDEX_HEADER.index("gate_run_id")
    return any(row[key] == run_id for row in _index_rows(path))


def _index_rows(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.reader(source))
    header = tuple(rows[0]) if rows else ()
    _require(header in (INDEX_HEADER, EARLIER_INDEX_HEADER), f"unexpected index header: {path}")
    if header == EARLIER_INDEX_HEADER:
        return [[*row, EARLIER_LEDGER_HANDICAP_HALF_POINTS] for row in rows[1:]]
    return rows[1:]


def _index_has_row(path: Path, row: list[str]) -> bool:
    key = INDEX_HEADER.index("gate_run_id")
    matches = [item for item in _index_rows(path) if item[key] == row[key]]
    _require(all(item == row for item in matches),
             f"{path} records gate {row[key]} with other values")
    return bool(matches)


def _append_index_row(path: Path, row: list[str]) -> None:
    if _index_has_row(path, row):
        return
    rows = _index_rows(path)
    if not path.exists() or _index_header(path) != INDEX_HEADER:
        lines = [INDEX_HEADER, *rows, row]
        contents = "".join(",".join(_csv_field(item) for item in line) + "\n" for line in lines)
        atomic_write_bytes(path, contents.encode("utf-8"), replace=path.exists())
        return
    with path.open("a", newline="", encoding="utf-8") as destination:
        csv.writer(destination, lineterminator="\n").writerow(row)


def _index_header(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as source:
        return tuple(next(csv.reader(source), ()))


def _csv_field(value: str) -> str:
    return f'"{value}"' if any(character in value for character in ',"\n') else value
