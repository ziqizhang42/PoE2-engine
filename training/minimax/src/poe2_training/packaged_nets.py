"""The nets the browser package ships (wasm/nets.csv for minimax, wasm/mcts-nets.csv for MCTS)
and the searches that check them."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Mapping, Sequence

from .net_file import NetFile

if TYPE_CHECKING:
    from .mcts_net import MctsNetFile

PACKAGED_NETS_PATH = Path("wasm/nets.csv")
NET_SEARCHES_PATH = Path("wasm/tests/net_searches.txt")
MCTS_PACKAGED_NETS_PATH = Path("wasm/mcts-nets.csv")
MCTS_NET_SEARCHES_PATH = Path("wasm/tests/mcts_net_searches.txt")
PACKAGED_NETS_HEADER = ("name", "id", "design", "sha256", "gate_against", "gate_games",
                        "gate_score_percent", "gate_book")
OPENING_BOOK_DIRECTORY = PurePosixPath("eval/openings")
# The depth the native test and the package's smoke test search net_searches.txt's position to.
NET_SEARCH_DEPTH = 4
# The visits they search mcts_net_searches.txt's position to, on one thread.
MCTS_NET_SEARCH_NODES = 20000
# An MCTS gate's base when its parent is MCTS with random playouts, which has no net.
PLAYOUTS_BASE = "playouts"
_PLAIN_VALUE = re.compile(r"[^\s,\"]+")


class PackagedNetsError(ValueError):
    """A list of packaged nets or of their searches that cannot take a net as asked."""


def _data_lines(contents: str) -> list[tuple[int, str]]:
    """Return each line that is not empty or a comment, with its index among all lines."""
    return [(index, line) for index, line in enumerate(contents.splitlines())
            if line and not line.startswith("#")]


def packaged_nets(contents: str, path: Path = PACKAGED_NETS_PATH) -> list[dict[str, str]]:
    """Return the rows of a list of packaged nets, strongest first."""
    lines = [line for _, line in _data_lines(contents)]
    if not lines or tuple(lines[0].split(",")) != PACKAGED_NETS_HEADER:
        raise PackagedNetsError(
            f"{path} must begin with the header {','.join(PACKAGED_NETS_HEADER)}")
    rows = []
    for line in lines[1:]:
        fields = line.split(",")
        if len(fields) != len(PACKAGED_NETS_HEADER):
            raise PackagedNetsError(f"{path} has a row of {len(fields)} columns: {line}")
        rows.append(dict(zip(PACKAGED_NETS_HEADER, fields, strict=True)))
    return rows


def packaged_row(net: NetFile, gate: Mapping[str, str]) -> dict[str, str]:
    """Return a net's row for wasm/nets.csv from the net and its gate's row in models/index.csv."""
    name = f"{gate['run']}/{gate['iteration']}"
    if net.name != name:
        raise PackagedNetsError(f"net {net.name} was gated as {name}")
    if gate["net_sha256"] != net.sha256 or gate["decision"] != "accept_alt":
        raise PackagedNetsError(f"models/index.csv records no gate that {name} won")
    row = {"name": name, "id": net.net_id, "design": net.design, "sha256": net.sha256,
           "gate_against": gate["base"], "gate_games": gate["games"],
           "gate_score_percent": gate["score_pct"],
           "gate_book": _book_stem(name, gate["opening_book"])}
    return _plain_row(row, PACKAGED_NETS_PATH)


def mcts_packaged_row(net: MctsNetFile, gate: Mapping[str, str]) -> dict[str, str]:
    """Return an MCTS net's row for wasm/mcts-nets.csv from the net and its gate's row in
    models/mcts-index.csv."""
    name = f"{gate['run']}/{gate['generation']}"
    if net.name != name:
        raise PackagedNetsError(f"net {net.name} was gated as {name}")
    if gate["net_sha256"] != net.sha256 or gate["sequential_decision"] != "accept_alt":
        raise PackagedNetsError(f"models/mcts-index.csv records no gate that {name} won")
    # The index names a parent by its generation in the same run, or an archived parent of
    # another run by its net's name, which holds the run.
    base = gate["base"]
    against = base if base == PLAYOUTS_BASE or "/" in base else f"{gate['run']}/{base}"
    row = {"name": name, "id": net.net_id, "design": net.design, "sha256": net.sha256,
           "gate_against": against, "gate_games": gate["games"],
           "gate_score_percent": gate["score_percent"],
           "gate_book": _book_stem(name, gate["opening_book"])}
    return _plain_row(row, MCTS_PACKAGED_NETS_PATH)


def _book_stem(name: str, opening_book: str) -> str:
    book = PurePosixPath(opening_book)
    if book.parent != OPENING_BOOK_DIRECTORY or book.suffix != ".txt":
        raise PackagedNetsError(
            f"the gate of {name} was played on {book}, which is not a book in "
            f"{OPENING_BOOK_DIRECTORY}/")
    return book.stem


def _plain_row(row: dict[str, str], path: Path) -> dict[str, str]:
    for column, value in row.items():
        if _PLAIN_VALUE.fullmatch(value) is None:
            raise PackagedNetsError(f"{path} cannot hold {column} {value!r}")
    return row


def with_packaged_row(contents: str, row: Mapping[str, str],
                      path: Path = PACKAGED_NETS_PATH) -> str:
    """Return a list of packaged nets with a row added at the top, which must be the net that
    beat the net there in its gate."""
    rows = packaged_nets(contents, path)
    if rows and row["gate_against"] != rows[0]["name"]:
        raise PackagedNetsError(
            f"{path} lists nets strongest first, each right after the net that "
            f"beat it in its gate, so a new built-in net must have beaten {rows[0]['name']}, at "
            f"the top; {row['name']} won its gate against {row['gate_against']}. Change the "
            "list by hand and commit it, then run handoff again")
    lines = contents.splitlines(keepends=True)
    header_index = _data_lines(contents)[0][0]
    lines.insert(header_index + 1, ",".join(row[column] for column in PACKAGED_NETS_HEADER) + "\n")
    return "".join(lines)


def net_search_moves(contents: str, path: Path = NET_SEARCHES_PATH) -> list[str]:
    """Return the moves to the position a list of searches records searches of."""
    lines = _data_lines(contents)
    if not lines:
        raise PackagedNetsError(f"{path} names no position")
    return lines[0][1].split(" ")


def recorded_net_search(contents: str, name: str) -> str | None:
    """Return the search a list of searches records for a net, if any."""
    return next((line for _, line in _data_lines(contents)[1:]
                 if line.startswith(f"{name} ")), None)


def with_net_search(contents: str, search: str, path: Path = NET_SEARCHES_PATH) -> str:
    """Return a list of searches with a net's search added before those of the other nets."""
    lines = [line if line.endswith("\n") else line + "\n"
             for line in contents.splitlines(keepends=True)]
    data = _data_lines(contents)
    if not data:
        raise PackagedNetsError(f"{path} names no position")
    lines.insert(data[1][0] if len(data) > 1 else len(lines), search + "\n")
    return "".join(lines)


def search_net(engine: Path, net: Path, name: str, moves: Sequence[str]) -> str:
    """Return a net's line for net_searches.txt: a new engine's search of the position after
    the moves with the net, as the browser package reports it."""
    script = (f"position startpos moves {' '.join(moves)}\n"
              f"go depth {NET_SEARCH_DEPTH}\nquit\n")
    try:
        completed = subprocess.run([str(engine), "--net", str(net)], input=script,
                                   capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PackagedNetsError(f"could not search with {net}: {error}") from error
    output = completed.stdout.splitlines()
    errors = [line for line in output if line.startswith("info error")]
    reports = [line.split() for line in output
               if line.startswith(f"info depth {NET_SEARCH_DEPTH} ")]
    best = [line.split()[1] for line in output
            if line.startswith("bestmove ") and len(line.split()) == 2]
    if completed.returncode != 0 or errors or len(reports) != 1 or len(best) != 1:
        detail = (errors or [completed.stderr.strip() or f"exit {completed.returncode}"])[0]
        raise PackagedNetsError(f"{engine} did not search to depth {NET_SEARCH_DEPTH} with "
                                f"{net}: {detail}")
    report = reports[0]
    try:
        score = int(report[report.index("score") + 1])
        nodes = int(report[report.index("nodes") + 1])
        principal_variation = report[report.index("pv") + 1:]
    except (ValueError, IndexError) as error:
        raise PackagedNetsError(f"unexpected search report from {engine}: "
                                f"{' '.join(report)}") from error
    # The engine scores for the side to move, in half points; the package reports Player 1's
    # evaluation, and Player 1 moves after an even number of moves.
    evaluation = score if len(moves) % 2 == 0 else -score
    return " ".join([name, best[0], str(evaluation), str(nodes), *principal_variation])


def search_mcts_net(engine: Path, net: Path, name: str, moves: Sequence[str]) -> str:
    """Return an MCTS net's line for mcts_net_searches.txt: a new poe2_mcts's search of the
    position after the moves with the net, on one thread to a number of visits."""
    if len(moves) % 2 != 0:
        # poe2_mcts prints the side to move's win rate to 4 decimals, and Player 1's would have
        # to be rounded again.
        raise PackagedNetsError(f"{MCTS_NET_SEARCHES_PATH} must name a position with Player 1 "
                                "to move")
    script = (f"position startpos moves {' '.join(moves)}\n"
              f"go nodes {MCTS_NET_SEARCH_NODES}\nquit\n")
    try:
        completed = subprocess.run([str(engine), "--net", str(net)], input=script,
                                   capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PackagedNetsError(f"could not search with {net}: {error}") from error
    output = completed.stdout.splitlines()
    errors = [line for line in output if line.startswith("info error")]
    # After the search come its diagnostics, then its last report.
    diagnostics = [index for index, line in enumerate(output)
                   if line.startswith("info objective ")]
    best = [line.split()[1] for line in output
            if line.startswith("bestmove ") and len(line.split()) == 2]
    if (completed.returncode != 0 or errors or len(diagnostics) != 1 or len(best) != 1 or
            diagnostics[0] + 1 >= len(output)):
        detail = (errors or [completed.stderr.strip() or f"exit {completed.returncode}"])[0]
        raise PackagedNetsError(f"{engine} did not search {MCTS_NET_SEARCH_NODES} visits with "
                                f"{net}: {detail}")
    summary = output[diagnostics[0]].split()
    report = output[diagnostics[0] + 1].split()
    try:
        win_rate = summary[summary.index("winrate") + 1]
        nodes = int(report[report.index("nodes") + 1])
        principal_variation = report[report.index("pv") + 1:]
    except (ValueError, IndexError) as error:
        raise PackagedNetsError(f"unexpected search report from {engine}: "
                                f"{' '.join(report)}") from error
    if report[:2] != ["info", "depth"] or nodes != MCTS_NET_SEARCH_NODES:
        raise PackagedNetsError(f"{engine} did not search {MCTS_NET_SEARCH_NODES} visits with "
                                f"{net}: {' '.join(report)}")
    return " ".join([name, best[0], str(nodes), win_rate, *principal_variation])
