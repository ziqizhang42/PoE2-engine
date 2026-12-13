"""The minimax nets the browser package ships (wasm/nets.csv) and the searches that check them."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from .net_file import NetFile

PACKAGED_NETS_PATH = Path("wasm/nets.csv")
NET_SEARCHES_PATH = Path("wasm/tests/net_searches.txt")
PACKAGED_NETS_HEADER = ("name", "id", "design", "sha256", "gate_against", "gate_games",
                        "gate_score_percent", "gate_book")
OPENING_BOOK_DIRECTORY = PurePosixPath("eval/openings")
# The depth the native test and the package's smoke test search net_searches.txt's position to.
NET_SEARCH_DEPTH = 4
_PLAIN_VALUE = re.compile(r"[^\s,\"]+")


class PackagedNetsError(ValueError):
    """A list of packaged nets or of their searches that cannot take a net as asked."""


def _data_lines(contents: str) -> list[tuple[int, str]]:
    """Return each line that is not empty or a comment, with its index among all lines."""
    return [(index, line) for index, line in enumerate(contents.splitlines())
            if line and not line.startswith("#")]


def packaged_nets(contents: str) -> list[dict[str, str]]:
    """Return the rows of wasm/nets.csv, strongest first."""
    lines = [line for _, line in _data_lines(contents)]
    if not lines or tuple(lines[0].split(",")) != PACKAGED_NETS_HEADER:
        raise PackagedNetsError(
            f"{PACKAGED_NETS_PATH} must begin with the header {','.join(PACKAGED_NETS_HEADER)}")
    rows = []
    for line in lines[1:]:
        fields = line.split(",")
        if len(fields) != len(PACKAGED_NETS_HEADER):
            raise PackagedNetsError(f"{PACKAGED_NETS_PATH} has a row of {len(fields)} columns: "
                                    f"{line}")
        rows.append(dict(zip(PACKAGED_NETS_HEADER, fields, strict=True)))
    return rows


def packaged_row(net: NetFile, gate: Mapping[str, str]) -> dict[str, str]:
    """Return a net's row for wasm/nets.csv from the net and its gate's row in models/index.csv."""
    name = f"{gate['run']}/{gate['iteration']}"
    if net.name != name:
        raise PackagedNetsError(f"net {net.name} was gated as {name}")
    if gate["net_sha256"] != net.sha256 or gate["decision"] != "accept_alt":
        raise PackagedNetsError(f"models/index.csv records no gate that {name} won")
    book = PurePosixPath(gate["opening_book"])
    if book.parent != OPENING_BOOK_DIRECTORY or book.suffix != ".txt":
        raise PackagedNetsError(
            f"the gate of {name} was played on {book}, which is not a book in "
            f"{OPENING_BOOK_DIRECTORY}/")
    row = {"name": name, "id": net.net_id, "design": net.design, "sha256": net.sha256,
           "gate_against": gate["base"], "gate_games": gate["games"],
           "gate_score_percent": gate["score_pct"], "gate_book": book.stem}
    for column, value in row.items():
        if _PLAIN_VALUE.fullmatch(value) is None:
            raise PackagedNetsError(f"{PACKAGED_NETS_PATH} cannot hold {column} {value!r}")
    return row


def with_packaged_row(contents: str, row: Mapping[str, str]) -> str:
    """Return wasm/nets.csv with a row added at the top, which must be the net that beat the
    net there in its gate."""
    rows = packaged_nets(contents)
    if rows and row["gate_against"] != rows[0]["name"]:
        raise PackagedNetsError(
            f"{PACKAGED_NETS_PATH} lists nets strongest first, each right after the net that "
            f"beat it in its gate, so a new built-in net must have beaten {rows[0]['name']}, at "
            f"the top; {row['name']} won its gate against {row['gate_against']}. Change the "
            "list by hand and commit it, then run handoff again")
    lines = contents.splitlines(keepends=True)
    header_index = _data_lines(contents)[0][0]
    lines.insert(header_index + 1, ",".join(row[column] for column in PACKAGED_NETS_HEADER) + "\n")
    return "".join(lines)


def net_search_moves(contents: str) -> list[str]:
    """Return the moves to the position net_searches.txt records searches of."""
    lines = _data_lines(contents)
    if not lines:
        raise PackagedNetsError(f"{NET_SEARCHES_PATH} names no position")
    return lines[0][1].split(" ")


def recorded_net_search(contents: str, name: str) -> str | None:
    """Return the search net_searches.txt records for a net, if any."""
    return next((line for _, line in _data_lines(contents)[1:]
                 if line.startswith(f"{name} ")), None)


def with_net_search(contents: str, search: str) -> str:
    """Return net_searches.txt with a net's search added before those of the other nets."""
    lines = [line if line.endswith("\n") else line + "\n"
             for line in contents.splitlines(keepends=True)]
    data = _data_lines(contents)
    if not data:
        raise PackagedNetsError(f"{NET_SEARCHES_PATH} names no position")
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
