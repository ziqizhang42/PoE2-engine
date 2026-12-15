from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fixture import REPOSITORY
from poe2_training.mcts_net import read_mcts_net
from poe2_training.net_file import read_net
from poe2_training.packaged_nets import (
    MCTS_NET_SEARCHES_PATH,
    MCTS_PACKAGED_NETS_PATH,
    NET_SEARCHES_PATH,
    PACKAGED_NETS_PATH,
    PackagedNetsError,
    mcts_packaged_row,
    net_search_moves,
    packaged_nets,
    packaged_row,
    recorded_net_search,
    search_mcts_net,
    search_net,
    with_net_search,
    with_packaged_row,
)

REFERENCE_NET = REPOSITORY / "tests" / "fixtures" / "nets" / "pattern-gain-v1" / "reference.poe2net"
REFERENCE_MCTS_NET = (REPOSITORY / "tests" / "fixtures" / "mcts-nets" / "mcts-v1" /
                      "reference.poe2net")
HEADER = "name,id,design,sha256,gate_against,gate_games,gate_score_percent,gate_book\n"
LISTED = f"# The nets.\n{HEADER}run0/g001,aaa,pattern-gain-v1,bbb,run0/g000,100,60.0,holdout\n"
SEARCHES = ("# The searches.\nd4 c3 e5\n# net, best move, evaluation, nodes, pv\n"
            "run0/g001 c4 9 100 c4 e4\n")


def fake_engine(directory: Path, output: str, exit_code: int = 0) -> Path:
    """Write an engine that records its arguments and input and prints output."""
    engine = directory / "engine"
    engine.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(directory / 'received.json')!r}, 'w') as record:\n"
        "    json.dump({'arguments': sys.argv[1:], 'input': sys.stdin.read()}, record)\n"
        f"sys.stdout.write({output!r})\n"
        f"sys.exit({exit_code})\n", encoding="utf-8")
    engine.chmod(0o755)
    return engine


class PackagedNetsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.net = read_net(REFERENCE_NET)
        self.gate = {
            "run": "run1", "iteration": "g000", "net_sha256": self.net.sha256,
            "decision": "accept_alt", "base": "run0/g001", "games": "84", "score_pct": "91.7",
            "opening_book": "eval/openings/holdout.txt",
        }

    def test_every_net_the_package_lists_has_its_search_recorded(self) -> None:
        for listed_path, searches_path in ((PACKAGED_NETS_PATH, NET_SEARCHES_PATH),
                                           (MCTS_PACKAGED_NETS_PATH, MCTS_NET_SEARCHES_PATH)):
            listed = packaged_nets((REPOSITORY / listed_path).read_text(encoding="utf-8"),
                                   listed_path)
            searches = (REPOSITORY / searches_path).read_text(encoding="utf-8")
            self.assertTrue(listed)
            self.assertTrue(net_search_moves(searches, searches_path))
            for row in listed:
                self.assertIsNotNone(recorded_net_search(searches, row["name"]), row["name"])

    def test_a_row_repeats_the_net_and_the_gate_it_won(self) -> None:
        self.assertEqual(packaged_row(self.net, self.gate), {
            "name": "run1/g000", "id": "633309adb322", "design": "pattern-gain-v1",
            "sha256": self.net.sha256, "gate_against": "run0/g001", "gate_games": "84",
            "gate_score_percent": "91.7", "gate_book": "holdout",
        })
        for change, message in (({"iteration": "g001"}, "gated as run1/g001"),
                                ({"decision": "accept_null"}, "no gate that run1/g000 won"),
                                ({"opening_book": "books/holdout.txt"}, "not a book"),
                                ({"base": "a,b"}, "cannot hold gate_against")):
            with self.subTest(change=change), self.assertRaisesRegex(PackagedNetsError, message):
                packaged_row(self.net, {**self.gate, **change})

    def test_an_mcts_row_names_its_gates_base_with_its_run(self) -> None:
        net = read_mcts_net(REFERENCE_MCTS_NET)
        gate = {"run": "reference", "generation": "mcts-v1", "net_sha256": net.sha256,
                "sequential_decision": "accept_alt", "base": "playouts", "games": "108",
                "score_percent": "75.0", "opening_book": "eval/openings/holdout-v2.txt"}
        row = {"name": "reference/mcts-v1", "id": "a6b5eb7f1401", "design": "mcts-v1",
               "sha256": net.sha256, "gate_against": "playouts", "gate_games": "108",
               "gate_score_percent": "75.0", "gate_book": "holdout-v2"}
        self.assertEqual(mcts_packaged_row(net, gate), row)
        self.assertEqual(mcts_packaged_row(net, {**gate, "base": "g000"}),
                         {**row, "gate_against": "reference/g000"})
        self.assertEqual(mcts_packaged_row(net, {**gate, "base": "mcts2/g000"}),
                         {**row, "gate_against": "mcts2/g000"})
        for change, message in (({"generation": "g001"}, "gated as reference/g001"),
                                ({"sequential_decision": "continue"}, "no gate that"),
                                ({"net_sha256": "0" * 64}, "no gate that"),
                                ({"opening_book": "holdout-v2.txt"}, "not a book"),
                                ({"games": "1 08"}, "mcts-nets.csv cannot hold gate_games")):
            with self.subTest(change=change), self.assertRaisesRegex(PackagedNetsError, message):
                mcts_packaged_row(net, {**gate, **change})
        listed = f"# The MCTS nets.\n{HEADER}"
        self.assertEqual(with_packaged_row(listed, row, MCTS_PACKAGED_NETS_PATH),
                         listed + ",".join(row.values()) + "\n")
        with self.assertRaisesRegex(PackagedNetsError, "mcts-nets.csv lists nets strongest"):
            with_packaged_row(listed + ",".join(row.values()) + "\n",
                              {**row, "gate_against": "playouts"}, MCTS_PACKAGED_NETS_PATH)

    def test_a_row_goes_on_top_only_for_the_net_that_beat_the_net_there(self) -> None:
        row = packaged_row(self.net, self.gate)
        line = ",".join(row.values())
        self.assertEqual(with_packaged_row(LISTED, row),
                         LISTED.replace(HEADER, HEADER + line + "\n"))
        self.assertEqual(with_packaged_row(HEADER, row), HEADER + line + "\n")
        with self.assertRaisesRegex(PackagedNetsError, "must have beaten run0/g001"):
            with_packaged_row(LISTED, {**row, "gate_against": "run0/g000"})
        with self.assertRaisesRegex(PackagedNetsError, "must begin with the header"):
            packaged_nets("# no header\n")

    def test_a_search_goes_before_the_searches_of_the_other_nets(self) -> None:
        self.assertEqual(net_search_moves(SEARCHES), ["d4", "c3", "e5"])
        self.assertEqual(recorded_net_search(SEARCHES, "run0/g001"), "run0/g001 c4 9 100 c4 e4")
        self.assertIsNone(recorded_net_search(SEARCHES, "run0/g00"))
        self.assertEqual(with_net_search(SEARCHES, "run1/g000 e4 5 7 e4"), SEARCHES.replace(
            "run0/g001", "run1/g000 e4 5 7 e4\nrun0/g001"))
        self.assertEqual(with_net_search("# The searches.\nd4", "run1/g000 e4 5 7 e4"),
                         "# The searches.\nd4\nrun1/g000 e4 5 7 e4\n")

    def test_a_search_reports_player_ones_evaluation_as_the_package_does(self) -> None:
        engine = fake_engine(self.directory, "info depth 3 score 2 nodes 10 pv a1\n"
                                             "info depth 4 score 7 nodes 123 pv b2 c3\n"
                                             "bestmove b2\n")
        self.assertEqual(search_net(engine, REFERENCE_NET, "run1/g000", ["d4", "c3", "e5"]),
                         "run1/g000 b2 -7 123 b2 c3")
        received = json.loads((self.directory / "received.json").read_text(encoding="utf-8"))
        self.assertEqual(received, {
            "arguments": ["--net", str(REFERENCE_NET)],
            "input": "position startpos moves d4 c3 e5\ngo depth 4\nquit\n"})
        self.assertEqual(search_net(engine, REFERENCE_NET, "run1/g000", ["d4", "c3"]),
                         "run1/g000 b2 7 123 b2 c3")

    def test_a_search_that_does_not_reach_its_depth_is_an_error(self) -> None:
        for output, exit_code, message in (
                ("info error unsupported_position\nbestmove a1\n", 0, "unsupported_position"),
                ("info depth 4 score 7 nodes 123 pv b2\nbestmove b2\n", 1, "exit 1"),
                ("info depth 3 score 7 nodes 123 pv b2\nbestmove b2\n", 0, "depth 4")):
            engine = fake_engine(self.directory, output, exit_code)
            with self.subTest(output=output), self.assertRaisesRegex(PackagedNetsError, message):
                search_net(engine, REFERENCE_NET, "run1/g000", ["d4"])

    def test_an_mcts_search_records_what_poe2_mcts_prints_after_it(self) -> None:
        output = ("info depth 1 seldepth 1 wdl 500 0 500 nodes 2 pv c4\n"
                  "info objective win value net selection puct winrate 0.4321 simulations 20000 "
                  "treenodes 9 treecapacity 99 prunings 0 reused 0\n"
                  "info depth 3 seldepth 6 wdl 432 0 568 nodes 20000 pv c4 e4 b5\n"
                  "bestmove c4\n")
        engine = fake_engine(self.directory, output)
        self.assertEqual(search_mcts_net(engine, REFERENCE_MCTS_NET, "mcts0/g001", ["d4", "c3"]),
                         "mcts0/g001 c4 20000 0.4321 c4 e4 b5")
        received = json.loads((self.directory / "received.json").read_text(encoding="utf-8"))
        self.assertEqual(received, {
            "arguments": ["--net", str(REFERENCE_MCTS_NET)],
            "input": "position startpos moves d4 c3\ngo nodes 20000\nquit\n"})
        with self.assertRaisesRegex(PackagedNetsError, "Player 1 to move"):
            search_mcts_net(engine, REFERENCE_MCTS_NET, "mcts0/g001", ["d4"])
        for broken, exit_code, message in (
                (output, 1, "exit 1"),
                ("info error unsupported_position\nbestmove a1\n", 0, "unsupported_position"),
                (output.replace("nodes 20000", "nodes 19999"), 0, "nodes 19999"),
                (output.replace(" winrate 0.4321", ""), 0, "unexpected search report"),
                (output.replace("info depth 3", "info string"), 0, "did not search 20000")):
            engine = fake_engine(self.directory, broken, exit_code)
            with self.subTest(output=broken), self.assertRaisesRegex(PackagedNetsError, message):
                search_mcts_net(engine, REFERENCE_MCTS_NET, "mcts0/g001", ["d4", "c3"])


if __name__ == "__main__":
    unittest.main()
