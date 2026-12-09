#!/usr/bin/env python3
"""Fit the curve that turns the net's score into the MCTS engine's chance of winning.

`games` plays minimax games from shuffled development-v2 openings and writes one line per game:
its number, the opening's length, and every move. `fit` scores each position after the opening
with `poe2_minimax_infer` and fits, by logistic regression on the games' outcomes,

    P(side to move wins) = 1 / (1 + exp(-(score * a(e) - m(e) - s * p(e))))

with the score in half-points, e empty squares, x = (e - 24) / 24, a quadratic in x, m and p
straight lines in x, and s = 1 when Player 1 is to move and -1 otherwise. Positions with at most
two empty squares are left out, since there the score is exact. Every fifth game is held out.
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CELLS = 49
SCORE_SCALE = 32
EXACT_EMPTY_SQUARES = 2


def play_games(engine: str, book: Path, games: int, nodes: int, workers: int, seed: int,
               output: Path) -> None:
    lines = [line.split("#")[0].split() for line in book.read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    random.Random(seed).shuffle(lines)
    numbered = list(enumerate(lines[:games]))

    def play(chunk: list[tuple[int, list[str]]]) -> list[str]:
        process = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, bufsize=1)
        assert process.stdin is not None and process.stdout is not None
        played = []
        for number, opening in chunk:
            process.stdin.write("newgame\n")
            moves = list(opening)
            while len(moves) < CELLS:
                process.stdin.write(f"position startpos moves {' '.join(moves)}\n"
                                    f"go nodes {nodes}\n")
                while not (line := process.stdout.readline()).startswith("bestmove "):
                    if not line:
                        raise RuntimeError("engine exited")
                moves.append(line.split()[1])
            played.append(f"{number} {len(opening)} {' '.join(moves)}")
        process.stdin.write("quit\n")
        process.stdin.close()
        process.wait()
        return played

    with ThreadPoolExecutor(workers) as pool:
        results = [game for chunk in pool.map(play, [numbered[w::workers] for w in range(workers)])
                   for game in chunk]
    results.sort(key=lambda line: int(line.split()[0]))
    output.write_text("\n".join(results) + "\n")


def square_index(move: str) -> int:
    return (ord(move[1]) - ord("1")) * 7 + (ord(move[0]) - ord("a"))


def read_samples(infer: str, games: Path, net: str | None) -> tuple[list, list]:
    """(score for the side to move in half-points, whether it won, empty squares) per position."""
    parsed = []
    boards = []
    for line in games.read_text().splitlines():
        fields = line.split()
        number, opening_length, moves = int(fields[0]), int(fields[1]), fields[2:]
        assert len(moves) == CELLS
        player_one = player_two = 0
        plies = []
        for ply, move in enumerate(moves, start=1):
            if ply % 2 == 1:
                player_one |= 1 << square_index(move)
            else:
                player_two |= 1 << square_index(move)
            if ply >= opening_length:
                plies.append(ply)
                boards.append((player_one, player_two))
        parsed.append((number, plies))

    command = [infer, "--evaluator", "pattern-gain"] + (["--net", net] if net else [])
    text = "".join(f"{one:x} {two:x}\n" for one, two in boards)
    output = subprocess.run(command, input=text, capture_output=True, text=True, check=True)
    scores = iter(int(value) for value in output.stdout.split())

    train, test = [], []
    for number, plies in parsed:
        values = [next(scores) for _ in plies]
        # At the full board the score is the exact final margin, for the side to move there.
        final_for_player_one = values[-1] if plies[-1] % 2 == 0 else -values[-1]
        for ply, score in zip(plies[:-1], values[:-1]):
            empty_squares = CELLS - ply
            if empty_squares <= EXACT_EMPTY_SQUARES:
                continue
            player_one_to_move = ply % 2 == 0
            final = final_for_player_one if player_one_to_move else -final_for_player_one
            sample = (score / SCORE_SCALE, int(final > 0), empty_squares)
            (test if number % 5 == 0 else train).append(sample)
    return train, test


def row(score: float, empty_squares: int) -> list[float]:
    x = (empty_squares - 24) / 24
    player_one = 1.0 if empty_squares % 2 == 1 else -1.0
    return [score, score * x, score * x * x, -1.0, -x, -player_one, -player_one * x]


def sigmoid(value: float) -> float:
    if value < -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row_values[:] + [vector[index]] for index, row_values in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(augmented[r][column]))
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        for other in range(size):
            if other != column:
                factor = augmented[other][column] / augmented[column][column]
                for index in range(column, size + 1):
                    augmented[other][index] -= factor * augmented[column][index]
    return [augmented[index][size] / augmented[index][index] for index in range(size)]


def fit(samples: list) -> list[float]:
    """Newton's method for the logistic regression of the outcome on row()."""
    size = len(row(1.0, 3))
    theta = [0.0] * size
    theta[0] = 0.5
    for _ in range(50):
        gradient = [0.0] * size
        hessian = [[0.0] * size for _ in range(size)]
        for score, won, empty_squares in samples:
            features = row(score, empty_squares)
            chance = sigmoid(sum(t * f for t, f in zip(theta, features)))
            weight = chance * (1.0 - chance)
            for i in range(size):
                gradient[i] += (chance - won) * features[i]
                for j in range(i, size):
                    hessian[i][j] += weight * features[i] * features[j]
        for i in range(size):
            for j in range(i):
                hessian[i][j] = hessian[j][i]
        step = solve(hessian, gradient)
        theta = [t - s for t, s in zip(theta, step)]
        if max(abs(s) for s in step) < 1e-13:
            break
    return theta


def log_loss(samples: list, theta: list[float]) -> float:
    total = 0.0
    for score, won, empty_squares in samples:
        chance = sigmoid(sum(t * f for t, f in zip(theta, row(score, empty_squares))))
        chance = min(max(chance, 1e-12), 1.0 - 1e-12)
        total -= math.log(chance if won else 1.0 - chance)
    return total / len(samples)


def report(train: list, test: list) -> None:
    theta = fit(train)
    print(f"positions: {len(train)} fitted, {len(test)} held out")
    print(f"steepness {theta[0]:.6f} {theta[1]:.6f} {theta[2]:.6f}")
    print(f"mover offset {theta[3]:.6f} {theta[4]:.6f}")
    print(f"player-one offset {theta[5]:.6f} {theta[6]:.6f}")
    print(f"held-out log loss {log_loss(test, theta):.4f} (an even chance: {math.log(2):.4f})")
    buckets: dict[int, list[float]] = defaultdict(lambda: [0, 0.0, 0])
    for score, won, empty_squares in test:
        chance = sigmoid(sum(t * f for t, f in zip(theta, row(score, empty_squares))))
        bucket = buckets[min(int(chance * 5), 4)]
        bucket[0] += 1
        bucket[1] += chance
        bucket[2] += won
    print("held out: chance  positions  predicted  won")
    for key in sorted(buckets):
        count, predicted, won = buckets[key]
        print(f"  {key / 5:.1f}-{(key + 1) / 5:.1f} {count:10} {predicted / count:10.3f} "
              f"{won / count:6.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    games = commands.add_parser("games", help="play minimax games and write their moves")
    games.add_argument("--engine", required=True, help="poe2_minimax")
    games.add_argument("--book", type=Path, default=Path("eval/openings/development-v2.txt"))
    games.add_argument("--games", type=int, default=2000)
    games.add_argument("--nodes", type=int, default=100_000)
    games.add_argument("--workers", type=int, default=6)
    games.add_argument("--seed", type=int, default=1)
    games.add_argument("--output", type=Path, required=True)
    fitting = commands.add_parser("fit", help="fit the curve to games written by `games`")
    fitting.add_argument("--infer", required=True, help="poe2_minimax_infer")
    fitting.add_argument("--net", help="a net file; the built-in net without one")
    fitting.add_argument("games", type=Path)
    arguments = parser.parse_args()

    if arguments.command == "games":
        play_games(arguments.engine, arguments.book, arguments.games, arguments.nodes,
                   arguments.workers, arguments.seed, arguments.output)
    else:
        report(*read_samples(arguments.infer, arguments.games, arguments.net))


if __name__ == "__main__":
    main()
