import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TRAINING = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, TRAINING)

import split_datagen
from tiki_nnue import binary

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
# A game from the start: a few quiet moves, positions a few plies apart.
OPENING = [START,
           "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
           "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
           "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"]
# Another game, from a middlegame: fewer pieces, other squares.
MIDDLE = ["r4rk1/pp3ppp/2n1b3/3q4/3P4/2N2N2/PP3PPP/R2Q1RK1 w - - 0 14",
          "r4rk1/pp3ppp/2n1b3/3q4/3P4/2N2N2/PP2QPPP/R4RK1 b - - 1 14",
          "r4rk1/pp3ppp/2n5/3q1b2/3P4/2N2N2/PP2QPPP/R4RK1 w - - 2 15"]


def game(fens, score, result):
    """Records of one game: 'score' and 'result' (1.0 / 0.5 / 0.0) are white's."""
    return binary.encode([f"{fen} | {score} | {result}" for fen in fens])


def games(count):
    """'count' games alternating OPENING (score 20, a draw) and MIDDLE (score 150, white wins)."""
    parts = [game(OPENING, 20, 0.5) if i % 2 == 0 else game(MIDDLE, 150, 1.0) for i in range(count)]
    return np.concatenate(parts)


def write(path, records):
    with open(path, "wb") as file:
        file.write(binary.MAGIC)
        file.write(records.tobytes())


def read(path):
    return split_datagen.read_records(path)


class SplitDatagenTest(unittest.TestCase):
    def test_non_pawn_material(self):
        records = game([START, MIDDLE[0]], 0, 0.5)
        # Start: 2 x (N N B B R R Q) = 2 x 31. Middle: white Q R R N N = 25, black q r r n b = 25.
        np.testing.assert_array_equal([62, 50], split_datagen.non_pawn_material(records))

    def test_game_starts(self):
        records = np.concatenate([game(OPENING, 20, 0.5), game(MIDDLE, 20, 0.5), game(OPENING, 20, 0.5)])
        starts = split_datagen.game_starts(records, max_diff=20)
        np.testing.assert_array_equal(np.flatnonzero(starts), [0, 4, 7])

    def test_result_change_starts_a_game(self):
        """The same moves twice: only the result tells the games apart."""
        records = np.concatenate([game(OPENING, 20, 0.5), game(OPENING, 20, 1.0)])
        np.testing.assert_array_equal(np.flatnonzero(split_datagen.game_starts(records, 20)), [0, 4])

    def test_rising_piece_count_starts_a_game(self):
        records = np.concatenate([game(MIDDLE[:1], 20, 0.5), game([START], 20, 0.5)])
        # Many squares differ too; with a huge --max-diff only the piece count is left to tell.
        np.testing.assert_array_equal(np.flatnonzero(split_datagen.game_starts(records, 64)), [0, 1])

    def test_held_out_games_depend_on_name_count_and_seed(self):
        first = split_datagen.held_out_games("a.bin", 1000, 0.1, 1)
        self.assertEqual(100, first.sum())
        np.testing.assert_array_equal(first, split_datagen.held_out_games("a.bin", 1000, 0.1, 1))
        self.assertFalse(np.array_equal(first, split_datagen.held_out_games("b.bin", 1000, 0.1, 1)))
        self.assertFalse(np.array_equal(first, split_datagen.held_out_games("a.bin", 1000, 0.1, 2)))
        self.assertEqual(0, split_datagen.held_out_games("a.bin", 1000, 0.0, 1).sum())
        self.assertEqual(0, split_datagen.held_out_games("a.bin", 1, 0.5, 1).sum())

    def test_split_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "s1.bin")
            records = games(200)
            write(path, records)
            core, middle, validation, count = split_datagen.split_file(path, 20, 100, 0.1, 1, 20)
            self.assertEqual(200, count)
            self.assertEqual(len(records), len(core) + len(middle) + len(validation))
            # OPENING games score 20: core. MIDDLE games score 150 (black to move: -150), npm 50: middlegame.
            self.assertTrue((np.abs(core["score"]) == 20).all())
            self.assertTrue((np.abs(middle["score"]) == 150).all())
            # Validation is 20 whole games: whole OPENING and MIDDLE games only.
            self.assertEqual(0, (len(core)) % len(OPENING))
            self.assertEqual(0, (len(middle)) % len(MIDDLE))
            held_opening = (np.abs(validation["score"]) == 20).sum()
            held_middle = (np.abs(validation["score"]) == 150).sum()
            self.assertEqual(0, held_opening % len(OPENING))
            self.assertEqual(0, held_middle % len(MIDDLE))
            self.assertEqual(20, held_opening // len(OPENING) + held_middle // len(MIDDLE))

    def test_command(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = os.path.join(directory, "in"), os.path.join(directory, "out")
            os.makedirs(source)
            write(os.path.join(source, "s1.bin"), games(100))
            write(os.path.join(source, "s2.bin"), games(51))
            open(os.path.join(source, "s3.bin.part"), "wb").close()     # Still being written: left out.
            open(os.path.join(source, "s1.bin.scores"), "w").close()     # Not data.
            run = lambda *extra: subprocess.run([sys.executable, os.path.join(TRAINING, "split_datagen.py"),
                                                 source, target, *extra], capture_output=True, text=True,
                                                cwd=TRAINING)
            proc = run()
            self.assertEqual(0, proc.returncode, proc.stderr)
            parts = [read(os.path.join(target, name)) for name in split_datagen.OUTPUTS]
            total = 50 * len(OPENING) + 50 * len(MIDDLE) + 26 * len(OPENING) + 25 * len(MIDDLE)
            self.assertEqual(total, sum(len(part) for part in parts))
            self.assertFalse(any(name.endswith(".part") for name in os.listdir(target)))

            proc = run()
            self.assertNotEqual(0, proc.returncode)
            self.assertIn("--force", proc.stderr)
            self.assertEqual(0, run("--force").returncode)


if __name__ == "__main__":
    unittest.main()
