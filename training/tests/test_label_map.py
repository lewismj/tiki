import json
import os
import sys
import tempfile
import unittest
import unittest.mock

import chess
import numpy as np

TRAINING = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, TRAINING)

import label_map
from tiki_nnue import binary


def random_fens(count, seed):
    """FENs of positions reached by random moves from the start (some can still castle)."""
    rng = np.random.default_rng(seed)
    fens = []
    while len(fens) < count:
        board = chess.Board()
        for _ in range(int(rng.integers(0, 60))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        fens.append(board.fen())
    return fens


def write_records(path, records):
    with open(path, "wb") as file:
        file.write(binary.MAGIC)
        file.write(records.tobytes())


class FenTests(unittest.TestCase):
    def test_pieces_and_side_round_trip(self):
        fens = random_fens(200, 1)
        records = binary.encode([f"{fen} | 0 | 0.5" for fen in fens])
        for fen, record in zip(fens, records):
            rebuilt = label_map.fen_of(record)
            self.assertEqual(rebuilt.split()[:2], fen.split()[:2])
            chess.Board(rebuilt)                    # Parses (castling rights consistent with the board).

    def test_castling_from_king_and_rook_squares(self):
        record = binary.encode(["r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 | 0 | 0.5"])[0]
        self.assertEqual("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", label_map.fen_of(record))
        record = binary.encode(["4k2r/8/8/8/8/8/8/R4K1R b - - 0 1 | 0 | 0.5"])[0]
        self.assertEqual("4k2r/8/8/8/8/8/8/R4K1R b k - 0 1", label_map.fen_of(record))


class ScoreTests(unittest.TestCase):
    def test_parse_score(self):
        self.assertEqual((35, None), label_map.parse_score("info depth 20 seldepth 30 score cp 35 nodes 100"))
        self.assertEqual((None, -3), label_map.parse_score("info depth 20 score mate -3 nodes 100"))
        self.assertIsNone(label_map.parse_score("info depth 20 score cp 35 lowerbound nodes 100"))
        self.assertIsNone(label_map.parse_score("info string NNUE evaluation"))


class SearchTests(unittest.TestCase):
    def test_an_engine_that_dies_is_restarted_and_the_position_left_unscored(self):
        class Dying:
            path, nodes = "engine", 1000

            def search(self, fen):
                raise RuntimeError("the engine stopped")

        started = []
        row = {"file": "a.bin", "index": 3, "fen": "8/8/8/8/8/8/8/K6k w - -", "label": 10}
        with unittest.mock.patch.object(label_map, "_engine", Dying()), \
                unittest.mock.patch.object(label_map, "Engine", lambda path, nodes: started.append((path, nodes))):
            out = label_map._search(row)
        self.assertEqual((out["engine"], out["mate"], out["error"]), (None, None, "the engine stopped"))
        self.assertEqual(started, [("engine", 1000)])

    def test_rows_are_told_apart_by_their_fen_too(self):
        self.assertNotEqual(label_map.key_of({"file": "a.bin", "index": 3, "fen": "x"}),
                            label_map.key_of({"file": "a.bin", "index": 3, "fen": "y"}))


class FitTests(unittest.TestCase):
    def setUp(self):
        # Labels compressed like Lichess's, and noisy: the label is the engine's score / 1.3 plus noise.
        rng = np.random.default_rng(2)
        self.engine = rng.normal(0, 320, 40000)
        self.x = np.clip((self.engine / 1.3 + rng.normal(0, 120, len(self.engine))).round(), -1500, 1500)

    def test_pool_adjacent_violators(self):
        out = label_map.pool_adjacent_violators(np.array([1.0, 3.0, 2.0, 4.0]), np.ones(4))
        np.testing.assert_allclose([1.0, 2.5, 2.5, 4.0], out)
        self.assertTrue(np.all(np.diff(out) >= 0))

    def test_curves_recover_the_factor_without_shrinking(self):
        # Grouped by the label, the engine's mean score at label 50 is only about 0.84 x 65 (the noise
        # pulls it towards 0); the inverse fit recovers 1.3 x 50.
        for kind, n in (("factor", None), ("table", 10), ("pchip", 10)):
            table = label_map.fit_curve(kind, n, self.x, self.engine, 2000)
            self.assertTrue(label_map.is_monotone(table), kind)
            at = np.array([-400, -100, 100, 400])
            np.testing.assert_allclose(1.3 * at, label_map.mapped(table, at, 2000), rtol=0.08, err_msg=kind)
            self.assertAlmostEqual(65, label_map.mapped(table, np.array([50]), 2000)[0], delta=8, msg=kind)

    def test_fit_chooses_a_curve_better_than_identity(self):
        rows = [{"file": "a.bin", "index": i, "label": int(v), "engine": float(e), "mate": None, "nodes": 1}
                for i, (v, e) in enumerate(zip(self.x, self.engine))]
        rows.append({"file": "a.bin", "index": -1, "label": 10, "engine": None, "mate": 5, "nodes": 1})
        curve = label_map.fit_map(rows, 2000, 1, None, None, _quiet())
        self.assertLess(curve["held_out_calibration"], 0.2 * curve["identity_calibration"])
        self.assertEqual(4001, len(curve["table"]))
        self.assertEqual(len(rows) - 1, curve["positions"])

    def test_beyond_max_label_keeps_the_end_factor(self):
        table = np.arange(-100, 101, dtype=np.float64) * 2.0
        out = label_map.mapped(table, np.array([150, -150, 100]), 100)
        np.testing.assert_allclose([300, -300, 200], out)

    def test_tails_keep_the_edge_factor(self):
        grid = np.arange(-10, 11, dtype=np.float64)
        values = grid * 2.0
        values[grid > 5] = 1000.0                 # A tail the data can't support.
        values[grid < -6] = -1000.0
        out = label_map.with_tails(grid, values, -6, 5)
        np.testing.assert_allclose(grid * 2.0, out)
        self.assertEqual((-6.0, 5.0), label_map.tail_edges(np.arange(-1000, 1001), -6, 5))

    def test_fitted_tails_stay_near_the_data(self):
        # Labels compressed more at large scores; beyond the edges the factor stays the edge's.
        table = label_map.fit_curve("pchip", 25, self.x, self.engine, 2000)
        low, high = label_map.tail_edges(self.x, -2000, 2000)
        factor = table[int(high) + 2000] / high
        self.assertAlmostEqual(1.3, factor, delta=0.15)
        np.testing.assert_allclose(1500 * factor, label_map.mapped(table, np.array([1500]), 2000)[0], rtol=1e-6)


class ApplyTests(unittest.TestCase):
    def test_only_scores_change(self):
        rng = np.random.default_rng(3)
        records = np.zeros(5000, dtype=binary.RECORD)
        records["pieces"] = rng.integers(0, 768, (len(records), 32))
        records["score"] = rng.integers(-3000, 3000, len(records))
        records["result"] = rng.integers(0, 3, len(records))
        records["side"] = rng.integers(0, 2, len(records))
        curve = {"max_label": 2000, "table": [round(1.25 * v, 3) for v in range(-2000, 2001)]}
        with tempfile.TemporaryDirectory() as tmp:
            source, target = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
            write_records(source, records)
            self.assertEqual(len(records), label_map.apply_file(source, target, curve))
            out = np.fromfile(target, dtype=binary.RECORD, offset=len(binary.MAGIC))
        for field in ("pieces", "result", "side"):
            np.testing.assert_array_equal(records[field], out[field])
        expected = np.clip(np.rint(1.25 * records["score"].astype(np.float64)), -32767, 32767)
        np.testing.assert_array_equal(expected.astype(np.int16), out["score"])


class SampleTests(unittest.TestCase):
    def test_sample_is_repeatable_and_matches_records(self):
        fens = random_fens(300, 4)
        lines = [f"{fen} | {i - 150} | 0.5" for i, fen in enumerate(fens)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.bin")
            write_records(path, binary.encode(lines))
            a = label_map.sample_positions([path], 50, 7)
            b = label_map.sample_positions([path], 50, 7)
            out = os.path.join(tmp, "s.jsonl")
            label_map.write_lines(out, a)
            self.assertEqual(a, label_map.read_lines(out))
        self.assertEqual(a, b)
        self.assertEqual(50, len(a))
        for row in a:
            white = 1 if fens[row["index"]].split()[1] == "w" else -1    # Text scores are white's view.
            self.assertEqual(white * (row["index"] - 150), row["label"])
            self.assertEqual(fens[row["index"]].split()[:2], row["fen"].split()[:2])


def _quiet():
    from rich.console import Console
    return Console(quiet=True)


if __name__ == "__main__":
    unittest.main()
