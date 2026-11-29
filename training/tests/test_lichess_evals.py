import os
import sys
import tempfile
import unittest
from unittest import mock

import chess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import lichess_evals  # noqa: E402
from tiki_nnue.features import BLACK, WHITE  # noqa: E402

START = chess.STARTING_FEN
BLACK_TO_MOVE = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
SETTINGS = {"tiki": "tiki", "net": "net", "depth": 4, "max_score": 3000, "min_pieces": 10, "bands": [22, 25, 30]}

try:
    import pyarrow
    import pyarrow.parquet as pq
except ImportError:
    pyarrow = None


class BandTests(unittest.TestCase):
    def test_names_and_bands(self):
        self.assertEqual(lichess_evals.band_names([22, 25, 30]), ["d00-21", "d22-24", "d25-29", "d30+"])
        self.assertEqual([lichess_evals.band_of(d, [22, 25, 30]) for d in (5, 21, 22, 24, 25, 30, 60)],
                         [0, 0, 1, 1, 2, 3, 3])


class LeftOutTests(unittest.TestCase):
    def reason(self, fen, cp=30, mate=None):
        return lichess_evals.why_left_out(fen, cp, mate, 3000, 10)

    def test_reasons(self):
        self.assertIsNone(self.reason(START))
        self.assertEqual(self.reason(START, None, 3), "mate")
        self.assertEqual(self.reason(START, 3500), "score")
        self.assertEqual(self.reason("4k3/8/4p3/3n4/8/4N3/8/4K3 w - - 0 1"), "pieces")
        self.assertEqual(self.reason("rnbqkbnr/pppppppp/8/8/P7/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "invalid")
        self.assertEqual(self.reason("rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2"), "check")

    def test_material_promotions_cant_explain(self):
        # Analysis-board setups that crashed the reference engine: three bishops with eight pawns, three
        # queens with eight.
        self.assertEqual(self.reason("rnbqkbnr/pppppppp/8/8/3P4/P7/1PP1PPPP/RNBBKBNR b KQkq -"), "invalid")
        self.assertEqual(self.reason("3r1rk1/ppp2pp1/2np1q1p/2b1p3/4P3/PPPP2PP/5P2/RQQQ1RK1 w - -"), "invalid")
        # Two queens with seven pawns is one promotion: possible.
        self.assertIsNone(self.reason("3r1rk1/ppp2pp1/2np1q1p/2b1p3/4P3/PPPP2P1/5P2/RQ1Q1RK1 w - -"))


@unittest.skipIf(pyarrow is None, "needs pyarrow")
class ConvertTests(unittest.TestCase):
    def parquet(self, tmp):
        table = pyarrow.table({"fen": [START, BLACK_TO_MOVE, START], "depth": [23, 31, 30],
                               "cp": [40, 25, None], "mate": [None, None, 2]})
        path = os.path.join(tmp, "train-00000.parquet")
        pq.write_table(table, path)
        return path

    def convert(self, quiet):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(lichess_evals, "quiet_flags", return_value=quiet) as flags:
                result = lichess_evals.convert_rows((self.parquet(tmp), 0, SETTINGS))
        flags.assert_called_once_with([START, BLACK_TO_MOVE], "tiki", "net", 4)
        return result

    def test_scores_are_for_the_side_to_move_in_their_depth_band(self):
        bands, counts, rows = self.convert([True, True])
        self.assertEqual(rows, 3)
        self.assertEqual(counts["mate"], 1)
        self.assertEqual([len(band) for band in bands], [0, 1, 0, 1])
        self.assertEqual((int(bands[1]["score"][0]), int(bands[1]["side"][0])), (40, WHITE))
        self.assertEqual((int(bands[3]["score"][0]), int(bands[3]["side"][0])), (-25, BLACK))
        self.assertEqual(int(bands[3]["result"][0]), 1)

    def test_positions_tiki_finds_tactical_are_left_out(self):
        bands, counts, _ = self.convert([False, True])
        self.assertEqual(counts["tactical"], 1)
        self.assertEqual([len(band) for band in bands], [0, 0, 0, 1])

    def test_sample_rows_name_their_band_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.parquet(tmp)
            with mock.patch.object(lichess_evals, "quiet_flags", return_value=[True, True]):
                rows = lichess_evals.sample_rows((path, 0, 10, 1, SETTINGS))
        self.assertEqual([(row["file"], row["label"], row["depth"]) for row in rows],
                         [("train-00000-d22-24.bin", 40, 23), ("train-00000-d30+.bin", -25, 31)])


if __name__ == "__main__":
    unittest.main()
