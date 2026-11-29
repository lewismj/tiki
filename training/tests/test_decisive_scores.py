import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import decisive_scores  # noqa: E402
from tiki_nnue import binary  # noqa: E402


def records(rows):
    """Records of (pieces, score, result) with the side to move white."""
    out = np.zeros(len(rows), dtype=binary.RECORD)
    out["pieces"] = binary.PAD
    for i, (pieces, score, result) in enumerate(rows):
        out["pieces"][i, :pieces] = np.arange(pieces)
        out["score"][i] = score
        out["result"][i] = result
    return out


class RescoredTests(unittest.TestCase):
    def test_scores_move_to_the_base_keeping_the_steps(self):
        new = decisive_scores.rescored(records([(10, 1000, 2), (10, -1190, 0), (12, 1050, 1)]), 1000, 3000, 6)
        self.assertEqual(list(new), [3000, -3190, 3050])           # Above the tables a game's draw keeps the score.

    def test_tablebase_results_set_the_sign(self):
        new = decisive_scores.rescored(records([(5, 1000, 1), (6, 1100, 0), (4, -1020, 2), (6, 1010, 2)]),
                                       1000, 3000, 6)
        self.assertEqual(list(new), [0, -3100, 3020, 3010])

    def test_rejects_other_data(self):
        with self.assertRaises(ValueError):
            decisive_scores.rescored(records([(10, 250, 2)]), 1000, 3000, 6)


class FileTests(unittest.TestCase):
    def test_only_scores_change(self):
        rows = records([(10, 1000, 2), (5, 1000, 1), (7, -1100, 0)])
        with tempfile.TemporaryDirectory() as tmp:
            source, target = os.path.join(tmp, "a.bin"), os.path.join(tmp, "b.bin")
            with open(source, "wb") as out:
                out.write(binary.MAGIC + rows.tobytes())
            count, draws, flipped = decisive_scores.rescore_file(source, target, 1000, 3000, 6)
            written = binary.load([target])
        self.assertEqual((count, draws, flipped), (3, 1, 0))
        self.assertEqual(list(written["score"]), [3000, 0, -3100])
        for field in ("pieces", "result", "side"):
            np.testing.assert_array_equal(written[field], rows[field])


if __name__ == "__main__":
    unittest.main()
