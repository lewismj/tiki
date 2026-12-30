import os
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tiki_nnue import binary
from tiki_nnue.data import batch_tensors
from tiki_nnue.export import dequantise, export, quantise, quantised_eval, read_network
from tiki_nnue.features import BLACK, WHITE, parse_fen, square
from tiki_nnue.model import THREAT_CLIP, THREAT_WIDTH, TikiNNUE, threat_columns
from tiki_nnue.threats import (ATTACKER_KINDS, ATTACK_RANK, MAX_THREATS, THREAT_INPUTS, VICTIMS, board_threats,
                               perspective_threats, threat_features, threat_index)

try:
    import chess
except ImportError:
    chess = None

POSITIONS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 3 54",
    "8/8/8/4k3/8/8/8/4KN2 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
]

# Many queens and knights in each other's way: near the most threats a position can have.
CROWDED = "QnQnQnQk/nQnQnQnQ/QnQnQnQn/nQnQnQn1/8/8/8/K7 w - - 0 1"

N, R, n, r, K, k, Q, q, P, p = 1, 3, 7, 9, 5, 11, 4, 10, 0, 6


def colour_flip(pieces):
    return [((pc + 6) % 12, sq ^ 56) for pc, sq in pieces]


def mirror(pieces):
    return [(pc, sq ^ 7) for pc, sq in pieces]


def random_fens(count, seed):
    rng = random.Random(seed)
    fens = []
    while len(fens) < count:
        board = chess.Board()
        for _ in range(rng.randrange(1, 160)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        fens.append(board.fen())
    return fens


def records_of(fens):
    return binary.encode([f"{fen} | 0 | 0.5" for fen in fens])


class ThreatFeatureTests(unittest.TestCase):

    def test_size(self):
        """Pawns 2 x 2 victims x 84 squares, knights 2 x 5 x 336, bishops and rooks 2 x 4 x 560 / 896, queens
        2 x 5 x 1456, both colours of attacker."""
        self.assertEqual(59808, THREAT_INPUTS)

    def test_every_index_is_one_threat(self):
        """Over every oriented attacker, square, victim and attacked square, each index is in range and no two
        threats share one."""
        seen = set()
        for kind in range(ATTACKER_KINDS):
            for sq in range(64):
                for to in range(64):
                    if ATTACK_RANK[kind, sq, to] < 0:
                        continue
                    for theirs in (0, 1):
                        for victim in VICTIMS[kind // 2]:
                            index = threat_index(kind, sq, theirs, victim, to)
                            if index is None:
                                continue
                            self.assertTrue(0 <= index < THREAT_INPUTS)
                            self.assertNotIn(index, seen)
                            seen.add(index)
        # Only the lower squares' halves of same-type pairs go unused.
        self.assertGreater(len(seen), THREAT_INPUTS * 0.8)

    def test_kings_attack_nothing_and_are_never_victims(self):
        pieces, _ = parse_fen("8/8/8/3k4/3K4/8/8/8 w - - 0 1")
        self.assertEqual([], threat_features(pieces, WHITE))
        pieces, _ = parse_fen("8/8/4k3/8/3N4/8/8/4K3 w - - 0 1")    # The knight checks the king: no feature.
        self.assertEqual([], threat_features(pieces, WHITE))

    def test_pawn_threats(self):
        """A white pawn on e4 takes on d5 and f5: a knight there is a threat, a bishop isn't (pawns threaten
        knights and rooks only)."""
        pieces, _ = parse_fen("4k3/8/8/3n1b2/4P3/8/8/4K3 w - - 0 1")
        threats = board_threats(pieces)
        self.assertIn((P, square("e4"), n, square("d5")), threats)
        self.assertIn((P, square("e4"), 8, square("f5")), threats)     # Found, but not a feature.
        e4, d5, f5 = square("e4"), square("d5"), square("f5")
        self.assertIsNotNone(threat_index(0, e4, 1, N, d5))           # Kind 0: own pawn (white, unoriented).
        self.assertIsNone(threat_index(0, e4, 1, 2, f5))              # 2: bishop.

    def test_sliders_stop_at_the_first_piece(self):
        pieces, _ = parse_fen("4k3/8/8/8/r2n3R/8/8/4K3 w - - 0 1")
        threats = board_threats(pieces)
        self.assertIn((R, square("h4"), n, square("d4")), threats)
        self.assertNotIn((R, square("h4"), r, square("a4")), threats)

    def test_same_type_pairs_count_once(self):
        """Two rooks attacking each other are one feature per perspective, not two."""
        pieces, _ = parse_fen("4k3/8/8/8/r6R/8/8/4K3 w - - 0 1")
        self.assertEqual(2, len(board_threats(pieces)))
        self.assertEqual(1, len(threat_features(pieces, WHITE)))
        self.assertEqual(1, len(threat_features(pieces, BLACK)))

    def test_colour_symmetric(self):
        """The colour-flipped position seen by the other side has exactly the same features."""
        for fen in POSITIONS:
            pieces, _ = parse_fen(fen)
            self.assertEqual(threat_features(pieces, WHITE), threat_features(colour_flip(pieces), BLACK), fen)
            self.assertEqual(threat_features(pieces, BLACK), threat_features(colour_flip(pieces), WHITE), fen)

    def test_mirrored_by_the_king(self):
        """Mirroring the whole board gives the same features (the perspective's king decides the mirror)."""
        for fen in POSITIONS:
            pieces, _ = parse_fen(fen)
            for side in (WHITE, BLACK):
                self.assertEqual(threat_features(pieces, side), threat_features(mirror(pieces), side), fen)

    def test_at_most_max_threats(self):
        pieces, _ = parse_fen(CROWDED)
        for side in (WHITE, BLACK):
            count = len(threat_features(pieces, side))
            self.assertLessEqual(count, 240)
            self.assertGreater(count, 100)
        self.assertLessEqual(240, MAX_THREATS)

    def check_batch(self, fens):
        records = records_of(fens)
        tensors = batch_tensors(records, threats=True)
        stm_index, stm_offset, nstm_index, nstm_offset = tensors[7]
        ends = lambda offsets, total: list(offsets[1:].tolist()) + [total]
        for i, fen in enumerate(fens):
            pieces, side = parse_fen(fen)
            for index, offset, perspective in ((stm_index, stm_offset, side), (nstm_index, nstm_offset, side ^ 1)):
                start, end = offset[i].item(), ends(offset, len(index))[i]
                self.assertEqual(threat_features(pieces, perspective), sorted(index[start:end].tolist()), fen)

    def test_batch_matches_reference(self):
        self.check_batch(POSITIONS + [CROWDED])

    @unittest.skipUnless(chess, "python-chess not installed")
    def test_batch_matches_reference_on_random_games(self):
        self.check_batch(random_fens(300, seed=7))

    def test_batch_without_threats_is_unchanged(self):
        self.assertEqual(7, len(batch_tensors(records_of(POSITIONS))))
        self.assertEqual(8, len(batch_tensors(records_of(POSITIONS), threats=True)))

    def test_empty_threat_rows(self):
        """A position with no threats has an empty bag (an offset equal to the next one)."""
        pieces = records_of(["4k3/8/8/8/8/8/8/4K3 w - - 0 1", POSITIONS[0]])
        _, offsets = perspective_threats(*self._pieces_side(pieces))
        self.assertEqual([0, 0], offsets.tolist())

    @staticmethod
    def _pieces_side(records):
        pieces = torch.from_numpy(np.ascontiguousarray(records["pieces"].view("<i2"))).int() & 0xFFFF
        side = torch.from_numpy(records["side"]).int()
        return pieces, side, None


class ThreatModelTests(unittest.TestCase):

    def test_zero_threat_rows_match_the_plain_model(self):
        """A threat model made from a plain one's weights (its threat rows zero, as --init leaves them) gives the
        same output."""
        torch.manual_seed(1)
        plain = TikiNNUE(factoriser=True)
        threat = TikiNNUE(factoriser=True, threats=True)
        state = dict(plain.state_dict(), **{"threat.weight": threat.threat.weight.detach().clone()})
        threat.load_state_dict(state)
        tensors = batch_tensors(records_of(POSITIONS), threats=True)
        a = plain(*tensors[:5])
        b = threat(*tensors[:5], tensors[7])
        self.assertTrue(torch.allclose(a, b))

    def test_threat_rows_change_the_output_and_learn(self):
        torch.manual_seed(2)
        model = TikiNNUE(threats=True)
        tensors = batch_tensors(records_of(POSITIONS), threats=True)
        before = model(*tensors[:5], tensors[7]).detach()
        with torch.no_grad():
            model.threat.weight.normal_(0.0, 0.2)
        self.assertFalse(torch.allclose(before, model(*tensors[:5], tensors[7])))
        model.threat.weight.data.zero_()
        model(*tensors[:5], tensors[7]).sum().backward()
        self.assertGreater(model.threat.weight.grad.abs().sum().item(), 0.0)

    def test_threat_rows_add_to_their_columns_only(self):
        """A threat row feeds the first THREAT_WIDTH / 2 pairs (both halves); the other values are the piece
        features' alone."""
        torch.manual_seed(5)
        model = TikiNNUE(threats=True)
        with torch.no_grad():
            model.threat.weight.normal_(0.0, 0.2)
        tensors = batch_tensors(records_of(POSITIONS), threats=True)
        pieces = model.piece_accumulators(*tensors[:4])
        both = model.accumulators(*tensors[:4], tensors[7])
        columns = threat_columns(model.hidden)
        self.assertEqual(THREAT_WIDTH, len(columns))
        rest = torch.ones(model.hidden, dtype=torch.bool)
        rest[columns] = False
        for piece, total in zip(pieces, both):
            self.assertTrue(torch.equal(piece[:, rest], total[:, rest]))
            self.assertFalse(torch.equal(piece[:, columns], total[:, columns]))

    def test_needs_the_threat_features(self):
        model = TikiNNUE(threats=True)
        with self.assertRaises(ValueError):
            model(*batch_tensors(records_of(POSITIONS))[:5])

    def test_clip(self):
        model = TikiNNUE(threats=True)
        with torch.no_grad():
            model.threat.weight.fill_(3.0)
        model.clip_weights()
        self.assertAlmostEqual(THREAT_CLIP, model.threat.weight.max().item(), places=6)

    def test_file_round_trip_and_quantised_eval(self):
        """Version 11 writes and reads back the threat rows (int8 at QA, THREAT_WIDTH wide), and the integer
        evaluation stays close to the float model."""
        torch.manual_seed(3)
        model = TikiNNUE(threats=True)
        with torch.no_grad():
            model.threat.weight.normal_(0.0, 0.05)
        model.clip_weights()
        network = quantise(model)
        self.assertEqual(np.int8, network["threat_weights"].dtype)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "net.nnue")
            export(model, path)
            back = read_network(path)
            with open(path, "rb") as file:
                header = file.read(28)
        self.assertEqual(11, int.from_bytes(header[8:12], "little"))
        self.assertEqual(THREAT_INPUTS, int.from_bytes(header[20:24], "little"))
        self.assertEqual(THREAT_WIDTH, int.from_bytes(header[24:28], "little"))
        for name, array in network.items():
            np.testing.assert_array_equal(array, back[name], name)
        exact = dequantise(back)
        self.assertTrue(exact.threats)
        tensors = batch_tensors(records_of(POSITIONS), threats=True)
        floats = (exact(*tensors[:5], tensors[7]) * 400).tolist()
        for fen, value in zip(POSITIONS, floats):
            self.assertLess(abs(quantised_eval(back, fen) - value), 3, fen)


if __name__ == "__main__":
    unittest.main()
