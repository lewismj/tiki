"""Threat features, the second input set (network format version 10), the same as engine/core/src/nnue/nnue.c
(see nnue.h for the definition). Change both sides together, tests/test_cross_check.py compares them.

A threat feature is a pair: a piece that attacks a square, and the piece standing on it. For each perspective
the board is oriented as for the piece features (features.feature_index: rank flipped for black, mirrored when
that side's king is on files e-h), but there are no king buckets. The rows are added into the same accumulator
as the piece features' rows.

    attacker kinds   own / their pawn, knight, bishop, rook, queen: type * 2 + (attacker's colour != perspective).
                     Kings attack nothing here.
    victims          by attacker type, either colour: pawn -> knight, rook; knight -> pawn, knight, bishop, rook,
                     queen; bishop and rook -> pawn, knight, bishop, rook; queen -> pawn, knight, bishop, rook,
                     queen. Never a king.
    one of a pair    when attacker and victim are the same type (they attack each other), only the threat
                     from the higher oriented square to the lower one is a feature.
    squares          the attacker's oriented square, and the victim's numbered within the attacker's attacks on an
                     empty board (pawns: their captures, up the board for own pawns and down for the other
                     side's, from ranks 2-7 only).

    index = KIND_OFFSET[kind] + (victim colour * len(victims) + victim slot) * KIND_SQUARES[kind]
            + SQUARE_BASE[kind][from] + (attack squares of 'kind' on 'from' below 'to')

59,808 features. A piece attacks at most 8 pieces (a knight's squares, a queen's first piece each way), the
kings none, so at most 30 * 8 = 240 are active: their int8 rows (scale QA) sum to at most 240 * 127, within
int16, and the engine adds that to the piece features' accumulator saturating, which the clamp to 0..QA after
it makes exact.
"""

import numpy as np
import torch

from .binary import PAD
from .features import BLACK, KING, WHITE

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING_TYPE = range(6)
VICTIMS = {
    PAWN: (KNIGHT, ROOK),
    KNIGHT: (PAWN, KNIGHT, BISHOP, ROOK, QUEEN),
    BISHOP: (PAWN, KNIGHT, BISHOP, ROOK),
    ROOK: (PAWN, KNIGHT, BISHOP, ROOK),
    QUEEN: (PAWN, KNIGHT, BISHOP, ROOK, QUEEN),
}
ATTACKER_KINDS = 10                         # type * 2 + their, types pawn .. queen.
MAX_THREATS = 256                           # More than the 240 that can be active.

KNIGHT_STEPS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
ROOK_DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
BISHOP_DIRECTIONS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _on_board(row, file):
    return 0 <= row < 8 and 0 <= file < 8


def _empty_attacks(kind, sq):
    """The squares a piece of 'kind' on (oriented) 'sq' attacks on an empty board, as a sorted list. Rows are
    tiki's (a8 = 0: row 0 is rank 8), so own pawns attack towards row 0."""
    piece_type, theirs = kind // 2, kind % 2
    row, file = sq >> 3, sq & 7
    if piece_type == PAWN:
        if row in (0, 7):
            return []
        step = 1 if theirs else -1
        return sorted((row + step) * 8 + file + df for df in (-1, 1) if _on_board(row + step, file + df))
    if piece_type == KNIGHT:
        return sorted((row + dr) * 8 + file + df for dr, df in KNIGHT_STEPS if _on_board(row + dr, file + df))
    directions = {BISHOP: BISHOP_DIRECTIONS, ROOK: ROOK_DIRECTIONS,
                  QUEEN: ROOK_DIRECTIONS + BISHOP_DIRECTIONS}[piece_type]
    squares = []
    for dr, df in directions:
        r, f = row + dr, file + df
        while _on_board(r, f):
            squares.append(r * 8 + f)
            r, f = r + dr, f + df
    return sorted(squares)


def _tables():
    attack_rank = np.full((ATTACKER_KINDS, 64, 64), -1, dtype=np.int64)
    square_base = np.zeros((ATTACKER_KINDS, 64), dtype=np.int64)
    kind_squares = np.zeros(ATTACKER_KINDS, dtype=np.int64)
    for kind in range(ATTACKER_KINDS):
        for sq in range(64):
            square_base[kind, sq] = kind_squares[kind]
            attacks = _empty_attacks(kind, sq)
            for rank, to in enumerate(attacks):
                attack_rank[kind, sq, to] = rank
            kind_squares[kind] += len(attacks)
    kind_offset = np.zeros(ATTACKER_KINDS, dtype=np.int64)
    total = 0
    for kind in range(ATTACKER_KINDS):
        kind_offset[kind] = total
        total += 2 * len(VICTIMS[kind // 2]) * kind_squares[kind]
    # victim_slot[attacker type][victim type]: the victim's place in VICTIMS, -1 if it isn't one.
    victim_slot = np.full((5, 6), -1, dtype=np.int64)
    for attacker, victims in VICTIMS.items():
        for slot, victim in enumerate(victims):
            victim_slot[attacker, victim] = slot
    return attack_rank, square_base, kind_squares, kind_offset, victim_slot, int(total)


ATTACK_RANK, SQUARE_BASE, KIND_SQUARES, KIND_OFFSET, VICTIM_SLOT, THREAT_INPUTS = _tables()
VICTIM_COUNT = np.array([len(VICTIMS[kind // 2]) for kind in range(ATTACKER_KINDS)], dtype=np.int64)


def threat_index(kind, oriented_from, victim_theirs, victim_type, oriented_to):
    """The feature of a threat already oriented (kind and victim colour relative to the perspective), or None if
    it isn't one (not a victim of that attacker, or the lower square's half of a same-type pair)."""
    piece_type = kind // 2
    slot = VICTIM_SLOT[piece_type, victim_type]
    rank = ATTACK_RANK[kind, oriented_from, oriented_to]
    if slot < 0 or rank < 0 or (piece_type == victim_type and oriented_from < oriented_to):
        return None
    return int(KIND_OFFSET[kind] + (victim_theirs * VICTIM_COUNT[kind] + slot) * KIND_SQUARES[kind]
               + SQUARE_BASE[kind, oriented_from] + rank)


def board_threats(pieces):
    """Every (attacker piece, its square, victim piece, its square) on the board, real squares and pieces
    (features.parse_fen's (piece, square) list), kings attacking nothing."""
    board = {sq: pc for pc, sq in pieces}
    threats = []
    for pc, sq in pieces:
        piece_type, colour = pc % 6, BLACK if pc >= 6 else WHITE
        if piece_type == KING_TYPE:
            continue
        row, file = sq >> 3, sq & 7
        if piece_type == PAWN:
            step = -1 if colour == WHITE else 1
            targets = [(row + step) * 8 + file + df for df in (-1, 1) if _on_board(row + step, file + df)]
        elif piece_type == KNIGHT:
            targets = [(row + dr) * 8 + file + df for dr, df in KNIGHT_STEPS if _on_board(row + dr, file + df)]
        else:
            directions = {BISHOP: BISHOP_DIRECTIONS, ROOK: ROOK_DIRECTIONS,
                          QUEEN: ROOK_DIRECTIONS + BISHOP_DIRECTIONS}[piece_type]
            targets = []
            for dr, df in directions:
                r, f = row + dr, file + df
                while _on_board(r, f):
                    targets.append(r * 8 + f)
                    if r * 8 + f in board:
                        break
                    r, f = r + dr, f + df
        threats.extend((pc, sq, board[to], to) for to in targets if to in board)
    return threats


def threat_features(pieces, perspective):
    """The active threat features of 'pieces' (parse_fen's list) for 'perspective', sorted."""
    king = next(sq for pc, sq in pieces if pc == KING[perspective])
    flip = 56 if perspective == BLACK else 0
    mirror = 7 if ((king ^ flip) & 7) >= 4 else 0
    features = []
    for attacker, sq, victim, to in board_threats(pieces):
        kind = (attacker % 6) * 2 + int((attacker >= 6) != (perspective == BLACK))
        victim_theirs = int((victim >= 6) != (perspective == BLACK))
        index = threat_index(kind, sq ^ flip ^ mirror, victim_theirs, victim % 6, to ^ flip ^ mirror)
        if index is not None:
            features.append(index)
    return sorted(features)


# The batch version's tables (tensors, moved to the batch's device on first use).
STEPS = 7                                   # Squares along a ray, at most.
SLOTS = 8                                   # Rays (or single squares) per piece, at most.


def _ray_table():
    """RAYS[piece][square][slot][step]: the squares a piece (tiki's 0..11, real colours) looks along, nearest
    first, -1 past the edge or unused. Pawns and knights: one square per slot (step 0); kings: none."""
    rays = np.full((12, 64, SLOTS, STEPS), -1, dtype=np.int64)
    for pc in range(12):
        piece_type, colour = pc % 6, BLACK if pc >= 6 else WHITE
        for sq in range(64):
            row, file = sq >> 3, sq & 7
            if piece_type == PAWN:
                step = -1 if colour == WHITE else 1
                singles = [(step, df) for df in (-1, 1)]
            elif piece_type == KNIGHT:
                singles = list(KNIGHT_STEPS)
            else:
                singles = None
            if piece_type == KING_TYPE:
                continue
            if singles is not None:
                for slot, (dr, df) in enumerate(singles):
                    if _on_board(row + dr, file + df):
                        rays[pc, sq, slot, 0] = (row + dr) * 8 + file + df
                continue
            directions = {BISHOP: BISHOP_DIRECTIONS, ROOK: ROOK_DIRECTIONS,
                          QUEEN: ROOK_DIRECTIONS + BISHOP_DIRECTIONS}[piece_type]
            for slot, (dr, df) in enumerate(directions):
                r, f, step = row + dr, file + df, 0
                while _on_board(r, f):
                    rays[pc, sq, slot, step] = r * 8 + f
                    r, f, step = r + dr, f + df, step + 1
    return rays


RAYS = _ray_table()
_device_tables = {}


def _tables_on(device):
    key = str(device)
    if key not in _device_tables:
        _device_tables[key] = tuple(torch.from_numpy(t).to(device) for t in
                                    (RAYS, ATTACK_RANK, SQUARE_BASE, KIND_SQUARES, KIND_OFFSET, VICTIM_SLOT,
                                     VICTIM_COUNT))
    return _device_tables[key]


def batch_threats(pieces):
    """Every threat of a batch: pieces (int32 [n, 32], binary.RECORD's pieces, PAD after the last) to
    (row, attacker piece, its square, victim piece, its square), each int64 [threats]."""
    rays, *_ = _tables_on(pieces.device)
    n = pieces.shape[0]
    valid = pieces != PAD
    piece = torch.where(valid, pieces >> 6, 0).long()
    sq = torch.where(valid, pieces & 63, 0).long()

    # The board as one piece per square, 12 for empty, and a 65th square (index 64) that is always empty.
    board = torch.full((n, 65), 12, dtype=torch.long, device=pieces.device)
    board.scatter_(1, torch.where(valid, sq, 64).long(), torch.where(valid, piece, 12))
    board[:, 64] = 12

    looks = rays[piece, sq]                                               # [n, 32, SLOTS, STEPS]
    looks = torch.where(valid[:, :, None, None], looks, -1)
    squares = torch.where(looks >= 0, looks, 64)
    occupied = board.gather(1, squares.view(n, -1)).view(squares.shape) != 12
    first = occupied.to(torch.uint8).argmax(dim=3, keepdim=True)          # The nearest piece along each ray.
    hit = occupied.any(dim=3)
    to = squares.gather(3, first).squeeze(3)                              # [n, 32, SLOTS]
    rows, entries, slots = torch.nonzero(hit, as_tuple=True)
    to = to[rows, entries, slots]
    return rows, piece[rows, entries], sq[rows, entries], board[rows, to], to


def perspective_threats(pieces, perspective, threats=None):
    """The threat features of a batch for each row's 'perspective' (int32 [n]), as EmbeddingBag inputs (flat
    indices, a start offset per row): threat_features for a whole batch, as tensor ops. 'threats' is
    batch_threats(pieces), computed once for both perspectives."""
    _, attack_rank, square_base, kind_squares, kind_offset, victim_slot, victim_count = _tables_on(pieces.device)
    if threats is None:
        threats = batch_threats(pieces)
    rows, attacker, sq, victim, to = threats
    n = pieces.shape[0]
    persp = perspective.long()

    valid = pieces != PAD
    king_piece = torch.where(persp == BLACK, KING[BLACK], KING[WHITE])
    is_king = valid & ((pieces >> 6).long() == king_piece[:, None])
    king = (pieces & 63).long().gather(1, is_king.to(torch.uint8).argmax(dim=1, keepdim=True)).squeeze(1)
    flip = persp * 56
    mirror = (((king ^ flip) & 7) >= 4).long() * 7
    orient = (flip ^ mirror)[rows]

    black = persp[rows] == BLACK
    kind = (attacker % 6) * 2 + ((attacker >= 6) != black).long()
    victim_theirs = ((victim >= 6) != black).long()
    piece_type, victim_type = attacker % 6, victim % 6
    oriented_from, oriented_to = sq ^ orient, to ^ orient
    slot = victim_slot[piece_type, victim_type]
    rank = attack_rank[kind, oriented_from, oriented_to]
    keep = (slot >= 0) & (rank >= 0) & ~((piece_type == victim_type) & (oriented_from < oriented_to))
    index = (kind_offset[kind] + (victim_theirs * victim_count[kind] + slot) * kind_squares[kind]
             + square_base[kind, oriented_from] + rank)
    rows, index = rows[keep], index[keep]
    counts = torch.bincount(rows, minlength=n)
    return index, torch.cumsum(counts, 0) - counts
