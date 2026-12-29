#ifndef TIKI_SEE_H
#define TIKI_SEE_H

#include "types.h"
#include "board.h"
#include "attack_mask.h"
#include "move_encoding.h"

/**
 * Static exchange evaluation: the material balance of the capture sequence on a move's target
 * square, each side recapturing with its least valuable piece and stopping when it would lose
 * by continuing. Used to order losing captures last and to skip them in quiescence.
 */

/* Piece values for SEE only (P, N, B, R, Q, K, then black). */
static const int see_values[12] = { 100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000 };

/* All pieces of both colours attacking 'sq' with the given occupancy (so x-rays appear as pieces are removed). */
static inline_always bitboard attackers_to(const board_t* board, square sq, bitboard occupancy) {
    return (pawn_attack(sq, black) & board->pieces[P]) |
           (pawn_attack(sq, white) & board->pieces[p]) |
           (knight_attack(sq) & (board->pieces[N] | board->pieces[n])) |
           (king_attack(sq) & (board->pieces[K] | board->pieces[k])) |
           (bishop_attack(sq, occupancy) & (board->pieces[B] | board->pieces[b] | board->pieces[Q] | board->pieces[q])) |
           (rook_attack(sq, occupancy) & (board->pieces[R] | board->pieces[r] | board->pieces[Q] | board->pieces[q]));
}

/* Piece of colour 'c' on 'sq', or none. */
static inline_always piece piece_on(const board_t* board, square sq, colour c) {
    const int* pieces = c == white ? white_pieces : black_pieces;
    for (int i = 0; i < 6; i++) {
        if (is_bit_set(&board->pieces[pieces[i]], sq)) return pieces[i];
    }
    return none;
}

/* Value of the piece a capture takes (a pawn for en passant), 0 if not a capture. */
static inline_always int captured_value(const board_t* board, move_t move) {
    if (!get_capture_flag(move)) return 0;
    if (get_enpassant_flag(move)) return see_values[P];
    piece victim = piece_on(board, get_target_square(move), board->side ^ 1);
    return victim == none ? 0 : see_values[victim];
}

static inline_always int see(const board_t* board, move_t move) {
    const square target = get_target_square(move);
    bitboard occupancy = board->occupancy[both];
    int gain[32];
    int d = 0;

    gain[0] = captured_value(board, move);
    if (get_enpassant_flag(move)) {
        occupancy ^= 1ULL << (board->side == white ? target + 8 : target - 8);
    }

    piece attacker = get_piece_moved(move);
    bitboard from = 1ULL << get_source_square(move);

    do {
        d++;
        /* Speculative, the score if the other side recaptures the piece now on 'target'. No early
         * exit: the usual max(-gain[d-1], gain[d]) < 0 cut keeps only the sign exact. */
        gain[d] = see_values[attacker] - gain[d - 1];

        occupancy ^= from;
        bitboard attackers = attackers_to(board, target, occupancy) & occupancy;

        /* Least valuable attacker of the side to recapture (odd d: the opponent of the mover). */
        colour side = (d & 1) ? board->side ^ 1 : board->side;
        bitboard own = attackers & board->occupancy[side];
        const int* pieces = side == white ? white_pieces : black_pieces;
        from = 0ULL;
        for (int i = 0; i < 6 && own; i++) {
            bitboard candidates = own & board->pieces[pieces[i]];
            if (!candidates) continue;
            /* The king can't recapture into a square the other side still attacks. */
            if ((pieces[i] == K || pieces[i] == k) && (attackers & board->occupancy[side ^ 1])) break;
            from = candidates & -candidates;
            attacker = pieces[i];
            break;
        }
    } while (from);

    while (--d) gain[d - 1] = -(-gain[d - 1] > gain[d] ? -gain[d - 1] : gain[d]);
    return gain[0];
}

/**
 * see(board, move) >= threshold, the question the search asks, answered without playing out the
 * whole exchange. 'swap' is how far the side that just captured is above the
 * threshold if the other side doesn't recapture, less the value of the piece it would lose if it
 * does; each side stops as soon as the result can't change. The attackers are found once, then
 * only the sliders behind a capturing piece are added (x-rays). Same rules as see: least valuable
 * attacker first, no king recapture into an attacked square, pins ignored.
 */
static inline_always bool see_ge(const board_t* board, move_t move, int threshold) {
    const square target = get_target_square(move);

    /* Even winning the captured piece for nothing doesn't reach the threshold. */
    int swap = captured_value(board, move) - threshold;
    if (swap < 0) return false;
    /* Even losing the moving piece for it stays at or above the threshold. */
    swap = see_values[get_piece_moved(move)] - swap;
    if (swap <= 0) return true;

    bitboard occupancy = board->occupancy[both] ^ (1ULL << get_source_square(move));
    if (get_enpassant_flag(move)) {
        occupancy ^= 1ULL << (board->side == white ? target + 8 : target - 8);
    }
    const bitboard diagonal = board->pieces[B] | board->pieces[b] | board->pieces[Q] | board->pieces[q];
    const bitboard straight = board->pieces[R] | board->pieces[r] | board->pieces[Q] | board->pieces[q];
    bitboard attackers = attackers_to(board, target, occupancy);

    colour side = board->side;
    bool result = true;
    while (true) {
        side ^= 1;
        attackers &= occupancy;
        const bitboard own = attackers & board->occupancy[side];
        if (!own) break;
        result = !result;

        /* Least valuable attacker (pieces in P, N, B, R, Q, K order), there is one. */
        const int* pieces = side == white ? white_pieces : black_pieces;
        int i = 0;
        bitboard candidates;
        while (!(candidates = own & board->pieces[pieces[i]])) i++;

        /* The king doesn't recapture while the other side still attacks the square. A king that
         * does recapture is then played like any other piece, as see does: leaving its square can
         * uncover a slider that takes it after all. */
        if (i == 5 && (attackers & board->occupancy[side ^ 1])) return !result;

        swap = see_values[pieces[i]] - swap;
        if (swap < (int) result) break;

        occupancy ^= candidates & -candidates;
        if (i == 0 || i == 2 || i == 4 || i == 5) attackers |= bishop_attack(target, occupancy) & diagonal;
        if (i == 3 || i == 4 || i == 5) attackers |= rook_attack(target, occupancy) & straight;
    }
    return result;
}

/* Piece values (P, N, B, R, Q, K) of the pruning test below. The king's is 0: a king move is legal, so nothing
 * takes it back. */
static const int prune_values[6] = { 100, 300, 300, 500, 900, 0 };

/**
 * The pieces of 'side' that shield their king from exactly one enemy slider with 'occupancy' (the sliders go to
 * 'pinners'). A slider on 'target' is left out, the exchange takes it first.
 */
static inline_always bitboard shielding_pieces(const board_t* board, colour side, bitboard occupancy, square target,
                                               bitboard* pinners) {
    const int enemy = side == white ? p : P;                /* The enemy's pawn, its other pieces follow. */
    const square king = trailing_zero_count(board->pieces[side == white ? K : k]);
    const bitboard enemies = occupancy & ~(1ULL << target);
    const bitboard queens = board->pieces[enemy + 4];
    bitboard shields = 0;
    *pinners = 0;
    for (int straight = 0; straight < 2; straight++) {
        const bitboard sliders = (queens | board->pieces[enemy + (straight ? 3 : 2)]) & enemies;
#define KING_LINES(occ) (straight ? rook_attack(king, occ) : bishop_attack(king, occ))
        if (!(KING_LINES(0ULL) & sliders)) continue;
        const bitboard seen = KING_LINES(occupancy);
        bitboard nearest = seen & occupancy & board->occupancy[side];
        /* Without the king's nearest pieces: any slider that comes into view is behind one of them. */
        if (!(KING_LINES(occupancy ^ nearest) & sliders & ~seen)) continue;
        while (nearest) {
            const bitboard shield = nearest & -nearest;
            nearest ^= shield;
            const bitboard behind = KING_LINES(occupancy ^ shield) & sliders & ~seen;
            if (behind) {
                shields |= shield;
                *pinners |= behind;
            }
        }
#undef KING_LINES
    }
    return shields;
}

/**
 * see_ge for the pruning decisions of the search (move loop, reductions, quiescence), with prune_values and pins:
 * a side's pinned pieces don't recapture while a slider pinning them is on the board. The pins are those of the
 * position after the move, found when the side first has a recapture. A promotion counts as a pawn move, a pawn
 * taken en passant still blocks its lines, and a king's recapture ends the exchange.
 */
static inline_always bool see_ge_pins(const board_t* board, move_t move, int threshold) {
    const square target = get_target_square(move);

    int swap = -threshold;
    if (get_enpassant_flag(move)) {
        swap += prune_values[0];
    } else if (get_capture_flag(move)) {
        swap += prune_values[piece_on(board, target, board->side ^ 1) % 6];
    }
    if (swap < 0) return false;
    swap = prune_values[get_piece_moved(move) % 6] - swap;
    if (swap <= 0) return true;

    const bitboard after_move = (board->occupancy[both] ^ (1ULL << get_source_square(move))) | (1ULL << target);
    const bitboard diagonal = board->pieces[B] | board->pieces[b] | board->pieces[Q] | board->pieces[q];
    const bitboard straight = board->pieces[R] | board->pieces[r] | board->pieces[Q] | board->pieces[q];
    bitboard occupancy = after_move;
    bitboard attackers = attackers_to(board, target, occupancy);
    bitboard shields[2], pinners[2];
    bool pins_known[2] = { false, false };

    colour side = board->side;
    bool result = true;
    while (true) {
        side ^= 1;
        attackers &= occupancy;
        bitboard own = attackers & board->occupancy[side];
        if (!own) break;
        if (!pins_known[side]) {
            shields[side] = shielding_pieces(board, side, after_move, target, &pinners[side]);
            pins_known[side] = true;
        }
        if (pinners[side] & occupancy) own &= ~shields[side];
        if (!own) break;
        result = !result;

        const int* pieces = side == white ? white_pieces : black_pieces;
        int i = 0;
        bitboard candidates;
        while (!(candidates = own & board->pieces[pieces[i]])) i++;
        if (i == 5) return attackers & board->occupancy[side ^ 1] ? !result : result;

        swap = prune_values[i] - swap;
        if (swap < (int) result) break;

        occupancy ^= candidates & -candidates;
        if (i == 0 || i == 2 || i == 4) attackers |= bishop_attack(target, occupancy) & diagonal;
        if (i == 3 || i == 4) attackers |= rook_attack(target, occupancy) & straight;
    }
    return result;
}

#endif
