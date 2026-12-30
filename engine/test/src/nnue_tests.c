#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "unity.h"
#include "nnue_tests.h"

#include "../../core/src/board.h"
#include "../../core/src/random.h"
#include "../../core/src/uci.h"
#include "../../core/src/nnue/nnue.h"
#include "../../core/src/datagen.h"
#include "core/tiki.h"
#include "../../core/src/search_constants.h"
#include "../../core/src/move_generator.h"
#include "test_network.h"
#include "test_positions.h"

#define START_FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

static const char* const positions[] = {
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
        "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 3 54",
};
#define POSITION_COUNT ((int) (sizeof(positions) / sizeof(positions[0])))

/* The property tests (an invariant in every position) also run over the shared test_positions. */
#define PROPERTY_POSITION_COUNT (POSITION_COUNT + TEST_POSITION_COUNT)
static const char* property_position(int i) {
    return i < POSITION_COUNT ? positions[i] : test_positions[i - POSITION_COUNT];
}


static uint8_t* saved_network(size_t* size);

#ifdef _WIN32
#define TEMP_TEMPLATE "tiki_nnue_test_XXXXXX"       /* No /tmp, the current directory. */
#else
#define TEMP_TEMPLATE "/tmp/tiki_nnue_test_XXXXXX"
#endif

static int compare_ints(const void* a, const void* b) {
    return *(const int*) a - *(const int*) b;
}

static int sorted_features(const board_t* board, colour perspective, int* features) {
    int n = nnue_active_features(board, perspective, features);
    qsort(features, n, sizeof(int), compare_ints);
    return n;
}

/* occupancy[] from pieces[], for the boards built here (the output bucket counts occupancy[both]). */
static void set_occupancy(board_t* board) {
    board->occupancy[white] = board->occupancy[black] = 0;
    for (int pc = P; pc <= k; pc++) board->occupancy[pc < p ? white : black] |= board->pieces[pc];
    board->occupancy[both] = board->occupancy[white] | board->occupancy[black];
}

/* Colours swapped and the board flipped vertically, the same position for the other side. */
static void colour_flip(const board_t* in, board_t* out) {
    memset(out, 0, sizeof(*out));
    for (int pc = P; pc <= k; pc++) {
        bitboard pieces = in->pieces[pc];
        int flipped = pc < p ? pc + 6 : pc - 6;
        while (pieces) out->pieces[flipped] |= 1ULL << (get_lsb_and_pop_bit(&pieces) ^ 56);
    }
    set_occupancy(out);
    out->side = in->side ^ 1;
    out->en_passant = none_sq;
}

/* Files reversed (castling ignored, the features don't use it). */
static void mirror(const board_t* in, board_t* out) {
    memset(out, 0, sizeof(*out));
    for (int pc = P; pc <= k; pc++) {
        bitboard pieces = in->pieces[pc];
        while (pieces) out->pieces[pc] |= 1ULL << (get_lsb_and_pop_bit(&pieces) ^ 7);
    }
    set_occupancy(out);
    out->side = in->side;
    out->en_passant = none_sq;
}

/* Bucket b's first layer unit u's weight for input i (the side to move's 384 first), wherever the engine keeps it. */
static int8_t* l1_weight(int b, int u, int i) {
    return &nnue_net.l1_weights[nnue_l1_index(b, u, i)];
}

/* The same for the skip units (k 0 is sum 14, 1 is sum 15), int16 at QS. */
static int16_t* skip_weight(int b, int k, int i) {
    return &nnue_net.skip_weights[nnue_skip_index(b, k, i)];
}

/* The same for the second hidden layer: unit u's weight for activation i of the first layer. */
static int8_t* l2_weight(int b, int u, int i) {
    return &nnue_net.l2_weights[nnue_l2_index(b, u, i)];
}

/* Small random feature weights (the accumulators stay well inside int16, many within 0..QA), int8
 * hidden weights over their whole range, skip weights over the trainer's range (+-127 / 64 at QS, 2032),
 * biases that put the hidden units on both sides of CReLU's range, and output weights of either sign (the
 * trainer's range, +-127 / 64, at scale QO). The int8 rows 14 and 15 are random too: they must not count. */
static void random_network(uint32_t seed) {
    const int out_scale = NNUE_QO / NNUE_QW;
    const int skip_max = 127 * (NNUE_QS / NNUE_QW);
    TEST_ASSERT_TRUE(nnue_allocate());
    uint32_t state = seed;
    for (size_t i = 0; i < (size_t) NNUE_INPUTS * NNUE_HIDDEN; i++)
        nnue_net.ft_weights[i] = (int16_t) ((int) (next_random_32(&state) % 129) - 64);
    for (int i = 0; i < NNUE_HIDDEN; i++)
        nnue_net.ft_bias[i] = (int16_t) ((int) (next_random_32(&state) % 201) - 50);
    for (int b = 0; b < NNUE_OUTPUT_BUCKETS; b++) {
        for (int u = 0; u < NNUE_L1; u++) {
            for (int i = 0; i < NNUE_L1_INPUTS; i++) *l1_weight(b, u, i) = (int8_t) ((int) (next_random_32(&state) % 256) - 128);
            nnue_net.l1_bias[b][u] = (int32_t) (next_random_32(&state) % (4 * NNUE_QH)) - 2 * NNUE_QH;
        }
        for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
            for (int i = 0; i < NNUE_L1_INPUTS; i++) {
                *skip_weight(b, k, i) = (int16_t) ((int) (next_random_32(&state) % (2 * skip_max + 1)) - skip_max);
            }
        }
        for (int u = 0; u < NNUE_L2; u++) {
            for (int i = 0; i < NNUE_L2_INPUTS; i++) *l2_weight(b, u, i) = (int8_t) ((int) (next_random_32(&state) % 256) - 128);
            nnue_net.l2_bias[b][u] = (int32_t) (next_random_32(&state) % (4 * NNUE_QH)) - 2 * NNUE_QH;
        }
        for (int i = 0; i < NNUE_OUT_INPUTS; i++) {
            nnue_net.out_weights[b][i] = (int16_t) (((int) (next_random_32(&state) % 255) - 127) * out_scale);
        }
        nnue_net.out_bias[b] = ((int32_t) (next_random_32(&state) % 200001) - 100000) * out_scale;
    }
    nnue_split_skip_weights();
}


void test_nnue_feature_index_known_values() {
    /* Start position, white's king e1 is mirrored to d1: bucket 7 * 4 + 3 = 31. */
    const int base = 31 * NNUE_PIECE_SQUARES;
    TEST_ASSERT_EQUAL_INT(base + 0 * 64 + (e2 ^ 7), nnue_feature_index(white, e1, P, e2));   /* 21875 */
    TEST_ASSERT_EQUAL_INT(21875, nnue_feature_index(white, e1, P, e2));
    TEST_ASSERT_EQUAL_INT(22396, nnue_feature_index(white, e1, Q, d1));                     /* own queen, kind 8 */
    TEST_ASSERT_EQUAL_INT(22467, nnue_feature_index(white, e1, k, e8));                     /* kings share kind 10 */
    TEST_ASSERT_EQUAL_INT(21899, nnue_feature_index(white, e1, p, e7));                     /* their pawn, kind 1 */

    /* Black's view of its own e7 pawn is white's view of e2. */
    TEST_ASSERT_EQUAL_INT(21875, nnue_feature_index(black, e8, p, e7));

    /* King on a1, no mirror: bucket 28, white pawn a2 = 48. */
    TEST_ASSERT_EQUAL_INT(28 * NNUE_PIECE_SQUARES + 48, nnue_feature_index(white, a1, P, a2));
}

void test_nnue_features_in_range_and_unique() {
    int features[NNUE_MAX_ACTIVE];
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board;
        parse_fen(property_position(i), &board);
        for (int c = white; c <= black; c++) {
            int n = sorted_features(&board, c, features);
            TEST_ASSERT_EQUAL_INT(pop_count(board.occupancy[both]), n);
            for (int f = 0; f < n; f++) {
                TEST_ASSERT_TRUE(features[f] >= 0 && features[f] < NNUE_INPUTS);
                if (f) TEST_ASSERT_TRUE(features[f] != features[f - 1]);
            }
        }
    }
}

void test_nnue_feature_symmetry() {
    int a[NNUE_MAX_ACTIVE], b[NNUE_MAX_ACTIVE];
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board, flipped, mirrored;
        parse_fen(property_position(i), &board);
        colour_flip(&board, &flipped);
        mirror(&board, &mirrored);

        for (int c = white; c <= black; c++) {
            /* Colour flip swaps the perspectives. */
            int n = sorted_features(&board, c, a);
            TEST_ASSERT_EQUAL_INT(n, sorted_features(&flipped, c ^ 1, b));
            TEST_ASSERT_EQUAL_INT_ARRAY(a, b, n);

            /* Horizontal mirror doesn't change anything ("_hm"). */
            TEST_ASSERT_EQUAL_INT(n, sorted_features(&mirrored, c, b));
            TEST_ASSERT_EQUAL_INT_ARRAY(a, b, n);
        }
    }
}

/* An evaluation of 'out' (the output layer's sum, scale QU * QO) plus 'skip' (scale QH), as nnue.h. */
static int expected_eval(int64_t out, int64_t skip) {
    return (int) ((out * (NNUE_QH / NNUE_QU) + skip * NNUE_QO) * NNUE_SCALE / ((int64_t) NNUE_QH * NNUE_QO));
}

void test_nnue_evaluate_known_value() {
    TEST_ASSERT_TRUE(nnue_allocate());
    board_t board;
    parse_fen(START_FEN, &board);

    /* 32 pieces, both queens: the last output bucket. */
    const int b = NNUE_OUTPUT_BUCKETS - 1;
    TEST_ASSERT_EQUAL_INT(b, nnue_board_bucket(&board));
    TEST_ASSERT_EQUAL_INT(0, nnue_evaluate(&board));

    /* Only the output bias, QU * QO is 1.0, which is SCALE centipawns. */
    nnue_net.out_bias[b] = NNUE_QU * NNUE_QO;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* First layer unit 0 at 1.0 (bias QH): its CReLU activation (input 0 of the output) is 127, 1.0, and with
     * output weight 1.0 (QO) adds SCALE. */
    nnue_net.l1_bias[b][0] = NNUE_QH;
    nnue_net.out_weights[b][0] = NNUE_QO;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));

    /* CReLU clamps at 1.0, a larger sum doesn't add more, and at 0 below it. */
    nnue_net.l1_bias[b][0] = 3 * NNUE_QH;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.l1_bias[b][0] = -NNUE_QH;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* Its SqrCReLU activation (input L1 of the output): (QH * QH + 2^18) >> 19 = 126 at 1.0, at half 1.0 a quarter
     * of that, rounded ((4064 * 4064 + 2^18) >> 19 = 32), while CReLU gives 64 there ((4064 + 32) >> 6). */
    nnue_net.out_weights[b][0] = 0;
    nnue_net.out_weights[b][NNUE_L1] = NNUE_QO;
    nnue_net.l1_bias[b][0] = NNUE_QH;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 126) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.l1_bias[b][0] = NNUE_QH / 2;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 32) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.out_weights[b][0] = NNUE_QO;
    nnue_net.out_weights[b][NNUE_L1] = 0;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 64) * NNUE_QO, 0), nnue_evaluate(&board));
    /* And just below a half step of CReLU: (4031 + 32) >> 6 = 63. */
    nnue_net.l1_bias[b][0] = NNUE_QH / 2 - 33;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + ((NNUE_QH / 2 - 33 + 32) >> 6)) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.out_weights[b][0] = 0;
    nnue_net.l1_bias[b][0] = 0;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* Second layer unit 1 at 1.0 by its bias: its CReLU activation (output input 2 * L1 + 1) with weight QO. */
    nnue_net.l2_bias[b][1] = NNUE_QH;
    nnue_net.out_weights[b][NNUE_L2_INPUTS + 1] = NNUE_QO;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));
    /* Its SqrCReLU activation (output input 2 * L1 + L2 + 1) is 126. */
    nnue_net.out_weights[b][NNUE_L2_INPUTS + 1] = 0;
    nnue_net.out_weights[b][NNUE_L2_INPUTS + NNUE_L2 + 1] = NNUE_QO;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 126) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.out_weights[b][NNUE_L2_INPUTS + NNUE_L2 + 1] = 0;
    nnue_net.out_weights[b][NNUE_L2_INPUTS + 1] = NNUE_QO;
    nnue_net.l2_bias[b][1] = 0;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* The same through the first layer: unit 3 at 1.0 gives activation 127, weight QW (1.0) on it makes second
     * layer unit 1 exactly QH. */
    nnue_net.l1_bias[b][3] = NNUE_QH;
    *l2_weight(b, 1, 3) = NNUE_QW;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));
    /* And through its SqrCReLU activation (first layer input L1 + 3, 126): 126 * 64 of QH, (+ 32) >> 6 is 126. */
    *l2_weight(b, 1, 3) = 0;
    *l2_weight(b, 1, NNUE_L1 + 3) = NNUE_QW;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 126) * NNUE_QO, 0), nnue_evaluate(&board));
    *l2_weight(b, 1, NNUE_L1 + 3) = 0;
    nnue_net.l1_bias[b][3] = 0;
    nnue_net.out_weights[b][NNUE_L2_INPUTS + 1] = 0;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* The skip: first layer sums 14 - 15, scale QH, not clamped. */
    nnue_net.l1_bias[b][NNUE_SKIP_PLUS] = NNUE_QH;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.l1_bias[b][NNUE_SKIP_PLUS] = 3 * NNUE_QH;
    TEST_ASSERT_EQUAL_INT(4 * NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.l1_bias[b][NNUE_SKIP_MINUS] = NNUE_QH / 2;
    TEST_ASSERT_EQUAL_INT(expected_eval(NNUE_QU * NNUE_QO, 3 * NNUE_QH - NNUE_QH / 2), nnue_evaluate(&board));
    nnue_net.l1_bias[b][NNUE_SKIP_PLUS] = nnue_net.l1_bias[b][NNUE_SKIP_MINUS] = 0;
    /* Sums 14 and 15 are activations too (the output's inputs 14 and L1 + 14). */
    nnue_net.l1_bias[b][NNUE_SKIP_PLUS] = NNUE_QH;
    nnue_net.out_weights[b][NNUE_SKIP_PLUS] = NNUE_QO;
    TEST_ASSERT_EQUAL_INT(3 * NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.out_weights[b][NNUE_SKIP_PLUS] = 0;
    nnue_net.l1_bias[b][NNUE_SKIP_PLUS] = 0;

    /* From the accumulator: units 0 and its partner 384 both at QA, their product is 1.0, input QI; first layer
     * weight 1.0 (QW) on the side to move's input 0 makes unit 1 exactly QH, 1.0, and its output weight 1.0 (QO)
     * adds SCALE. */
    nnue_net.out_weights[b][1] = NNUE_QO;
    const int partner = NNUE_HIDDEN / 2;
    nnue_net.ft_bias[0] = NNUE_QA;
    nnue_net.ft_bias[partner] = NNUE_QA;
    *l1_weight(b, 1, 0) = NNUE_QW;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));

    /* The same through the other side's input 0 (the biases are in both accumulators): the same. */
    *l1_weight(b, 1, 0) = 0;
    *l1_weight(b, 1, NNUE_HIDDEN / 2) = NNUE_QW;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));

    /* Each value clamps at QA, a larger accumulator doesn't add more; either at 0 or below makes the
     * product 0. */
    nnue_net.ft_bias[0] = 2 * NNUE_QA;
    TEST_ASSERT_EQUAL_INT(2 * NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.ft_bias[0] = -NNUE_QA;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));
    nnue_net.ft_bias[0] = NNUE_QA;
    nnue_net.ft_bias[partner] = 0;
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));

    /* Half times all: (128 * 255 + 256) >> 9 = 64 (63.75 rounded), so first layer unit 1 is 64 * QW, its
     * activation (64 * 64 + 32) >> 6 = 64. 127 * 255 is 63.25: 63. */
    nnue_net.ft_bias[0] = 128;
    nnue_net.ft_bias[partner] = NNUE_QA;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 64) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.ft_bias[0] = 127;
    TEST_ASSERT_EQUAL_INT(expected_eval((int64_t) (NNUE_QU + 63) * NNUE_QO, 0), nnue_evaluate(&board));
    nnue_net.ft_bias[0] = 128;
    *l1_weight(b, 1, 0) = 0;
    nnue_net.out_weights[b][1] = 0;

    /* The skip units take their weights from skip_weights (int16 at QS), not the int8 rows 14 and 15. Input 0 is
     * 64 (above): an int8 weight on unit 14 counts for nothing. */
    *l1_weight(b, NNUE_SKIP_PLUS, 0) = 100;
    nnue_split_skip_weights();                      /* As loading does: rows 14 and 15 come from the skip weights. */
    TEST_ASSERT_EQUAL_INT(NNUE_SCALE, nnue_evaluate(&board));
    TEST_ASSERT_EQUAL_INT8(0, *l1_weight(b, NNUE_SKIP_PLUS, 0));
    /* Skip weight 1.0 (QS) on it: 64 * QS at scale QI * QS is 64 * QW at QH, exactly (64 * 1024 + 8) >> 4. */
    *skip_weight(b, 0, 0) = NNUE_QS;
    nnue_split_skip_weights();
    TEST_ASSERT_EQUAL_INT(expected_eval(NNUE_QU * NNUE_QO, 64 * NNUE_QW), nnue_evaluate(&board));
    /* A weight finer than QW can carry: 1 / 1024. The sum 64 is (64 + 8) >> 4 = 4 at QH, on unit 15 -4. */
    *skip_weight(b, 0, 0) = 0;
    *skip_weight(b, 1, 0) = 1;
    nnue_split_skip_weights();
    TEST_ASSERT_EQUAL_INT(expected_eval(NNUE_QU * NNUE_QO, -4), nnue_evaluate(&board));
    /* Rounding: 8 rounds up (8 + 8) >> 4 = 1, 7 down to 0, and -8 up to 0 ((-8 + 8) >> 4), -9 down to -1 (floor). */
    nnue_net.ft_bias[0] = 2;                        /* (2 * 255 + 256) >> 9 = 1: input 0 is 1. */
    *skip_weight(b, 1, 0) = 0;
    /* And the split (16 h + l) at its edges: l = -8 and 7, |w| = 2032. */
    const int cases[][2] = { { 8, 1 }, { 7, 0 }, { -8, 0 }, { -9, -1 }, { 24, 2 }, { -24, -1 }, { -25, -2 },
                             { 2032, 127 }, { -2032, -127 }, { 2031, 127 }, { -2025, -126 } };
    for (int c = 0; c < (int) (sizeof(cases) / sizeof(cases[0])); c++) {
        *skip_weight(b, 0, 0) = (int16_t) cases[c][0];
        nnue_split_skip_weights();
        TEST_ASSERT_EQUAL_INT(expected_eval(NNUE_QU * NNUE_QO, cases[c][1]), nnue_evaluate(&board));
        TEST_ASSERT_EQUAL_INT(nnue_output_scalar(&(nnue_accumulator_t) { 0 }, white, b),
                              nnue_output(&(nnue_accumulator_t) { 0 }, white, b));
    }
    nnue_free();
}

void test_nnue_output_buckets() {
    /* The piece count part: (pieces - 2) / 4. */
    TEST_ASSERT_EQUAL_INT(0, nnue_piece_bucket(2));
    TEST_ASSERT_EQUAL_INT(0, nnue_piece_bucket(5));
    TEST_ASSERT_EQUAL_INT(1, nnue_piece_bucket(6));
    TEST_ASSERT_EQUAL_INT(6, nnue_piece_bucket(29));
    TEST_ASSERT_EQUAL_INT(7, nnue_piece_bucket(30));
    TEST_ASSERT_EQUAL_INT(7, nnue_piece_bucket(32));
    /* Times 4, plus 2 for the side to move's queen and 1 for the other side's. */
    TEST_ASSERT_EQUAL_INT(0, nnue_output_bucket(2, false, false));
    TEST_ASSERT_EQUAL_INT(1, nnue_output_bucket(3, false, true));
    TEST_ASSERT_EQUAL_INT(2, nnue_output_bucket(3, true, false));
    TEST_ASSERT_EQUAL_INT(4 * 2 + 3, nnue_output_bucket(10, true, true));
    TEST_ASSERT_EQUAL_INT(31, nnue_output_bucket(32, true, true));

    static const struct { const char* fen; int bucket; } cases[] = {
            { START_FEN, 31 },
            { "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 30 },  /* Only white's queen, white to move. */
            { "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", 29 },  /* The same, black to move. */
            { "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1", 29 },
            { "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 8 },                  /* 10 pieces, no queens. */
            { "4k3/8/8/8/8/8/8/3QK3 b - - 0 1", 1 },
            { "4k3/8/8/8/8/8/8/2QQK3 w - - 0 1", 2 },                            /* Two queens count as one. */
            { "4k3/pppp4/8/8/8/8/PPPPPPP1/QQ2K3 b - - 0 1", 3 * 4 + 1 },         /* 15 pieces. */
    };
    for (int i = 0; i < (int) (sizeof(cases) / sizeof(cases[0])); i++) {
        board_t board;
        parse_fen(cases[i].fen, &board);
        TEST_ASSERT_EQUAL_INT_MESSAGE(cases[i].bucket, nnue_board_bucket(&board), cases[i].fen);
    }

    /* A position's evaluation uses its bucket's layer stack and no other. */
    random_network(99);
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board;
        parse_fen(property_position(i), &board);
        const int bucket = nnue_board_bucket(&board);
        const int before = nnue_evaluate(&board);

        const int other = (bucket + 1) % NNUE_OUTPUT_BUCKETS;
        nnue_net.out_bias[other] += NNUE_QU * NNUE_QO;
        nnue_net.l1_bias[other][3] += NNUE_QH;
        nnue_net.l2_bias[other][9] += NNUE_QH;
        *l1_weight(other, 5, 7) ^= 0x55;
        *skip_weight(other, 1, 7) = (int16_t) -*skip_weight(other, 1, 7);
        *skip_weight(other, 0, 9) = (int16_t) (*skip_weight(other, 0, 9) == 0 ? 1000 : 0);
        nnue_split_skip_weights();
        *l2_weight(other, 6, 8) ^= 0x55;
        TEST_ASSERT_EQUAL_INT_MESSAGE(before, nnue_evaluate(&board), property_position(i));
        *l2_weight(other, 6, 8) ^= 0x55;
        *l1_weight(other, 5, 7) ^= 0x55;
        nnue_net.l2_bias[other][9] -= NNUE_QH;
        nnue_net.l1_bias[other][3] -= NNUE_QH;
        nnue_net.out_bias[other] -= NNUE_QU * NNUE_QO;

        /* +1.0 on its own output bias is +SCALE centipawns (give or take the truncating division). */
        nnue_net.out_bias[bucket] += NNUE_QU * NNUE_QO;
        TEST_ASSERT_INT_WITHIN_MESSAGE(1, before + NNUE_SCALE, nnue_evaluate(&board), property_position(i));
        nnue_net.out_bias[bucket] -= NNUE_QU * NNUE_QO;
    }
    nnue_free();
}

void test_nnue_file_keeps_hidden_weight_order() {
    /* The engine keeps the hidden weights grouped for its SIMD (nnue_l1_index, nnue_l2_index), the file in
     * the trainer's order: bucket, unit, input. Weight [3][5][300] of the first layer, skip unit 1's [3][300]
     * and the second layer's [3][5][20] are the values at those places in the file. */
    random_network(4711);
    *l1_weight(3, 5, 300) = 77;
    *l1_weight(3, 5, 301) = -78;
    *skip_weight(3, 1, 300) = 1999;
    nnue_split_skip_weights();
    *l2_weight(3, 5, 20) = 55;
    *l2_weight(3, 5, 21) = -56;
    size_t size;
    uint8_t* data = saved_network(&size);
    const size_t l1_count = (size_t) NNUE_OUTPUT_BUCKETS * NNUE_L1 * NNUE_L1_INPUTS;
    const size_t skip_count = (size_t) NNUE_OUTPUT_BUCKETS * NNUE_SKIP_UNITS * NNUE_HIDDEN;
    const size_t l2_count = (size_t) NNUE_OUTPUT_BUCKETS * NNUE_L2 * NNUE_L2_INPUTS;
    const size_t l1_at = 8 + 3 * sizeof(uint32_t) + ((size_t) NNUE_INPUTS * NNUE_HIDDEN + NNUE_HIDDEN) * sizeof(int16_t);
    const size_t at = l1_at + ((size_t) 3 * NNUE_L1 + 5) * NNUE_L1_INPUTS + 300;
    TEST_ASSERT_EQUAL_INT8(77, (int8_t) data[at]);
    TEST_ASSERT_EQUAL_INT8(-78, (int8_t) data[at + 1]);
    /* Rows 14 and 15 hold the skip weights' int8 part in memory, zeros in the file (the skip weights are there). */
    TEST_ASSERT_EQUAL_INT8((1999 + 8) >> 4, *l1_weight(3, NNUE_SKIP_MINUS, 300));
    for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
        for (int i = 0; i < NNUE_L1_INPUTS; i++) {
            TEST_ASSERT_EQUAL_INT8(0, (int8_t) data[l1_at + ((size_t) 3 * NNUE_L1 + NNUE_SKIP_PLUS + k) * NNUE_L1_INPUTS + i]);
        }
    }
    const size_t skip_at = l1_at + l1_count + sizeof(nnue_net.l1_bias);
    int16_t skip;
    memcpy(&skip, data + skip_at + (((size_t) 3 * NNUE_SKIP_UNITS + 1) * NNUE_HIDDEN + 300) * sizeof(int16_t), sizeof(skip));
    TEST_ASSERT_EQUAL_INT16(1999, skip);
    const size_t l2_at = skip_at + skip_count * sizeof(int16_t) + ((size_t) 3 * NNUE_L2 + 5) * NNUE_L2_INPUTS + 20;
    TEST_ASSERT_EQUAL_INT8(55, (int8_t) data[l2_at]);
    TEST_ASSERT_EQUAL_INT8(-56, (int8_t) data[l2_at + 1]);
    /* And every weight reads back where it was. */
    int8_t* before = malloc(l1_count + l2_count);
    int16_t* skip_before = malloc(skip_count * sizeof(int16_t));
    TEST_ASSERT_NOT_NULL(before);
    TEST_ASSERT_NOT_NULL(skip_before);
    memcpy(before, nnue_net.l1_weights, l1_count);
    memcpy(before + l1_count, nnue_net.l2_weights, l2_count);
    memcpy(skip_before, nnue_net.skip_weights, skip_count * sizeof(int16_t));
    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "order"));
    TEST_ASSERT_EQUAL_INT8_ARRAY(before, nnue_net.l1_weights, l1_count);
    TEST_ASSERT_EQUAL_INT8_ARRAY(before + l1_count, nnue_net.l2_weights, l2_count);
    TEST_ASSERT_EQUAL_INT16_ARRAY(skip_before, nnue_net.skip_weights, skip_count);
    free(skip_before);
    free(before);
    free(data);
    nnue_free();
}

void test_nnue_rejects_other_versions() {
    /* Versions 1-8 (no hidden layer, PSQT, SCReLU inputs, one hidden layer, PawnPairs) are another network: a
     * current file with any other version in its header is rejected, keeping the current network (versions 10
     * and 11 too: they need the threat features' header and rows). */
    random_network(2024);
    size_t size;
    uint8_t* data = saved_network(&size);
    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "current"));
    for (uint32_t version = 1; version <= 12; version++) {
        if (version == NNUE_VERSION) continue;
        memcpy(data + 8, &version, sizeof(version));
        TEST_ASSERT_FALSE(nnue_load_memory(data, size, "other version"));
        TEST_ASSERT_EQUAL_STRING("current", nnue_loaded_path());
    }
    /* A different width or input count too. */
    const uint32_t version = NNUE_VERSION, hidden = 512, inputs = NNUE_INPUTS + 4560;
    memcpy(data + 8, &version, sizeof(version));
    memcpy(data + 12, &inputs, sizeof(inputs));
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "other inputs"));
    const uint32_t current_inputs = NNUE_INPUTS;
    memcpy(data + 12, &current_inputs, sizeof(current_inputs));
    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "current"));
    memcpy(data + 16, &hidden, sizeof(hidden));
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "other width"));
    free(data);
    nnue_free();
}

void test_nnue_rejects_large_skip_weights() {
    /* A skip weight beyond +-NNUE_SKIP_WEIGHT_MAX (2032) doesn't split into int8 parts: such a file is rejected. */
    random_network(31337);
    *skip_weight(7, 0, 100) = NNUE_SKIP_WEIGHT_MAX;
    *skip_weight(7, 1, 101) = -NNUE_SKIP_WEIGHT_MAX;
    size_t size;
    uint8_t* data = saved_network(&size);
    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "within"));
    *skip_weight(9, 1, 5) = NNUE_SKIP_WEIGHT_MAX + 1;
    free(data);
    data = saved_network(&size);
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "beyond"));
    TEST_ASSERT_EQUAL_STRING("within", nnue_loaded_path());
    free(data);
    nnue_free();
}

void test_nnue_evaluate_colour_symmetric() {
    random_network(12345);
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board, flipped;
        parse_fen(property_position(i), &board);
        colour_flip(&board, &flipped);
        /* Same position for the other colour, same score for the side to move. */
        TEST_ASSERT_EQUAL_INT_MESSAGE(nnue_evaluate(&board), nnue_evaluate(&flipped), property_position(i));
    }
    nnue_free();
}

void test_nnue_save_load_round_trip() {
#ifdef _WIN32
    char path[] = "tiki_nnue_test_XXXXXX";      /* No /tmp, the current directory. */
#else
    char path[] = "/tmp/tiki_nnue_test_XXXXXX";
#endif
    int fd = mkstemp(path);
    TEST_ASSERT_TRUE(fd >= 0);
    close(fd);

    random_network(777);
    int expected[POSITION_COUNT];
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        expected[i] = nnue_evaluate(&board);
    }
    TEST_ASSERT_TRUE(nnue_save(path));
    nnue_free();
    TEST_ASSERT_FALSE(nnue_is_loaded());

    TEST_ASSERT_TRUE(nnue_load(path));
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        TEST_ASSERT_EQUAL_INT(expected[i], nnue_evaluate(&board));
    }

    TEST_ASSERT_EQUAL_STRING(path, nnue_loaded_path());

    /* A truncated or missing file is rejected, keeping the current network. */
    TEST_ASSERT_EQUAL_INT(0, truncate(path, 1000));
    TEST_ASSERT_FALSE(nnue_load(path));
    TEST_ASSERT_FALSE(nnue_load("/nonexistent/tiki.nnue"));
    TEST_ASSERT_TRUE(nnue_is_loaded());
    TEST_ASSERT_EQUAL_STRING(path, nnue_loaded_path());
    board_t board;
    parse_fen(positions[0], &board);
    TEST_ASSERT_EQUAL_INT(expected[0], nnue_evaluate(&board));
    unlink(path);
}

/* The current network in the file format, plus one spare byte. The caller frees it. */
static uint8_t* saved_network(size_t* size) {
    char path[] = TEMP_TEMPLATE;
    int fd = mkstemp(path);
    TEST_ASSERT_TRUE(fd >= 0);
    close(fd);
    TEST_ASSERT_TRUE(nnue_save(path));

    FILE* file = fopen(path, "rb");
    TEST_ASSERT_NOT_NULL(file);
    fseek(file, 0, SEEK_END);
    *size = (size_t) ftell(file);
    fseek(file, 0, SEEK_SET);
    uint8_t* data = malloc(*size + 1);
    TEST_ASSERT_NOT_NULL(data);
    TEST_ASSERT_EQUAL_size_t(*size, fread(data, 1, *size, file));
    fclose(file);
    unlink(path);
    return data;
}

void test_nnue_load_memory() {
    random_network(4242);
    int expected[POSITION_COUNT];
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        expected[i] = nnue_evaluate(&board);
    }
    size_t size;
    uint8_t* data = saved_network(&size);
    nnue_free();

    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "memory"));
    TEST_ASSERT_EQUAL_STRING("memory", nnue_loaded_path());
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        TEST_ASSERT_EQUAL_INT(expected[i], nnue_evaluate(&board));
    }

    /* Short, long or with the wrong magic, rejected keeping the current network. */
    data[size] = 0;
    TEST_ASSERT_FALSE(nnue_load_memory(data, size - 1, "short"));
    TEST_ASSERT_FALSE(nnue_load_memory(data, size + 1, "long"));
    TEST_ASSERT_FALSE(nnue_load_memory(NULL, 0, "none"));
    data[0] ^= 1;
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "magic"));
    data[0] ^= 1;
    TEST_ASSERT_EQUAL_STRING("memory", nnue_loaded_path());

    /* A file with anything after the network is rejected too. */
    char path[] = TEMP_TEMPLATE;
    int fd = mkstemp(path);
    TEST_ASSERT_TRUE(fd >= 0);
    TEST_ASSERT_EQUAL_INT((int) (size + 1), (int) write(fd, data, (unsigned) (size + 1)));
    close(fd);
    TEST_ASSERT_FALSE(nnue_load(path));
    TEST_ASSERT_EQUAL_STRING("memory", nnue_loaded_path());
    unlink(path);

    free(data);
    nnue_free();
}

void test_nnue_embedded_network() {
    const char* name = nnue_embedded_name();
    if (name == NULL) {
        /* Built without TIKI_EMBED_NETWORK. */
        TEST_ASSERT_FALSE(nnue_load_embedded());
        return;
    }
    TEST_ASSERT_TRUE(nnue_load_embedded());
    TEST_ASSERT_EQUAL_STRING(name, nnue_loaded_path());
    board_t board;
    parse_fen(START_FEN, &board);
    const int start = nnue_evaluate(&board);
    TEST_ASSERT_TRUE(start > -100 && start < 100);

    /* Its name through EvalFile selects it again, whatever the current directory holds. */
    load_material_network();
    char command[256];
    snprintf(command, sizeof(command), "setoption name EvalFile value %s", name);
    parse_setoption(command);
    TEST_ASSERT_EQUAL_STRING(name, nnue_loaded_path());
    TEST_ASSERT_EQUAL_INT(start, nnue_evaluate(&board));
}

/* Moves of each kind the walk made, so the test can check they were all covered. */
typedef struct {
    int evaluated;
    int castles;
    int en_passants;
    int promotions;
    int null_moves;
} walk_counts_t;

/**
 * Random walk from 'board': a few random moves per node, each made with nnue_push as the search
 * does. Evaluates at about half the nodes, so some evaluations catch up over several moves, and
 * compares the incremental eval with a full refresh.
 */
static void walk(board_t* board, nnue_stack_t* stack, int depth, uint32_t* rng, walk_counts_t* counts) {
    if (depth == 0) return;

    /* As in the search, not in check (the king could then be captured). */
    const bool in_check = board->side == white ?
                          is_square_attacked_by_black(board, trailing_zero_count(board->pieces[K])) :
                          is_square_attacked_by_white(board, trailing_zero_count(board->pieces[k]));
    if (!in_check && next_random_32(rng) % 6 == 0) {
        /* Null move: no push, the same accumulators with the other side to move. */
        make_null_move(board);
        TEST_ASSERT_EQUAL_INT(nnue_evaluate(board), nnue_evaluate_incremental(stack, board));
        counts->null_moves++;
        walk(board, stack, depth - 1, rng, counts);
        pop_null_move(board);
    }

    move_buffer_t buffer;
    generate_moves(board, &buffer);
    for (int i = 0; i < buffer.index; i++) {
        const move_t mv = buffer.moves[i];
        const bool special = get_king_side_castle_flag(mv) || get_queen_side_castle_flag(mv) ||
                             get_enpassant_flag(mv) || get_promoted_piece(mv);
        /* Every special move, about one in four of the rest. */
        if (!special && next_random_32(rng) % 4 != 0) continue;

        const bool legal = make_move(board, mv);
        nnue_push(stack, board, mv);
        if (legal) {
            counts->castles += get_king_side_castle_flag(mv) || get_queen_side_castle_flag(mv);
            counts->en_passants += get_enpassant_flag(mv) != 0;
            counts->promotions += get_promoted_piece(mv) != 0;
            if (next_random_32(rng) & 1) {
                TEST_ASSERT_EQUAL_INT(nnue_evaluate(board), nnue_evaluate_incremental(stack, board));
                counts->evaluated++;
            }
            walk(board, stack, depth - 1, rng, counts);
        }
        pop_move(board);
        nnue_pop(stack);
    }
}

void test_nnue_incremental_matches_refresh() {
    static const char* const walk_positions[] = {
            /* Castling both sides, en passant after the pawn pushes. */
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            /* En passant now (c6), promotions with and without captures for both sides, castling. */
            "r3k2r/1P4P1/8/2pP4/8/8/1p4p1/R3K2R w KQkq c6 0 1",
            "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 3 54",
            /* Mostly king moves, each one a refresh through the cache. */
            "8/2k5/8/3p4/4P3/8/5K2/8 w - - 0 1",
    };
    /* One stack for every position, so the refresh cache also starts from unrelated positions. */
    static nnue_stack_t stack;
    nnue_stack_init(&stack);
    random_network(4242);
    walk_counts_t counts = { 0 };
    uint32_t rng = 99;

    for (int i = 0; i < (int) (sizeof(walk_positions) / sizeof(walk_positions[0])); i++) {
        board_t board;
        parse_fen(walk_positions[i], &board);
        nnue_reset(&stack);
        TEST_ASSERT_EQUAL_INT(nnue_evaluate(&board), nnue_evaluate_incremental(&stack, &board));
        walk(&board, &stack, 5, &rng, &counts);
        TEST_ASSERT_EQUAL_INT(0, stack.top);
    }
    TEST_ASSERT_TRUE(counts.evaluated > 1000);
    TEST_ASSERT_TRUE(counts.castles > 0);
    TEST_ASSERT_TRUE(counts.en_passants > 0);
    TEST_ASSERT_TRUE(counts.promotions > 0);
    TEST_ASSERT_TRUE(counts.null_moves > 0);
    nnue_free();
}

void test_nnue_output_simd_matches_scalar() {
    /* The layer stack (SIMD if built) against the plain C reference, at the worst cases: accumulators
     * over the whole int16 range (below 0, above QA, exactly QA so every input is 127), hidden weights
     * at the int8 limits (-128 and 127, where maddubs pairs come closest to saturating), skip weights at
     * +-NNUE_SKIP_WEIGHT_MAX, output weights at the int16 limits, and biases far outside 0..QH (the
     * activations' int16 packing saturates them). */
    random_network(5150);
    uint32_t rng = 7;
    nnue_accumulator_t accumulator;
    for (int trial = 0; trial < 400; trial++) {
        const int bucket = trial % NNUE_OUTPUT_BUCKETS;
        for (int u = 0; u < NNUE_L1; u++) {
            for (int i = 0; i < NNUE_L1_INPUTS; i++) {
                *l1_weight(bucket, u, i) = (int8_t) (trial % 4 == 0 ? -128 : trial % 4 == 1 ? 127
                                   : (int) (next_random_32(&rng) % 256) - 128);
            }
            nnue_net.l1_bias[bucket][u] = (int32_t) (next_random_32(&rng) % 1000001) - 500000;
        }
        for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
            for (int i = 0; i < NNUE_L1_INPUTS; i++) {
                *skip_weight(bucket, k, i) = (int16_t) (trial % 4 == 0 ? -NNUE_SKIP_WEIGHT_MAX
                                           : trial % 4 == 1 ? NNUE_SKIP_WEIGHT_MAX
                                           : (int) (next_random_32(&rng) % (2 * NNUE_SKIP_WEIGHT_MAX + 1)) - NNUE_SKIP_WEIGHT_MAX);
            }
        }
        for (int u = 0; u < NNUE_L2; u++) {
            for (int i = 0; i < NNUE_L2_INPUTS; i++) {
                *l2_weight(bucket, u, i) = (int8_t) (trial % 4 == 0 ? -128 : trial % 4 == 1 ? 127
                                   : (int) (next_random_32(&rng) % 256) - 128);
            }
            nnue_net.l2_bias[bucket][u] = (int32_t) (next_random_32(&rng) % 1000001) - 500000;
        }
        for (int i = 0; i < NNUE_OUT_INPUTS; i++) {
            nnue_net.out_weights[bucket][i] = (int16_t) (trial % 8 < 2 ? (trial & 1 ? 32767 : -32768)
                                                         : (int) (next_random_32(&rng) % 65536) - 32768);
        }
        nnue_split_skip_weights();
        /* Dense, mixed and sparse inputs: the plain C reference skips groups of 4 zero inputs, so mostly-zero,
         * all-zero and a single non-zero input (each position in its group) must agree too. */
        const int kind = trial % 6;
        const int lone = (int) (next_random_32(&rng) % (NNUE_HIDDEN / 2));       /* With its partner: one input. */
        for (int c = white; c <= black; c++) {
            for (int i = 0; i < NNUE_HIDDEN; i++) {
                const uint32_t r = next_random_32(&rng);
                accumulator.values[c][i] = (int16_t) (kind == 0 ? NNUE_QA + (int) (r % 4) - 1
                                                    : kind == 1 ? (int) (r % (NNUE_QA + 41)) - 20
                                                    : kind == 2 ? (int) (r % 65536) - 32768
                                                    : kind == 3 ? (r % 20 == 0 ? (int) (r % NNUE_QA) + 1 : -(int) (r % 100))
                                                    : kind == 4 ? -(int) (r % 100)
                                                    : (c == white && i % (NNUE_HIDDEN / 2) == lone ? NNUE_QA : 0));
            }
        }
        for (int side = white; side <= black; side++) {
            TEST_ASSERT_EQUAL_INT(nnue_output_scalar(&accumulator, side, bucket), nnue_output(&accumulator, side, bucket));
        }
    }
    nnue_free();
}

void test_nnue_output_reference_formula() {
    /* nnue_output_scalar against the formula in nnue.h, written out separately in int64. */
    random_network(8080);
    uint32_t rng = 3;
    nnue_accumulator_t accumulator;
    for (int trial = 0; trial < 50; trial++) {
        for (int c = white; c <= black; c++) {
            for (int i = 0; i < NNUE_HIDDEN; i++) {
                accumulator.values[c][i] = (int16_t) ((int) (next_random_32(&rng) % (NNUE_QA + 101)) - 50);
            }
        }
        const int bucket = trial % NNUE_OUTPUT_BUCKETS;
        for (int side = white; side <= black; side++) {
            int64_t in[NNUE_L1_INPUTS];
            for (int i = 0; i < NNUE_L1_INPUTS; i++) {
                /* The side to move's 384 pairwise products, then the other side's. */
                const int16_t* values = accumulator.values[i < NNUE_HIDDEN / 2 ? side : side ^ 1];
                const int j = i % (NNUE_HIDDEN / 2);
                const int64_t x = values[j] < 0 ? 0 : values[j] > NNUE_QA ? NNUE_QA : values[j];
                const int16_t v = values[j + NNUE_HIDDEN / 2];
                const int64_t y = v < 0 ? 0 : v > NNUE_QA ? NNUE_QA : v;
                in[i] = (x * y + 256) / 512;
            }
            /* First layer (units 14 and 15 from the int16 skip weights at QS, divided by 16 rounding half up),
             * its activations (CReLU of each sum, then SqrCReLU of each), the second layer and its activations,
             * the output over both, and the skip. */
            int64_t h0[NNUE_L1], a[NNUE_OUT_INPUTS];
            for (int u = 0; u < NNUE_L1; u++) {
                int64_t sum = 0;
                if (u == NNUE_SKIP_PLUS || u == NNUE_SKIP_MINUS) {
                    for (int i = 0; i < NNUE_L1_INPUTS; i++) sum += in[i] * *skip_weight(bucket, u - NNUE_SKIP_PLUS, i);
                    const int64_t t = sum + 8;
                    sum = t >= 0 ? t / 16 : -((15 - t) / 16);       /* floor(t / 16) */
                } else {
                    for (int i = 0; i < NNUE_L1_INPUTS; i++) sum += in[i] * *l1_weight(bucket, u, i);
                }
                h0[u] = nnue_net.l1_bias[bucket][u] + sum;
                const int64_t x = h0[u] < 0 ? 0 : h0[u] > NNUE_QH ? NNUE_QH : h0[u];
                a[u] = (x + 32) / 64;
                a[NNUE_L1 + u] = (x * x + (1 << 18)) / (1 << 19);
            }
            for (int u = 0; u < NNUE_L2; u++) {
                int64_t h = nnue_net.l2_bias[bucket][u];
                for (int i = 0; i < NNUE_L2_INPUTS; i++) h += a[i] * *l2_weight(bucket, u, i);
                const int64_t x = h < 0 ? 0 : h > NNUE_QH ? NNUE_QH : h;
                a[NNUE_L2_INPUTS + u] = (x + 32) / 64;
                a[NNUE_L2_INPUTS + NNUE_L2 + u] = (x * x + (1 << 18)) / (1 << 19);
            }
            int64_t out = nnue_net.out_bias[bucket];
            for (int i = 0; i < NNUE_OUT_INPUTS; i++) out += a[i] * nnue_net.out_weights[bucket][i];
            const int expected = expected_eval(out, h0[NNUE_SKIP_PLUS] - h0[NNUE_SKIP_MINUS]);
            TEST_ASSERT_EQUAL_INT(expected, nnue_output_scalar(&accumulator, side, bucket));
        }
    }
    nnue_free();
}

void test_nnue_refresh_matches_plain_sum() {
    /* The accumulator code (SIMD if built) against a plain sum of the feature rows. */
    random_network(2718);
    int features[NNUE_MAX_ACTIVE];
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board;
        parse_fen(property_position(i), &board);
        nnue_accumulator_t accumulator;
        nnue_refresh(&board, &accumulator);
        for (int c = white; c <= black; c++) {
            int n = nnue_active_features(&board, c, features);
            for (int j = 0; j < NNUE_HIDDEN; j++) {
                int sum = nnue_net.ft_bias[j];
                for (int f = 0; f < n; f++) sum += nnue_net.ft_weights[(size_t) features[f] * NNUE_HIDDEN + j];
                TEST_ASSERT_EQUAL_INT16_MESSAGE((int16_t) sum, accumulator.values[c][j], property_position(i));
            }
        }
    }
    nnue_free();
}

void test_nnue_cache_rebuilt_for_new_network() {
    static nnue_stack_t stack;
    nnue_stack_init(&stack);
    board_t board;
    parse_fen(positions[2], &board);

    /* Fill the cache with one network, then evaluate the same position with another. */
    random_network(1);
    nnue_reset(&stack);
    TEST_ASSERT_EQUAL_INT(nnue_evaluate(&board), nnue_evaluate_incremental(&stack, &board));
    random_network(2);
    nnue_reset(&stack);
    TEST_ASSERT_EQUAL_INT(nnue_evaluate(&board), nnue_evaluate_incremental(&stack, &board));
    TEST_ASSERT_EQUAL_UINT32(nnue_generation(), stack.cache_generation);
    nnue_free();
}

void test_nnue_setoption_evalfile() {
#ifdef _WIN32
    char path[] = "tiki_nnue_test_XXXXXX";      /* No /tmp, the current directory. */
#else
    char path[] = "/tmp/tiki_nnue_test_XXXXXX";
#endif
    int fd = mkstemp(path);
    TEST_ASSERT_TRUE(fd >= 0);
    close(fd);

    random_network(31337);
    board_t board;
    parse_fen(positions[1], &board);
    const int expected = nnue_evaluate(&board);
    TEST_ASSERT_TRUE(nnue_save(path));
    load_material_network();
    TEST_ASSERT_NOT_EQUAL(expected, nnue_evaluate(&board));

    char command[128];
    snprintf(command, sizeof(command), "setoption name EvalFile value %s", path);
    parse_setoption(command);
    TEST_ASSERT_EQUAL_STRING(path, nnue_loaded_path());
    TEST_ASSERT_EQUAL_INT(expected, nnue_evaluate(&board));

    /* A bad path keeps the network. */
    parse_setoption("setoption name EvalFile value /nonexistent/tiki.nnue");
    TEST_ASSERT_EQUAL_STRING(path, nnue_loaded_path());
    TEST_ASSERT_EQUAL_INT(expected, nnue_evaluate(&board));
    unlink(path);
}

void test_material_network_values() {
    /* The tests' material network (setUp, test_network.c): the usual piece values for the side to move,
     * exactly, in any bucket (with and without queens), up to 7 pieces of a kind. */
    static const struct { const char* fen; int centipawns; } cases[] = {
            { START_FEN, 0 },
            { "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 900 },     /* Black has no queen. */
            { "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", -900 },
            { "4k3/8/8/8/8/8/P7/4K3 w - - 0 1", 100 },
            { "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", 500 },
            { "4k3/8/8/8/8/8/8/N3K3 b - - 0 1", -300 },
            { "4k3/8/8/8/8/8/8/B3K3 w - - 0 1", 300 },
            { "4k3/pppp4/8/8/8/8/PPPPPPP1/QQ2K3 w - - 0 1", 2100 },                 /* 7 v 4 pawns, two queens. */
            { "1r2k3/8/8/8/8/8/8/1Q2K3 b - - 0 1", -400 },
    };
    for (int i = 0; i < (int) (sizeof(cases) / sizeof(cases[0])); i++) {
        board_t board;
        parse_fen(cases[i].fen, &board);
        TEST_ASSERT_EQUAL_INT_MESSAGE(cases[i].centipawns, nnue_evaluate(&board), cases[i].fen);
    }
}


/* Runs datagen with 'options', returns what it wrote (NUL terminated), its size in 'bytes' and the
 * positions in 'written' (either may be NULL), and fills 'stats' (NULL for none). */
static char* run_datagen_options(const datagen_options_t* options, uint64_t* written, long* bytes,
                                 datagen_stats_t* stats) {
    FILE* out = tmpfile();
    TEST_ASSERT_NOT_NULL(out);
    const uint64_t count = datagen(out, options, stats);
    if (written != NULL) *written = count;

    long size = ftell(out);
    if (bytes != NULL) *bytes = size;
    char* text = calloc((size_t) size + 1, 1);
    rewind(out);
    TEST_ASSERT_EQUAL_size_t((size_t) size, fread(text, 1, (size_t) size, out));
    fclose(out);
    return text;
}

/* Two short games from the start position. */
static datagen_options_t short_games(uint32_t seed, datagen_format_t format) {
    return (datagen_options_t) { .games = 2, .depth = 3, .random_plies = 8, .max_plies = 80, .seed = seed,
                                 .format = format };
}

static char* run_datagen_as(uint32_t seed, uint64_t* written, datagen_format_t format, long* bytes) {
    const datagen_options_t options = short_games(seed, format);
    return run_datagen_options(&options, written, bytes, NULL);
}

static char* run_datagen(uint32_t seed, uint64_t* written) {
    return run_datagen_as(seed, written, datagen_text, NULL);
}

void test_datagen_output_format() {
    uint64_t written;
    char* text = run_datagen(42, &written);
    TEST_ASSERT_TRUE(written > 0);

    uint64_t lines = 0;
    char fen[128];
    for (char* line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        char* bar1 = strstr(line, " | ");
        TEST_ASSERT_NOT_NULL(bar1);
        char* bar2 = strstr(bar1 + 3, " | ");
        TEST_ASSERT_NOT_NULL(bar2);

        /* The FEN parses back to itself. */
        *bar1 = '\0';
        board_t board;
        parse_fen(line, &board);
        board_to_fen(&board, atoi(strrchr(line, ' ') + 1), fen, sizeof(fen));
        TEST_ASSERT_EQUAL_STRING(line, fen);

        /* Score is an integer below the mate range, result one of three values. */
        int score = atoi(bar1 + 3);
        TEST_ASSERT_TRUE(score > -MATE_SCORE && score < MATE_SCORE);
        const char* result = bar2 + 3;
        TEST_ASSERT_TRUE(strcmp(result, "1.0") == 0 || strcmp(result, "0.5") == 0 || strcmp(result, "0.0") == 0);
        lines++;
    }
    TEST_ASSERT_EQUAL_UINT64(written, lines);
    free(text);
}

/* The record training/tiki_nnue/binary.py's encode() makes of a text line, built here from the FEN. */
static void expected_record(const char* fen, int white_score, const char* white_result, uint8_t* record) {
    board_t board;
    parse_fen(fen, &board);
    int count = 0;
    for (int sq = 0; sq < 64; sq++) {
        for (int pc = P; pc <= k; pc++) {
            if (board.pieces[pc] & (1ULL << sq)) {
                const int value = pc * 64 + sq;
                record[2 * count] = (uint8_t) (value & 0xFF);
                record[2 * count + 1] = (uint8_t) (value >> 8);
                count++;
            }
        }
    }
    for (; count < 32; count++) record[2 * count] = record[2 * count + 1] = 0xFF;
    const int score = board.side == white ? white_score : -white_score;
    record[64] = (uint8_t) ((uint16_t) (int16_t) score & 0xFF);
    record[65] = (uint8_t) ((uint16_t) (int16_t) score >> 8);
    const int result = strcmp(white_result, "1.0") == 0 ? 2 : strcmp(white_result, "0.5") == 0 ? 1 : 0;
    record[66] = (uint8_t) (board.side == white ? result : 2 - result);
    record[67] = (uint8_t) board.side;
}

void test_datagen_binary_matches_text() {
    /* The same games in both formats: each binary record is its text line encoded. */
    uint64_t text_written, binary_written;
    long binary_bytes;
    char* text = run_datagen_as(42, &text_written, datagen_text, NULL);
    uint8_t* binary = (uint8_t*) run_datagen_as(42, &binary_written, datagen_binary, &binary_bytes);
    TEST_ASSERT_TRUE(text_written > 0);
    TEST_ASSERT_EQUAL_UINT64(text_written, binary_written);
    TEST_ASSERT_EQUAL_INT64((long) binary_written * DATAGEN_RECORD_SIZE, binary_bytes);

    uint64_t i = 0;
    bool black_to_move_seen = false;
    for (char* line = strtok(text, "\n"); line; line = strtok(NULL, "\n"), i++) {
        char* bar1 = strstr(line, " | ");
        char* bar2 = strstr(bar1 + 3, " | ");
        *bar1 = '\0';
        uint8_t expected[DATAGEN_RECORD_SIZE];
        expected_record(line, atoi(bar1 + 3), bar2 + 3, expected);
        TEST_ASSERT_EQUAL_UINT8_ARRAY(expected, binary + i * DATAGEN_RECORD_SIZE, DATAGEN_RECORD_SIZE);
        black_to_move_seen |= expected[67] == black;
    }
    TEST_ASSERT_EQUAL_UINT64(text_written, i);
    TEST_ASSERT_TRUE(black_to_move_seen);   /* Both sides' scores and results were converted. */
    free(text);
    free(binary);
}

/* datagen_to_file's settings: 'games' games at 'depth' from the start position, no opening check. */
static datagen_settings_t file_settings(int games, int depth, uint32_t seed) {
    return (datagen_settings_t) { .games = games, .depth = depth, .seed = seed, .random_plies = 8 };
}

void test_datagen_binary_file() {
    /* A new .bin file gets the header, later runs append records to it, and a file that isn't
     * binary data is refused rather than appended to. */
    const char* path = "datagen_test.bin";
    remove(path);
    const datagen_settings_t first_settings = file_settings(1, 2, 3), second_settings = file_settings(1, 2, 4);
    const int64_t first = datagen_to_file(path, &first_settings);
    const int64_t second = datagen_to_file(path, &second_settings);
    TEST_ASSERT_TRUE(first > 0 && second > 0);
    FILE* in = fopen(path, "rb");
    TEST_ASSERT_NOT_NULL(in);
    char magic[DATAGEN_MAGIC_SIZE];
    TEST_ASSERT_EQUAL_size_t(DATAGEN_MAGIC_SIZE, fread(magic, 1, DATAGEN_MAGIC_SIZE, in));
    TEST_ASSERT_EQUAL_MEMORY(DATAGEN_BINARY_MAGIC, magic, DATAGEN_MAGIC_SIZE);
    fseek(in, 0, SEEK_END);
    TEST_ASSERT_EQUAL_INT64(DATAGEN_MAGIC_SIZE + (first + second) * DATAGEN_RECORD_SIZE, ftell(in));
    fclose(in);
    remove(path);

    FILE* other = fopen(path, "wb");
    fputs("not binary data\n", other);
    fclose(other);
    TEST_ASSERT_EQUAL_INT64(-2, datagen_to_file(path, &first_settings));
    remove(path);
}

void test_datagen_deterministic() {
    uint64_t a_written, b_written, c_written;
    char* a = run_datagen(7, &a_written);
    char* b = run_datagen(7, &b_written);
    char* c = run_datagen(8, &c_written);
    TEST_ASSERT_EQUAL_UINT64(a_written, b_written);
    TEST_ASSERT_EQUAL_STRING(a, b);
    TEST_ASSERT_TRUE(strcmp(a, c) != 0);
    free(a);
    free(b);
    free(c);
}

static void write_text_file(const char* path, const char* text) {
    FILE* f = fopen(path, "wb");
    TEST_ASSERT_NOT_NULL(f);
    fputs(text, f);
    fclose(f);
}

void test_datagen_book_index() {
    /* Every non-blank line is a position; a missing or empty book is refused. */
    const char* path = "datagen_book_test.epd";
    write_text_file(path, "8/8/8/8/8/8/8/K6k w - - 0 1\n\n  \r\n4k3/8/8/8/8/8/8/4K3 b - - ; c0 \"a comment\"\r\n");
    datagen_book_t book;
    TEST_ASSERT_TRUE(datagen_open_book(path, &book));
    TEST_ASSERT_EQUAL_UINT32(2, book.count);
    datagen_close_book(&book);

    write_text_file(path, "\n \n");
    TEST_ASSERT_FALSE(datagen_open_book(path, &book));
    remove(path);
    TEST_ASSERT_FALSE(datagen_open_book(path, &book));

    datagen_settings_t settings = file_settings(1, 2, 3);
    settings.book = path;
    TEST_ASSERT_EQUAL_INT64(-3, datagen_to_file("datagen_book_test.bin", &settings));
    remove("datagen_book_test.bin");
}

void test_datagen_book_start_position() {
    /* A book of only the start position (as an EPD line) plays the same games as no book: the book's
     * choice doesn't use the random moves' sequence. */
    const char* path = "datagen_book_test.epd";
    write_text_file(path, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 ; id \"start\"\n");
    datagen_book_t book;
    TEST_ASSERT_TRUE(datagen_open_book(path, &book));

    datagen_options_t options = short_games(11, datagen_text);
    uint64_t plain_written, book_written;
    char* plain = run_datagen_options(&options, &plain_written, NULL, NULL);
    options.book = &book;
    char* from_book = run_datagen_options(&options, &book_written, NULL, NULL);
    TEST_ASSERT_TRUE(plain_written > 0);
    TEST_ASSERT_EQUAL_UINT64(plain_written, book_written);
    TEST_ASSERT_EQUAL_STRING(plain, from_book);

    datagen_close_book(&book);
    remove(path);
    free(plain);
    free(from_book);
}

void test_datagen_discards_lopsided_openings() {
    /* From three queens up, every game's first search is far beyond the limit: all are discarded and
     * nothing is written. Without the check the same games are played. */
    const char* path = "datagen_book_test.epd";
    write_text_file(path, "4k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1\n");
    datagen_book_t book;
    TEST_ASSERT_TRUE(datagen_open_book(path, &book));

    datagen_options_t options = short_games(5, datagen_text);
    options.book = &book;
    options.random_plies = 0;
    options.max_open_score = 400;
    datagen_stats_t stats;
    uint64_t written;
    char* text = run_datagen_options(&options, &written, NULL, &stats);
    TEST_ASSERT_EQUAL_UINT64(0, written);
    TEST_ASSERT_EQUAL_STRING("", text);
    TEST_ASSERT_EQUAL_UINT64(2, stats.games);
    TEST_ASSERT_EQUAL_UINT64(2, stats.discarded);
    TEST_ASSERT_EQUAL_UINT64(0, stats.positions);
    free(text);

    options.max_open_score = 0;
    text = run_datagen_options(&options, &written, NULL, &stats);
    TEST_ASSERT_EQUAL_UINT64(2, stats.games);
    TEST_ASSERT_EQUAL_UINT64(0, stats.discarded);
    TEST_ASSERT_EQUAL_UINT64(written, stats.positions);
    free(text);

    datagen_close_book(&book);
    remove(path);
}

void test_datagen_abandons_at_the_node_limit() {
    datagen_options_t options = short_games(42, datagen_text);
    uint64_t written;
    char* unlimited = run_datagen_options(&options, &written, NULL, NULL);
    TEST_ASSERT_TRUE(written > 0);

    /* A limit no search reaches changes nothing. */
    datagen_stats_t stats;
    options.max_nodes = 100000000;
    char* text = run_datagen_options(&options, &written, NULL, &stats);
    TEST_ASSERT_EQUAL_STRING(unlimited, text);
    TEST_ASSERT_EQUAL_UINT64(0, stats.abandoned);
    free(text);
    free(unlimited);

    /* One the first search reaches: every game is abandoned with no position before it. The hard file
     * has the position of that search. */
    options.max_nodes = 10;
    options.hard = tmpfile();
    TEST_ASSERT_NOT_NULL(options.hard);
    text = run_datagen_options(&options, &written, NULL, &stats);
    TEST_ASSERT_EQUAL_UINT64(0, written);
    TEST_ASSERT_EQUAL_STRING("", text);
    TEST_ASSERT_EQUAL_UINT64(2, stats.games);
    TEST_ASSERT_EQUAL_UINT64(2, stats.abandoned);
    TEST_ASSERT_EQUAL_UINT64(0, stats.discarded);
    char line[256];
    int lines = 0;
    rewind(options.hard);
    while (fgets(line, sizeof(line), options.hard) != NULL) lines++;
    TEST_ASSERT_EQUAL_INT(2, lines);
    fclose(options.hard);
    free(text);
}

void test_datagen_abandoned_game_keeps_its_positions() {
    /* A seed and limit whose game is abandoned past DATAGEN_HARD_POSITIONS positions: which ones do
     * depends on the network. */
    datagen_options_t options = short_games(1, datagen_text);
    options.games = 1;
    uint64_t all = 0, written = 0;
    char* unlimited = NULL;
    char* text = NULL;
    datagen_stats_t stats = {0};
    bool found = false;
    for (uint32_t seed = 1; seed <= 50 && !found; seed++) {
        options.seed = seed;
        options.max_nodes = 0;
        options.hard = NULL;
        free(unlimited);
        unlimited = run_datagen_options(&options, &all, NULL, NULL);
        for (options.max_nodes = 50; ; options.max_nodes += options.max_nodes / 10) {
            options.hard = tmpfile();
            TEST_ASSERT_NOT_NULL(options.hard);
            text = run_datagen_options(&options, &written, NULL, &stats);
            found = stats.abandoned == 1 && written > DATAGEN_HARD_POSITIONS;
            if (found) break;
            fclose(options.hard);
            free(text);
            if (stats.abandoned == 0) break;
        }
    }
    TEST_ASSERT_TRUE(found);
    TEST_ASSERT_TRUE(written < all);

    /* The same positions and scores as the start of the unlimited game, as a draw. The hard file has
     * the last of them, then the position of the search that reached the limit. */
    char hard_line[256];
    rewind(options.hard);
    const char* a = unlimited;
    const char* b = text;
    for (uint64_t i = 0; i < written; i++) {
        const char* a_end = strchr(a, '\n');
        const char* b_end = strchr(b, '\n');
        TEST_ASSERT_NOT_NULL(a_end);
        TEST_ASSERT_NOT_NULL(b_end);
        TEST_ASSERT_EQUAL_INT64(a_end - a, b_end - b);
        TEST_ASSERT_EQUAL_MEMORY(a, b, (size_t) (a_end - a) - 3);
        TEST_ASSERT_EQUAL_MEMORY("0.5", b_end - 3, 3);
        if (i + DATAGEN_HARD_POSITIONS >= written) {
            TEST_ASSERT_NOT_NULL(fgets(hard_line, sizeof(hard_line), options.hard));
            TEST_ASSERT_EQUAL_MEMORY(b, hard_line, (size_t) (b_end - b));
        }
        a = a_end + 1;
        b = b_end + 1;
    }
    TEST_ASSERT_EQUAL_STRING("", b);
    TEST_ASSERT_NOT_NULL(fgets(hard_line, sizeof(hard_line), options.hard));
    TEST_ASSERT_NOT_NULL(strstr(hard_line, " | 0.5"));
    TEST_ASSERT_NULL(fgets(hard_line, sizeof(hard_line), options.hard));
    fclose(options.hard);
    free(text);
    free(unlimited);
}

void test_datagen_hard_file() {
    /* datagen_to_file gives the hard file its own header, and refuses one in the other format. */
    const char* path = "datagen_test.bin";
    const char* hard = "datagen_test_hard.bin";
    remove(path);
    remove(hard);
    datagen_settings_t settings = file_settings(2, 3, 42);
    settings.max_nodes = 10;
    settings.hard = "datagen_test_hard.txt";
    TEST_ASSERT_EQUAL_INT64(-5, datagen_to_file(path, &settings));
    settings.hard = hard;
    TEST_ASSERT_EQUAL_INT64(0, datagen_to_file(path, &settings));
    FILE* in = fopen(hard, "rb");
    TEST_ASSERT_NOT_NULL(in);
    char magic[DATAGEN_MAGIC_SIZE];
    TEST_ASSERT_EQUAL_size_t(DATAGEN_MAGIC_SIZE, fread(magic, 1, DATAGEN_MAGIC_SIZE, in));
    TEST_ASSERT_EQUAL_MEMORY(DATAGEN_BINARY_MAGIC, magic, DATAGEN_MAGIC_SIZE);
    fseek(in, 0, SEEK_END);
    TEST_ASSERT_EQUAL_INT64(DATAGEN_MAGIC_SIZE + 2 * DATAGEN_RECORD_SIZE, ftell(in));
    fclose(in);
    remove(path);
    remove(hard);
}

void test_datagen_progress() {
    /* A progress line every 'progress_games' games, and after the last. */
    FILE* progress = tmpfile();
    TEST_ASSERT_NOT_NULL(progress);
    datagen_options_t options = short_games(3, datagen_text);
    options.games = 3;
    options.progress = progress;
    options.progress_games = 2;
    char* text = run_datagen_options(&options, NULL, NULL, NULL);
    free(text);

    char lines[512] = "";
    rewind(progress);
    const size_t n = fread(lines, 1, sizeof(lines) - 1, progress);
    lines[n] = '\0';
    fclose(progress);
    TEST_ASSERT_NOT_NULL(strstr(lines, "games 2/3 ("));
    TEST_ASSERT_NOT_NULL(strstr(lines, "games 3/3 ("));
    TEST_ASSERT_NULL(strstr(lines, "games 1/3 ("));
}

/* quiet_filter: a line out for each line in, "1" only for a quiet position. */
void test_quiet_filter() {
    static const char* lines[] = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",     /* Quiet.                         */
            "rnb1kbnr/pppp1ppp/8/4p3/3qP3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1", /* Black's queen can't be taken.  */
            "4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1",                            /* The knight takes the queen.    */
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",                                /* A promotion.                   */
            "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2", /* In check.                      */
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",                                /* Stalemate: no legal move.      */
            "",
    };
    static const char expected[] = "1\n1\n0\n0\n0\n0\n0\n";
    FILE* in = tmpfile();
    FILE* out = tmpfile();
    TEST_ASSERT_NOT_NULL(in);
    TEST_ASSERT_NOT_NULL(out);
    for (size_t i = 0; i < sizeof(lines) / sizeof(lines[0]); i++) fprintf(in, "%s\n", lines[i]);
    rewind(in);
    TEST_ASSERT_EQUAL_UINT64(sizeof(lines) / sizeof(lines[0]), quiet_filter(in, out, 3));
    char text[64] = {0};
    rewind(out);
    TEST_ASSERT_EQUAL_size_t(strlen(expected), fread(text, 1, sizeof(text) - 1, out));
    TEST_ASSERT_EQUAL_STRING(expected, text);
    fclose(in);
    fclose(out);
}


/* random_network plus threat rows over the whole int8 range (240 of them sum within int16). */
static void random_threat_network(uint32_t seed) {
    random_network(seed);
    TEST_ASSERT_TRUE(nnue_allocate_threats());
    uint32_t state = seed ^ 0x9e3779b9u;
    for (size_t i = 0; i < (size_t) NNUE_THREAT_INPUTS * NNUE_THREAT_WIDTH; i++) {
        nnue_net.threat_weights[i] = (int8_t) ((int) (next_random_32(&state) % 256) - 128);
    }
}

static int sorted_threats(const board_t* board, colour perspective, int* features) {
    int n = nnue_active_threats(board, perspective, features);
    qsort(features, n, sizeof(int), compare_ints);
    return n;
}

void test_nnue_threat_known_values() {
    /* The same values as training/tiki_nnue/threats.py gives (threat_features). */
    int features[NNUE_MAX_THREATS];
    board_t board;
    parse_fen("4k3/8/8/3n1b2/4P3/8/8/4K3 w - - 0 1", &board);
    TEST_ASSERT_EQUAL_INT(2, sorted_threats(&board, white, features));
    TEST_ASSERT_EQUAL_INT(216, features[0]);
    TEST_ASSERT_EQUAL_INT(12094, features[1]);
    TEST_ASSERT_EQUAL_INT(2, sorted_threats(&board, black, features));
    TEST_ASSERT_EQUAL_INT(370, features[0]);
    TEST_ASSERT_EQUAL_INT(9933, features[1]);

    parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &board);
    static const int white_first[] = { 81, 389, 514, 517, 926, 928 };
    static const int black_first[] = { 80, 83, 207, 515, 907, 937 };
    TEST_ASSERT_EQUAL_INT(38, sorted_threats(&board, white, features));
    TEST_ASSERT_EQUAL_INT_ARRAY(white_first, features, 6);
    TEST_ASSERT_EQUAL_INT(38, sorted_threats(&board, black, features));
    TEST_ASSERT_EQUAL_INT_ARRAY(black_first, features, 6);

    /* Two rooks attacking each other are one feature per perspective; kings attack nothing and aren't victims. */
    parse_fen("4k3/8/8/8/r6R/8/8/4K3 w - - 0 1", &board);
    TEST_ASSERT_EQUAL_INT(1, nnue_active_threats(&board, white, features));
    TEST_ASSERT_EQUAL_INT(1, nnue_active_threats(&board, black, features));
    parse_fen("8/8/4k3/8/3N4/8/8/4K3 w - - 0 1", &board);
    TEST_ASSERT_EQUAL_INT(0, nnue_active_threats(&board, white, features));
    TEST_ASSERT_EQUAL_INT(-1, nnue_threat_index(white, e1, N, d4, k, e6));
}

void test_nnue_threats_in_range_and_unique() {
    int features[NNUE_MAX_THREATS];
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board;
        parse_fen(property_position(i), &board);
        for (int c = white; c <= black; c++) {
            const int n = sorted_threats(&board, c, features);
            TEST_ASSERT_TRUE(n <= 240);
            for (int f = 0; f < n; f++) {
                TEST_ASSERT_TRUE(features[f] >= 0 && features[f] < NNUE_THREAT_INPUTS);
                if (f) TEST_ASSERT_TRUE(features[f] != features[f - 1]);
            }
        }
    }
    /* Near the most a position can have. */
    board_t board;
    parse_fen("QnQnQnQk/nQnQnQnQ/QnQnQnQn/nQnQnQn1/8/8/8/K7 w - - 0 1", &board);
    TEST_ASSERT_EQUAL_INT(128, nnue_active_threats(&board, white, features));
}

void test_nnue_threat_symmetry() {
    int a[NNUE_MAX_THREATS], b[NNUE_MAX_THREATS];
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board, flipped, mirrored;
        parse_fen(property_position(i), &board);
        colour_flip(&board, &flipped);
        mirror(&board, &mirrored);
        for (int c = white; c <= black; c++) {
            const int n = sorted_threats(&board, c, a);
            TEST_ASSERT_EQUAL_INT(n, sorted_threats(&flipped, c ^ 1, b));
            if (n) TEST_ASSERT_EQUAL_INT_ARRAY(a, b, n);
            TEST_ASSERT_EQUAL_INT(n, sorted_threats(&mirrored, c, b));
            if (n) TEST_ASSERT_EQUAL_INT_ARRAY(a, b, n);
        }
    }
}

void test_nnue_zero_threat_rows_change_nothing() {
    /* A version 11 network whose threat rows are zero evaluates as the version 9 network it was made from. */
    random_network(606);
    int expected[POSITION_COUNT];
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        expected[i] = nnue_evaluate(&board);
    }
    TEST_ASSERT_TRUE(nnue_allocate_threats());
    TEST_ASSERT_TRUE(nnue_has_threats());
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        TEST_ASSERT_EQUAL_INT(expected[i], nnue_evaluate(&board));
    }
    nnue_free();
}

void test_nnue_threat_evaluate_colour_symmetric() {
    random_threat_network(4040);
    for (int i = 0; i < PROPERTY_POSITION_COUNT; i++) {
        board_t board, flipped;
        parse_fen(property_position(i), &board);
        colour_flip(&board, &flipped);
        TEST_ASSERT_EQUAL_INT_MESSAGE(nnue_evaluate(&board), nnue_evaluate(&flipped), property_position(i));
    }
    nnue_free();
}

void test_nnue_threat_save_load_round_trip() {
    random_threat_network(909);
    int expected[POSITION_COUNT];
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        expected[i] = nnue_evaluate(&board);
    }
    size_t size;
    uint8_t* data = saved_network(&size);
    uint32_t version, threat_inputs, threat_width;
    memcpy(&version, data + 8, sizeof(version));
    memcpy(&threat_inputs, data + 20, sizeof(threat_inputs));
    memcpy(&threat_width, data + 24, sizeof(threat_width));
    TEST_ASSERT_EQUAL_UINT32(NNUE_THREAT_VERSION, version);
    TEST_ASSERT_EQUAL_UINT32(NNUE_THREAT_INPUTS, threat_inputs);
    TEST_ASSERT_EQUAL_UINT32(NNUE_THREAT_WIDTH, threat_width);
    nnue_free();

    TEST_ASSERT_TRUE(nnue_load_memory(data, size, "threats"));
    TEST_ASSERT_TRUE(nnue_has_threats());
    for (int i = 0; i < POSITION_COUNT; i++) {
        board_t board;
        parse_fen(positions[i], &board);
        TEST_ASSERT_EQUAL_INT(expected[i], nnue_evaluate(&board));
    }
    /* Another threat feature count or row width, or a file cut short, is rejected. */
    TEST_ASSERT_FALSE(nnue_load_memory(data, size - 1, "short"));
    const uint32_t other_width = NNUE_HIDDEN;
    memcpy(data + 24, &other_width, sizeof(other_width));
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "other width"));
    memcpy(data + 24, &threat_width, sizeof(threat_width));
    const uint32_t other = NNUE_THREAT_INPUTS + 1;
    memcpy(data + 20, &other, sizeof(other));
    TEST_ASSERT_FALSE(nnue_load_memory(data, size, "other threats"));
    TEST_ASSERT_EQUAL_STRING("threats", nnue_loaded_path());
    free(data);
    nnue_free();
}

void test_nnue_threat_incremental_matches_refresh() {
    /* As test_nnue_incremental_matches_refresh, with threat features: captures, castling, en passant, promotions
     * and king moves across the board's halves (a new orientation) all change threats. */
    static const char* const walk_positions[] = {
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/2pP4/8/8/1p4p1/R3K2R w KQkq c6 0 1",
            "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
            "8/2k5/8/3p4/4P3/8/5K2/8 w - - 0 1",
    };
    static nnue_stack_t stack;
    nnue_stack_init(&stack);
    random_threat_network(5252);
    walk_counts_t counts = { 0 };
    uint32_t rng = 17;
    for (int i = 0; i < (int) (sizeof(walk_positions) / sizeof(walk_positions[0])); i++) {
        board_t board;
        parse_fen(walk_positions[i], &board);
        if (i % 2) nnue_reset_root(&stack, &board);
        else nnue_reset(&stack);
        TEST_ASSERT_EQUAL_INT(nnue_evaluate(&board), nnue_evaluate_incremental(&stack, &board));
        walk(&board, &stack, 4, &rng, &counts);
        TEST_ASSERT_EQUAL_INT(0, stack.top);
    }
    TEST_ASSERT_TRUE(counts.evaluated > 500);
    TEST_ASSERT_TRUE(counts.castles > 0);
    TEST_ASSERT_TRUE(counts.en_passants > 0);
    TEST_ASSERT_TRUE(counts.promotions > 0);
    TEST_ASSERT_TRUE(counts.null_moves > 0);
    nnue_free();
}
