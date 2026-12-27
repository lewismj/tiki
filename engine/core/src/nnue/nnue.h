#ifndef TIKI_NNUE_H
#define TIKI_NNUE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../types.h"
#include "../board.h"

/**
 * Tiki's NNUE: HalfKAv2_hm features -> 768 x 2 accumulator -> pairwise products -> 768 -> 16
 * -> [CReLU, SqrCReLU] -> 32 -> [CReLU, SqrCReLU] -> 1 over both layers' activations, plus a skip from two of
 * the first layer's sums. The part after the accumulator (a layer stack) is one of 32 chosen by the number of
 * pieces on the board and which sides have a queen.
 * The trainer (training/tiki_nnue) implements the same features and quantisation, any change
 * here must be made there too (training/tests check the two agree).
 *
 * Features (HalfKAv2_hm), per perspective (the side whose accumulator it is):
 *   - Squares are oriented so the perspective plays "up": tiki's square index (a8 = 0) as is for
 *     white, rank flipped (sq ^ 56) for black.
 *   - If the perspective's (oriented) king is on files e-h, every square is mirrored (sq ^ 7),
 *     so the king is always on files a-d ("_hm": horizontal mirror).
 *   - King bucket = rank * 4 + file of that king square, 32 buckets.
 *   - Piece kind: own pawn, their pawn, own knight, their knight, ... own queen, their queen
 *     (type * 2 + (colour != perspective)), and 10 for either king ("A": both kings share one).
 *   - index = bucket * 704 + kind * 64 + oriented square. 32 * 11 * 64 = 22528 inputs.
 *
 * Threat features (format version 11 only), per perspective, added into part of the same accumulator:
 *   - A threat is a piece that attacks a square and the piece on it, kings attacking nothing and never a victim.
 *     Victims by attacker: pawn -> knight, rook; knight and queen -> pawn, knight, bishop, rook, queen;
 *     bishop and rook -> pawn, knight, bishop, rook; of either colour.
 *   - Squares oriented as for the piece features (rank flipped for black, mirrored when that side's king is on
 *     files e-h), but no king buckets.
 *   - Attacker kind = type * 2 + (attacker's colour != perspective), pawn .. queen (10). Victim slot = (victim's
 *     colour != perspective) * (that attacker's victim types) + the victim type's place in its list.
 *   - When attacker and victim are the same type (they attack each other) only the threat from the higher
 *     oriented square to the lower is a feature.
 *   - index = kind offset + slot * kind squares + square base[kind][from] + (attack squares of the kind on 'from',
 *     on an empty board, below 'to'). Pawns: their captures (up the board for the perspective's own), from
 *     oriented ranks 2-7. 59808 features, at most 240 active (30 pieces, each attacking at most 8).
 *   A threat row is NNUE_THREAT_WIDTH (256) int8 values at QA, for the accumulator's first NNUE_THREAT_PAIRS pairs:
 *   values 0..127 and their partners NNUE_PAIRS..NNUE_PAIRS + 127 (a change costs a row's width, and these pairs keep
 *   most of what full-width rows gave). They sum in their own int16 accumulator (no bias): 240 * 127 fits. It's
 *   added to those values of the piece features' accumulator saturating as the hidden layer's inputs are read,
 *   which the clamp to 0..QA that follows makes exact.
 *   training/tiki_nnue/threats.py is the same definition.
 *
 * Output bucket = piece bucket * 4 + (side to move has a queen ? 2 : 0) + (the other side has ? 1 : 0),
 * piece bucket = (pieces on the board, kings included, - 2) / 4: 2-5 pieces is 0 ... 30-32 is 7.
 * Both perspectives share the accumulator, only the layer stack depends on the bucket.
 *
 * Quantisation (what the trainer exports), for output bucket b:
 *   accumulator = ft_bias + sum of ft_weights rows for active features, int16, scale QA (255).
 *   in[i] = (x * y + 256) >> 9 with x = clamp(acc[i], 0, QA), y = clamp(acc[i + 384], 0, QA), i < 384:
 *           the pairwise product of the accumulator's halves, 0..127 (scale QI = 127, rounded half up), the side
 *           to move's 384 then the other side's.
 *   h0[j] = l1_bias[b][j] + sum(in[i] * l1_w[b][j][i]), 16 sums (int8 weights scale QW = 64, QH = QI * QW
 *           = 8128 is 1.0). Sums 14 and 15 (the skip's) use skip_w[b][j - 14][i] instead, int16 at the finer
 *           scale QS = 1024, brought to QH by (sum + 8) >> 4 (rounded): their weights are small and also feed
 *           the output directly, so int8 at QW rounded them too coarsely. The file's int8 rows 14 and 15 are
 *           not used (the trainer writes zeros).
 *   act(h): x = clamp(h, 0, QH), (x + 32) >> 6 (CReLU, 0..127) for every sum, then (x * x + 2^18) >> 19
 *           (SqrCReLU, 0..126) for every sum: u8, 1.0 is 127 (QU), both rounded half up. Rounding (rather than
 *           flooring, as Stockfish does) keeps the first layer's sums unbiased: the skip passes sums 14 and 15 to
 *           the output unclamped, where the floors' bias was most of the quantisation error.
 *   a0 = act(h0) (32), h1[j] = l2_bias[b][j] + sum(a0[i] * l2_w[b][j][i]) (32, int8 weights at QW), a1 = act(h1)
 *   out = out_bias[b] + sum over the 96 of a0 ++ a1 times out_w[b][k] (int16 at QO = 2048, bias at QU * QO)
 *   skip = h0[14] - h0[15]
 *   eval = (out * 64 + skip * QO) * SCALE / (QH * QO), int64 (out / (QU QO) + skip / QH, as QH = QU * 64).
 *          The division truncates (C).
 *   Float model: a = pairwise_f(acc / QA), h0 = W1 a + b1, a0 = act_f(h0), a1 = act_f(W2 a0 + b2),
 *   y = w3 . (a0 ++ a1) + b3 + h0[14] - h0[15], eval = y * SCALE, act_f(x) = clamp(x, 0, 1) ++ clamp(x, 0, 1)^2
 *   * 127 / 128, with W1 = l1_w / QW (rows 14, 15: skip_w / QS), b1 = l1_bias / QH, W2 = l2_w / QW,
 *   b2 = l2_bias / QH, w3 = out_w / QO, b3 = out_bias / (QU * QO).
 *   The layers after the first are the same shape as Stockfish's (both activations of each layer, the output
 *   reading every layer's, the skip from the first layer's last two sums), with a 16-wide first layer.
 *
 * File format (little endian), version 9:
 *   char magic[8] = "TIKINNUE", uint32 version, uint32 inputs (22528), uint32 hidden (768),
 *   int16 ft_weights[inputs][hidden] (row per feature), int16 ft_bias[hidden],
 *   int8 l1_weights[32][16][hidden] (per bucket and hidden unit, the side to move's inputs first),
 *   int32 l1_bias[32][16], int16 skip_weights[32][2][hidden] (units 14 and 15 at QS),
 *   int8 l2_weights[32][32][32], int32 l2_bias[32][32], int16 out_weights[32][96], int32 out_bias[32].
 * Version 11 is version 9 with threat features: the header has uint32 threat_inputs (59808) and uint32
 *   threat_width (256) after hidden, and int8 threat_weights[threat_inputs][threat_width] (at QA) follow ft_bias.
 *   (Version 10 had full-width threat rows and isn't read.)
 * Earlier versions (8, 7: the same layer stack with PawnPairs features, 512 wide; 6: one hidden layer
 * 512 -> 16 -> 1; 5 and older) are a different network. Versions 9 and 11 are loaded.
 */

#define NNUE_KING_BUCKETS 32
#define NNUE_PIECE_KINDS 11
#define NNUE_PIECE_SQUARES (NNUE_PIECE_KINDS * 64)              /* 704   */
#define NNUE_INPUTS (NNUE_KING_BUCKETS * NNUE_PIECE_SQUARES)    /* 22528 */
#define NNUE_HIDDEN 768
#define NNUE_MAX_ACTIVE 32                                      /* One feature per piece. */
#define NNUE_L1 16                                              /* First hidden layer width, per bucket. */
#define NNUE_L1_INPUTS NNUE_HIDDEN                              /* 2 x 384 pairwise products */
#define NNUE_SKIP_PLUS 14                                       /* skip = h0[14] - h0[15] */
#define NNUE_SKIP_MINUS 15
#define NNUE_SKIP_UNITS 2                                       /* Units 14 and 15, int16 weights. */
#define NNUE_L2 32                                              /* Second hidden layer width, per bucket. */
#define NNUE_L2_INPUTS (2 * NNUE_L1)                            /* The first layer's two activations. */
#define NNUE_OUT_INPUTS (2 * NNUE_L1 + 2 * NNUE_L2)             /* 96: both layers' activations. */
#define NNUE_PIECE_BUCKETS 8
#define NNUE_OUTPUT_BUCKETS (NNUE_PIECE_BUCKETS * 4)            /* 32 layer stacks */

#define NNUE_QA 255
#define NNUE_QI 127                                             /* First hidden layer inputs, 0..127. */
#define NNUE_QW 64                                              /* Hidden layer weights (int8). */
#define NNUE_QH (NNUE_QI * NNUE_QW)                             /* Hidden layer sum 1.0, 8128. */
#define NNUE_QS 1024                                            /* The skip units' weights (int16). */
#define NNUE_QO 2048                                            /* Output layer weights. */
#define NNUE_QU 127                                             /* Hidden layer activations (u8), 1.0. */
#define NNUE_SCALE 400

/* The skip weights' largest magnitude a file may have, 127 * 16: the trainer clips them to 127 / 64 (2032 at QS).
 * In memory each weight w is split as w = 16 h + l, h = (w + 8) >> 4 in -127..127 (int8, kept in the first layer's
 * rows 14 and 15, so the first layer's pass sums it) and l in -8..7 (int8, nnue_net.skip_residual): the skip sum is
 * 16 * (h's sum) + (l's sum), exactly. */
#define NNUE_SKIP_WEIGHT_MAX (127 * 16)

#define NNUE_MAGIC "TIKINNUE"
#define NNUE_VERSION 9
#define NNUE_THREAT_VERSION 11                                  /* Version 9 plus the threat features. */
#define NNUE_THREAT_INPUTS 59808
#define NNUE_THREAT_WIDTH 256                                   /* A threat row: the first NNUE_THREAT_PAIRS pairs. */
#define NNUE_THREAT_PAIRS (NNUE_THREAT_WIDTH / 2)
#define NNUE_MAX_THREATS 256                                    /* More than the 240 that can be active. */
#define NNUE_MAX_THREAT_CHANGES 128                             /* A move's threat changes (nnue.c), at most ~110. */

/* The weights and accumulators are 64 byte aligned (align, rows of 1536 bytes), so no SIMD load
 * splits a cache line. */
typedef struct {
    int16_t* ft_weights;                    /* [NNUE_INPUTS][NNUE_HIDDEN] */
    int8_t* threat_weights;                 /* [NNUE_THREAT_INPUTS][NNUE_THREAT_WIDTH], NULL for a version 9 network */
    int16_t ft_bias[NNUE_HIDDEN] align;
    int8_t* l1_weights;                     /* In memory as nnue_l1_index (below), not the file's order */
    int32_t l1_bias[NNUE_OUTPUT_BUCKETS][NNUE_L1];
    int16_t* skip_weights;                  /* [NNUE_OUTPUT_BUCKETS][NNUE_SKIP_UNITS][NNUE_HIDDEN], as the file */
    int8_t* skip_residual;                  /* The same shape: each weight less 16 times its part in l1_weights. */
    int8_t* l2_weights;                     /* In memory as nnue_l2_index (below), not the file's order */
    int32_t l2_bias[NNUE_OUTPUT_BUCKETS][NNUE_L2];
    int16_t out_weights[NNUE_OUTPUT_BUCKETS][NNUE_OUT_INPUTS];
    int32_t out_bias[NNUE_OUTPUT_BUCKETS];
} nnue_network_t;

/*
 * Where hidden layer weight [bucket][unit][input] is in nnue_net.l1_weights. In memory the weights are
 * grouped by 4 inputs: for each group, the 16 units' 4 weights each (64 bytes, two AVX2 registers), so
 * the AVX2 layer adds a group of 4 inputs to all 16 sums at once, with no horizontal additions. The
 * file keeps [bucket][unit][input]; load and save convert.
 */
static inline size_t nnue_l1_index(int bucket, int unit, int input) {
    return (((size_t) bucket * (NNUE_L1_INPUTS / 4) + (size_t) (input / 4)) * NNUE_L1 + (size_t) unit) * 4 +
           (size_t) (input % 4);
}

/* The same for the second hidden layer: by group of 4 inputs, the 32 units' 4 weights each (128 bytes). */
static inline size_t nnue_l2_index(int bucket, int unit, int input) {
    return (((size_t) bucket * (NNUE_L2_INPUTS / 4) + (size_t) (input / 4)) * NNUE_L2 + (size_t) unit) * 4 +
           (size_t) (input % 4);
}

/* Where skip unit 'unit' (0 for sum 14, 1 for sum 15)'s weight for 'input' of 'bucket' is in nnue_net.skip_weights. */
static inline size_t nnue_skip_index(int bucket, int unit, int input) {
    return ((size_t) bucket * NNUE_SKIP_UNITS + (size_t) unit) * NNUE_HIDDEN + (size_t) input;
}

typedef struct {
    int16_t values[2][NNUE_HIDDEN] align;   /* Indexed by perspective (white, black). */
} nnue_accumulator_t;

typedef struct {
    int16_t values[2][NNUE_THREAT_WIDTH] align;     /* The threat rows' sum, per perspective (white, black). */
} nnue_threat_accumulator_t;

/**
 * Accumulators along the search path, updated lazily. Each made move pushes an entry recording
 * the features it adds and removes (at most two of each: a castle moves the king and the rook, a
 * capture removes the moved piece's old square and the captured piece). Only the root's accumulators
 * are computed straight away (nnue_reset_root); the rest wait until a position is evaluated, as many
 * moves are made and undone without one (illegal, pruned). Then each perspective walks back to the
 * nearest computed accumulator and applies the changes forward, or, if that side's king moved on the
 * way (every one of its features changes), refreshes from the board (through the refresh cache) and
 * fills the entries back to the king move by undoing their changes, so the next position evaluated
 * below that move needn't refresh again. A null move changes no pieces, so it pushes nothing.
 */
#define NNUE_STACK_SIZE 128                 /* More than the deepest search path (MAX_PLY). */

typedef struct {
    piece pc;
    square sq;
} nnue_piece_square_t;

/*
 * With threat features each entry also keeps the threats' accumulator and its move's threat changes (the threats
 * that start or end, found from the move's pieces and the lines through their squares, when an evaluation first
 * needs them). A threat
 * accumulator is brought up to date a move at a time from the nearest computed one below, as the piece features'
 * are, or refreshed when a king crossing between files d and e changed its orientation.
 */
typedef struct {
    nnue_accumulator_t accumulator;
    nnue_threat_accumulator_t threats;      /* The threat features' part (no bias), for a network with them. */
    bool computed[2];                       /* Per perspective, whether 'accumulator' is up to date. */
    bool threats_computed[2];               /* The same for 'threats'. */
    bool refresh[2];                        /* This entry's move moved that perspective's king. */
    bool threat_refresh[2];                 /* ... across files d and e, changing its threats' orientation. */
    move_t move;                            /* This entry's move. */
    bool threats_recorded;                  /* Whether threat_changes holds its threat changes (recorded when needed). */
    uint8_t threat_change_count;
    uint32_t threat_changes[NNUE_MAX_THREAT_CHANGES + 16];  /* + room for a full SIMD store past the last. */
    int8_t added_count;
    int8_t removed_count;
    nnue_piece_square_t added[2];
    nnue_piece_square_t removed[2];
} nnue_entry_t;

/**
 * Refresh cache ("Finny table"): when a king moves, every feature of its side changes, but most
 * pieces are where they were the last time that king stood on that square. Each entry holds a
 * perspective's accumulator for a king square and the pieces it was computed from, so a refresh
 * only applies the pieces that differ (usually a few) rather than adding all of them.
 */
typedef struct {
    int16_t values[NNUE_HIDDEN] align;
    bitboard pieces[12];
} nnue_cache_entry_t;

typedef struct {
    nnue_entry_t entries[NNUE_STACK_SIZE];  /* entries[0] is the search root. */
    int top;
    nnue_cache_entry_t cache[2][64];        /* [perspective][that side's king square] */
    uint32_t cache_generation;              /* The network the cache was built for (nnue_generation). */
} nnue_stack_t;

/* The loaded network, a single instance like the TT. */
extern nnue_network_t nnue_net;

/* Feature index of piece 'pc' on 'sq', for 'perspective' whose king is on 'king'. */
int nnue_feature_index(colour perspective, square king, piece pc, square sq);

/* Writes the active feature indices for 'perspective' to 'features', returns how many. */
int nnue_active_features(const board_t* board, colour perspective, int* features);

/* Threat feature index of 'attacker' on 'from' attacking 'victim' on 'to', for 'perspective' whose king is on
 * 'king', or -1 if that isn't a feature (a king, a victim the attacker type doesn't have, or the lower square's
 * half of a same-type pair). 'to' must be one of the attacker's attack squares. */
int nnue_threat_index(colour perspective, square king, piece attacker, square from, piece victim, square to);

/* Writes the active threat feature indices for 'perspective' to 'features' (at least NNUE_MAX_THREATS), returns
 * how many. */
int nnue_active_threats(const board_t* board, colour perspective, int* features);

/* Allocates (zeroed) weights, so a network can be built in code (tests). */
bool nnue_allocate(void);

/* After nnue_allocate: adds (zeroed) threat weights, making it a version 11 network. */
bool nnue_allocate_threats(void);

/* After setting nnue_net.skip_weights in code (tests): splits them into the first layer's rows 14 and 15 and
 * nnue_net.skip_residual (NNUE_SKIP_WEIGHT_MAX), as loading does. Every weight must be within the limit. */
void nnue_split_skip_weights(void);
void nnue_free(void);

/* Loads / saves the file format above. Load returns false on any mismatch, keeping the current network. */
bool nnue_load(const char* path);
bool nnue_save(const char* path);

/* Loads the file format above from memory, 'name' is then reported by nnue_loaded_path. */
bool nnue_load_memory(const void* data, size_t size, const char* name);

/* The network built into the binary (TIKI_EMBED_NETWORK in CMake, see nnue_embedded.c): its file
 * name (e.g. tiki-2026-10-23.nnue), or NULL if there isn't one. */
const char* nnue_embedded_name(void);

/* Loads the built in network, false if there isn't one. */
bool nnue_load_embedded(void);

/* The file the network was loaded from, "" if none or it was built in code (nnue_allocate). */
const char* nnue_loaded_path(void);

static inline bool nnue_is_loaded(void) {
    return nnue_net.ft_weights != NULL;
}

static inline bool nnue_has_threats(void) {
    return nnue_net.threat_weights != NULL;
}

/* Accumulators from scratch (the piece features only; nnue_evaluate adds the threats' part). */
void nnue_refresh(const board_t* board, nnue_accumulator_t* accumulator);

/* Evaluation in centipawns from the side to move's point of view (refreshes the accumulator). */
int nnue_evaluate(const board_t* board);

/* Changes whenever the network is replaced (nnue_allocate, nnue_load), so caches built for the old one are rebuilt. */
uint32_t nnue_generation(void);

/* The accumulator and layer stack code compiled in (TIKI_ARCH): "avx512-vnni", "avx512", "avx-vnni", "avx2",
 * "ssse3", "sse2" or "scalar". */
const char* nnue_simd(void);

/* The piece count part of the output bucket, for 'pieces' pieces (kings included, so at least 2). */
static inline int nnue_piece_bucket(int pieces) {
    const int bucket = (pieces - 2) / 4;
    return bucket < 0 ? 0 : bucket >= NNUE_PIECE_BUCKETS ? NNUE_PIECE_BUCKETS - 1 : bucket;
}

/* The output bucket (layer stack): 'pieces' on the board, and whether the side to move and the other
 * side have a queen. */
static inline int nnue_output_bucket(int pieces, bool stm_queen, bool nstm_queen) {
    return nnue_piece_bucket(pieces) * 4 + (stm_queen ? 2 : 0) + (nstm_queen ? 1 : 0);
}

/* The output bucket of 'board', for its side to move. */
int nnue_board_bucket(const board_t* board);

/* The layer stack of 'bucket' on an accumulator, in centipawns for 'side': as nnue_evaluate uses it
 * (SIMD if compiled in) and the plain C reference. */
int nnue_output(const nnue_accumulator_t* accumulator, colour side, int bucket);
int nnue_output_scalar(const nnue_accumulator_t* accumulator, colour side, int bucket);

/* A new stack: empty, and its refresh cache to be built on first use. */
void nnue_stack_init(nnue_stack_t* stack);

/* Empties the stack, 'board' (whatever position it's next evaluated with) is the root. The refresh
 * cache is kept, it stays valid for the same network. */
void nnue_reset(nnue_stack_t* stack);

/* nnue_reset with 'board' the root, its accumulators computed now (from the refresh cache): every walk back
 * from the search tree then ends at the root at worst, rather than refreshing each root move's subtree. */
void nnue_reset_root(nnue_stack_t* stack, const board_t* board);

/* After make_move(board, move): records the move's feature changes (legal or not). */
void nnue_push(nnue_stack_t* stack, const board_t* board, move_t move);

/* With pop_move, discards the last push. */
static inline void nnue_pop(nnue_stack_t* stack) {
    stack->top--;
}

/* nnue_evaluate for the position at the top of the stack, which must be 'board', incrementally. */
int nnue_evaluate_incremental(nnue_stack_t* stack, const board_t* board);

#endif
