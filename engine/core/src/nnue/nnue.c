#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nnue.h"

#if defined(__SSE2__) && !defined(TIKI_NO_SIMD)
#include <immintrin.h>
#endif


nnue_network_t nnue_net;

/* Where nnue_net came from, "" if it was built in code. */
static char loaded_path[1024];

/* Bumped when nnue_net is replaced, 0 is never used (a new stack's cache_generation). */
static uint32_t generation;

static void next_generation(void) {
    if (++generation == 0) generation = 1;
}

uint32_t nnue_generation(void) {
    return generation;
}


int nnue_feature_index(colour perspective, square king, piece pc, square sq) {
    /* Orient so the perspective plays up the board (a8 = 0, so black is rank flipped). */
    int oriented_king = perspective == white ? king : king ^ 56;
    int oriented_sq = perspective == white ? sq : sq ^ 56;

    /* Horizontal mirror, the king is always on files a-d. */
    if ((oriented_king & 7) >= 4) {
        oriented_king ^= 7;
        oriented_sq ^= 7;
    }
    int bucket = (oriented_king >> 3) * 4 + (oriented_king & 7);

    int type = pc % 6;
    colour pc_colour = pc >= p ? black : white;
    int kind = type == 5 ? 10 : type * 2 + (pc_colour != perspective);

    return bucket * NNUE_PIECE_SQUARES + kind * 64 + oriented_sq;
}

int nnue_active_features(const board_t* board, colour perspective, int* features) {
    square king = trailing_zero_count(board->pieces[perspective == white ? K : k]);
    int n = 0;
    for (int pc = P; pc <= k; pc++) {
        bitboard pieces = board->pieces[pc];
        while (pieces) {
            square sq = get_lsb_and_pop_bit(&pieces);
            features[n++] = nnue_feature_index(perspective, king, pc, sq);
        }
    }
    return n;
}

/* Feature transformer weights, 64 byte aligned like the rest of the network (see nnue.h). */
#define NNUE_FT_BYTES ((size_t) NNUE_INPUTS * NNUE_HIDDEN * sizeof(int16_t))
static_assert(NNUE_FT_BYTES % 64 == 0, "aligned_alloc needs a multiple of the alignment");

/* The layer stacks' weights, on the heap like the feature transformer (not in nnue_network_t, which
 * nnue_load_memory builds on the stack): the first hidden layer's (384 KB), the skip units' (96 KB) and the
 * second hidden layer's (32 KB). */
#define NNUE_L1_COUNT ((size_t) NNUE_OUTPUT_BUCKETS * NNUE_L1 * NNUE_L1_INPUTS)
static_assert(NNUE_L1_COUNT % 64 == 0, "aligned_alloc needs a multiple of the alignment");
#define NNUE_SKIP_COUNT ((size_t) NNUE_OUTPUT_BUCKETS * NNUE_SKIP_UNITS * NNUE_HIDDEN)
static_assert(NNUE_SKIP_COUNT * sizeof(int16_t) % 64 == 0, "aligned_alloc needs a multiple of the alignment");
#define NNUE_L2_COUNT ((size_t) NNUE_OUTPUT_BUCKETS * NNUE_L2 * NNUE_L2_INPUTS)
static_assert(NNUE_L2_COUNT % 64 == 0, "aligned_alloc needs a multiple of the alignment");

static void* allocate_aligned(size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, 64);
#else
    return aligned_alloc(64, bytes);
#endif
}

static void free_aligned(void* pointer) {
#if defined(_WIN32)
    _aligned_free(pointer);
#else
    free(pointer);
#endif
}

static void free_network(nnue_network_t* net) {
    free_aligned(net->ft_weights);
    free_aligned(net->l1_weights);
    free_aligned(net->skip_weights);
    free_aligned(net->skip_residual);
    free_aligned(net->l2_weights);
    net->ft_weights = NULL;
    net->l1_weights = NULL;
    net->skip_weights = NULL;
    net->skip_residual = NULL;
    net->l2_weights = NULL;
}

/* A network with its weight arrays allocated (not initialised), false if any allocation failed
 * (then none is kept). */
static bool allocate_network(nnue_network_t* net) {
    net->ft_weights = allocate_aligned(NNUE_FT_BYTES);
    net->l1_weights = allocate_aligned(NNUE_L1_COUNT);
    net->skip_weights = allocate_aligned(NNUE_SKIP_COUNT * sizeof(int16_t));
    net->skip_residual = allocate_aligned(NNUE_SKIP_COUNT);
    net->l2_weights = allocate_aligned(NNUE_L2_COUNT);
    if (net->ft_weights == NULL || net->l1_weights == NULL || net->skip_weights == NULL || net->skip_residual == NULL ||
        net->l2_weights == NULL) {
        free_network(net);
        return false;
    }
    return true;
}

bool nnue_allocate(void) {
    nnue_free();
    next_generation();
    memset(&nnue_net, 0, sizeof(nnue_net));
    if (!allocate_network(&nnue_net)) return false;
    memset(nnue_net.ft_weights, 0, NNUE_FT_BYTES);
    memset(nnue_net.l1_weights, 0, NNUE_L1_COUNT);
    memset(nnue_net.skip_weights, 0, NNUE_SKIP_COUNT * sizeof(int16_t));
    memset(nnue_net.skip_residual, 0, NNUE_SKIP_COUNT);
    memset(nnue_net.l2_weights, 0, NNUE_L2_COUNT);
    return true;
}

void nnue_free(void) {
    free_network(&nnue_net);
    loaded_path[0] = '\0';
}

const char* nnue_loaded_path(void) {
    return loaded_path;
}

/* The format is little endian, read and written directly on a little endian host. */
static bool little_endian_host(void) {
    const uint16_t one = 1;
    return *(const uint8_t*) &one == 1;
}

/* Size of a network in the file format, every valid file is exactly this long. */
#define NNUE_FT_COUNT ((size_t) NNUE_INPUTS * NNUE_HIDDEN)
#define NNUE_FILE_SIZE (8 + 3 * sizeof(uint32_t) + NNUE_FT_COUNT * sizeof(int16_t) + NNUE_HIDDEN * sizeof(int16_t) + \
                        NNUE_L1_COUNT * sizeof(int8_t) + sizeof(nnue_net.l1_bias) + NNUE_SKIP_COUNT * sizeof(int16_t) + \
                        NNUE_L2_COUNT * sizeof(int8_t) + sizeof(nnue_net.l2_bias) + sizeof(nnue_net.out_weights) + \
                        sizeof(nnue_net.out_bias))

/* Copies the first hidden layer's weights between the file's order ([bucket][unit][input], 'file') and memory's
 * (nnue_l1_index, 'memory'): into memory if 'load', else out to the file order. The one place the two
 * orders meet, so load and save can't disagree. */
static void convert_l1_weights(int8_t* memory, int8_t* file, bool load) {
    size_t f = 0;
    for (int b = 0; b < NNUE_OUTPUT_BUCKETS; b++) {
        for (int u = 0; u < NNUE_L1; u++) {
            for (int i = 0; i < NNUE_L1_INPUTS; i++, f++) {
                if (load) memory[nnue_l1_index(b, u, i)] = file[f];
                else file[f] = memory[nnue_l1_index(b, u, i)];
            }
        }
    }
}

/* The same for the second hidden layer (nnue_l2_index). */
static void convert_l2_weights(int8_t* memory, int8_t* file, bool load) {
    size_t f = 0;
    for (int b = 0; b < NNUE_OUTPUT_BUCKETS; b++) {
        for (int u = 0; u < NNUE_L2; u++) {
            for (int i = 0; i < NNUE_L2_INPUTS; i++, f++) {
                if (load) memory[nnue_l2_index(b, u, i)] = file[f];
                else file[f] = memory[nnue_l2_index(b, u, i)];
            }
        }
    }
}

/* The first hidden layer's weights at 'data' + *at (file order) into 'out' (memory order), false if fewer are left. */
static bool take_l1_weights(const uint8_t* data, size_t size, size_t* at, int8_t* out) {
    if (size - *at < NNUE_L1_COUNT) return false;
    convert_l1_weights(out, (int8_t*) (data + *at), true);
    *at += NNUE_L1_COUNT;
    return true;
}

/* The same for the second hidden layer. */
static bool take_l2_weights(const uint8_t* data, size_t size, size_t* at, int8_t* out) {
    if (size - *at < NNUE_L2_COUNT) return false;
    convert_l2_weights(out, (int8_t*) (data + *at), true);
    *at += NNUE_L2_COUNT;
    return true;
}

/* Copies the next 'bytes' of 'data' to 'out', false if fewer are left. */
static bool take(const uint8_t* data, size_t size, size_t* at, void* out, size_t bytes) {
    if (size - *at < bytes) return false;
    memcpy(out, data + *at, bytes);
    *at += bytes;
    return true;
}

/* The skip weights within +-NNUE_SKIP_WEIGHT_MAX, so they split into int8 parts (nnue.h). */
static bool skip_weights_in_range(const int16_t* weights) {
    for (size_t i = 0; i < NNUE_SKIP_COUNT; i++) {
        if (weights[i] > NNUE_SKIP_WEIGHT_MAX || weights[i] < -NNUE_SKIP_WEIGHT_MAX) return false;
    }
    return true;
}

/* Each skip weight w as 16 h + l (nnue.h): h into the first layer's row 14 or 15 (whatever the file had there),
 * l into the residual. h = floor((w + 8) / 16) is within -127..127 for |w| <= 2032, l = w - 16 h within -8..7. */
static void split_skip_weights(nnue_network_t* net) {
    for (int b = 0; b < NNUE_OUTPUT_BUCKETS; b++) {
        for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
            for (int i = 0; i < NNUE_HIDDEN; i++) {
                const int w = net->skip_weights[nnue_skip_index(b, k, i)];
                const int t = w + 8;
                const int h = t >= 0 ? t / 16 : -((15 - t) / 16);
                assert(h >= -127 && h <= 127 && w - 16 * h >= -8 && w - 16 * h <= 7);
                net->l1_weights[nnue_l1_index(b, NNUE_SKIP_PLUS + k, i)] = (int8_t) h;
                net->skip_residual[nnue_skip_index(b, k, i)] = (int8_t) (w - 16 * h);
            }
        }
    }
}

void nnue_split_skip_weights(void) {
    assert(skip_weights_in_range(nnue_net.skip_weights));
    split_skip_weights(&nnue_net);
}

bool nnue_load_memory(const void* data, size_t size, const char* name) {
    if (!little_endian_host() || data == NULL) return false;

    /* Read into a new network, the current one is only replaced once this one is complete. */
    nnue_network_t net = { 0 };
    char magic[8];
    uint32_t header[3];
    size_t at = 0;
    bool ok = allocate_network(&net) &&
              take(data, size, &at, magic, sizeof(magic)) &&
              memcmp(magic, NNUE_MAGIC, sizeof(magic)) == 0 &&
              take(data, size, &at, header, sizeof(header)) &&
              header[0] == NNUE_VERSION && header[1] == NNUE_INPUTS && header[2] == NNUE_HIDDEN &&
              take(data, size, &at, net.ft_weights, NNUE_FT_COUNT * sizeof(int16_t)) &&
              take(data, size, &at, net.ft_bias, sizeof(net.ft_bias)) &&
              take_l1_weights(data, size, &at, net.l1_weights) &&
              take(data, size, &at, net.l1_bias, sizeof(net.l1_bias)) &&
              take(data, size, &at, net.skip_weights, NNUE_SKIP_COUNT * sizeof(int16_t)) &&
              skip_weights_in_range(net.skip_weights) &&
              take_l2_weights(data, size, &at, net.l2_weights) &&
              take(data, size, &at, net.l2_bias, sizeof(net.l2_bias)) &&
              take(data, size, &at, net.out_weights, sizeof(net.out_weights)) &&
              take(data, size, &at, net.out_bias, sizeof(net.out_bias)) &&
              at == size; /* Nothing after the network. */

    if (!ok) {
        free_network(&net);
        return false;
    }
    split_skip_weights(&net);
    nnue_free();
    nnue_net = net;
    snprintf(loaded_path, sizeof(loaded_path), "%s", name);
    next_generation();
    return true;
}

bool nnue_load(const char* path) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) return false;

    /* One byte more than a network, so a longer file is rejected too. */
    uint8_t* data = malloc(NNUE_FILE_SIZE + 1);
    const size_t size = data != NULL ? fread(data, 1, NNUE_FILE_SIZE + 1, file) : 0;
    fclose(file);

    const bool ok = size == NNUE_FILE_SIZE && nnue_load_memory(data, size, path);

    /* A tiki network of another version (another architecture): say so, rather than leave only "could not load". */
    uint32_t version;
    if (!ok && size >= 12 && memcmp(data, NNUE_MAGIC, 8) == 0 &&
        (memcpy(&version, data + 8, sizeof(version)), version != NNUE_VERSION)) {
        fprintf(stderr, "%s is a version %u network, this build of tiki reads version %d.\n",
                path, (unsigned) version, NNUE_VERSION);
    }
    free(data);
    return ok;
}

bool nnue_save(const char* path) {
    if (!nnue_is_loaded() || !little_endian_host()) return false;

    /* The hidden layers' weights back in the file's order, [bucket][unit][input]. */
    int8_t* l1_file = malloc(NNUE_L1_COUNT);
    int8_t* l2_file = malloc(NNUE_L2_COUNT);
    if (l1_file == NULL || l2_file == NULL) {
        free(l1_file);
        free(l2_file);
        return false;
    }
    convert_l1_weights(nnue_net.l1_weights, l1_file, false);
    convert_l2_weights(nnue_net.l2_weights, l2_file, false);
    /* Rows 14 and 15 hold the skip weights' int8 part in memory; the file has zeros there (as the trainer writes),
     * the skip weights are in skip_weights. */
    for (int b = 0; b < NNUE_OUTPUT_BUCKETS; b++) {
        memset(l1_file + ((size_t) b * NNUE_L1 + NNUE_SKIP_PLUS) * NNUE_L1_INPUTS, 0, (size_t) NNUE_SKIP_UNITS * NNUE_L1_INPUTS);
    }

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        free(l1_file);
        free(l2_file);
        return false;
    }
    const uint32_t header[3] = { NNUE_VERSION, NNUE_INPUTS, NNUE_HIDDEN };
    const size_t ft_count = (size_t) NNUE_INPUTS * NNUE_HIDDEN;
    bool ok = fwrite(NNUE_MAGIC, 1, 8, file) == 8 &&
              fwrite(header, sizeof(uint32_t), 3, file) == 3 &&
              fwrite(nnue_net.ft_weights, sizeof(int16_t), ft_count, file) == ft_count &&
              fwrite(nnue_net.ft_bias, sizeof(int16_t), NNUE_HIDDEN, file) == NNUE_HIDDEN &&
              fwrite(l1_file, sizeof(int8_t), NNUE_L1_COUNT, file) == NNUE_L1_COUNT &&
              fwrite(nnue_net.l1_bias, sizeof(nnue_net.l1_bias), 1, file) == 1 &&
              fwrite(nnue_net.skip_weights, sizeof(int16_t), NNUE_SKIP_COUNT, file) == NNUE_SKIP_COUNT &&
              fwrite(l2_file, sizeof(int8_t), NNUE_L2_COUNT, file) == NNUE_L2_COUNT &&
              fwrite(nnue_net.l2_bias, sizeof(nnue_net.l2_bias), 1, file) == 1 &&
              fwrite(nnue_net.out_weights, sizeof(nnue_net.out_weights), 1, file) == 1 &&
              fwrite(nnue_net.out_bias, sizeof(nnue_net.out_bias), 1, file) == 1;
    free(l1_file);
    free(l2_file);
    return fclose(file) == 0 && ok;
}

static inline const int16_t* feature_row(int feature) {
    return &nnue_net.ft_weights[(size_t) feature * NNUE_HIDDEN];
}

/*
 * The parts that run on every evaluation, in SIMD and plain C, with exactly the same results (integer
 * arithmetic either way): the accumulator update, the first hidden layer's inputs (pairwise products, 0..127),
 * its sums and the skip units', the activations, the second hidden layer's sums and the output layer. The
 * plain C versions are always compiled, as the reference the tests check the SIMD ones against
 * (nnue_output_scalar).
 */
#define NNUE_PAIRS (NNUE_HIDDEN / 2)            /* First hidden layer inputs per perspective. */
#define NNUE_GROUPS (NNUE_L1_INPUTS / 4)        /* Groups of 4 inputs (nnue_l1_index). */
#define NNUE_L2_GROUPS (NNUE_L2_INPUTS / 4)     /* The same for the second hidden layer (nnue_l2_index). */

/* in[j] = (x * y + 256) >> 9 (x * y / 512 rounded, half up) with x = clamp(v[j], 0, QA) and
 * y = clamp(v[j + NNUE_PAIRS], 0, QA), 0..127:
 * one perspective's NNUE_HIDDEN accumulator values to its NNUE_PAIRS inputs. */
static inline void hidden_inputs_scalar(uint8_t* in, const int16_t* values) {
    for (int j = 0; j < NNUE_PAIRS; j++) {
        const int x = values[j] < 0 ? 0 : values[j] > NNUE_QA ? NNUE_QA : values[j];
        const int y = values[j + NNUE_PAIRS] < 0 ? 0 : values[j + NNUE_PAIRS] > NNUE_QA ? NNUE_QA : values[j + NNUE_PAIRS];
        in[j] = (uint8_t) ((x * y + 256) >> 9);
    }
}

/* sums[u] = sum(in[i] * weight[bucket][u][i]) over the NNUE_L1_INPUTS inputs, for each hidden unit u,
 * a group of 4 inputs at a time over the weights as stored (nnue_l1_index), skipping groups of zeros.
 * At most 768 * 127 * 128 in magnitude, int32. */
static inline void hidden_sums_scalar(int32_t* sums, const uint8_t* in, int bucket) {
    for (int u = 0; u < NNUE_L1; u++) sums[u] = 0;
    const int8_t* weights = nnue_net.l1_weights + nnue_l1_index(bucket, 0, 0);
    for (int g = 0; g < NNUE_GROUPS; g++) {
        const uint8_t* x = in + 4 * g;
        if ((x[0] | x[1] | x[2] | x[3]) == 0) continue;
        const int8_t* w = weights + (size_t) g * NNUE_L1 * 4;
        for (int u = 0; u < NNUE_L1; u++) {
            sums[u] += x[0] * w[4 * u] + x[1] * w[4 * u + 1] + x[2] * w[4 * u + 2] + x[3] * w[4 * u + 3];
        }
    }
}

/* skip[k] = sum(in[i] * skip weight[bucket][k][i]) over the NNUE_L1_INPUTS inputs, for the two skip units
 * (scale QI * QS), from the int16 weights as the file has them: the reference for the split the evaluation uses
 * (skip_residual, nnue.h). Weights within +-2032 (checked on loading), so at most 768 * 127 * 2032. */
static inline void skip_sums_scalar(int32_t* skip, const uint8_t* in, int bucket) {
    for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
        const int16_t* w = nnue_net.skip_weights + nnue_skip_index(bucket, k, 0);
        int32_t sum = 0;
        for (int i = 0; i < NNUE_L1_INPUTS; i++) sum += in[i] * w[i];
        skip[k] = sum;
    }
}

/* sums[u] = sum(in[i] * l2 weight[bucket][u][i]) over the NNUE_L2_INPUTS activations, for each unit of the
 * second hidden layer, a group of 4 inputs at a time over the weights as stored (nnue_l2_index). At most
 * 32 * 127 * 128, int32. */
static inline void l2_sums_scalar(int32_t* sums, const uint8_t* in, int bucket) {
    for (int u = 0; u < NNUE_L2; u++) sums[u] = 0;
    const int8_t* weights = nnue_net.l2_weights + nnue_l2_index(bucket, 0, 0);
    for (int g = 0; g < NNUE_L2_GROUPS; g++) {
        const uint8_t* x = in + 4 * g;
        const int8_t* w = weights + (size_t) g * NNUE_L2 * 4;
        for (int u = 0; u < NNUE_L2; u++) {
            sums[u] += x[0] * w[4 * u] + x[1] * w[4 * u + 1] + x[2] * w[4 * u + 2] + x[3] * w[4 * u + 3];
        }
    }
}

/* A hidden layer's 'n' sums (with their biases, scale QH) to its 2n activations (nnue.h): each sum clamped to
 * 0..QH, then (x + 32) >> 6 (CReLU, x / 64 rounded, 0..127) for all of them, then (x * x + 2^18) >> 19 (SqrCReLU,
 * x * x / 2^19 rounded, 0..126). */
static_assert(NNUE_QH == NNUE_QU * 64, "CReLU's >> 6 maps QH to 127");
static_assert((int64_t) NNUE_QH * NNUE_QH <= INT32_MAX, "the square of a clamped sum fits int32");
static inline void activations_scalar(uint8_t* restrict out, const int32_t* restrict h, int n) {
    for (int i = 0; i < n; i++) {
        const int32_t x = h[i] < 0 ? 0 : h[i] > NNUE_QH ? NNUE_QH : h[i];
        out[i] = (uint8_t) ((x + 32) >> 6);
        out[n + i] = (uint8_t) ((x * x + (1 << 18)) >> 19);
    }
}

/* The output layer's sum without its bias: the NNUE_OUT_INPUTS activations (0..127) times bucket 'bucket's int16
 * weights, at most 96 * 127 * 32768, int32. */
static inline int32_t output_sum_scalar(const uint8_t* a, int bucket) {
    const int16_t* w = nnue_net.out_weights[bucket];
    int32_t sum = 0;
    for (int i = 0; i < NNUE_OUT_INPUTS; i++) sum += a[i] * w[i];
    return sum;
}

/*
 * The SIMD versions, one code for every x86 level (TIKI_ARCH): vec_t is a register of NNUE_VEC_BYTES,
 * 64 with AVX-512 (BW), 32 with AVX2, 16 with SSE2. The hidden layer's dot products (uint8 inputs times
 * int8 weights, four at a time into int32) are one VNNI instruction (vpdpbusd) where the CPU has it,
 * otherwise maddubs + madd + add (SSSE3 and up); SSE2 alone has no maddubs, so its hidden layer sums are
 * the plain C ones. Every version gives exactly the scalar results.
 */
#if defined(TIKI_NO_SIMD)

/* Plain C (TIKI_ARCH general-64), below. */

#elif defined(__AVX512BW__)

#define NNUE_VEC_BYTES 64
typedef __m512i vec_t;
#define vec_load(p) _mm512_loadu_si512((const void*) (p))
#define vec_store(p, v) _mm512_storeu_si512((void*) (p), (v))
#define vec_add_16 _mm512_add_epi16
#define vec_sub_16 _mm512_sub_epi16
#define vec_max_16 _mm512_max_epi16
#define vec_min_16 _mm512_min_epi16
#define vec_slli_16 _mm512_slli_epi16
#define vec_mulhrs_16 _mm512_mulhrs_epi16
#define vec_set1_16 _mm512_set1_epi16
#define vec_set1_32 _mm512_set1_epi32
#define vec_zero _mm512_setzero_si512
#define vec_add_32 _mm512_add_epi32
#define vec_hsum_32 _mm512_reduce_add_epi32
#define NNUE_TILE_REGISTERS 12                  /* Of 32: half the accumulator (768 = 2 x 12 x 32) in registers. */

/* NNUE_VEC_BYTES / 2 bytes (0..255) at 'p' widened to int16. */
static inline vec_t vec_load_u8_16(const uint8_t* p) {
    return _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) p));
}

/* _mm512_packus_epi16 packs within each 128-bit lane (a0 b0 a1 b1 ... in 64-bit quarters), the
 * permute puts the quarters back in order (a0 a1 a2 a3 b0 b1 b2 b3). */
static inline vec_t vec_packus_16(vec_t a, vec_t b) {
    return _mm512_permutexvar_epi64(_mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0), _mm512_packus_epi16(a, b));
}

/* A bit for each 32-bit lane of 'v' above 0, lane 0 the lowest. */
static inline unsigned vec_positive_32(vec_t v) {
    return _mm512_cmpgt_epi32_mask(v, _mm512_setzero_si512());
}

#if defined(__AVX512VNNI__)
#define NNUE_SIMD_NAME "avx512-vnni"
#define vec_dpbusd _mm512_dpbusd_epi32
#define NNUE_VNNI                               /* vec_dpbusd is one instruction. */
#define vec_dpwssd _mm512_dpwssd_epi32
#else
#define NNUE_SIMD_NAME "avx512"
static inline vec_t vec_dpbusd(vec_t sum, vec_t x, vec_t w) {
    return _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(x, w), _mm512_set1_epi16(1)));
}
static inline vec_t vec_dpwssd(vec_t sum, vec_t x, vec_t w) {
    return _mm512_add_epi32(sum, _mm512_madd_epi16(x, w));
}
#endif

#elif defined(__AVX2__)

#define NNUE_VEC_BYTES 32
typedef __m256i vec_t;
#define vec_load(p) _mm256_loadu_si256((const __m256i*) (p))
#define vec_store(p, v) _mm256_storeu_si256((__m256i*) (p), (v))
#define vec_add_16 _mm256_add_epi16
#define vec_sub_16 _mm256_sub_epi16
#define vec_max_16 _mm256_max_epi16
#define vec_min_16 _mm256_min_epi16
#define vec_slli_16 _mm256_slli_epi16
#define vec_mulhrs_16 _mm256_mulhrs_epi16
#define vec_set1_16 _mm256_set1_epi16
#define vec_set1_32 _mm256_set1_epi32
#define vec_zero _mm256_setzero_si256
#define vec_add_32 _mm256_add_epi32
#define NNUE_TILE_REGISTERS 8                   /* Of 16, the rest hold the rows' loads. */

static inline vec_t vec_load_u8_16(const uint8_t* p) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) p));
}

static inline int32_t vec_hsum_32(vec_t v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* Within each 128-bit half (a0 b0 a1 b1 in 64-bit quarters), the permute restores a0 a1 b0 b1. */
static inline vec_t vec_packus_16(vec_t a, vec_t b) {
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xD8);
}

static inline unsigned vec_positive_32(vec_t v) {
    return (unsigned) _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, _mm256_setzero_si256())));
}

#if defined(__AVXVNNI__)
#define NNUE_SIMD_NAME "avx-vnni"
#define vec_dpbusd _mm256_dpbusd_avx_epi32
#define NNUE_VNNI                               /* vec_dpbusd is one instruction. */
#define vec_dpwssd _mm256_dpwssd_avx_epi32
#else
#define NNUE_SIMD_NAME "avx2"
static inline vec_t vec_dpbusd(vec_t sum, vec_t x, vec_t w) {
    return _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1)));
}
static inline vec_t vec_dpwssd(vec_t sum, vec_t x, vec_t w) {
    return _mm256_add_epi32(sum, _mm256_madd_epi16(x, w));
}
#endif

#elif defined(__SSE2__)

#define NNUE_VEC_BYTES 16
typedef __m128i vec_t;
#define vec_load(p) _mm_loadu_si128((const __m128i*) (p))
#define vec_store(p, v) _mm_storeu_si128((__m128i*) (p), (v))
#define vec_add_16 _mm_add_epi16
#define vec_sub_16 _mm_sub_epi16
#define vec_max_16 _mm_max_epi16
#define vec_min_16 _mm_min_epi16
#define vec_slli_16 _mm_slli_epi16
#define vec_set1_16 _mm_set1_epi16
#define vec_set1_32 _mm_set1_epi32
#define vec_zero _mm_setzero_si128
#define vec_add_32 _mm_add_epi32
#define vec_packus_16 _mm_packus_epi16          /* One lane, already in order. */
#define NNUE_TILE_REGISTERS 8                   /* Of 16. */

static inline vec_t vec_load_u8_16(const uint8_t* p) {
    return _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*) p), _mm_setzero_si128());
}

static inline int32_t vec_hsum_32(vec_t s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline vec_t vec_dpwssd(vec_t sum, vec_t x, vec_t w) {
    return _mm_add_epi32(sum, _mm_madd_epi16(x, w));
}

#if defined(__SSSE3__)
#define NNUE_SIMD_NAME "ssse3"
#define vec_mulhrs_16 _mm_mulhrs_epi16
static inline vec_t vec_dpbusd(vec_t sum, vec_t x, vec_t w) {
    return _mm_add_epi32(sum, _mm_madd_epi16(_mm_maddubs_epi16(x, w), _mm_set1_epi16(1)));
}
static inline unsigned vec_positive_32(vec_t v) {
    return (unsigned) _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(v, _mm_setzero_si128())));
}
#else
#define NNUE_SIMD_NAME "sse2"
#define NNUE_SCALAR_SUMS                        /* No maddubs or mulhrs: plain C inputs and hidden layer sums. */
#endif

#endif

/* The plain C skip residual, for the builds without a SIMD dot product (plain C, SSE2). */
#if !defined(NNUE_VEC_BYTES) || defined(NNUE_SCALAR_SUMS)

/* residual[k] = sum(in[i] * skip residual[bucket][k][i]): the skip weights' part beyond 16 times their int8 part
 * in the first layer's rows 14 and 15 (nnue.h), at most 768 * 127 * 8. */
static inline void skip_residual_scalar(int32_t* residual, const uint8_t* in, int bucket) {
    for (int k = 0; k < NNUE_SKIP_UNITS; k++) {
        const int8_t* w = nnue_net.skip_residual + nnue_skip_index(bucket, k, 0);
        int32_t sum = 0;
        for (int i = 0; i < NNUE_L1_INPUTS; i++) sum += in[i] * w[i];
        residual[k] = sum;
    }
}

#endif

#if defined(NNUE_VEC_BYTES)

const char* nnue_simd(void) {
    return NNUE_SIMD_NAME;
}

/*
 * out = in + the 'added' rows - the 'removed' rows, over the whole accumulator ('out' may be 'in').
 * A tile of the accumulator stays in registers while every row is applied to it.
 */
#define NNUE_TILE (NNUE_TILE_REGISTERS * NNUE_VEC_BYTES / 2)
static_assert(NNUE_HIDDEN % NNUE_TILE == 0, "the accumulator is a whole number of tiles");

static inline void apply_rows(int16_t* out, const int16_t* in, const int16_t* const* added, int added_count,
                              const int16_t* const* removed, int removed_count) {
    enum { lanes = NNUE_VEC_BYTES / 2 };
    for (int t = 0; t < NNUE_HIDDEN; t += NNUE_TILE) {
        vec_t v[NNUE_TILE_REGISTERS];
        for (int k = 0; k < NNUE_TILE_REGISTERS; k++) v[k] = vec_load(in + t + lanes * k);
        for (int a = 0; a < added_count; a++) {
            const int16_t* row = added[a] + t;
            for (int k = 0; k < NNUE_TILE_REGISTERS; k++) v[k] = vec_add_16(v[k], vec_load(row + lanes * k));
        }
        for (int r = 0; r < removed_count; r++) {
            const int16_t* row = removed[r] + t;
            for (int k = 0; k < NNUE_TILE_REGISTERS; k++) v[k] = vec_sub_16(v[k], vec_load(row + lanes * k));
        }
        for (int k = 0; k < NNUE_TILE_REGISTERS; k++) vec_store(out + t + lanes * k, v[k]);
    }
}

#if defined(vec_mulhrs_16)

/*
 * hidden_inputs_scalar, a register of inputs at a time: x (clamped to 0..QA) shifted left 6 is at most 16320,
 * so it fits int16, and mulhrs by y gives (x * 64 * y + 2^14) >> 15 = (x * y + 256) >> 9 in one instruction.
 * y is only clamped above (to QA): a negative y gives a product of 0 or below, which packus saturates to 0, the
 * same as clamping it to 0 first. Results 0..127, so they pack to uint8 exactly.
 */
static_assert((NNUE_QA << 6) <= INT16_MAX, "x << 6 must fit int16");
static_assert(NNUE_PAIRS % NNUE_VEC_BYTES == 0, "a register of inputs a step");

static inline vec_t scaled_x(const int16_t* values) {
    return vec_slli_16(vec_min_16(vec_max_16(vec_load(values), vec_zero()), vec_set1_16(NNUE_QA)), 6);
}

static inline vec_t capped_y(const int16_t* values) {
    return vec_min_16(vec_load(values), vec_set1_16(NNUE_QA));
}

/*
 * As it stores the inputs, hidden_inputs lists the groups of 4 with any nonzero input, in order: most inputs are 0
 * (a pairwise product is 0 whenever either value is clamped to 0), so the first layer only reads the weights of
 * these (hidden_sums). A group is nonzero exactly when its 4 bytes as an int32 are above 0 (each byte is 0..127, so
 * the int32 is never negative), which gives a bit per group of the register just stored. Each 8 of those bits
 * index nonzero_offsets, the positions of the set bits, a byte each in order, which are widened, added to the 8
 * groups' first and stored together (8 entries, of which the first nonzero_counts[mask] are kept: the next store
 * starts there, so the list needs room for NNUE_GROUPS + 8). Both tables are built by the compiler.
 */
#define NZ_BIT(m, k) (((m) >> (k)) & 1u)
#define NZ_COUNT(m) (NZ_BIT(m, 0) + NZ_BIT(m, 1) + NZ_BIT(m, 2) + NZ_BIT(m, 3) + NZ_BIT(m, 4) + NZ_BIT(m, 5) + \
                     NZ_BIT(m, 6) + NZ_BIT(m, 7))
#define NZ_AT(m, k) ((uint64_t) (NZ_BIT(m, k) * (k)) << (8 * NZ_COUNT((m) & ((1u << (k)) - 1u))))
#define NZ_OFFSETS(m) (NZ_AT(m, 1) | NZ_AT(m, 2) | NZ_AT(m, 3) | NZ_AT(m, 4) | NZ_AT(m, 5) | NZ_AT(m, 6) | NZ_AT(m, 7))
#define NZ_4(f, m) f(m), f((m) + 1), f((m) + 2), f((m) + 3)
#define NZ_16(f, m) NZ_4(f, m), NZ_4(f, (m) + 4), NZ_4(f, (m) + 8), NZ_4(f, (m) + 12)
#define NZ_64(f, m) NZ_16(f, m), NZ_16(f, (m) + 16), NZ_16(f, (m) + 32), NZ_16(f, (m) + 48)
#define NZ_256(f) NZ_64(f, 0u), NZ_64(f, 64u), NZ_64(f, 128u), NZ_64(f, 192u)
static const uint64_t nonzero_offsets[256] = {NZ_256(NZ_OFFSETS)};
static const uint8_t nonzero_counts[256] = {NZ_256(NZ_COUNT)};

/* Appends the groups 'first' + the set bits of 'mask' (8 bits) to groups[count...], returns the new count. */
static inline int append_groups(uint16_t* groups, int count, unsigned mask, int first) {
    const __m128i offsets = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*) &nonzero_offsets[mask]), _mm_setzero_si128());
    _mm_storeu_si128((__m128i*) (groups + count), _mm_add_epi16(_mm_set1_epi16((int16_t) first), offsets));
    return count + nonzero_counts[mask];
}

/* One perspective's inputs into 'in', its nonzero groups appended to groups[count...] (the first of them is group
 * 'first'). Returns the new count. */
static inline int hidden_inputs(uint8_t* in, const int16_t* values, uint16_t* groups, int count, int first) {
    enum { lanes = NNUE_VEC_BYTES / 2, step_groups = NNUE_VEC_BYTES / 4 };
    for (int j = 0; j < NNUE_PAIRS; j += NNUE_VEC_BYTES) {
        const vec_t p = vec_mulhrs_16(scaled_x(values + j), capped_y(values + NNUE_PAIRS + j));
        const vec_t q = vec_mulhrs_16(scaled_x(values + j + lanes), capped_y(values + NNUE_PAIRS + j + lanes));
        const vec_t packed = vec_packus_16(p, q);
        vec_store(in + j, packed);
        const unsigned mask = vec_positive_32(packed);
        for (int g = 0; g < step_groups; g += 8) {
            count = append_groups(groups, count, (mask >> g) & 0xFF, first + j / 4 + g);
        }
    }
    return count;
}

#else

/* Without mulhrs the first layer is plain C, which finds the nonzero groups itself: none are listed. */
static inline int hidden_inputs(uint8_t* in, const int16_t* values, uint16_t* groups, int count, int first) {
    (void) groups;
    (void) first;
    hidden_inputs_scalar(in, values);
    return count;
}

#endif

#if defined(NNUE_SCALAR_SUMS)

static inline void hidden_sums(int32_t* sums, const uint8_t* in, const uint16_t* groups, int count, int bucket) {
    (void) groups;
    (void) count;
    hidden_sums_scalar(sums, in, bucket);
}

static inline void skip_residual(int32_t* residual, const uint8_t* in, int bucket) {
    skip_residual_scalar(residual, in, bucket);
}

static inline void l2_sums(int32_t* sums, const uint8_t* in, int bucket) {
    l2_sums_scalar(sums, in, bucket);
}

#else

/*
 * hidden_sums_scalar over the nonzero groups only (listed by hidden_inputs). The weights are stored by group of 4 inputs
 * (nnue_l1_index): 16 units x 4 weights, 64 bytes, NNUE_SUM_VECS registers (one with AVX-512, two with AVX2, four
 * with SSE). A group's 4 inputs are broadcast to every 32-bit lane and dot-multiplied (vec_dpbusd) by each unit's 4
 * weights into that unit's int32 lane: each lane of the sums is one unit's sum, in order, with no horizontal
 * additions. Without VNNI maddubs adds pairs into int16 first, at most 2 * 127 * 128 = 32512, so it never
 * saturates and every version gives the same sums. With VNNI the dot product's latency runs through its sum, so
 * NNUE_CHAINS groups a step go into separate sums (four registers of sums in flight), the rest into the first,
 * added at the end; without it the only step that depends on the sum is the final add, and one set is enough.
 */
#define NNUE_SUM_VECS (NNUE_L1 * 4 / NNUE_VEC_BYTES)
#if defined(NNUE_VNNI)
#define NNUE_CHAINS (4 / NNUE_SUM_VECS)
#else
#define NNUE_CHAINS 1
#endif
static_assert(2 * NNUE_QI * 128 <= INT16_MAX, "maddubs pairs must not saturate");
static_assert(NNUE_L1 * 4 % NNUE_VEC_BYTES == 0, "a group's weights are whole registers");

static inline void hidden_sum_group(vec_t* acc, const int8_t* weights, const uint8_t* in, int group) {
    int32_t four;
    memcpy(&four, in + 4 * group, sizeof(four));
    const vec_t x = vec_set1_32(four);
    const int8_t* w = weights + (size_t) group * NNUE_L1 * 4;
    for (int k = 0; k < NNUE_SUM_VECS; k++) acc[k] = vec_dpbusd(acc[k], x, vec_load(w + NNUE_VEC_BYTES * k));
}

static inline void hidden_sums(int32_t* sums, const uint8_t* in, const uint16_t* groups, int count, int bucket) {
    const int8_t* weights = nnue_net.l1_weights + nnue_l1_index(bucket, 0, 0);
    vec_t acc[NNUE_CHAINS][NNUE_SUM_VECS];
    for (int c = 0; c < NNUE_CHAINS; c++) {
        for (int k = 0; k < NNUE_SUM_VECS; k++) acc[c][k] = vec_zero();
    }
    int i = 0;
    for (; i + NNUE_CHAINS <= count; i += NNUE_CHAINS) {
        for (int c = 0; c < NNUE_CHAINS; c++) hidden_sum_group(acc[c], weights, in, groups[i + c]);
    }
    for (; i < count; i++) hidden_sum_group(acc[0], weights, in, groups[i]);
    for (int k = 0; k < NNUE_SUM_VECS; k++) {
        vec_t total = acc[0][k];
        for (int c = 1; c < NNUE_CHAINS; c++) total = vec_add_32(total, acc[c][k]);
        vec_store(sums + k * (NNUE_VEC_BYTES / 4), total);
    }
}

/* l2_sums_scalar the same way: a group's 32 units x 4 weights are NNUE_L2_SUM_VECS registers (two with AVX-512,
 * four with AVX2), NNUE_L2_CHAINS groups a step. The inputs are 0..127, as the first layer's, so maddubs can't
 * saturate here either. */
#define NNUE_L2_SUM_VECS (NNUE_L2 * 4 / NNUE_VEC_BYTES)
#define NNUE_L2_CHAINS (NNUE_L2_SUM_VECS <= 4 ? 2 : 1)
static_assert(NNUE_L2 * 4 % NNUE_VEC_BYTES == 0, "a group's weights are whole registers");
static_assert(NNUE_L2_GROUPS % NNUE_L2_CHAINS == 0, "NNUE_L2_CHAINS groups a step");

static inline void l2_sums(int32_t* sums, const uint8_t* in, int bucket) {
    const int8_t* weights = nnue_net.l2_weights + nnue_l2_index(bucket, 0, 0);
    vec_t acc[NNUE_L2_CHAINS][NNUE_L2_SUM_VECS];
    for (int c = 0; c < NNUE_L2_CHAINS; c++) {
        for (int k = 0; k < NNUE_L2_SUM_VECS; k++) acc[c][k] = vec_zero();
    }
    for (int group = 0; group < NNUE_L2_GROUPS; group += NNUE_L2_CHAINS) {
        for (int c = 0; c < NNUE_L2_CHAINS; c++) {
            int32_t four;
            memcpy(&four, in + 4 * (group + c), sizeof(four));
            const vec_t x = vec_set1_32(four);
            const int8_t* w = weights + (size_t) (group + c) * NNUE_L2 * 4;
            for (int k = 0; k < NNUE_L2_SUM_VECS; k++) acc[c][k] = vec_dpbusd(acc[c][k], x, vec_load(w + NNUE_VEC_BYTES * k));
        }
    }
    for (int k = 0; k < NNUE_L2_SUM_VECS; k++) {
        vec_t total = acc[0][k];
        for (int c = 1; c < NNUE_L2_CHAINS; c++) total = vec_add_32(total, acc[c][k]);
        vec_store(sums + k * (NNUE_VEC_BYTES / 4), total);
    }
}

/* skip_residual_scalar: a register of inputs (u8) times the residuals (int8, -8..7), four at a time into int32
 * lanes (vpdpbusd, or maddubs + madd: a pair is at most 2 * 127 * 8, no saturation), both units sharing the
 * inputs' loads, NNUE_SKIP_CHAINS sums in flight each, then the lanes added. */
#define NNUE_SKIP_CHAINS 4
static_assert(NNUE_L1_INPUTS % (NNUE_VEC_BYTES * NNUE_SKIP_CHAINS) == 0, "whole steps of the skip residual");

static inline void skip_residual(int32_t* residual, const uint8_t* in, int bucket) {
    const int8_t* w0 = nnue_net.skip_residual + nnue_skip_index(bucket, 0, 0);
    const int8_t* w1 = nnue_net.skip_residual + nnue_skip_index(bucket, 1, 0);
    vec_t acc0[NNUE_SKIP_CHAINS], acc1[NNUE_SKIP_CHAINS];
    for (int c = 0; c < NNUE_SKIP_CHAINS; c++) acc0[c] = acc1[c] = vec_zero();
    for (int i = 0; i < NNUE_L1_INPUTS; i += NNUE_VEC_BYTES * NNUE_SKIP_CHAINS) {
        for (int c = 0; c < NNUE_SKIP_CHAINS; c++) {
            const int at = i + NNUE_VEC_BYTES * c;
            const vec_t x = vec_load(in + at);
            acc0[c] = vec_dpbusd(acc0[c], x, vec_load(w0 + at));
            acc1[c] = vec_dpbusd(acc1[c], x, vec_load(w1 + at));
        }
    }
    for (int c = 1; c < NNUE_SKIP_CHAINS; c++) {
        acc0[0] = vec_add_32(acc0[0], acc0[c]);
        acc1[0] = vec_add_32(acc1[0], acc1[c]);
    }
    residual[0] = vec_hsum_32(acc0[0]);
    residual[1] = vec_hsum_32(acc1[0]);
}

#endif

/*
 * output_sum_scalar: u8 activations times int16 weights. A register of inputs is widened to int16 and
 * dot-multiplied by the weights in pairs into int32 lanes (vpdpwssd with VNNI, else pmaddwd and an add: exact
 * either way, a pair is at most 2 * 255 * 32768), then the lanes are added. NNUE_OUT_CHAINS are independent sums
 * in flight, added at the end.
 */
#define NNUE_LANES_16 (NNUE_VEC_BYTES / 2)
#define NNUE_OUT_CHAINS 3
static_assert(NNUE_OUT_INPUTS % (NNUE_LANES_16 * NNUE_OUT_CHAINS) == 0, "whole steps of the output sum");

static inline int32_t output_sum(const uint8_t* a, int bucket) {
    const int16_t* w = nnue_net.out_weights[bucket];
    vec_t acc[NNUE_OUT_CHAINS];
    for (int c = 0; c < NNUE_OUT_CHAINS; c++) acc[c] = vec_zero();
    for (int i = 0; i < NNUE_OUT_INPUTS; i += NNUE_LANES_16 * NNUE_OUT_CHAINS) {
        for (int c = 0; c < NNUE_OUT_CHAINS; c++) {
            const int at = i + NNUE_LANES_16 * c;
            acc[c] = vec_dpwssd(acc[c], vec_load_u8_16(a + at), vec_load(w + at));
        }
    }
    for (int c = 1; c < NNUE_OUT_CHAINS; c++) acc[0] = vec_add_32(acc[0], acc[c]);
    return vec_hsum_32(acc[0]);
}

#if defined(__AVX2__)

/*
 * activations_scalar for 16 and 32 sums with AVX2 (AVX-512 builds have it too). The sums are packed to int16 with
 * signed saturation, which keeps the clamp exact (a sum above QH saturates to 32767 or stays above QH, one below 0
 * to -32768 or stays below 0), and clamped to 0..QH. CReLU is (x + 32) >> 6 (at most 8160, no overflow);
 * SqrCReLU is (x * x + 2^18) >> 19 as the high half of the 16-bit product, t = (x * x) >> 16, then (t + 4) >> 3
 * (the same: floor((floor(a) + 4) / 8) = floor((a + 4) / 8); x is at most 8128, so unsigned mulhi is exact).
 * Packing the int16 results to u8 is exact (0..127). The packs work within 128-bit lanes; the permutes put the
 * 64-bit quarters back in order.
 */
static inline __m256i clamped_16(const int32_t* h) {
    const __m256i packed = _mm256_permute4x64_epi64(
        _mm256_packs_epi32(_mm256_loadu_si256((const __m256i*) h), _mm256_loadu_si256((const __m256i*) (h + 8))), 0xD8);
    return _mm256_min_epi16(_mm256_max_epi16(packed, _mm256_setzero_si256()), _mm256_set1_epi16(NNUE_QH));
}

static inline __m256i crelu_16(__m256i x) {
    return _mm256_srli_epi16(_mm256_add_epi16(x, _mm256_set1_epi16(32)), 6);
}

static inline __m256i sqr_crelu_16(__m256i x) {
    return _mm256_srli_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(x, x), _mm256_set1_epi16(4)), 3);
}

/* Both u8 results of 16 int16 'a' and 16 int16 'b', in order: a's 16 then b's 16. */
static inline __m256i packus_ordered(__m256i a, __m256i b) {
    return _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xD8);
}

/* 16 sums: CReLU's 16 then SqrCReLU's 16. */
static inline void activations_16(uint8_t* out, const int32_t* h) {
    const __m256i x = clamped_16(h);
    _mm256_storeu_si256((__m256i*) out, packus_ordered(crelu_16(x), sqr_crelu_16(x)));
}

/* 32 sums: CReLU's 32 then SqrCReLU's 32. */
static inline void activations_32(uint8_t* out, const int32_t* h) {
    const __m256i x0 = clamped_16(h), x1 = clamped_16(h + 16);
    _mm256_storeu_si256((__m256i*) out, packus_ordered(crelu_16(x0), crelu_16(x1)));
    _mm256_storeu_si256((__m256i*) (out + 32), packus_ordered(sqr_crelu_16(x0), sqr_crelu_16(x1)));
}

static_assert(NNUE_L1 == 16 && NNUE_L2 == 32, "activations_16 and activations_32 are the two layers'");

#else

static inline void activations_16(uint8_t* out, const int32_t* h) {
    activations_scalar(out, h, 16);
}

static inline void activations_32(uint8_t* out, const int32_t* h) {
    activations_scalar(out, h, 32);
}

#endif

#else

const char* nnue_simd(void) {
    return "scalar";
}

static inline void apply_rows(int16_t* out, const int16_t* in, const int16_t* const* added, int added_count,
                              const int16_t* const* removed, int removed_count) {
    for (int j = 0; j < NNUE_HIDDEN; j++) {
        int v = in[j];
        for (int a = 0; a < added_count; a++) v += added[a][j];
        for (int r = 0; r < removed_count; r++) v -= removed[r][j];
        out[j] = (int16_t) v;
    }
}

static inline int hidden_inputs(uint8_t* in, const int16_t* values, uint16_t* groups, int count, int first) {
    (void) groups;
    (void) first;
    hidden_inputs_scalar(in, values);
    return count;
}

static inline void hidden_sums(int32_t* sums, const uint8_t* in, const uint16_t* groups, int count, int bucket) {
    (void) groups;
    (void) count;
    hidden_sums_scalar(sums, in, bucket);
}

static inline void skip_residual(int32_t* residual, const uint8_t* in, int bucket) {
    skip_residual_scalar(residual, in, bucket);
}

static inline void l2_sums(int32_t* sums, const uint8_t* in, int bucket) {
    l2_sums_scalar(sums, in, bucket);
}

static inline void activations_16(uint8_t* out, const int32_t* h) {
    activations_scalar(out, h, 16);
}

static inline void activations_32(uint8_t* out, const int32_t* h) {
    activations_scalar(out, h, 32);
}

static inline int32_t output_sum(const uint8_t* a, int bucket) {
    return output_sum_scalar(a, bucket);
}

#endif

/* A skip unit's sum (scale QI * QS) at the first layer's scale QH: divided by QS / QW = 16, rounded (half up),
 * as the trainer's (s + 8) >> 4 (floor division, also for a negative sum). */
static_assert(NNUE_QS / NNUE_QW == 16, "the skip sums are 16 times the first layer's scale");
static inline int32_t skip_at_qh(int32_t s) {
    const int32_t t = s + 8;
    return t >= 0 ? t / 16 : -((15 - t) / 16);
}

/*
 * The layer stack of bucket 'bucket' on the first layer's inputs 'in', in centipawns (nnue.h), by SIMD ('simd')
 * or the plain C reference: everything else is the same code. The SIMD path takes the skip sums from the split
 * weights: sums 14 and 15 of the first layer's pass are A = sum(in * h), the residual B = sum(in * l), and
 * (16 A + B + 8) >> 4 = A + ((B + 8) >> 4) exactly; the reference sums the int16 weights as the file has them.
 * int32 until the end: a first layer sum is at most 768 * 127 * 128, a skip sum 768 * 127 * 2032, a second layer
 * sum 32 * 127 * 128, each plus its bias (the trainer's biases are a few QH; a file with biases near 2^31 would
 * overflow), a square at most QH * QH, the output's sum at most 96 * 127 * 32768 plus its bias; the final scaling
 * is int64.
 */
static inline int stack_output(const uint8_t* in, const uint16_t* groups, int count, int bucket, bool simd) {
    int32_t sums0[NNUE_L1] align, skip[NNUE_SKIP_UNITS], h0[NNUE_L1] align;
    int32_t sums1[NNUE_L2] align, h1[NNUE_L2] align;
    uint8_t a[NNUE_OUT_INPUTS] align;
    if (simd) {
        hidden_sums(sums0, in, groups, count, bucket);
        skip_residual(skip, in, bucket);
        sums0[NNUE_SKIP_PLUS] += skip_at_qh(skip[0]);
        sums0[NNUE_SKIP_MINUS] += skip_at_qh(skip[1]);
    } else {
        hidden_sums_scalar(sums0, in, bucket);
        skip_sums_scalar(skip, in, bucket);
        sums0[NNUE_SKIP_PLUS] = skip_at_qh(skip[0]);
        sums0[NNUE_SKIP_MINUS] = skip_at_qh(skip[1]);
    }
    for (int u = 0; u < NNUE_L1; u++) h0[u] = sums0[u] + nnue_net.l1_bias[bucket][u];

    if (simd) activations_16(a, h0);
    else activations_scalar(a, h0, NNUE_L1);
    if (simd) l2_sums(sums1, a, bucket);
    else l2_sums_scalar(sums1, a, bucket);
    for (int u = 0; u < NNUE_L2; u++) h1[u] = sums1[u] + nnue_net.l2_bias[bucket][u];
    if (simd) activations_32(a + NNUE_L2_INPUTS, h1);
    else activations_scalar(a + NNUE_L2_INPUTS, h1, NNUE_L2);

    const int32_t out = nnue_net.out_bias[bucket] + (simd ? output_sum(a, bucket) : output_sum_scalar(a, bucket));
    const int64_t skip_sum = (int64_t) h0[NNUE_SKIP_PLUS] - h0[NNUE_SKIP_MINUS];
    return (int) (((int64_t) out * (NNUE_QH / NNUE_QU) + skip_sum * NNUE_QO) * NNUE_SCALE /
                  ((int64_t) NNUE_QH * NNUE_QO));
}

int nnue_output(const nnue_accumulator_t* accumulator, colour side, int bucket) {
    uint8_t in[NNUE_L1_INPUTS] align;
    uint16_t groups[NNUE_GROUPS + 8];
    int count = hidden_inputs(in, accumulator->values[side], groups, 0, 0);
    count = hidden_inputs(in + NNUE_PAIRS, accumulator->values[side ^ 1], groups, count, NNUE_PAIRS / 4);
    return stack_output(in, groups, count, bucket, true);
}

int nnue_output_scalar(const nnue_accumulator_t* accumulator, colour side, int bucket) {
    uint8_t in[NNUE_L1_INPUTS];
    hidden_inputs_scalar(in, accumulator->values[side]);
    hidden_inputs_scalar(in + NNUE_PAIRS, accumulator->values[side ^ 1]);
    return stack_output(in, NULL, 0, bucket, false);
}

int nnue_board_bucket(const board_t* board) {
    const colour side = board->side;
    return nnue_output_bucket(pop_count(board->occupancy[both]), board->pieces[side == white ? Q : q] != 0,
                              board->pieces[side == white ? q : Q] != 0);
}

/* From scratch: the bias plus every active feature's row. */
static void refresh_perspective(const board_t* board, colour perspective, int16_t* values) {
    int features[NNUE_MAX_ACTIVE];
    const int16_t* rows[NNUE_MAX_ACTIVE];
    int n = nnue_active_features(board, perspective, features);
    for (int f = 0; f < n; f++) rows[f] = feature_row(features[f]);
    apply_rows(values, nnue_net.ft_bias, rows, n, NULL, 0);
}

void nnue_refresh(const board_t* board, nnue_accumulator_t* accumulator) {
    for (int c = white; c <= black; c++) refresh_perspective(board, c, accumulator->values[c]);
}

int nnue_evaluate(const board_t* board) {
    nnue_accumulator_t accumulator;
    nnue_refresh(board, &accumulator);
    return nnue_output(&accumulator, board->side, nnue_board_bucket(board));
}

void nnue_stack_init(nnue_stack_t* stack) {
    stack->cache_generation = 0;
    nnue_reset(stack);
}

void nnue_reset(nnue_stack_t* stack) {
    stack->top = 0;
    stack->entries[0].computed[white] = stack->entries[0].computed[black] = false;
}

/* Every cache entry back to the empty board (the bias, no pieces), for the current network. */
static void init_cache(nnue_stack_t* stack) {
    for (int c = white; c <= black; c++) {
        for (int sq = 0; sq < 64; sq++) {
            memcpy(stack->cache[c][sq].values, nnue_net.ft_bias, sizeof(nnue_net.ft_bias));
            memset(stack->cache[c][sq].pieces, 0, sizeof(stack->cache[c][sq].pieces));
        }
    }
    stack->cache_generation = nnue_generation();
}

/* refresh_perspective through the cache: only the pieces that differ from the cached position. */
static void refresh_cached(nnue_stack_t* stack, const board_t* board, colour perspective, int16_t* values) {
    if (stack->cache_generation != nnue_generation()) init_cache(stack);

    const square king = trailing_zero_count(board->pieces[perspective == white ? K : k]);
    nnue_cache_entry_t* entry = &stack->cache[perspective][king];

    /* At most 32 pieces were on the board then, and 32 are now. */
    const int16_t* added[NNUE_MAX_ACTIVE];
    const int16_t* removed[NNUE_MAX_ACTIVE];
    int added_count = 0, removed_count = 0;
    for (int pc = P; pc <= k; pc++) {
        const bitboard now = board->pieces[pc];
        bitboard gone = entry->pieces[pc] & ~now;
        bitboard arrived = now & ~entry->pieces[pc];
        while (gone) removed[removed_count++] = feature_row(nnue_feature_index(perspective, king, pc, get_lsb_and_pop_bit(&gone)));
        while (arrived) added[added_count++] = feature_row(nnue_feature_index(perspective, king, pc, get_lsb_and_pop_bit(&arrived)));
        entry->pieces[pc] = now;
    }
    apply_rows(entry->values, entry->values, added, added_count, removed, removed_count);
    memcpy(values, entry->values, sizeof(entry->values));
}

static inline void add_change(nnue_piece_square_t* changes, int8_t* count, piece pc, square sq) {
    changes[*count].pc = pc;
    changes[(*count)++].sq = sq;
}

void nnue_push(nnue_stack_t* stack, const board_t* board, move_t move) {
    assert(stack->top + 1 < NNUE_STACK_SIZE);
    nnue_entry_t* entry = &stack->entries[++stack->top];
    const colour mover = board->side ^ 1;   /* make_move has already switched sides. */
    const piece moved = get_piece_moved(move);
    const square source = get_source_square(move);
    const square target = get_target_square(move);
    const piece promoted = get_promoted_piece(move);

    entry->computed[white] = entry->computed[black] = false;
    entry->refresh[white] = moved == K;
    entry->refresh[black] = moved == k;
    entry->added_count = entry->removed_count = 0;

    add_change(entry->removed, &entry->removed_count, moved, source);
    add_change(entry->added, &entry->added_count, promoted ? promoted : moved, target);

    if (get_capture_flag(move)) {
        if (get_enpassant_flag(move)) {
            add_change(entry->removed, &entry->removed_count,
                       mover == white ? p : P, mover == white ? target + 8 : target - 8);
        } else {
            add_change(entry->removed, &entry->removed_count, board->stack[board->stack_ptr - 1].captured_piece, target);
        }
    } else if (get_king_side_castle_flag(move) || get_queen_side_castle_flag(move)) {
        const piece rook = mover == white ? R : r;
        const bool king_side = get_king_side_castle_flag(move);
        add_change(entry->removed, &entry->removed_count, rook, king_side ? target + 1 : target - 2);
        add_change(entry->added, &entry->added_count, rook, king_side ? target - 1 : target + 1);
    }
}

/* Brings the top entry's 'perspective' accumulator up to date. */
/*
 * After the top entry's 'perspective' was refreshed: entries top - 1 down to 'to' from the one above, each move's
 * changes undone (its added rows removed, its removed rows added). The king hasn't moved after 'to', so it's where
 * it is now. Otherwise the next position evaluated below 'to' would walk back to it, still not computed, and
 * refresh again.
 */
static void update_backward(nnue_stack_t* stack, const board_t* board, colour perspective, int to) {
    const square king = trailing_zero_count(board->pieces[perspective == white ? K : k]);
    for (int i = stack->top - 1; i >= to; i--) {
        const nnue_entry_t* next = &stack->entries[i + 1];
        const int16_t* added[2];
        const int16_t* removed[2];
        for (int r = 0; r < next->removed_count; r++) {
            added[r] = feature_row(nnue_feature_index(perspective, king, next->removed[r].pc, next->removed[r].sq));
        }
        for (int a = 0; a < next->added_count; a++) {
            removed[a] = feature_row(nnue_feature_index(perspective, king, next->added[a].pc, next->added[a].sq));
        }
        apply_rows(stack->entries[i].accumulator.values[perspective], next->accumulator.values[perspective],
                   added, next->removed_count, removed, next->added_count);
        stack->entries[i].computed[perspective] = true;
    }
}

static void update_perspective(nnue_stack_t* stack, const board_t* board, colour perspective) {
    nnue_entry_t* top = &stack->entries[stack->top];

    /* Back to the nearest computed accumulator, unless the king moved on the way. */
    int from = stack->top;
    while (from > 0 && !stack->entries[from].computed[perspective] && !stack->entries[from].refresh[perspective]) {
        from--;
    }
    if (!stack->entries[from].computed[perspective]) {
        refresh_cached(stack, board, perspective, top->accumulator.values[perspective]);
        top->computed[perspective] = true;
        update_backward(stack, board, perspective, from);
        return;
    }

    /* The king hasn't moved since 'from', so it's where it is now. */
    const square king = trailing_zero_count(board->pieces[perspective == white ? K : k]);
    for (int i = from + 1; i <= stack->top; i++) {
        nnue_entry_t* entry = &stack->entries[i];
        const int16_t* added[2];
        const int16_t* removed[2];
        for (int a = 0; a < entry->added_count; a++) {
            added[a] = feature_row(nnue_feature_index(perspective, king, entry->added[a].pc, entry->added[a].sq));
        }
        for (int r = 0; r < entry->removed_count; r++) {
            removed[r] = feature_row(nnue_feature_index(perspective, king, entry->removed[r].pc, entry->removed[r].sq));
        }
        apply_rows(entry->accumulator.values[perspective], stack->entries[i - 1].accumulator.values[perspective],
                   added, entry->added_count, removed, entry->removed_count);
        entry->computed[perspective] = true;
    }
}

void nnue_reset_root(nnue_stack_t* stack, const board_t* board) {
    nnue_reset(stack);
    nnue_entry_t* root = &stack->entries[0];
    for (int c = white; c <= black; c++) {
        refresh_cached(stack, board, c, root->accumulator.values[c]);
        root->computed[c] = true;
    }
}

int nnue_evaluate_incremental(nnue_stack_t* stack, const board_t* board) {
    nnue_entry_t* top = &stack->entries[stack->top];
    for (int c = white; c <= black; c++) {
        if (!top->computed[c]) update_perspective(stack, board, c);
    }
    return nnue_output(&top->accumulator, board->side, nnue_board_bucket(board));
}
