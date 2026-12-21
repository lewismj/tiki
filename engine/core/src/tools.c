#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/core/tiki.h"
#include "datagen.h"
#include "board.h"
#include "syzygy.h"
#include "uci.h"
#include "nnue/nnue.h"


/* Whether 'path' ends in '.bin': the trainer's binary format, otherwise text. */
static bool is_binary_path(const char* path) {
    const size_t n = strlen(path);
    return n >= 4 && strcmp(path + n - 4, ".bin") == 0;
}

/* Opens 'path' to append positions: NULL with 'error' -1 if it can't be opened, or -2 if it's a .bin
 * file that exists and isn't binary data. A new .bin file gets the header. */
static FILE* open_positions(const char* path, int* error) {
    const bool binary = is_binary_path(path);
    FILE* out = fopen(path, binary ? "ab" : "a");
    *error = -1;
    if (out == NULL || !binary) return out;

    fseek(out, 0, SEEK_END);
    if (ftell(out) == 0) {
        fwrite(DATAGEN_BINARY_MAGIC, 1, DATAGEN_MAGIC_SIZE, out);
        return out;
    }
    FILE* in = fopen(path, "rb");
    char magic[DATAGEN_MAGIC_SIZE] = {0};
    const bool ok = in != NULL && fread(magic, 1, DATAGEN_MAGIC_SIZE, in) == DATAGEN_MAGIC_SIZE &&
                    memcmp(magic, DATAGEN_BINARY_MAGIC, DATAGEN_MAGIC_SIZE) == 0;
    if (in != NULL) fclose(in);
    if (ok) return out;
    fclose(out);
    *error = -2;
    return NULL;
}

int64_t datagen_to_file(const char* path, const datagen_settings_t* settings) {
    const bool binary = is_binary_path(path);
    /* Both files are written in one format. */
    if (settings->hard != NULL && is_binary_path(settings->hard) != binary) return -5;
    if (settings->syzygy != NULL && syzygy_init(settings->syzygy) == 0) return -4;
    datagen_book_t book;
    if (settings->book != NULL && !datagen_open_book(settings->book, &book)) return -3;

    int error;
    FILE* hard = NULL;
    FILE* out = open_positions(path, &error);
    if (out != NULL && settings->hard != NULL) {
        int hard_error;
        hard = open_positions(settings->hard, &hard_error);
        if (hard == NULL) {
            fclose(out);
            out = NULL;
            error = -5;
        }
    }
    if (out == NULL) {
        if (settings->book != NULL) datagen_close_book(&book);
        return error;
    }

    const datagen_options_t options = {
            .games = settings->games,
            .depth = settings->depth,
            .random_plies = settings->random_plies,
            .max_plies = 400,
            .max_open_score = settings->max_open_score,
            .max_nodes = settings->max_nodes,
            .seed = settings->seed,
            .format = binary ? datagen_binary : datagen_text,
            .book = settings->book != NULL ? &book : NULL,
            .hard = hard,
            .progress = stdout,
            .progress_games = settings->progress_games,
    };
    uint64_t written = datagen(out, &options, NULL);
    fclose(out);
    if (hard != NULL) fclose(hard);
    if (settings->book != NULL) datagen_close_book(&book);
    return (int64_t) written;
}

uint64_t quiet_positions(int depth) {
    return quiet_filter(stdin, stdout, depth);
}

bool load_startup_network(void) {
    const char* path = getenv(TIKI_EVALFILE_ENV);
    if (path == NULL || *path == '\0') {
        if (nnue_load_embedded()) return true;
        fprintf(stderr, "No network: set %s to a .nnue file, or build with -DTIKI_EMBED_NETWORK=ON "
                        "(see the README).\n", TIKI_EVALFILE_ENV);
        return false;
    }
    if (!nnue_load(path)) {
        fprintf(stderr, "Could not load the network '%s' (%s).\n", path, TIKI_EVALFILE_ENV);
        return false;
    }
    return true;
}

int nnue_eval_fen(const char* net_path, const char* fen) {
    if (!nnue_load(net_path)) {
        fprintf(stderr, "Could not load network '%s'.\n", net_path);
        return 1;
    }
    board_t board;
    parse_fen(fen, &board);
    printf("%d\n", nnue_evaluate(&board));
    nnue_free();
    return 0;
}
