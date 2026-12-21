#include <ctype.h>
#include <stdlib.h>
#include <string.h>

#include "datagen.h"
#include "board.h"
#include "move_generator.h"
#include "search.h"
#include "search_state.h"
#include "transposition.h"
#include "random.h"
#include "syzygy.h"
#include "uci.h"

#define DATAGEN_MAX_PLIES 1000
#define DATAGEN_BOOK_LINE 256           /* Longest book line read.           */
#define DATAGEN_BOOK_STREAM 0x9E3779B9u  /* Seeds the book's random sequence. */


typedef struct {
    char fen[100];      /* Text format only. */
    int score;          /* White's point of view. */
    uint8_t record[DATAGEN_RECORD_SIZE];   /* Binary format only, the result is filled in at the end. */
} datagen_position_t;

#define RECORD_PAD 0xFFFF
#define RECORD_SCORE 64     /* Offsets in a record. */
#define RECORD_RESULT 66
#define RECORD_SIDE 67

static void put_u16(uint8_t* at, uint16_t value) {
    at[0] = (uint8_t) (value & 0xFF);
    at[1] = (uint8_t) (value >> 8);
}

/* The binary record of 'board' with the search score for the side to move (datagen.h). */
static void encode_record(const board_t* board, int score, uint8_t* record) {
    int count = 0;
    for (int sq = 0; sq < 64; sq++) {
        for (int pc = P; pc <= k; pc++) {
            if (board->pieces[pc] & (1ULL << sq)) {
                put_u16(record + 2 * count++, (uint16_t) (pc * 64 + sq));
                break;
            }
        }
    }
    for (; count < 32; count++) put_u16(record + 2 * count, RECORD_PAD);
    if (score > 32767) score = 32767;
    if (score < -32767) score = -32767;
    put_u16(record + RECORD_SCORE, (uint16_t) (int16_t) score);
    record[RECORD_RESULT] = 1;
    record[RECORD_SIDE] = (uint8_t) board->side;
}


static bool in_check(board_t* board) {
    return board->side == white ?
           is_square_attacked_by_black(board, trailing_zero_count(board->pieces[K])) :
           is_square_attacked_by_white(board, trailing_zero_count(board->pieces[k]));
}

static int legal_moves(board_t* board, move_t* moves) {
    move_buffer_t buffer;
    generate_moves(board, &buffer);
    int n = 0;
    for (int i = 0; i < buffer.index; i++) {
        if (make_move(board, buffer.moves[i])) moves[n++] = buffer.moves[i];
        pop_move(board);
    }
    return n;
}

/* Appends the move in UCI notation (e7e8q) to the 'position ... moves' command. */
static void append_move(char* command, size_t size, move_t mv) {
    size_t n = strlen(command);
    piece promoted = get_promoted_piece(mv);
    snprintf(command + n, size - n, " %s%s", square_to_str[get_source_square(mv)], square_to_str[get_target_square(mv)]);
    if (promoted) {
        n = strlen(command);
        snprintf(command + n, size - n, "%c", tolower(piece_to_char[promoted]));
    }
}

bool datagen_open_book(const char* path, datagen_book_t* book) {
    *book = (datagen_book_t) {0};
    book->file = fopen(path, "rb");
    if (book->file == NULL) return false;

    uint32_t capacity = 0;
    char line[DATAGEN_BOOK_LINE];
    for (long offset = ftell(book->file); fgets(line, sizeof(line), book->file) != NULL; offset = ftell(book->file)) {
        if (strspn(line, " \t\r\n") == strlen(line)) continue;       /* Blank. */
        if (book->count == capacity) {
            capacity = capacity ? capacity * 2 : 1024;
            long* grown = realloc(book->offsets, capacity * sizeof(long));
            if (grown == NULL) {
                datagen_close_book(book);
                return false;
            }
            book->offsets = grown;
        }
        book->offsets[book->count++] = offset;
    }
    if (book->count == 0) {
        datagen_close_book(book);
        return false;
    }
    return true;
}

void datagen_close_book(datagen_book_t* book) {
    if (book->file != NULL) fclose(book->file);
    free(book->offsets);
    *book = (datagen_book_t) {0};
}

/* The 'position' command for a random book position, or the start position without a book. */
static void start_command(char* command, size_t size, const datagen_book_t* book, uint32_t* book_rng) {
    if (book == NULL) {
        snprintf(command, size, "position startpos moves");
        return;
    }
    char line[DATAGEN_BOOK_LINE];
    fseek(book->file, book->offsets[next_random_32(book_rng) % book->count], SEEK_SET);
    if (fgets(line, sizeof(line), book->file) == NULL) line[0] = '\0';
    line[strcspn(line, ";\r\n")] = '\0';
    for (size_t n = strlen(line); n > 0 && isspace((unsigned char) line[n - 1]); n--) line[n - 1] = '\0';
    snprintf(command, size, "position fen %s moves", line);
}

/* Records the position at 'ply' with 'score' for the side to move (the result is filled in at the end). */
static void save_position(const board_t* board, datagen_format_t format, int ply, int score,
                          datagen_position_t* position) {
    if (format == datagen_binary) {
        encode_record(board, score, position->record);
    } else {
        board_to_fen(board, 1 + ply / 2, position->fen, sizeof(position->fen));
    }
    position->score = board->side == white ? score : -score;
}

/* Writes a game's positions, 'result' is the game's for white. */
static void write_positions(FILE* out, datagen_format_t format, datagen_position_t* positions, int count,
                            double result) {
    for (int i = 0; i < count; i++) {
        if (format == datagen_binary) {
            /* The game result for the side to move: 2 / 1 / 0. */
            const int white_result = (int) (result * 2.0 + 0.5);
            uint8_t* record = positions[i].record;
            record[RECORD_RESULT] = (uint8_t) (record[RECORD_SIDE] == white ? white_result : 2 - white_result);
            fwrite(record, 1, DATAGEN_RECORD_SIZE, out);
        } else {
            fprintf(out, "%s | %d | %.1f\n", positions[i].fen, positions[i].score, result);
        }
    }
}

/* Plays one game, returns positions written (0 if the random opening ended the game, or the game was
 * discarded). Discarded and abandoned games are counted in 'stats'. */
static uint64_t play_game(FILE* out, const datagen_options_t* options, uint32_t* rng, uint32_t* book_rng,
                          board_t* board, search_state_t* search_state, datagen_position_t* positions,
                          datagen_stats_t* stats) {
    static char command[DATAGEN_MAX_PLIES * 6 + DATAGEN_BOOK_LINE + 32];
    move_t moves[MOVE_BUFFER_SIZE];
    limits_t limits;

    tt_clear();
    init_search_state(search_state);
    start_command(command, sizeof(command), options->book, book_rng);
    parse_position(command, board, search_state);

    /* Random opening, so the games differ. */
    for (int i = 0; i < options->random_plies; i++) {
        int n = legal_moves(board, moves);
        if (n == 0) return 0;
        append_move(command, sizeof(command), moves[next_random_32(rng) % n]);
        parse_position(command, board, search_state);
    }

    int recorded = 0;
    int winning_plies = 0;  /* Consecutive plies with |score| >= DATAGEN_WIN_SCORE, same side. */
    int last_sign = 0;
    double result = 0.5;    /* For white. */
    const int max_plies = options->max_plies < DATAGEN_MAX_PLIES ? options->max_plies : DATAGEN_MAX_PLIES;

    for (int ply = options->random_plies; ; ply++) {
        const bool check = in_check(board);
        if (legal_moves(board, moves) == 0) {
            /* Mated: the side to move lost. Otherwise stalemate. */
            if (check) result = board->side == white ? 0.0 : 1.0;
            break;
        }
        if (is_draw(board, search_state) || ply >= max_plies) break;

        /* In the tablebases (when loaded), the game's result is known: it ends, with the position
         * recorded at the tables' score unless in check (datagen.h). */
        int wdl;
        const bool in_tables = syzygy_rank_root(board) && syzygy_root_wdl(&wdl);
        syzygy_end_search();
        if (in_tables) {
            if (!check) save_position(board, options->format, ply, wdl * DATAGEN_TB_WIN_SCORE, &positions[recorded++]);
            result = wdl == 0 ? 0.5 : (wdl > 0) == (board->side == white) ? 1.0 : 0.0;
            break;
        }

        clear_pv_table(search_state);
        tt_new_search();
        reset_time_control(&limits);
        limits.depth = options->depth;
        limits.nodes = options->max_nodes;
        limits.quiet = true;
        move_t mv = find_best_move(board, search_state, &limits);
        if (options->max_nodes && search_state->nodes >= options->max_nodes) {
            stats->abandoned++;
            if (options->hard != NULL) {
                const int first = recorded > DATAGEN_HARD_POSITIONS ? recorded - DATAGEN_HARD_POSITIONS : 0;
                save_position(board, options->format, ply, search_state->score, &positions[recorded]);
                write_positions(options->hard, options->format, positions + first, recorded + 1 - first, result);
                fflush(options->hard);
            }
            break;
        }
        const int score = board->side == white ? search_state->score : -search_state->score;

        if (ply == options->random_plies && options->max_open_score > 0 &&
            (score > options->max_open_score || score < -options->max_open_score)) {
            stats->discarded++;
            return 0;
        }

        if (score >= MATE_SCORE || score <= -MATE_SCORE) {
            result = score > 0 ? 1.0 : 0.0;
            break;
        }

        const int sign = score >= DATAGEN_WIN_SCORE ? 1 : score <= -DATAGEN_WIN_SCORE ? -1 : 0;
        winning_plies = sign != 0 && sign == last_sign ? winning_plies + 1 : (sign != 0);
        last_sign = sign;
        if (winning_plies >= DATAGEN_WIN_PLIES) {
            result = sign > 0 ? 1.0 : 0.0;
            break;
        }

        if (!check && !get_capture_flag(mv) && !get_promoted_piece(mv)) {
            save_position(board, options->format, ply, search_state->score, &positions[recorded++]);
        }

        append_move(command, sizeof(command), mv);
        parse_position(command, board, search_state);
    }

    write_positions(out, options->format, positions, recorded, result);
    return (uint64_t) recorded;
}

uint64_t datagen(FILE* out, const datagen_options_t* options, datagen_stats_t* stats) {
    static board_t board;
    static search_state_t search_state;
    static datagen_position_t positions[DATAGEN_MAX_PLIES];
    uint32_t rng = options->seed ? options->seed : random_seed;
    /* The book's choices have their own sequence, so the random moves don't depend on the book. */
    uint32_t book_rng = (rng ^ DATAGEN_BOOK_STREAM) != 0 ? rng ^ DATAGEN_BOOK_STREAM : random_seed;

    /* A small TT, cleared every game. The previous size is restored after. */
    const size_t previous_mb = (tt_size * sizeof(transposition_node_t)) >> 20;
    init_transposition_table(DATAGEN_HASH_MB);

    datagen_stats_t done = {0};
    const uint64_t start = clock_time_ms();
    for (int game = 0; game < options->games; game++) {
        done.positions += play_game(out, options, &rng, &book_rng, &board, &search_state, positions, &done);
        done.games++;
        fflush(out);
        if (options->progress != NULL && options->progress_games > 0 &&
            (done.games % (uint64_t) options->progress_games == 0 || game + 1 == options->games)) {
            const uint64_t ms = clock_time_ms() - start;
            fprintf(options->progress, "games %llu/%d (%llu discarded, %llu abandoned), positions %llu, %llu positions/s\n",
                    (unsigned long long) done.games, options->games, (unsigned long long) done.discarded,
                    (unsigned long long) done.abandoned, (unsigned long long) done.positions,
                    (unsigned long long) (ms ? done.positions * 1000 / ms : 0));
            fflush(options->progress);
        }
    }

    init_transposition_table(previous_mb ? previous_mb : DATAGEN_HASH_MB);
    if (stats != NULL) *stats = done;
    return done.positions;
}

/* Whether the position is quiet (quiet_filter in datagen.h). */
static bool is_quiet_position(board_t* board, search_state_t* search_state, int depth) {
    move_t moves[MOVE_BUFFER_SIZE];
    if (in_check(board) || legal_moves(board, moves) == 0) return false;
    limits_t limits;
    clear_pv_table(search_state);
    tt_new_search();
    reset_time_control(&limits);
    limits.depth = depth;
    limits.quiet = true;
    const move_t mv = find_best_move(board, search_state, &limits);
    const int score = search_state->score;
    return mv != 0 && !get_capture_flag(mv) && !get_promoted_piece(mv) && score < MATE_SCORE && score > -MATE_SCORE;
}

uint64_t quiet_filter(FILE* in, FILE* out, int depth) {
    static board_t board;
    static search_state_t search_state;
    static char command[256];
    char line[200];

    const size_t previous_mb = (tt_size * sizeof(transposition_node_t)) >> 20;
    init_transposition_table(DATAGEN_HASH_MB);
    init_search_state(&search_state);

    uint64_t lines = 0;
    while (fgets(line, sizeof(line), in) != NULL) {
        line[strcspn(line, "\r\n")] = '\0';
        bool quiet = false;
        if (line[0] != '\0') {
            snprintf(command, sizeof(command), "position fen %s", line);
            parse_position(command, &board, &search_state);
            quiet = is_quiet_position(&board, &search_state, depth);
        }
        fputs(quiet ? "1\n" : "0\n", out);
        lines++;
    }
    fflush(out);

    init_transposition_table(previous_mb ? previous_mb : DATAGEN_HASH_MB);
    return lines;
}
