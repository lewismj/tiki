#ifndef TIKI_DATAGEN_H
#define TIKI_DATAGEN_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/**
 * Self-play training data for the NNUE trainer (training/). Each game starts from the start position,
 * or a random position of a book, and a few random legal moves, then tiki plays itself at a fixed
 * depth. A game whose first search scores beyond max_open_score is discarded, so lopsided openings
 * add nothing. Quiet positions (not in check, best move not a capture or promotion, not a mate score)
 * are written, a game's when it ends, in one of two formats:
 *
 * - datagen_text, one per line:
 *
 *       <fen> | <score> | <result>
 *
 *   score is the search score in centipawns from white's point of view, and result the game result
 *   for white: 1.0, 0.5 or 0.0.
 *
 * - datagen_binary, the trainer's own format (training/tiki_nnue/binary.py): after the file's
 *   DATAGEN_BINARY_MAGIC header, DATAGEN_RECORD_SIZE bytes per position, little endian:
 *
 *       uint16 pieces[32]   piece * 64 + square for each piece in square order (a8 first, tiki's
 *                           piece order P N B R Q K p n b r q k), then 0xFFFF
 *       int16  score        the search score for the side to move
 *       uint8  result       2 / 1 / 0, a win / draw / loss for the side to move
 *       uint8  side         the side to move, 0 white, 1 black
 *
 *   datagen() writes only the records; datagen_to_file writes the header to a new file.
 *
 * Games end on mate, stalemate, the draw rules (fifty moves,
 * insufficient material, repetition), a mate score, a score of +/-DATAGEN_WIN_SCORE for
 * DATAGEN_WIN_PLIES plies in a row (adjudicated win), or max_plies (adjudicated draw).
 *
 * The depth is fixed, so nothing else bounds a search, and in some blocked endings (a fortress the
 * net scores as a win) singular extensions can keep one going for hours. A game with a search that
 * reaches max_nodes is abandoned there: the positions before that search are written, with a draw as
 * the result (it isn't known). The opening's random moves are the only ones drawn from the seed, so
 * the games after it are the same as without the limit.
 *
 * With a 'hard' file, an abandoned game's last DATAGEN_HARD_POSITIONS written positions and the one
 * whose search reached the limit (even in check, with the unfinished search's score) also go there,
 * in the same format, to be scored again by a deeper search.
 *
 * With Syzygy tables loaded (syzygy_init), a game also ends at its first position in the tables,
 * with the tables' result (a win the fifty-move rule turns into a draw is a draw). That position is
 * recorded, unless in check, scored 0 for a draw and +/-DATAGEN_TB_WIN_SCORE for a win or loss, and
 * not searched: the net's eval can misjudge such endings badly (a drawn fortress scored as a win),
 * and the search's score with it.
 */

#define DATAGEN_WIN_SCORE 2000
#define DATAGEN_TB_WIN_SCORE 1000   /* A tablebase win's recorded score (cp, side to move). */
#define DATAGEN_WIN_PLIES 4
#define DATAGEN_HARD_POSITIONS 20
#define DATAGEN_HASH_MB 16
#define DATAGEN_BINARY_MAGIC "TIKIBIN1"
#define DATAGEN_MAGIC_SIZE 8
#define DATAGEN_RECORD_SIZE 68

typedef enum { datagen_text, datagen_binary } datagen_format_t;

/* Opening positions, one FEN per line (an EPD's first four fields are enough; text from a ';' on
 * is ignored): the offset of each line in the open file, so a large book isn't held in memory. */
typedef struct {
    FILE* file;
    long* offsets;
    uint32_t count;
} datagen_book_t;

/* Indexes the book at 'path', false if it can't be read or has no positions. */
bool datagen_open_book(const char* path, datagen_book_t* book);
void datagen_close_book(datagen_book_t* book);

typedef struct {
    int games;          /* Games played, discarded ones included.                                 */
    int depth;          /* Search depth per move.                                                 */
    int random_plies;   /* Random legal moves at the start of a game, after the book position.    */
    int max_plies;      /* Longer games are adjudicated a draw.                                   */
    int max_open_score; /* Discard a game whose first search scores beyond +-this (cp), 0 never.  */
    uint64_t max_nodes; /* Abandon a game when one search reaches this many nodes, 0 never.       */
    uint32_t seed;      /* Same seed, same games (single threaded).                               */
    datagen_format_t format;
    datagen_book_t* book;     /* Where games start, NULL for the start position.                  */
    FILE* hard;               /* The end of each abandoned game, NULL for none.                   */
    FILE* progress;           /* A progress line every progress_games games, NULL for none.       */
    int progress_games;
} datagen_options_t;

typedef struct {
    uint64_t games;
    uint64_t discarded;     /* First search beyond max_open_score. */
    uint64_t abandoned;     /* A search reached max_nodes.         */
    uint64_t positions;
} datagen_stats_t;

/* Plays the games and writes the positions to 'out', flushed after each game. Returns the number of
 * positions written to it, and fills 'stats' (NULL for none). */
uint64_t datagen(FILE* out, const datagen_options_t* options, datagen_stats_t* stats);

/**
 * Datagen's quiet test for positions from elsewhere (training data without a next move): reads FENs
 * from 'in', one per line, and writes a line to 'out' for each, "1" if the position is quiet and "0"
 * if not. Quiet as datagen keeps a position: not in check, a legal move, and the best move of a search
 * to 'depth' neither a capture nor a promotion, with a score short of mate. The searches share one
 * TT and the history tables, as a game's moves do. Returns the number of lines read.
 */
uint64_t quiet_filter(FILE* in, FILE* out, int depth);

#endif
