#ifndef TIKI_H
#define TIKI_H

#include <stdbool.h>
#include <stdint.h>

/* Environment variable naming the network file, read by load_startup_network. */
#define TIKI_EVALFILE_ENV "TIKI_EVALFILE"

/**
 * Public interface of the engine library. The internals (board, search, etc.) are in
 * core/src and aren't part of it.
 */

/* Initialise the tables and the transposition table, call once before anything else. */
void on_startup(void);

/**
 * Loads the network tiki evaluates with, required before searching (there's no other
 * evaluation): the file named by TIKI_EVALFILE if it's set, otherwise the network built into the
 * binary (TIKI_EMBED_NETWORK=ON in CMake). Prints the reason to stderr and returns false if
 * there's no network, or the TIKI_EVALFILE one can't be loaded.
 */
bool load_startup_network(void);

/* Run the UCI loop on stdin until 'quit' or end of input. */
void uci_main(void);

/* Search the fixed bench positions to 'depth' (0 for the default) and print nodes and nodes/second. */
uint64_t bench(int depth);

/* Self-play NNUE training data appended to 'path' (formats in core/src/datagen.h): the trainer's
 * binary format if 'path' ends in .bin (a new file gets its header), text otherwise. Returns the
 * number of positions written, -1 if the file can't be opened, -2 if it exists and isn't binary data. */
int64_t datagen_to_file(const char* path, int games, int depth, uint32_t seed);

/* Datagen's quiet test for FENs on stdin, one per line: writes "1" (quiet) or "0" to stdout for each
 * (quiet_filter in core/src/datagen.h). Returns the number of lines read. */
uint64_t quiet_positions(int depth);

/* Loads the network at 'net_path' and prints its evaluation of 'fen' (centipawns, side to move).
 * Returns 0, or 1 if the network can't be loaded. Used to check the trainer's export. */
int nnue_eval_fen(const char* net_path, const char* fen);

/* OpenBench's SPSA input for the tunable search parameters, a line each (core/src/tune.h). Only a
 * build with TIKI_TUNE has them, otherwise it says so. */
void print_spsa_input(void);

/* 'tiki verify <mode> <fen file> <depth> [sample] [log file]': search checks (core/src/verify.h). Only
 * a build with TIKI_VERIFY runs them, otherwise it says so. Returns the process exit code. */
int verify_main(int argc, char* argv[]);

#endif
