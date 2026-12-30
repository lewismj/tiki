#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <core/tiki.h>


int main(int argc, char* argv[]) {
    setbuf(stdout,  0);
    setbuf(stdin, 0);

    /* Initialise tables.           */
    on_startup();

    /* 'tiki nnue-eval <net> <fen>', the FEN may be given as several arguments. */
    if (argc >= 4 && strcmp(argv[1], "nnue-eval") == 0) {
        char fen[128] = "";
        for (int i = 3; i < argc; i++) {
            if (i > 3) strncat(fen, " ", sizeof(fen) - strlen(fen) - 1);
            strncat(fen, argv[i], sizeof(fen) - strlen(fen) - 1);
        }
        return nnue_eval_fen(argv[2], fen) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    /* 'tiki tune', OpenBench's SPSA input for the tunable parameters (a TIKI_TUNE build). */
    if (argc >= 2 && strcmp(argv[1], "tune") == 0) {
        print_spsa_input();
        return EXIT_SUCCESS;
    }

    /* Everything else searches, which needs the network. */
    if (!load_startup_network()) return EXIT_FAILURE;

    /* 'tiki bench [depth]', run the benchmark and exit (e.g. for OpenBench/regression checks). */
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        bench(argc >= 3 ? atoi(argv[2]) : 0);
        return EXIT_SUCCESS;
    }

    /* 'tiki verify <mode> <fen file> <depth> [sample] [log file]', search checks (a TIKI_VERIFY build,
     * core/src/verify.h). */
    if (argc >= 2 && strcmp(argv[1], "verify") == 0) {
        return verify_main(argc, argv);
    }

    /* 'tiki datagen <file> [games] [depth] [seed] [--book <file>] [--random <plies>] [--max-open <cp>]
     * [--max-nodes <nodes>] [--hard <file>] [--progress <games>] [--syzygy <dirs>]', NNUE training data
     * (see training/py/README.md): the trainer's binary format for a .bin file, text otherwise. Random plies
     * default to 8, or 2 with a book. --hard also saves the end of each game abandoned at --max-nodes.
     * With --syzygy (directories as SyzygyPath) games end in the tables (core/src/datagen.h). */
    if (argc >= 3 && strcmp(argv[1], "datagen") == 0) {
        datagen_settings_t settings = { .games = 100, .depth = 8, .seed = 1, .book = NULL, .random_plies = -1,
                                        .max_open_score = 400, .max_nodes = 10000000, .progress_games = 100 };
        int positional = 0;
        for (int i = 3; i < argc; i++) {
            const bool has_value = i + 1 < argc;
            if (strcmp(argv[i], "--book") == 0 && has_value) settings.book = argv[++i];
            else if (strcmp(argv[i], "--random") == 0 && has_value) settings.random_plies = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-open") == 0 && has_value) settings.max_open_score = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-nodes") == 0 && has_value) settings.max_nodes = strtoull(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--hard") == 0 && has_value) settings.hard = argv[++i];
            else if (strcmp(argv[i], "--progress") == 0 && has_value) settings.progress_games = atoi(argv[++i]);
            else if (strcmp(argv[i], "--syzygy") == 0 && has_value) settings.syzygy = argv[++i];
            else if (strncmp(argv[i], "--", 2) == 0) {
                fprintf(stderr, "Unknown datagen option '%s', or it needs a value.\n", argv[i]);
                return EXIT_FAILURE;
            }
            else {
                switch (positional++) {
                    case 0: settings.games = atoi(argv[i]); break;
                    case 1: settings.depth = atoi(argv[i]); break;
                    case 2: settings.seed = (uint32_t) strtoul(argv[i], NULL, 10); break;
                    default:
                        fprintf(stderr, "Unexpected datagen argument '%s'.\n", argv[i]);
                        return EXIT_FAILURE;
                }
            }
        }
        if (settings.random_plies < 0) settings.random_plies = settings.book != NULL ? 2 : 8;

        int64_t written = datagen_to_file(argv[2], &settings);
        if (written == -5) {
            fprintf(stderr, "Could not open '%s', or it isn't the same format as '%s'.\n", settings.hard, argv[2]);
            return EXIT_FAILURE;
        }
        if (written == -4) {
            fprintf(stderr, "No Syzygy tablebases in '%s'.\n", settings.syzygy);
            return EXIT_FAILURE;
        }
        if (written == -3) {
            fprintf(stderr, "Could not read a position from the book '%s'.\n", settings.book);
            return EXIT_FAILURE;
        }
        if (written == -2) {
            fprintf(stderr, "'%s' exists and isn't tiki binary training data.\n", argv[2]);
            return EXIT_FAILURE;
        }
        if (written < 0) {
            fprintf(stderr, "Could not open '%s'.\n", argv[2]);
            return EXIT_FAILURE;
        }
        printf("%lld positions written to %s\n", (long long) written, argv[2]);
        return EXIT_SUCCESS;
    }

    /* 'tiki quiet [depth]', datagen's quiet test for training positions: a FEN per line on stdin,
     * "1" (quiet) or "0" per line on stdout. */
    if (argc >= 2 && strcmp(argv[1], "quiet") == 0) {
        setvbuf(stdout, NULL, _IOFBF, 1 << 16);
        quiet_positions(argc >= 3 ? atoi(argv[2]) : 4);
        return EXIT_SUCCESS;
    }

    /* Run main UCI loop.           */
    uci_main();

    return EXIT_SUCCESS;
}
