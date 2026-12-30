#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>

#include "uci.h"
#include "attack_mask.h"
#include "zobrist_key.h"
#include "transposition.h"
#include "search_state.h"
#include "tune.h"
#include "search.h"
#include "limits.h"
#include "uci_input.h"
#include "bench.h"
#include "version.h"
#include "nnue/nnue.h"
#include "syzygy.h"


#define startpos "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

/* 'Threads' option, used by each 'go'. */
static int search_threads = 1;

/* 'Move Overhead' option (ms), used by each 'go' with a clock. */
static int move_overhead = MOVE_OVERHEAD_DEFAULT;


/* Will be invoked on atexit, no need to invoke directly. */
void on_shutdown() {
    free_transposition_table();
    nnue_free();
}

/* Call once at program start (main), registers on_shutdown with atexit. */
void on_startup() {
    init_zobrist_key();
    init_attack_table();
    init_lmr_table();
    init_transposition_table(TT_DEFAULT_MB);
    search_threads = 1;
    move_overhead = MOVE_OVERHEAD_DEFAULT;
    atexit(on_shutdown);
}


void reset_board(board_t* board) {
    memset(board->pieces, 0, 12 * sizeof(bitboard));
    memset(board->occupancy, 0, 3 * sizeof(bitboard));
    board->en_passant = none_sq;
    board->castle_flag = 0;
    board->side = white;
    board->fifty_move = 0;
    board->stack_ptr = 0;
    board->hash = 0ULL;
    memset(board->corr_keys, 0, sizeof(board->corr_keys));
}

void parse_fen(const char* fen, board_t* board) {
    int rank = 0;
    int file = 0;
    const char* ptr = fen;

    reset_board(board);

    /* parse pieces.        */
    while (*ptr && *ptr != ' ') {
        if (isdigit(*ptr)) {
            file += *ptr - '0';
        } else if (*ptr == '/') {
            rank++;
            file=0;
        } else if (file < 8 && strchr("PNBRQKpnbrqk", *ptr)) {
            /* Piece letters only: char_to_piece ends at 'r' and maps any other letter to 0 (P). */
            int piece = char_to_piece[(unsigned char) *ptr];
            set_bit(&board->pieces[piece], rank * 8 + file);
            board->occupancy[piece < p ? white : black] |= board->pieces[piece];
            file++;
        }
        ptr++;
    }
    /* side to move.        */
    ptr++;
    board->side = *ptr == 'w' ? white : black;
    ptr+=2; /* skip to castling flag. */

    /* castling rights.     */
    while (*ptr != ' ') {
        switch (*ptr) {
            case 'K': board->castle_flag |= white_king_side; break;
            case 'Q': board->castle_flag |= white_queen_side; break;
            case 'k': board->castle_flag |= black_king_side; break;
            case 'q': board->castle_flag |= black_queen_side; break;
            case '-': break;
        }
        ptr++;
    }

    /* en-passant square.   */
    ptr++;
    if (*ptr != '-') {
        int ep_file = ptr[0] - 'a';
        int ep_rank = 8 - (ptr[1] - '0');
        board->en_passant = ep_rank * 8 + ep_file;
        /* Kept only if the side to move has a pawn that could take there, as make_move does. */
        if (!en_passant_capturable(board, board->en_passant, board->side)) board->en_passant = none_sq;
        ptr++;
    }
    else {
        board->en_passant = none_sq;
    }
    ptr++;

    /* half-move & full-move counters. Don't use 'strtol' engine shouldn't validate, GUI clients do. */
    board->fifty_move = atoi(ptr); ptr++;

    /* Skip the full move counter. */
    /*  while (*ptr++ != ' ') ;
        board->fifty_move = atoi(ptr); */

    board->occupancy[both] |= board->occupancy[white];
    board->occupancy[both] |= board->occupancy[black];

    recalculate_hash(board);
}

void board_to_fen(const board_t* board, int fullmove, char* fen, size_t size) {
    char out[128];
    int n = 0;

    for (int rank = 0; rank < 8; rank++) {
        int empty = 0;
        for (int file = 0; file < 8; file++) {
            square sq = rank * 8 + file;
            int found = -1;
            for (int pc = P; pc <= k; pc++) {
                if (is_bit_set(&board->pieces[pc], sq)) { found = pc; break; }
            }
            if (found < 0) { empty++; continue; }
            if (empty) { out[n++] = (char) ('0' + empty); empty = 0; }
            out[n++] = piece_to_char[found];
        }
        if (empty) out[n++] = (char) ('0' + empty);
        if (rank < 7) out[n++] = '/';
    }

    out[n++] = ' ';
    out[n++] = board->side == white ? 'w' : 'b';
    out[n++] = ' ';
    if (board->castle_flag & white_king_side) out[n++] = 'K';
    if (board->castle_flag & white_queen_side) out[n++] = 'Q';
    if (board->castle_flag & black_king_side) out[n++] = 'k';
    if (board->castle_flag & black_queen_side) out[n++] = 'q';
    if (!board->castle_flag) out[n++] = '-';
    out[n] = '\0';

    snprintf(fen, size, "%s %s %d %d", out,
             board->en_passant == none_sq ? "-" : square_to_str[board->en_passant],
             board->fifty_move, fullmove);
}

move_t parse_move(const char* input, board_t* board) {
    /* Parse the move and validate the move. */
    move_buffer_t buffer;
    generate_moves(board, &buffer);

    square source_sq = (input[0] - 'a') + (8 - (input[1] - '0')) * 8;
    square target_sq = (input[2] - 'a') + (8 - (input[3] - '0')) * 8;

    for (int i=0; i < buffer.index; i++ ) {
        move_t mv = buffer.moves[i];

        if (source_sq == get_source_square(mv) && target_sq == get_target_square(mv)) {
            piece promoted = get_promoted_piece(mv);
            if (promoted) {
               if ((promoted==Q || promoted==q) && (input[4]=='q' || input[4] =='Q')) return mv;
               if ((promoted==R || promoted==r) && (input[4]=='r' || input[4] =='R')) return mv;
               if ((promoted==B || promoted==b) && (input[4]=='b' || input[4] =='B')) return mv;
               if ((promoted==N || promoted==n) && (input[4]=='n' || input[4] =='N')) return mv;
               continue; /* Check that move doesn't contain incorrect promotion, e.g. d2d4P */
            }
            return mv;
        }
    }

    return 0; /* No move found. */
}


void parse_position(const char* position, board_t* board, search_state_t* search_state) {
    reset_board(board);
    search_state->repetition_index = 0; /* Each 'position' command sends the whole game. */
    const char *ptr = position +9;
    if (strncmp(ptr, "startpos",8) == 0) {
        parse_fen(startpos, board);
    } else {
        ptr = strstr(ptr, "fen");
        if (ptr == NULL) {
            parse_fen(startpos, board);
        } else {
            ptr += 4;
            parse_fen(ptr, board);
        }
    }
    ptr = strstr(position, "moves");
    if (ptr != NULL) {
        /* Past "moves" and the spaces after it. Not a fixed 6: "moves" may end the command, and
         * skipping its terminator read whatever followed in memory (datagen's reused buffer). */
        ptr += 5;
        while (*ptr == ' ') ptr++;
        while (*ptr) {
            move_t move = parse_move(ptr, board);
            if (move == 0) break;
            record_position(search_state, search_state->repetition_index, board->hash, board->fifty_move);
            search_state->repetition_index++;
            make_move(board, move);
            /* Positions before an irreversible move (pawn move or capture) can't repeat. */
            if (board->fifty_move == 0) search_state->repetition_index = 0;
            /* Keep room for the search path, only the last 100 plies matter for repetition. */
            if (search_state->repetition_index >= MAX_MOVES - MAX_PLY - 1) {
                memmove(search_state->repetition_check,
                        search_state->repetition_check + search_state->repetition_index - 100,
                        100 * sizeof(search_state->repetition_check[0]));
                /* The distances are relative, they stay valid. */
                memmove(search_state->repetition_distance,
                        search_state->repetition_distance + search_state->repetition_index - 100,
                        100 * sizeof(search_state->repetition_distance[0]));
                search_state->repetition_index = 100;
            }
            while (*ptr && *ptr != ' ') ptr++;
            if (*ptr == ' ') ptr++; /* Don't step past the terminator after the last move. */
        }
    }


    /* Root position, the search stores each child at the next index. */
    record_position(search_state, search_state->repetition_index, board->hash, board->fifty_move);

    board->stack_ptr = 0; /* Reset the stack pointer for undo state. */
}

static bool is_token(const char* command, const char* token) {
    size_t n = strlen(token);
    return strncmp(command, token, n) == 0 && (command[n] == '\0' || isspace((unsigned char) command[n]));
}

uci_command_t parse_uci_command(const char* command) {
    /* Whole token match, so that 'ucinewgame' isn't treated as 'uci'. */
    if (is_token(command, "uci")) return uci_cmd_uci;
    if (is_token(command, "ucinewgame")) return uci_cmd_ucinewgame;
    if (is_token(command, "isready")) return uci_cmd_isready;
    if (is_token(command, "position")) return uci_cmd_position;
    if (is_token(command, "go")) return uci_cmd_go;
    if (is_token(command, "stop")) return uci_cmd_stop;
    if (is_token(command, "quit")) return uci_cmd_quit;
    if (is_token(command, "setoption")) return uci_cmd_setoption;
    if (is_token(command, "bench")) return uci_cmd_bench;
    return uci_cmd_unknown;
}

void parse_go_limits(const char* command, const board_t* board, limits_t* limits) {
    reset_time_control(limits);

    char* arg;

    if ((arg = strstr(command, "winc")) && board->side == white)
        limits->increment = atoi(arg+5);

    if ((arg = strstr(command, "binc")) && board->side == black)
        limits->increment = atoi(arg+5);

    if ((arg = strstr(command, "wtime")) && board->side == white)
        limits->time = atoi(arg+6);

    if ((arg = strstr(command, "btime")) && board->side == black)
        limits->time = atoi(arg+6);

    if ((arg= strstr(command, "movetime")))
        limits->move_time = atoi(arg+9);

    /* Without 'movestogo' the rest of the game is sudden death, TM_MOVES_LEFT is the estimate. */
    const bool moves_to_go_given = strstr(command, "movestogo") != NULL;
    if ((arg = strstr(command, "movestogo")))
        limits->moves_to_go = atoi(arg+10);
    if (limits->moves_to_go < 1) limits->moves_to_go = 1;

    if ((arg = strstr(command, "nodes")))
        limits->nodes = strtoull(arg + 6, NULL, 10);

    limits->depth = MAX_SEARCH_DEPTH;
    if ((arg = strstr(command, "depth"))) {
        limits->time_set = false;
        limits->time = -1;
        limits->depth = atoi(arg + 6);
    }

    if (limits->move_time != -1) {
        limits->time = limits->move_time;
        limits->moves_to_go = 1;
    }

    /* Search until 'stop', ignore any clock values. */
    if (strstr(command, "infinite")) {
        limits->infinite = true;
        limits->time = -1;
        limits->depth = MAX_SEARCH_DEPTH;
    }

    limits->start_time = clock_time_ms();
    if (limits->time != -1) {
        limits->time_set= true;

        /* The clock less the overhead, which every move loses on top of its search. */
        int available = limits->time - move_overhead;
        if (available < 0) available = 0;

        /* Hard and soft limits in ms from now, see limits.h. */
        int hard, soft;
        if (limits->move_time != -1) {
            /* 'movetime': all of it, and every depth that starts in time is searched. */
            hard = soft = available;
        } else if (moves_to_go_given && limits->moves_to_go == 1) {
            /* The last move before the time control can use all of it. */
            hard = available;
            soft = available / 2;
        } else {
            const int moves_left = moves_to_go_given ? limits->moves_to_go : TM_MOVES_LEFT;
            const int64_t base = available / moves_left + (int64_t) limits->increment * TM_INCREMENT_PERCENT / 100;
            /* Never more than half of what's left, however large the increment, so a low clock can't
             * run out. */
            const int64_t cap = available / 2;
            int64_t h = base * TM_HARD_PERCENT / 100;
            int64_t s = base * (moves_to_go_given ? TM_MTG_SOFT_PERCENT : TM_SOFT_PERCENT) / 100;
            if (h > cap) h = cap;
            if (s > h) s = h;
            hard = (int) h;
            soft = (int) s;
            limits->adaptive = true;
        }
        /* With nothing left, a moment: the search returns its depth 1 move, or the first legal one. */
        if (hard < 1) hard = 1;
        if (soft < 1) soft = 1;
        limits->time = hard;
        limits->stop_time = limits->start_time + (uint64_t) hard;
        limits->soft_stop_time = limits->start_time + (uint64_t) soft;
    }
}

void parse_search_moves(const char* command, board_t* board, limits_t* limits) {
    limits->search_move_count = 0;
    const char* arg = strstr(command, "searchmoves");
    if (!arg) return;
    /* The moves follow up to the end or the next token that isn't a legal move (another 'go' parameter). */
    const char* ptr = arg + strlen("searchmoves");
    while (*ptr && limits->search_move_count < LIMITS_MAX_SEARCH_MOVES) {
        while (*ptr && isspace((unsigned char) *ptr)) ptr++;
        if (strlen(ptr) < 4) break;
        const move_t mv = parse_move(ptr, board);
        if (!mv) break;
        const bool legal = make_move(board, mv);
        pop_move(board);
        if (legal) limits->search_moves[limits->search_move_count++] = mv;
        while (*ptr && !isspace((unsigned char) *ptr)) ptr++;
    }
}

void parse_go(const char* command, board_t* board, search_state_t* search_state, limits_t* limits) {
    clear_pv_table(search_state); /* Preserves the game history from 'position' for repetition checks. */
    tt_new_search(); /* The TT is kept between moves, it's only cleared on 'ucinewgame'. */
    parse_go_limits(command, board, limits);
    parse_search_moves(command, board, limits);
    limits->threads = search_threads;
    input_search_started(limits); /* After the limits are reset, a queued 'stop' may set the flag. */

    move_t mv = find_best_move(board, search_state, limits);

    /* UCI: with 'go infinite' bestmove must not be sent before 'stop', even if the search completed. */
    if (limits->infinite) input_wait_for_stop(limits);

    input_search_finished();
    print_bestmove(mv);
}

void new_game(board_t* board, search_state_t* search_state) {
    tt_clear();
    init_search_state(search_state);
    parse_position("position startpos", board, search_state);
}

int get_search_threads() {
    return search_threads;
}

/* Case insensitive, GUIs differ in how they send option names. */
static bool is_option(const char* name, size_t length, const char* option) {
    return length == strlen(option) && strncasecmp(name, option, length) == 0;
}

void parse_setoption(const char* command) {
    const char* name = strstr(command, "name ");
    if (name == NULL) return;
    name += 5;
    while (*name == ' ') name++;

    /* The name runs up to ' value' (option names may contain spaces), or the end of the line. */
    const char* value = strstr(name, " value ");
    size_t length = value ? (size_t) (value - name) : strlen(name);
    while (length > 0 && isspace((unsigned char) name[length - 1])) length--;
    if (value) value += 7;

    if (is_option(name, length, "Hash") && value) {
        long mb = atol(value);
        if (mb < 1) mb = 1;
        if (mb > TT_MAX_MB) mb = TT_MAX_MB;
        init_transposition_table((size_t) mb);
    } else if (is_option(name, length, "Threads") && value) {
        int threads = atoi(value);
        if (threads < 1) threads = 1;
        if (threads > MAX_SEARCH_THREADS) threads = MAX_SEARCH_THREADS;
        search_threads = threads;
    } else if (is_option(name, length, "Move Overhead") && value) {
        int overhead = atoi(value);
        if (overhead < 0) overhead = 0;
        if (overhead > MOVE_OVERHEAD_MAX) overhead = MOVE_OVERHEAD_MAX;
        move_overhead = overhead;
    } else if (is_option(name, length, "EvalFile")) {
        /* The path runs to the end of the line (it may contain spaces). */
        size_t path_length = value ? strlen(value) : 0;
        while (path_length > 0 && isspace((unsigned char) value[path_length - 1])) path_length--;
        char path[1024];
        snprintf(path, sizeof(path), "%.*s", (int) path_length, value ? value : "");
        /* The built in network's name (the option's default when there is one, GUIs send it back) selects it. */
        const char* embedded = nnue_embedded_name();
        if (embedded != NULL && strcmp(path, embedded) == 0 && nnue_load_embedded()) {
            printf("info string Loaded the built in network %s\n", embedded);
        } else if (nnue_load(path)) {
            printf("info string Loaded network %s\n", path);
        } else {
            printf("info string Could not load network '%s', still using %s\n", path,
                   *nnue_loaded_path() ? nnue_loaded_path() : "the current network");
        }
    } else if (is_option(name, length, "SyzygyPath")) {
        /* Directories separated by ';' on Windows, ':' elsewhere, to the end of the line. */
        size_t path_length = value ? strlen(value) : 0;
        while (path_length > 0 && isspace((unsigned char) value[path_length - 1])) path_length--;
        char path[4096];
        snprintf(path, sizeof(path), "%.*s", (int) path_length, value ? value : "");
        const int pieces = syzygy_init(path);
        if (pieces > 0) printf("info string Syzygy tablebases up to %d pieces\n", pieces);
        else if (path_length > 0 && strcmp(path, "<empty>") != 0) printf("info string No Syzygy tablebases in '%s'\n", path);
    } else if (is_option(name, length, "SyzygyProbeLimit") && value) {
        syzygy_set_probe_limit(atoi(value));
    } else if (is_option(name, length, "SyzygyProbeDepth") && value) {
        int depth = atoi(value);
        if (depth < 1) depth = 1;
        if (depth > SYZYGY_PROBE_DEPTH_MAX) depth = SYZYGY_PROBE_DEPTH_MAX;
        syzygy_probe_depth = depth;
    } else if (value && set_tunable(name, length, atoi(value))) {
        /* A tunable search parameter (TIKI_TUNE build). */
    } else {
        printf("info string Unknown option: %.*s\n", (int) length, name);
    }
}

bool handle_uci_command(const char* command, board_t* board, search_state_t* search_state, limits_t* limits) {
    switch (parse_uci_command(command)) {
        case uci_cmd_uci:
            printf("id name %s %s\n", ENGINE_NAME, ENGINE_VERSION);
            printf("id author %s\n", ENGINE_AUTHOR);
            printf("option name Hash type spin default %d min 1 max %d\n", TT_DEFAULT_MB, TT_MAX_MB);
            printf("option name Threads type spin default 1 min 1 max %d\n", MAX_SEARCH_THREADS);
            printf("option name Move Overhead type spin default %d min 0 max %d\n", MOVE_OVERHEAD_DEFAULT,
                   MOVE_OVERHEAD_MAX);
            printf("option name EvalFile type string default %s\n",
                   *nnue_loaded_path() ? nnue_loaded_path() : "<empty>");
            printf("option name SyzygyPath type string default <empty>\n");
            printf("option name SyzygyProbeDepth type spin default %d min 1 max %d\n", SYZYGY_PROBE_DEPTH_DEFAULT,
                   SYZYGY_PROBE_DEPTH_MAX);
            printf("option name SyzygyProbeLimit type spin default %d min 0 max %d\n", SYZYGY_PROBE_LIMIT_DEFAULT,
                   SYZYGY_PROBE_LIMIT_MAX);
            print_tunable_options(); /* Only in a TIKI_TUNE build. */
            printf("uciok\n");
            break;
        case uci_cmd_setoption:
            parse_setoption(command);
            break;
        case uci_cmd_isready:
            printf("readyok\n");
            break;
        case uci_cmd_ucinewgame:
            new_game(board, search_state);
            break;
        case uci_cmd_position:
            parse_position(command, board, search_state);
            break;
        case uci_cmd_go:
            parse_go(command, board, search_state, limits);
            break;
        case uci_cmd_stop:
            /* No search running, nothing to stop. */
            break;
        case uci_cmd_quit:
            limits->stop_engine_flag = true;
            break;
        case uci_cmd_bench: {
            bench(atoi(command + 5)); /* 0 (no depth given) is the default depth. */
            new_game(board, search_state); /* Bench leaves its last position on the board. */
            break;
        }
        default:
            printf("info string Unknown command: %s\n", command);
    }
    /* 'quit' may also have been received while searching. */
    return !limits->stop_engine_flag;
}


void uci_loop(FILE* in, board_t* board, search_state_t* search_state, limits_t* limits) {
    input_start(in);

    char* command;
    while ((command = input_pop()) != NULL) {
        bool running = handle_uci_command(command, board, search_state, limits);
        free(command);
        if (!running) break;
    }

    input_join();
}

void uci_main() {
    board_t board;
    search_state_t search_state;
    init_search_state(&search_state);
    limits_t limits;
    reset_time_control(&limits);
    parse_position("position startpos", &board, &search_state);

    uci_loop(stdin, &board, &search_state, &limits);
}
