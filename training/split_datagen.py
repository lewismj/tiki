"""Splits Stockfish-relabelled self-play data into a core file and a middlegame file, holding whole
games out for validation, so each part can be given its own share of training (train_streaming.py
--share):

    python3 split_datagen.py /mnt/f/datagen-sf /mnt/f/datagen-split
    python3 train_streaming.py ... --share /mnt/f/datagen-split/datagen-core.bin 0.10 \
                                   --share /mnt/f/datagen-split/datagen-mg.bin 0.10

Writes, to the target directory:

datagen-mg.bin    middlegame positions: non-pawn material (both sides, N/B 3, R 5, Q 9) of at least
                  --min-npm and a score of at least --min-score either way. The score is the record's,
                  so on relabelled data it is Stockfish's, not the self-play search's.
datagen-core.bin  every other position, so the two files never hold the same record.
datagen-val.bin   the positions of the held-out games (--validation of the games of each file), core and
                  middlegame alike. Neither training file holds any of them, so a game is never trained
                  on in one file and validated on in the other.

The records don't mark where a game ends, but a game's positions are consecutive and each follows from
the one before by a few moves (quiet positions only, so a few plies apart). A new game starts where
more than --max-diff squares change between two records, the piece count rises or the game's result
for white changes. On tiki's datagen the squares changed are 2-18 within a game and 22 or more
between games, and the game count matches the generator's own.

Which games are held out depends only on the file's name, its game count and --seed, so adding files
doesn't change what the others hold out. Records are copied unchanged. Outputs are written via .part
files and existing ones are refused unless --force.
"""

import argparse
import os
import zlib

import numpy as np
from rich.console import Console
from rich.table import Table

from tiki_nnue import binary
from tiki_nnue.features import PIECES

NPM_VALUES = np.zeros(len(PIECES), dtype=np.int32)
for _kind, _value in zip("NBRQ", (3, 3, 5, 9)):
    NPM_VALUES[PIECES.index(_kind)] = _value
    NPM_VALUES[PIECES.index(_kind.lower())] = _value

OUTPUTS = ("datagen-core.bin", "datagen-mg.bin", "datagen-val.bin")


def read_records(path):
    binary.count(path)    # Checks the header and that no record is cut short.
    return np.fromfile(path, dtype=binary.RECORD, offset=len(binary.MAGIC))


def boards(records):
    """Each record's 64 squares: the piece (index in PIECES) on it, -1 when empty."""
    board = np.full((len(records), 64), -1, dtype=np.int16)
    pieces = records["pieces"].astype(np.int32)
    present = pieces != binary.PAD
    rows = np.nonzero(present)[0]
    codes = pieces[present]
    board[rows, codes % 64] = codes // 64
    return board


def game_starts(records, max_diff):
    """True for each record that starts a game (the first always does)."""
    starts = np.ones(len(records), dtype=bool)
    if len(records) < 2:
        return starts
    board = boards(records)
    changed = (board[1:] != board[:-1]).sum(axis=1)
    count = (records["pieces"] != binary.PAD).sum(axis=1)
    white_result = np.where(records["side"] == 0, records["result"], 2 - records["result"].astype(np.int16))
    starts[1:] = (changed > max_diff) | (count[1:] > count[:-1]) | (white_result[1:] != white_result[:-1])
    return starts


def non_pawn_material(records):
    pieces = records["pieces"].astype(np.int32)
    present = pieces != binary.PAD
    values = np.where(present, NPM_VALUES[np.where(present, pieces // 64, 0)], 0)
    return values.sum(axis=1)


def held_out_games(name, games, fraction, seed):
    """A bool per game: held out for validation. Depends only on the name, the count and the seed."""
    rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
    held = np.zeros(games, dtype=bool)
    if fraction > 0 and games > 1:
        chosen = min(max(1, round(games * fraction)), games - 1)
        held[rng.choice(games, chosen, replace=False)] = True
    return held


def split_file(path, min_npm, min_score, fraction, seed, max_diff):
    """(core, middlegame, validation) records of one file, and its number of games."""
    records = read_records(path)
    starts = game_starts(records, max_diff)
    game = np.cumsum(starts) - 1
    games = int(game[-1]) + 1 if len(records) else 0
    validating = held_out_games(os.path.basename(path), games, fraction, seed)[game]
    middlegame = (non_pawn_material(records) >= min_npm) & (np.abs(records["score"].astype(np.int32)) >= min_score)
    return (records[~validating & ~middlegame], records[~validating & middlegame], records[validating], games)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="+", help=".bin files or directories of them")
    parser.add_argument("target", help="the output directory")
    parser.add_argument("--min-npm", type=int, default=20, help="middlegame: at least this non-pawn material")
    parser.add_argument("--min-score", type=int, default=100, help="middlegame: |score| at least this (cp)")
    parser.add_argument("--validation", type=float, default=0.02, help="fraction of each file's games held out")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-diff", type=int, default=20, help="more squares changed than this = a new game")
    parser.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    args = parser.parse_args()

    files = [path for path in binary.data_files(args.source) if path.endswith(".bin")]
    if not files:
        parser.error("no .bin files")
    os.makedirs(args.target, exist_ok=True)
    targets = [os.path.join(args.target, name) for name in OUTPUTS]
    if not args.force and any(os.path.exists(path) for path in targets):
        parser.error(f"outputs exist in {args.target} (--force to rewrite)")
    if {os.path.abspath(path) for path in targets} & {os.path.abspath(path) for path in files}:
        parser.error("a source is also an output")

    console = Console()
    table = Table(title=f"Split: middlegame = npm >= {args.min_npm}, |score| >= {args.min_score}; "
                        f"{args.validation:.1%} of games held out")
    for column in ("File", "Records", "Games", "Per game", "Core", "Middlegame", "Validation"):
        table.add_column(column, justify="left" if column == "File" else "right")
    outs = []
    for path in targets:
        out = open(path + ".part", "wb")
        out.write(binary.MAGIC)
        outs.append(out)
    totals = np.zeros(5, dtype=np.int64)
    try:
        for path in files:
            core, middle, validation, games = split_file(path, args.min_npm, args.min_score, args.validation,
                                                         args.seed, args.max_diff)
            for out, part in zip(outs, (core, middle, validation)):
                out.write(part.tobytes())
            records = len(core) + len(middle) + len(validation)
            totals += (records, games, len(core), len(middle), len(validation))
            table.add_row(os.path.basename(path), f"{records:,}", f"{games:,}",
                          f"{records / max(games, 1):.1f}", f"{len(core):,}", f"{len(middle):,}",
                          f"{len(validation):,}")
            console.print(f"{os.path.basename(path)}: {records:,} records, {games:,} games")
    finally:
        for out in outs:
            out.close()
    for path in targets:
        os.replace(path + ".part", path)
    records, games, core, middle, validation = (int(value) for value in totals)
    table.add_row("all", f"{records:,}", f"{games:,}", f"{records / max(games, 1):.1f}",
                  f"{core:,} ({core / max(records, 1):.1%})", f"{middle:,} ({middle / max(records, 1):.1%})",
                  f"{validation:,} ({validation / max(records, 1):.1%})")
    console.print(table)


if __name__ == "__main__":
    main()
