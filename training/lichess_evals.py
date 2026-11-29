"""Converts Lichess's cloud evaluations (the Hugging Face dataset mateuszgrzyb/lichess-stockfish-normalized,
parquet files of fen / depth / cp / mate, White's view) into tiki's binary training data.

    python lichess_evals.py convert F:/lichess-sf-eval F:/lichess-sf-eval-bin --tiki <tiki.exe> --net <net.nnue>
    python lichess_evals.py sample F:/lichess-sf-eval --out sample.jsonl --tiki <tiki.exe> --net <net.nnue>

convert  each parquet file becomes one .bin file per depth band (train-00000-d22-24.bin, ...: the search
         depth of the evaluation, --depth-bands), so each band can be mapped onto the reference engine's
         scale with its own curve (label_map.py). Files whose bands all exist are skipped.
sample   random positions that pass the same filters, as label_map.py's sample command writes them
         (file, index, FEN, label for the side to move, result), with the band's file name, so the
         sample can be scored while the conversion runs.

Kept, as lichess_convert keeps a game's positions: a centipawn score (not a mate) within --max-score, not
in check, and at least --min-pieces pieces, in a position that can arise in a game (python-chess is_valid,
at most 32 pieces). The positions have no next move, so whether one is quiet is datagen's test, run by
'tiki quiet <depth>': the best move of a search to --depth is neither a capture nor a promotion.

There are no game results: every record's result is a draw, so train on this data with --wdl 0.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
import zlib

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiki_nnue import binary  # noqa: E402

REASONS = ("mate", "score", "pieces", "invalid", "check", "tactical")


def band_names(edges):
    """The depth bands' names for edges [22, 25, 30]: d00-21, d22-24, d25-29, d30+."""
    lows = [0] + list(edges)
    return [f"d{lo:02d}-{hi - 1:02d}" for lo, hi in zip(lows, edges)] + [f"d{lows[-1]:02d}+"]


def band_of(depth, edges):
    """The index of the band of 'depth'."""
    return int(np.searchsorted(edges, depth, side="right"))


START_COUNT = {chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 2, chess.KNIGHT: 2}


def impossible_material(board):
    """Whether a side has more pieces than its missing pawns could have promoted to (analysis-board setups:
    reference engines trust their FEN and can crash on them)."""
    for colour in chess.COLORS:
        pawns = len(board.pieces(chess.PAWN, colour))
        promoted = sum(max(0, len(board.pieces(piece, colour)) - count) for piece, count in START_COUNT.items())
        if promoted > 8 - pawns:
            return True
    return False


def why_left_out(fen, cp, mate, max_score, min_pieces):
    """The reason a row is left out before the quiet test (one of REASONS), or None."""
    if mate is not None or cp is None:
        return "mate"
    if abs(cp) > max_score:
        return "score"
    placement = fen.split()[0]
    if sum(ch.isalpha() for ch in placement) < min_pieces:
        return "pieces"
    board = chess.Board(fen)
    if not board.is_valid() or len(board.piece_map()) > binary.MAX_ACTIVE or impossible_material(board):
        return "invalid"
    if board.is_check():
        return "check"
    return None


def quiet_flags(fens, tiki, net, depth):
    """Whether each FEN is quiet, by 'tiki quiet <depth>' with the network 'net'."""
    if not fens:
        return []
    env = dict(os.environ, TIKI_EVALFILE=net)
    out = subprocess.run([tiki, "quiet", str(depth)], input="\n".join(fens) + "\n", capture_output=True,
                         text=True, env=env, check=True).stdout.split()
    if len(out) != len(fens):
        raise RuntimeError(f"tiki quiet answered {len(out)} of {len(fens)} positions")
    return [flag == "1" for flag in out]


def kept_rows(fens, cps, mates, settings):
    """(indices of the rows kept, counts by reason): the filters, then the quiet test."""
    counts = dict.fromkeys(REASONS, 0)
    candidates = []
    for i, (fen, cp, mate) in enumerate(zip(fens, cps, mates)):
        reason = why_left_out(fen, cp, mate, settings["max_score"], settings["min_pieces"])
        if reason:
            counts[reason] += 1
        else:
            candidates.append(i)
    quiet = quiet_flags([fens[i] for i in candidates], settings["tiki"], settings["net"], settings["depth"])
    counts["tactical"] = quiet.count(False)
    return [i for i, keep in zip(candidates, quiet) if keep], counts


SLICE = 1 << 17     # Rows turned into Python objects at once: a whole row group (about 1M) took ~0.9 GB.


def read_group(path, group):
    """The row group as a pyarrow table (fen, depth, cp, mate), in the system memory pool, which gives freed
    memory back (pyarrow's default pool keeps it)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_memory_pool(pa.system_memory_pool())
    return pq.ParquetFile(path).read_row_group(group, columns=["fen", "depth", "cp", "mate"])


def columns(table):
    """(fens, cps, mates, depths) of a table, as Python lists."""
    return tuple(table.column(name).to_pylist() for name in ("fen", "cp", "mate", "depth"))


def convert_rows(task):
    """([records of each depth band], counts by reason, rows) for one row group of one parquet file, read
    SLICE rows at a time."""
    path, group, settings = task
    table = read_group(path, group)
    size = table.num_rows
    counts = dict.fromkeys(REASONS, 0)
    bands = [[] for _ in range(len(settings["bands"]) + 1)]
    for start in range(0, size, SLICE):
        fens, cps, mates, depths = columns(table.slice(start, SLICE))
        kept, part = kept_rows(fens, cps, mates, settings)
        for reason in REASONS:
            counts[reason] += part[reason]
        lines = [[] for _ in bands]
        for i in kept:
            lines[band_of(depths[i], settings["bands"])].append(f"{fens[i]} | {cps[i]} | 0.5")
        for band, part_lines in zip(bands, lines):
            band.append(binary.encode(part_lines))
    return [np.concatenate(band) for band in bands], counts, size


def band_paths(target, name, settings):
    stem = name.replace(".parquet", "")
    return [os.path.join(target, f"{stem}-{band}.bin") for band in band_names(settings["bands"])]


def convert_file(path, out_paths, pool, settings):
    import pyarrow.parquet as pq
    groups = pq.ParquetFile(path).metadata.num_row_groups
    tasks = [(path, group, settings) for group in range(groups)]
    totals, rows, kept = dict.fromkeys(REASONS, 0), 0, [0] * len(out_paths)
    partials = [out + ".part" for out in out_paths]
    outs = [open(partial, "wb") for partial in partials]
    try:
        for out in outs:
            out.write(binary.MAGIC)
        for records, counts, n in pool.imap(convert_rows, tasks):
            for b, band in enumerate(records):
                outs[b].write(band.tobytes())
                kept[b] += len(band)
            rows += n
            for reason in REASONS:
                totals[reason] += counts[reason]
    finally:
        for out in outs:
            out.close()
    for partial, out, count in zip(partials, out_paths, kept):
        if binary.count(partial) != count:
            raise RuntimeError(f"{partial}: wrong number of records")
        os.replace(partial, out)
    return rows, kept, totals


def sample_rows(task):
    """Up to 'per_group' random kept rows of one row group, as label_map.py sample rows."""
    path, group, per_group, seed, settings = task
    fens, cps, mates, depths = columns(read_group(path, group))
    rng = np.random.default_rng([seed, zlib.crc32(os.path.basename(path).encode()), group])
    picked = np.sort(rng.choice(len(fens), min(per_group, len(fens)), replace=False)).tolist()
    kept, _ = kept_rows([fens[i] for i in picked], [cps[i] for i in picked], [mates[i] for i in picked], settings)
    names = band_names(settings["bands"])
    stem = os.path.basename(path).replace(".parquet", "")
    rows = []
    for k in kept:
        i = picked[k]
        white = fens[i].split()[1] == "w"
        rows.append({"file": f"{stem}-{names[band_of(depths[i], settings['bands'])]}.bin", "index": i,
                     "fen": fens[i], "label": cps[i] if white else -cps[i], "result": 1, "depth": depths[i]})
    return rows


def sample(source, positions, seed, pool, settings):
    """About 'positions' rows spread evenly over every row group of every parquet file."""
    import pyarrow.parquet as pq
    groups = [(os.path.join(source, name), group)
              for name in sorted(n for n in os.listdir(source) if n.endswith(".parquet"))
              for group in range(pq.ParquetFile(os.path.join(source, name)).metadata.num_row_groups)]
    per_group = -(-2 * positions // len(groups))            # About half the rows are kept.
    rows = [row for part in pool.imap(sample_rows, [(path, group, per_group, seed, settings)
                                                     for path, group in groups]) for row in part]
    rng = np.random.default_rng(seed)
    if len(rows) > positions:
        rows = [rows[i] for i in np.sort(rng.choice(len(rows), positions, replace=False))]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="the parquet files as .bin files, one per depth band")
    convert.add_argument("source", help="the directory of parquet files")
    convert.add_argument("target", help="the output directory")
    pick = commands.add_parser("sample", help="random kept positions, as label_map.py's sample writes them")
    pick.add_argument("source", help="the directory of parquet files")
    pick.add_argument("--out", required=True)
    pick.add_argument("--positions", type=int, default=50_000)
    pick.add_argument("--seed", type=int, default=1)
    for command in (convert, pick):
        command.add_argument("--tiki", required=True, help="the tiki executable, for 'tiki quiet'")
        command.add_argument("--net", required=True, help="the network tiki searches with")
        command.add_argument("--depth", type=int, default=4, help="the quiet test's search depth")
        command.add_argument("--depth-bands", default="22,25,30", help="evaluation depths where bands start")
        command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
        command.add_argument("--max-score", type=int, default=3000)
        command.add_argument("--min-pieces", type=int, default=10)
    args = parser.parse_args()
    settings = {"tiki": os.path.abspath(args.tiki), "net": os.path.abspath(args.net), "depth": args.depth,
                "max_score": args.max_score, "min_pieces": args.min_pieces,
                "bands": [int(edge) for edge in args.depth_bands.split(",")]}

    with multiprocessing.Pool(args.workers) as pool:
        if args.command == "sample":
            start = time.time()
            rows = sample(args.source, args.positions, args.seed, pool, settings)
            with open(args.out, "w") as out:
                out.writelines(json.dumps(row) + "\n" for row in rows)
            print(f"{len(rows):,} positions -> {args.out}, {time.time() - start:.0f}s", flush=True)
            return
        os.makedirs(args.target, exist_ok=True)
        for name in sorted(n for n in os.listdir(args.source) if n.endswith(".parquet")):
            out_paths = band_paths(args.target, name, settings)
            if all(os.path.exists(path) for path in out_paths):
                print(f"{name}: exists, skipped", flush=True)
                continue
            start = time.time()
            rows, kept, totals = convert_file(os.path.join(args.source, name), out_paths, pool, settings)
            bands = ", ".join(f"{band} {count:,}" for band, count in zip(band_names(settings["bands"]), kept))
            left = ", ".join(f"{reason} {count:,}" for reason, count in totals.items())
            print(f"{name}: {rows:,} rows, {sum(kept):,} kept ({sum(kept) / rows:.1%}: {bands}); left out: {left}; "
                  f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
