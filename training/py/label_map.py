"""Maps training labels onto one engine's scale with a smooth curve fitted to that engine's own scores.

    python3 label_map.py sample /mnt/f/lichess2/data-2000-s100-tb-s335 --positions 50000 --out sample.jsonl
    python3 label_map.py score sample.jsonl --out scored.jsonl --engine stockfish --nodes 1000000 --workers 14
    python3 label_map.py fit scored.jsonl --out lichess-map.json
    python3 label_map.py apply /mnt/f/lichess2/data-2000-s100-tb-s335 /mnt/f/lichess2/data-mapped --map lichess-map.json
    python3 label_map.py compare scored-1m.jsonl scored-100k.jsonl
    python3 label_map.py relabel /mnt/f/datagen /mnt/f/datagen-sf --map map-100k-1m.json --engine stockfish \
        --nodes 100000 --workers 11

Lichess's evaluations come from many Stockfish versions searched to different depths, and their scale
isn't Stockfish 19's: above 150 cp they are about 0.75 of its score at 1M nodes, while Fishtest's
labels match it (0.94-1.00). rescale.py's one factor per file can't remove that, because the shortfall
depends on the score's size. Instead, a sample of the data is scored by one engine at fixed settings,
which defines the scale, and a curve from label to engine score is fitted to it and applied to every
record.

sample   random records spread over the .bin files in proportion to their sizes, as the trainer's
         sampler sees them: file, index, FEN, label and result, one JSON object per line. The records
         don't keep castling rights, the en passant square or the move counters: a side may castle when
         its king and that rook stand on their first squares, and the rest is left empty.
score    each position searched by the engine at --nodes, one thread, a fresh game (ucinewgame) each
         time, by --workers engines at once. Results are appended as they come in, so a run that
         stops is resumed by running it again. Mate scores are kept apart (and left out of the fit).
fit      the curves below, each fitted on one half of the positions and measured on the other (and
         the other way round); the best-calibrated one that never decreases is refitted on all of them
         and written as a table with one value per centipawn. The report shows each curve's held-out
         calibration, and by |engine score| band and by file the scale and error before and after.
apply    every score of every file replaced by the curve's value, rounded, as rescale.py writes files
         (via .part, outputs that exist are skipped unless --force); the pieces, result and side to move
         are checked to be unchanged afterwards.
compare  two scored samples of the same positions (e.g. at two node counts): by band, the median
         ratio of their scores and their rank correlation.
relabel  every record of the .bin files scored by the engine (as score does) and written to the target
         directory with that score through --map, within +-cap (a mate scores the cap; a position the
         engine can't score is left out). Pieces, result and side to move are checked unchanged. The
         scores are kept per file in <target>/<name>.scores as they come in, so the run can be stopped
         at any time (a reboot included) and resumed by running it again; a finished file is skipped.
         The engine has no tablebases, as when the map was fitted (and Stockfish reloads them at every
         ucinewgame, seconds from a hard disk): for exact scores of the positions the tables hold, run
         syzygy_relabel --rescore on the output.

The trainer learns, for each position, the average win probability p = sigmoid(score / 400) of its
targets (model.SCALE). So a good map makes the labels right on average for a given engine score: over
positions the engine scores at X, the mapped labels' mean p should be X's. That is the calibration
error measured (CALIBRATION_BINS equal-count groups by engine score), and it is why the curve is fitted
as label = h(engine score), grouped by the engine's score, and inverted. Fitting the engine's score
grouped by the label instead would pull every label towards 0 by as much as the labels are noisy
(regression to the mean), so the net would learn to understate small evals. The curves:

    identity   the labels as they are (the baseline)
    factor     a single factor: the c fitting label ~ c x engine score, and labels divided by c
    table      N equal-count groups by engine score: their mean engine score and the mean p of their
               labels, made non-decreasing (pool adjacent violators), joined by straight lines
    pchip      the same points joined by a monotone cubic (smooth, with a continuous slope, and never
               overshooting)

The largest labels are too few for the curve, and the engine scores grouped there spread too widely: the
inverted curve turns nearly vertical. So beyond the edges that TAIL of the fitted labels lie outside
(half on each side), and beyond --max-label (left out of the fit), a label is multiplied by the curve's
factor at the edge. The fit reports the edges and their factors.
"""

import argparse
import json
import multiprocessing
import os
import subprocess
import time
import zlib

import numpy as np
from rich.console import Console
from rich.table import Table

from tiki_nnue import binary
from tiki_nnue.binary import data_files
from tiki_nnue.features import BLACK, PIECES, SCALE

BANDS = [(0, 50), (50, 150), (150, 300), (300, 1000)]
CHUNK = 1 << 22                  # Records per write in apply, about 285 MB.
TAIL = 0.01                      # The share of fitted labels beyond the tail edges (half on each side).
P_EDGE = 1e-6                    # p is kept within [P_EDGE, 1 - P_EDGE] before turning it back into a score.
CALIBRATION_BINS = 50           # Equal-count groups by engine score for the calibration error.
CANDIDATES = [("identity", None), ("factor", None)] + \
             [(kind, n) for kind in ("table", "pchip") for n in (10, 25, 50, 100, 200)]


def p_of(score):
    return 1.0 / (1.0 + np.exp(-np.asarray(score, np.float64) / SCALE))


def score_of(p):
    p = np.clip(np.asarray(p, np.float64), P_EDGE, 1 - P_EDGE)
    return SCALE * np.log(p / (1 - p))


# --- sample ----------------------------------------------------------------------------------------

def fen_of(record):
    """The FEN of a binary.RECORD: pieces and side to move as stored; castling where the king and rook
    stand on their first squares; no en passant square; move counters 0 1."""
    board = [""] * 64
    for value in record["pieces"]:
        if value == binary.PAD:
            break
        board[value & 63] = PIECES[value >> 6]
    rows = []
    for rank in range(8):
        row, empty = "", 0
        for file in range(8):
            piece = board[rank * 8 + file]
            if piece:
                row += (str(empty) if empty else "") + piece
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    castling = ""
    if board[60] == "K":                     # e1; tiki's squares run a8 = 0 .. h1 = 63.
        castling += ("K" if board[63] == "R" else "") + ("Q" if board[56] == "R" else "")
    if board[4] == "k":                      # e8
        castling += ("k" if board[7] == "r" else "") + ("q" if board[0] == "r" else "")
    side = "b" if record["side"] == BLACK else "w"
    return f"{'/'.join(rows)} {side} {castling or '-'} - 0 1"


def sample_positions(paths, positions, seed):
    """[{file, index, fen, label, result}] for about 'positions' random records over the .bin files in
    'paths', in proportion to their sizes. Each file's choice depends only on the seed, its name and
    the number asked of it."""
    files = [path for path in data_files(paths) if path.endswith(".bin")]
    counts = [binary.count(path) for path in files]
    total = sum(counts)
    rows = []
    for path, count in zip(files, counts):
        k = min(count, int(round(positions * count / total)))
        if k == 0:
            continue
        name = os.path.basename(path)
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        index = np.sort(rng.choice(count, k, replace=False))
        records = np.memmap(path, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(count,))
        chosen = np.array(records[index])
        for i, record in zip(index, chosen):
            rows.append({"file": name, "index": int(i), "fen": fen_of(record),
                         "label": int(record["score"]), "result": int(record["result"])})
        del records
    return rows


def write_lines(path, rows):
    with open(path + ".part", "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    os.replace(path + ".part", path)


def read_lines(path):
    with open(path) as file:
        return [json.loads(line) for line in file if line.strip()]


# --- score -----------------------------------------------------------------------------------------

def parse_score(line):
    """(cp, mate) from a UCI 'info ... score ...' line, or None if it has no exact score."""
    words = line.split()
    if "score" not in words:
        return None
    at = words.index("score")
    if at + 2 >= len(words) or "lowerbound" in words or "upperbound" in words:
        return None
    if words[at + 1] == "cp":
        return int(words[at + 2]), None
    if words[at + 1] == "mate":
        return None, int(words[at + 2])
    return None


class Engine:
    """A UCI engine searching one position at a time to a fixed number of nodes."""

    def __init__(self, path, nodes, hash_mb=16):
        self.path, self.nodes = path, nodes
        self.process = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        self.send("setoption name Threads value 1")
        self.send(f"setoption name Hash value {hash_mb}")
        self.send("isready")
        self.wait("readyok")

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the engine stopped")
        return line

    def wait(self, token):
        while not self.read().startswith(token):
            pass

    def search(self, fen):
        """(cp, mate) for the side to move: the last exact score before bestmove."""
        self.send("ucinewgame")
        self.send(f"position fen {fen}")
        self.send("isready")
        self.wait("readyok")
        self.send(f"go nodes {self.nodes}")
        score = None
        while True:
            line = self.read()
            if line.startswith("info"):
                score = parse_score(line) or score
            elif line.startswith("bestmove"):
                if score is None:
                    raise RuntimeError(f"no score for {fen}")
                return score

    def close(self):
        try:
            self.send("quit")
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


_engine = None


def _start_engine(path, nodes):
    global _engine
    _engine = Engine(path, nodes)


def _search(row):
    """The row with the engine's score, or with none and an error if the engine dies on the position (an
    engine trusts its FEN: material that promotions can't explain can crash it). The engine is restarted
    and the position left out of the fit."""
    global _engine
    try:
        cp, mate = _engine.search(row["fen"])
    except RuntimeError as error:
        _engine = Engine(_engine.path, _engine.nodes)
        return {**row, "engine": None, "mate": None, "error": str(error)}
    return {**row, "engine": cp, "mate": mate}


def key_of(row):
    return row["file"], row["index"], row["fen"]


def score_sample(sample_path, out_path, engine, nodes, workers, console):
    rows = read_lines(sample_path)
    done = {key_of(row) for row in read_lines(out_path)} if os.path.exists(out_path) else set()
    todo = [row for row in rows if key_of(row) not in done]
    console.print(f"{len(rows):,} positions, {len(done):,} already scored, {len(todo):,} to score "
                  f"at {nodes:,} nodes by {workers} engines")
    start, finished = time.time(), 0
    with open(out_path, "a") as out, multiprocessing.Pool(workers, _start_engine, (engine, nodes)) as pool:
        for row in pool.imap_unordered(_search, todo, chunksize=8):
            out.write(json.dumps({**row, "nodes": nodes}) + "\n")
            finished += 1
            if finished % 1000 == 0 or finished == len(todo):
                out.flush()
                rate = finished / (time.time() - start)
                console.print(f"  {finished:,} / {len(todo):,}, {rate:.1f} per second, "
                              f"{(len(todo) - finished) / rate / 3600:.1f} h left")


# --- relabel ---------------------------------------------------------------------------------------

RELABEL_BLOCK = 1 << 16          # Records turned into FENs and handed to the engines at a time.
RELABEL_FLUSH = 200              # Scores written between flushes of a .scores file.


def _search_indexed(item):
    """(index, cp, mate, error) for an (index, FEN), restarting an engine that dies as _search does."""
    global _engine
    index, fen = item
    try:
        cp, mate = _engine.search(fen)
    except RuntimeError as error:
        _engine = Engine(_engine.path, _engine.nodes)
        return index, None, None, str(error)
    return index, cp, mate, None


def records_in(path):
    """Whole records in a binary file, ignoring a partial one at its end (a file datagen is still writing)."""
    with open(path, "rb") as file:
        if file.read(len(binary.MAGIC)) != binary.MAGIC:
            raise ValueError(f"{path}: not a tiki binary data file")
    return (os.path.getsize(path) - len(binary.MAGIC)) // binary.RECORD.itemsize


def read_scores(path):
    """A .scores file: (records, {index: (cp, mate, error)}). A last line cut short (a crash while it was
    written) is removed from the file, so appending carries on cleanly."""
    with open(path, "rb") as file:
        data = file.read()
    if data and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
        with open(path, "r+b") as file:
            file.truncate(len(data))
    lines = data.decode().splitlines()
    header = json.loads(lines[0])
    scores = {}
    for line in lines[1:]:
        row = json.loads(line)
        scores[row[0]] = (row[1], row[2], row[3] if len(row) > 3 else None)
    return header["records"], scores


def final_score(cp, mate, curve, cap):
    """A record's new score: the engine's centipawns through the curve, within +-cap; a mate at +-cap.
    None for a position the engine couldn't score."""
    if mate is not None:
        return cap if mate > 0 else -cap
    if cp is None:
        return None
    value = mapped(np.array(curve["table"], np.float64), [cp], curve["max_label"])[0]
    return int(np.clip(np.rint(value), -cap, cap))


def write_relabelled(source, target, records, scores, curve, cap):
    """Writes the first 'records' records of 'source' to 'target' (via .part) with their new scores, leaving
    out those the engine couldn't score, and checks that everything but the scores matches the source.
    Returns (written, left out)."""
    rows = np.memmap(source, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(records,))
    keep = np.zeros(records, bool)
    new = np.zeros(records, "<i2")
    for index, (cp, mate, _) in scores.items():
        score = final_score(cp, mate, curve, cap)
        if score is not None:
            keep[index], new[index] = True, score
    out = np.array(rows[keep])
    del rows
    out["score"] = new[keep]
    partial = target + ".part"
    with open(partial, "wb") as file:
        file.write(binary.MAGIC)
        file.write(out.tobytes())
    written = np.memmap(partial, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(len(out),))
    original = np.memmap(source, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(records,))
    same = all(np.array_equal(original[keep][field], written[field]) for field in ("pieces", "result", "side"))
    del written, original                  # Every view of the maps: Windows can't rename a mapped file.
    if not same:
        raise RuntimeError(f"{partial}: pieces, result or side differ from {source}")
    os.replace(partial, target)
    return len(out), records - len(out)


def relabel(sources, target_dir, search_all, curve, cap, nodes, console):
    """Scores every record of each source with the engine and writes it to target_dir with the new scores.

    Per source, the scores go to target_dir/<name>.scores as they come in (a header with the number of
    records the source had when its scoring started, then one [index, cp, mate, error] line per record), so
    a stopped run resumes where it was: run it again. A source that has grown since (datagen still writing)
    is only relabelled up to that number. When a source is fully scored, target_dir/<name> is written and
    the source is skipped from then on. 'search_all' maps an iterable of (index, FEN) to (index, cp, mate,
    error) in any order (a pool of engines)."""
    os.makedirs(target_dir, exist_ok=True)
    totals = {"written": 0, "left_out": 0}
    for source in sources:
        name = os.path.basename(source)
        target = os.path.join(target_dir, name)
        if os.path.exists(target):
            console.print(f"{name}: done, skipped")
            continue
        scores_path = target + ".scores"
        if os.path.exists(scores_path):
            records, scores = read_scores(scores_path)
        else:
            records, scores = records_in(source), {}
            with open(scores_path, "w") as file:
                file.write(json.dumps({"source": name, "records": records, "nodes": nodes}) + "\n")
        if records_in(source) > records:
            console.print(f"{name}: {records_in(source) - records:,} records added since scoring started, "
                          f"left out (relabelled up to {records:,})")
        todo = records - len(scores)
        console.print(f"{name}: {records:,} records, {len(scores):,} already scored, {todo:,} to score")
        start, finished = time.time(), 0
        rows = np.memmap(source, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(records,))
        with open(scores_path, "a") as out:
            for block in range(0, records, RELABEL_BLOCK):
                items = [(i, fen_of(rows[i])) for i in range(block, min(block + RELABEL_BLOCK, records))
                         if i not in scores]
                for index, cp, mate, error in search_all(items):
                    scores[index] = (cp, mate, error)
                    out.write(json.dumps([index, cp, mate] + ([error] if error else [])) + "\n")
                    finished += 1
                    if finished % RELABEL_FLUSH == 0:
                        out.flush()
                    if finished % 10000 == 0:
                        rate = finished / (time.time() - start)
                        console.print(f"  {name}: {len(scores):,} / {records:,}, {rate:.1f} per second, "
                                      f"{(todo - finished) / rate / 3600:.1f} h left in this file")
        del rows
        written, left_out = write_relabelled(source, target, records, scores, curve, cap)
        totals["written"] += written
        totals["left_out"] += left_out
        console.print(f"{name}: {written:,} records written, {left_out:,} left out (no score) -> {target}")
    return totals


# --- fit -------------------------------------------------------------------------------------------

def pool_adjacent_violators(y, w):
    """The non-decreasing sequence closest to y in weighted least squares."""
    values, weights, sizes = [], [], []
    for value, weight in zip(y, w):
        values.append(value)
        weights.append(weight)
        sizes.append(1)
        while len(values) > 1 and values[-2] > values[-1]:
            weight = weights[-2] + weights[-1]
            values[-2] = (values[-2] * weights[-2] + values[-1] * weights[-1]) / weight
            weights[-2] = weight
            sizes[-2] += sizes[-1]
            values.pop(), weights.pop(), sizes.pop()
    return np.repeat(values, sizes)


def bucket_points(labels, engine, buckets):
    """For 'buckets' equal-count groups by engine score: the mean engine score and the mean p of the
    labels, made non-decreasing in p and kept where p strictly rises (so the curve can be inverted)."""
    order = np.argsort(engine, kind="stable")
    groups = [g for g in np.array_split(order, buckets) if len(g)]
    ex = np.array([engine[g].mean() for g in groups])
    py = pool_adjacent_violators(np.array([p_of(labels[g]).mean() for g in groups]),
                                 np.array([len(g) for g in groups]))
    keep = np.concatenate([[True], np.diff(py) > 0])
    return ex[keep], py[keep]


def tail_edges(labels, lo, hi):
    """The labels beyond which TAIL of the fitted labels lie (half on each side), kept within lo .. hi
    and on their own side of 0."""
    low, high = np.quantile(labels, [TAIL / 2, 1 - TAIL / 2])
    return min(-1.0, max(lo, float(np.floor(low)))), max(1.0, min(hi, float(np.ceil(high))))


def with_tails(grid, values, low, high):
    """'values' on 'grid' between the edges 'low' and 'high'; beyond them, the label times the curve's
    factor at the edge (continuous, increasing, and the last factor the data measured)."""
    out = values.copy()
    for edge, outside in ((high, grid > high), (low, grid < low)):
        factor = values[int(np.searchsorted(grid, edge))] / edge
        out[outside] = grid[outside] * factor
    return out


def fit_curve(kind, n, labels, engine, max_label):
    """The curve's value at every integer label -max_label .. max_label, as scores. The curve is the
    inverse of label = h(engine score): h is fitted grouped by the engine's score, where the labels'
    noise averages out, rather than the engine's score fitted grouped by the label, which pulls every
    label towards 0 by as much as the labels are noisy (regression to the mean)."""
    grid = np.arange(-max_label, max_label + 1, dtype=np.float64)
    if kind == "identity":
        return grid.copy()
    p = p_of(labels)
    if kind == "factor":
        lo, hi = 0.2, 3.0                    # Golden-section search for label ~ c x engine score.
        ratio = (np.sqrt(5) - 1) / 2
        for _ in range(60):
            a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            if np.mean((p_of(a * engine) - p) ** 2) < np.mean((p_of(b * engine) - p) ** 2):
                hi = b
            else:
                lo = a
        return grid / ((lo + hi) / 2)
    ex, py = bucket_points(labels, engine, n)
    q = p_of(grid)
    inside = (q >= py[0]) & (q <= py[-1])
    values = np.zeros_like(grid)
    if kind == "table":
        values[inside] = np.interp(q[inside], py, ex)
    else:
        from scipy.interpolate import PchipInterpolator
        values[inside] = PchipInterpolator(py, ex)(q[inside])
    return with_tails(grid, values, *tail_edges(labels, grid[inside][0], grid[inside][-1]))


def mapped(table, labels, max_label):
    """Labels through a curve's table; beyond max_label, the label times the table's factor at its end."""
    labels = np.asarray(labels, np.int64)
    out = table[np.clip(labels, -max_label, max_label) + max_label].astype(np.float64)
    over, under = labels > max_label, labels < -max_label
    out[over] = labels[over] * (table[-1] / max_label)
    out[under] = labels[under] * (table[0] / -max_label)
    return out


def is_monotone(table):
    return bool(np.all(np.diff(table) >= -1e-6))


def calibration_error(scores, engine):
    """How far the mean p of 'scores' is from the mean p of the engine's, over CALIBRATION_BINS
    equal-count groups by engine score: the mean of the squared differences."""
    order = np.argsort(engine, kind="stable")
    return float(np.mean([(p_of(scores[g]).mean() - p_of(engine[g]).mean()) ** 2
                          for g in np.array_split(order, CALIBRATION_BINS)]))


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra = np.empty(len(a))
    rb = np.empty(len(b))
    ra[np.argsort(a, kind="stable")] = np.arange(len(a))
    rb[np.argsort(b, kind="stable")] = np.arange(len(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fit_rows(rows, max_label):
    """(labels, engine scores, files) of the rows the fit uses: an exact engine score and
    |label| <= max_label."""
    rows = [row for row in rows if row.get("mate") is None and row.get("engine") is not None
            and abs(row["label"]) <= max_label]
    return (np.array([row["label"] for row in rows], np.float64), np.array([row["engine"] for row in rows], np.float64),
            np.array([row["file"] for row in rows]))


def held_out(kind, n, labels, engine, halves, max_label):
    """Each position's mapped label from the curve fitted on the other half, or None if either half's
    curve decreases somewhere."""
    out = np.empty(len(labels))
    for half in (0, 1):
        fit, test = halves != half, halves == half
        table = fit_curve(kind, n, labels[fit], engine[fit], max_label)
        if not is_monotone(table):
            return None
        out[test] = mapped(table, labels[test], max_label)
    return out


def scale(scores, engine):
    """The mean of the scores over the mean of the engine's, both signed by the engine's score."""
    sign = np.sign(engine)
    return float(np.sum(sign * scores) / np.sum(sign * engine))


def report(console, labels, engine, files, after, title):
    table = Table(title=title)
    for column in ("|engine| band", "Positions", "Rank", "Scale before", "Scale after", "Error before",
                   "Error after"):
        table.add_column(column, justify="left" if column == "|engine| band" else "right")
    groups = [(f"{lo}-{hi}", (np.abs(engine) >= lo) & (np.abs(engine) < hi)) for lo, hi in BANDS]
    groups.append(("all", np.ones(len(labels), dtype=bool)))
    p = p_of(engine)
    for name, band in groups:
        big = band & (np.abs(engine) >= 20)
        table.add_row(name, f"{band.sum():,}", f"{spearman(labels[band], engine[band]):.3f}",
                      f"{scale(labels[big], engine[big]):.2f}" if big.any() else "-",
                      f"{scale(after[big], engine[big]):.2f}" if big.any() else "-",
                      f"{np.mean((p_of(labels[band]) - p[band]) ** 2):.5f}",
                      f"{np.mean((p_of(after[band]) - p[band]) ** 2):.5f}")
    console.print(table)
    by_file = Table(title="By file")
    for column in ("File", "Positions", "Rank", "Scale >150 before", "Scale >150 after", "Calibration before",
                   "Calibration after"):
        by_file.add_column(column, justify="left" if column == "File" else "right")
    for name in sorted(set(files)):
        f = files == name
        big = f & (np.abs(engine) > 150)
        by_file.add_row(name, f"{f.sum():,}", f"{spearman(labels[f], engine[f]):.3f}",
                        f"{scale(labels[big], engine[big]):.2f}" if big.sum() > 10 else "-",
                        f"{scale(after[big], engine[big]):.2f}" if big.sum() > 10 else "-",
                        f"{calibration_error(labels[f], engine[f]):.6f}" if f.sum() >= CALIBRATION_BINS else "-",
                        f"{calibration_error(after[f], engine[f]):.6f}" if f.sum() >= CALIBRATION_BINS else "-")
    console.print(by_file)


def fit_map(rows, max_label, seed, kind, param, console):
    labels, engine, files = fit_rows(rows, max_label)
    if len(labels) < 1000:
        raise ValueError(f"only {len(labels)} positions to fit (at least 1000 needed)")
    halves = np.random.default_rng(seed).integers(0, 2, len(labels))
    console.print(f"{len(labels):,} positions fitted ({len(rows) - len(labels):,} left out: mates or "
                  f"|label| > {max_label})")
    results = Table(title="Held-out calibration error (each half's labels mapped by the curve fitted on the other)")
    for column in ("Curve", "N", "Calibration", "vs identity", "Error (p MSE)"):
        results.add_column(column, justify="left" if column == "Curve" else "right")
    best, scores, base = None, {}, None
    candidates = CANDIDATES if not kind else [("identity", None), (kind, param)]
    for candidate_kind, n in candidates:
        out = held_out(candidate_kind, n, labels, engine, halves, max_label)
        name = "-" if n is None else str(n)
        if out is None:
            results.add_row(candidate_kind, name, "decreases", "-", "-")
            continue
        error = calibration_error(out, engine)
        scores[(candidate_kind, n)] = (error, out)
        base = error if candidate_kind == "identity" else base
        results.add_row(candidate_kind, name, f"{error:.7f}", f"{error / base:.3f}",
                        f"{np.mean((p_of(out) - p_of(engine)) ** 2):.6f}")
        if candidate_kind != "identity" and (best is None or error < scores[best][0]):
            best = (candidate_kind, n)
    console.print(results)
    if best is None:
        raise ValueError("no curve that never decreases")
    console.print(f"chosen: {best[0]}" + (f" N = {best[1]}" if best[1] is not None else ""))
    report(console, labels, engine, files, scores[best][1], "Held-out, by |engine score|")
    table = fit_curve(best[0], best[1], labels, engine, max_label)
    low, high = tail_edges(labels, -max_label, max_label)
    for name, edge in (("low", low), ("high", high)):
        console.print(f"{name} tail edge {edge:.0f}: x {table[int(edge) + max_label] / edge:.3f} beyond it")
    return {"edges": [low, high], "kind": best[0], "n": best[1], "max_label": max_label, "positions": len(labels),
            "held_out_calibration": scores[best][0], "identity_calibration": base,
            "nodes": sorted({row.get("nodes") for row in rows if row.get("nodes")}),
            "table": [round(float(v), 3) for v in table]}


# --- apply -----------------------------------------------------------------------------------------

def mapped_scores(scores, curve):
    table = np.array(curve["table"], np.float64)
    out = mapped(table, scores, curve["max_label"])
    return np.clip(np.rint(out), -32767, 32767).astype("<i2")


def apply_file(source, target, curve):
    """Writes 'source' to 'target' (via .part) with every score mapped, then checks that everything
    but the scores is unchanged. Returns the number of records."""
    count = binary.count(source)
    records = np.memmap(source, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(count,))
    partial = target + ".part"
    with open(partial, "wb") as out:
        out.write(binary.MAGIC)
        for start in range(0, count, CHUNK):
            chunk = np.array(records[start:start + CHUNK])
            chunk["score"] = mapped_scores(chunk["score"], curve)
            out.write(chunk.tobytes())
    if binary.count(partial) != count:
        raise RuntimeError(f"{partial}: wrong number of records")
    written = np.memmap(partial, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(count,))
    a = b = None
    for start in range(0, count, CHUNK):
        a, b = records[start:start + CHUNK], written[start:start + CHUNK]
        for field in ("pieces", "result", "side"):
            if not np.array_equal(a[field], b[field]):
                raise RuntimeError(f"{partial}: {field} changed near record {start}")
    del records, written, a, b             # Every view of the maps: Windows can't rename a mapped file.
    os.replace(partial, target)
    return count


# --- compare ---------------------------------------------------------------------------------------

def compare(a_path, b_path, console):
    a = {row["fen"]: row for row in read_lines(a_path)}
    pairs = [(a[row["fen"]]["engine"], row["engine"]) for row in read_lines(b_path)
             if row["fen"] in a and row.get("engine") is not None and a[row["fen"]].get("engine") is not None]
    sa, sb = np.array(pairs, np.float64).T
    table = Table(title=f"{os.path.basename(b_path)} against {os.path.basename(a_path)}, {len(sa):,} positions")
    for column in ("|first| band", "Positions", "Median ratio", "Mean ratio", "Rank"):
        table.add_column(column, justify="left" if column == "|first| band" else "right")
    for lo, hi in BANDS:
        band = (np.abs(sa) >= max(lo, 20)) & (np.abs(sa) < hi)
        ratio = sb[band] / sa[band]
        table.add_row(f"{lo}-{hi}", f"{band.sum():,}", f"{np.median(ratio):.3f}", f"{np.mean(np.clip(ratio, -5, 5)):.3f}",
                      f"{spearman(sa[band], sb[band]):.3f}")
    console.print(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="random positions from the data")
    sample.add_argument("data", nargs="+", help=".bin files or directories of them")
    sample.add_argument("--positions", type=int, default=50_000)
    sample.add_argument("--seed", type=int, default=1)
    sample.add_argument("--out", required=True)
    score = commands.add_parser("score", help="the engine's scores for a sample (resumable)")
    score.add_argument("sample")
    score.add_argument("--out", required=True)
    score.add_argument("--engine", required=True, help="the UCI engine's executable")
    score.add_argument("--nodes", type=int, default=1_000_000)
    score.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    fit = commands.add_parser("fit", help="fit the curves to a scored sample, write the best")
    fit.add_argument("scored")
    fit.add_argument("--out", required=True)
    fit.add_argument("--max-label", type=int, default=2000)
    fit.add_argument("--seed", type=int, default=1)
    fit.add_argument("--kind", choices=sorted({kind for kind, _ in CANDIDATES}), help="this curve instead of the best")
    fit.add_argument("--n", type=int, help="its N (groups by engine score)")
    apply = commands.add_parser("apply", help="write the data with mapped scores")
    apply.add_argument("source", help="a .bin file or a directory of them")
    apply.add_argument("target", help="the output file or directory")
    apply.add_argument("--map", required=True)
    apply.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    rel = commands.add_parser("relabel", help="every record scored by the engine, through a map (resumable)")
    rel.add_argument("source", help="a .bin file or a directory of them")
    rel.add_argument("target", help="the output directory (also holds the .scores files to resume from)")
    rel.add_argument("--map", required=True, help="the curve from the engine's scores at --nodes to the scale wanted")
    rel.add_argument("--engine", required=True, help="the UCI engine's executable")
    rel.add_argument("--nodes", type=int, default=100_000)
    rel.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    rel.add_argument("--cap", type=int, default=3000, help="scores kept within +-this; a mate scores it")
    comp = commands.add_parser("compare", help="two scored samples of the same positions")
    comp.add_argument("first")
    comp.add_argument("second")
    args = parser.parse_args()
    console = Console()

    if args.command == "sample":
        rows = sample_positions(args.data, args.positions, args.seed)
        write_lines(args.out, rows)
        console.print(f"{len(rows):,} positions from {len({row['file'] for row in rows})} files -> {args.out}")
    elif args.command == "score":
        score_sample(args.sample, args.out, args.engine, args.nodes, args.workers, console)
    elif args.command == "fit":
        if args.kind and args.kind not in ("identity", "factor") and args.n is None:
            parser.error(f"--kind {args.kind} needs --n")
        curve = fit_map(read_lines(args.scored), args.max_label, args.seed, args.kind, args.n, console)
        with open(args.out, "w") as out:
            json.dump(curve, out)
        console.print(f"-> {args.out}")
    elif args.command == "apply":
        with open(args.map) as file:
            curve = json.load(file)
        sources = [path for path in data_files([args.source]) if path.endswith(".bin")]
        if os.path.isdir(args.source):
            os.makedirs(args.target, exist_ok=True)
        for source in sources:
            target = os.path.join(args.target, os.path.basename(source)) if os.path.isdir(args.target) else args.target
            if os.path.exists(target) and os.path.realpath(target) == os.path.realpath(source):
                parser.error(f"{source}: the target is the same file")
            if os.path.exists(target) and not args.force:
                console.print(f"{os.path.basename(source)}: exists, skipped (--force rewrites it)")
                continue
            start = time.time()
            count = apply_file(source, target, curve)
            console.print(f"{os.path.basename(source)}: {count:,} records, {time.time() - start:.0f}s")
    elif args.command == "relabel":
        with open(args.map) as file:
            curve = json.load(file)
        sources = [path for path in data_files([args.source]) if path.endswith(".bin")]
        if any(os.path.realpath(os.path.dirname(path)) == os.path.realpath(args.target) for path in sources):
            parser.error("the target directory holds the sources: write elsewhere")
        console.print(f"{len(sources)} files, {args.nodes:,} nodes by {args.workers} engines")
        with multiprocessing.Pool(args.workers, _start_engine, (args.engine, args.nodes)) as pool:
            totals = relabel(sources, args.target, lambda items: pool.imap_unordered(_search_indexed, items, chunksize=8),
                             curve, args.cap, args.nodes, console)
        console.print(f"done: {totals['written']:,} records written, {totals['left_out']:,} left out")
    else:
        compare(args.first, args.second, console)


if __name__ == "__main__":
    main()
