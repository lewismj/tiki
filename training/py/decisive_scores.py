"""Rewrites the scores of lichess_convert --decisive-only data (after syzygy_relabel) onto the mapped scale.

    python3 decisive_scores.py /mnt/f/lichess2/decisive-2000-tb /mnt/f/lichess2/decisive-2000-tb-3000 \
        --old-base 1000 --base 3000 --tb-pieces 6

The made-up scores were --old-base for an eval beyond lichess_convert's --max-score and --old-base plus
a step per move for a mate. They move up to --base, the normal data's cap, keeping the steps, so a mate
still scores above any eval: at 1000 the trainer's target (sigmoid(score / 400)) was 0.92 for positions
Lichess scored beyond 3000 cp. With --tb-pieces pieces or fewer the result is the tablebase's
(syzygy_relabel), and the score follows it: 0 for a draw, the score's size with the result's sign
otherwise. Above that the result is the game's, and the score is kept. Only scores change.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiki_nnue import binary  # noqa: E402

CHUNK = 1 << 22


def rescored(records, old_base, base, tb_pieces):
    """The new scores for 'records' (binary.RECORD)."""
    score = records["score"].astype(np.int64)
    size = np.abs(score)
    if np.any(size < old_base):
        raise ValueError(f"a score below --old-base {old_base}: not --decisive-only data")
    size = size - old_base + base
    sign = np.sign(score)
    covered = (records["pieces"] != binary.PAD).sum(axis=1) <= tb_pieces
    sign = np.where(covered, records["result"].astype(np.int64) - 1, sign)
    return np.clip(sign * size, -32767, 32767).astype("<i2")


def rescore_file(source, target, old_base, base, tb_pieces):
    """Writes 'source' to 'target' (via .part) with new scores, checks everything else is unchanged and
    returns (records, draws set to 0, signs changed)."""
    count = binary.count(source)
    records = np.memmap(source, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(count,))
    partial = target + ".part"
    draws = flipped = 0
    with open(partial, "wb") as out:
        out.write(binary.MAGIC)
        for start in range(0, count, CHUNK):
            chunk = np.array(records[start:start + CHUNK])
            new = rescored(chunk, old_base, base, tb_pieces)
            draws += int(np.sum(new == 0))
            flipped += int(np.sum((new != 0) & (np.sign(new) != np.sign(chunk["score"]))))
            chunk["score"] = new
            out.write(chunk.tobytes())
    written = np.memmap(partial, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC), shape=(count,))
    if len(written) != count:
        raise RuntimeError(f"{partial}: wrong number of records")
    a = b = None
    for start in range(0, count, CHUNK):
        a, b = records[start:start + CHUNK], written[start:start + CHUNK]
        for field in ("pieces", "result", "side"):
            if not np.array_equal(a[field], b[field]):
                raise RuntimeError(f"{partial}: {field} changed near record {start}")
    del records, written, a, b             # Every view of the maps: Windows can't rename a mapped file.
    os.replace(partial, target)
    return count, draws, flipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="the directory of .bin files")
    parser.add_argument("target", help="the output directory")
    parser.add_argument("--old-base", type=int, default=1000, help="lichess_convert's --decisive-only N")
    parser.add_argument("--base", type=int, default=3000)
    parser.add_argument("--tb-pieces", type=int, default=6, help="the largest tablebases syzygy_relabel used")
    args = parser.parse_args()
    os.makedirs(args.target, exist_ok=True)
    for name in sorted(n for n in os.listdir(args.source) if n.endswith(".bin")):
        target = os.path.join(args.target, name)
        if os.path.realpath(target) == os.path.realpath(os.path.join(args.source, name)):
            parser.error(f"{name}: the target is the same file")
        start = time.time()
        count, draws, flipped = rescore_file(os.path.join(args.source, name), target, args.old_base, args.base,
                                             args.tb_pieces)
        print(f"{name}: {count:,} records, {draws:,} tablebase draws set to 0, {flipped:,} signs changed, "
              f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
