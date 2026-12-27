## Training tiki's NNUE

A small PyTorch trainer for tiki's own network. The engine side is `engine/core/src/nnue/nnue.h`
(features, quantisation, file format) and `engine/core/src/datagen.h` (training data). Both sides
implement the features and the integer evaluation, and the tests check that they agree.

### Network

```text
HalfKAv2_hm (22528) -> 512 per side -> pairwise -> concat (512) -> 16 -> CReLU -> 1
                                                   \__ one of 32 layer stacks: piece count x queens __/
```

- **Features (HalfKAv2_hm).** For each side ("perspective"), every piece is a feature indexed by
  (king bucket, piece kind, square). Squares are oriented so the perspective plays up the board,
  and mirrored left-right when its king is on files e-h, so there are 32 king buckets. The kinds
  are own/their pawn, knight, bishop, rook and queen (10), plus one shared kind for both kings
  (the "A"). So 32 × 11 × 64 = 22528 inputs, and at most 32 are active.
- **Accumulator.** 768 values per perspective (`--hidden`, the engine's `NNUE_HIDDEN`): the feature transformer's bias plus the sum of
  the active features' rows.
- **Pairwise.** Each perspective's accumulator becomes 384 hidden layer inputs: the first half times
  the second, each clamped to 0..1 (Stockfish's pairwise activation), the side to move's first. A
  smooth, square-like activation like SCReLU, at half the inputs: on 30M positions (3 epochs of
  2026-10) it trained as well as 1024 SCReLU inputs (validation 0.024267 vs 0.024260; the
  architecture before the hidden layer: 0.024559), and the hidden layer costs half as much.
- **Layer stacks (output buckets).** 32 small networks (768 -> 16 -> [CReLU, SqrCReLU] -> 32 -> [CReLU, SqrCReLU]
  -> 1 over all 96 activations, plus the first layer's sums 14 - 15 as a skip; `model.py`) share the
  accumulator, and a position uses one, as in Stockfish's SFNNv18: piece bucket × 4 + 2 if the side
  to move has a queen + 1 if the other side has, where the piece bucket is (pieces - 2) / 4 (kings
  included, so 2-5 pieces is 0 and 30-32 is 7). The hidden layer is trained as each bucket's own
  layer plus one shared by all of them (folded together on export, like the factoriser), so rarely
  seen buckets start from what the common ones learnt; the own layers start at zero and the output
  layers equal, so every bucket starts as the same network. Only one stack is evaluated, so 32 cost
  no more than 1. The one-hidden-layer stack (version 6) took about 116 ns per evaluation against
  52 ns before (AVX2), about 6% of search speed; the version 9 stack (second layer, squared CReLU,
  int16 skip) adds about 70 ns to it on x86-64-bmi2 and 45 ns on x86-64-vnni512, at 768 inputs. Earlier formats (versions 1-4: an output layer straight
  from the accumulator, PSQT, a hidden layer on 1024 SCReLU inputs) are a different network and aren't
  loaded; the 1024-input version cost about 290 ns, 30% of search speed. PSQT was tried (a value per feature and bucket, as Stockfish
  had until SFNNv17) and lost: validation 0.021374 vs 0.021330, and -6 ± 20 Elo after 340 games.
- **Factoriser (`--factoriser`, training only).** Each feature's row is trained as the sum of its own
  row and a row shared by that piece on that square in all 32 king buckets (704 shared rows). The
  shared rows learn from every position, so rarely seen king buckets start from what the common ones
  learnt and only learn their difference. On export the shared rows are added into every bucket's
  rows, so the network file and the engine are the same as without it. On 30M positions of 2026-09
  (3 epochs) it lowered the validation loss from 0.02709 to 0.02634, about 6% slower to train.
- **Threat features (`--threats`, network format version 10; not yet trained).** A second input set
  whose rows are added into the same accumulator: one feature per piece that attacks a piece (kings
  attack nothing and are never victims; pawns threaten knights and rooks, bishops and rooks pawns to
  rooks, knights and queens pawns to queens; a same-type pair that attack each other counts once),
  oriented as the piece features but without king buckets, 59,808 in all and at most 240 active
  (`tiki_nnue/threats.py`, `nnue.h`). Their rows are int8 at QA in the file. They start at zero, so
  `--init` from a version 9 checkpoint starts the threat network as that network. The batch features
  are computed on the device like the piece features; the loader's speed with them hasn't been measured.
- **Quantisation.** Accumulator × 255 (QA) as int16. The hidden layer's inputs are the pairwise
  products (x × y) >> 9 of the clamped (0..255) halves, 0..127 (QI) as uint8; its weights × 64 (QW) as int8 (clipped to
  127 / 64 in training) and biases × QI × QW (QH = 8128, an activation of 1.0) as int32, so the
  engine's AVX2 code multiplies uint8 by int8 with `_mm256_maddubs_epi16` (pairs fit int16). CReLU
  clamps the sums to 0..QH. Output weights × 2048 (QO) as int16 (clipped to 127 / 64 in training, so
  up to ±4064), bias × QH × QO as int32, and eval in centipawns = output × 400 (SCALE) / (QH × QO), the
  division truncating. `quantised_eval()` in `export.py` is the reference; the engine gives exactly the
  same. Format version 5 had the output layer at QW (64), where its rounding was the largest
  quantisation error (about 4 cp sd of eval, against 1.4 cp for the `>> 9` rounding); `read_network`
  converts a version 5 file exactly, and re-exporting from the checkpoint gets the finer weights.

### Pipeline

| Step | Script | Output |
|---|---|---|
| 1. [Build the engine](#1-build-the-engine) | see the top-level README | `tiki` |
| 2. [Get training data](#2-get-training-data) | `tiki datagen`, `lichess.py`, `lc0.py` | `.txt` / `.bin` data files |
| 3. [Train](#3-train) | `train.py`, `train_streaming.py`, `run_training.sh` | `tiki-<epoch>.nnue` per epoch |
| 4. [Check a network](#4-check-a-network) | `tiki nnue-eval`, `tiki bench` | |
| 5. [Test it in games](#5-test-it-in-games) | `scripts/match.bat`, `scripts/match.sh` | Elo against the current net |
| 6. [Promote it](#6-promote-it) | copy into `models/` | the engine's default network |

The data and training steps (2 and 3) can also be run from a terminal interface, `tui.py`:

```bash
pip install textual          # once; the interface's only extra dependency
python3 training/tui.py      # Linux, WSL, macOS
python training\tui.py       # Windows (PowerShell or cmd)
```

On Windows the interface runs natively and each job runs in WSL (through `wsl.exe`), where the tools and PyTorch
are, so the paths in its settings are WSL paths (`/mnt/f/lichess2`; a Windows path such as `F:\lichess2` is
understood and converted). The Windows and WSL interfaces keep separate settings and jobs (each its own home
directory).

| Stage | Runs |
|---|---|
| Prepare data | the next four in order, for the months that aren't in the rescaled directory yet |
| Download | `lichess_download.py` |
| Convert | `lichess_convert`, one month at a time, skipping months already converted |
| Relabel | `syzygy_relabel`, by month, or the whole directory without months |
| Rescale | `rescale.py` (or `--fit-only`), by month, or the whole directory without months |
| Train | `train_streaming.py` |
| Tests | the trainer's tests |
| Analyse games | `analyse_games.py` on a match's PGN (see [Why tiki loses a match](#why-tiki-loses-a-match)) |

- **Running:** pick a stage on the left, set its options, and press F5 (F8 stops it; again to insist). The
  commands a stage will run are shown under its options before it runs, and its output and progress below.
- **Shared settings:** the months and the directories are the same fields on every stage that uses them.
  Everything is remembered in `~/.config/tiki-training-tui` (or `TIKI_TUI_DIR`), with each job's log.
- **Jobs are detached:** each stage runs as its own job (a download can run beside a conversion), stopping at
  the first command that fails. Closing the interface (Ctrl+Q) leaves the jobs running, and opening it again
  shows them.
- **Training graphs:** the Train stage plots the run in its *Output* directory, read from its `train.log` every
  few seconds: the training and validation loss by epoch, and the validation loss's improvement over the first
  epoch in percent, with the latest and best epochs in a line above. It works for any run, started from the
  interface or not, so pointing *Output* at a run in progress or a finished one shows its curves.
- **Training never overwrites a run:** if the output directory already has checkpoints, Train asks for a
  resume (tick *Resume latest*, or name a checkpoint) or another directory.
- The C tools are built with `make` first if they aren't there. `pipeline.py` has the stages and their commands.

### 1. Build the engine

See the top-level README.

### 2. Get training data

All three sources write the same formats: datagen's text (`fen | score | result`) or the trainer's
binary format (68 bytes per position), and the trainer reads either. Only quiet positions are kept
(not in check, best move not a capture or promotion). A first useful net needs millions of
positions; more data matters more than more epochs.

#### Self-play (`tiki datagen`)

The arguments are file, games (default 100), depth (8) and seed (1), then any of these options:

| Option | Default | |
| ------ | ------- | - |
| `--book <file>` | none | start each game from a random position of this book, a FEN per line (an EPD such as `tools/books/uho/UHO_Lichess_4852_v1.epd`; text from a `;` on is ignored). Without it, games start from the start position |
| `--random <plies>` | 8, or 2 with a book | random legal moves at the start, after the book position |
| `--max-open <cp>` | 400 | discard a game whose first search, after the random moves, scores beyond +-this; 0 keeps every game |
| `--max-nodes <nodes>` | 10000000 | abandon a game when one search reaches this many nodes: the depth is fixed, and a blocked ending can otherwise keep a search going for hours. The positions before that search are written, with a draw as the result; 0 for no limit |
| `--hard <file>` | none | also write the end of each abandoned game here (its last 20 positions and the one whose search reached the limit), in the same format, to be scored again by a deeper search. Keep it out of the folder of the main files, or both get relabelled |
| `--progress <games>` | 100 | a progress line every this many games (games, discarded, abandoned, positions, positions per second); 0 for none |

datagen runs on one thread: run several processes with different seeds and the same or different files.

```bash
build/engine/app/tiki datagen data/d8-s1.bin 10000 8 1      # the trainer's binary format
build/engine/app/tiki datagen data/d8-s1.txt 10000 8 1      # text
build/engine/app/tiki datagen data/uho-d9-s1.bin 100000 9 1 --book tools/books/uho/UHO_Lichess_4852_v1.epd
```

- **A `.bin` file** gets the trainer's binary format (`TIKIBIN1`, `tiki_nnue/binary.py`), ready to train on,
  with no conversion. A new file gets the header; later runs append to it, and a file that isn't binary
  data is refused.
- **Any other name** gets text: each line is `fen | score | result`, with the score in centipawns and the
  result 1.0 / 0.5 / 0.0, both from white's side. The trainer converts it to a `.bin` on first use.
- Both hold the same positions for the same games: the binary records are exactly the text lines encoded.
- A game's positions are written, and the file flushed, when the game ends (each record needs the result), so
  stopping a run loses only the game in progress.
- The book is indexed, not loaded: about 8 bytes of memory per position. Its choices have their own random
  sequence, so a book of only the start position plays the same games as no book.
- At depth 8 expect very roughly 100 positions per second per process.
- Before 2026-11-07 about half the games were broken: every second game started from the previous game's
  position (a UCI parsing bug), and many then repeated the start position for hundreds of plies. Don't
  train on datagen output made before then.

#### Lichess games (`lichess.py`)

The monthly dumps from https://database.lichess.org (CC0) include the games Lichess analysed, which
have a Stockfish eval after every move, and their results. The script downloads each month (resuming
an interrupted download), reads the `.pgn.zst` dump without unpacking it, skips the games without
evals unparsed, and writes `--out-dir/lichess-YYYY-MM.bin`.

```bash
python3 lichess.py --download-dir /mnt/f/lichess --out-dir /mnt/f/lichess/data \
                   --months 2024-01:2024-03 --max-positions 20000000
```

| Option | Default | |
|---|---|---|
| `--download-dir` | required | where the dumps go, 30 GB or more a month |
| `--out-dir` | required | where the converted data goes |
| `--months` | required | `YYYY-MM`, or ranges `YYYY-MM:YYYY-MM` |
| `--skip-plies` | 16 | opening plies dropped (book moves) |
| `--sample` | 0.5 | fraction of the remaining positions kept |
| `--min-elo` | 0 | minimum rating of both players |
| `--max-score` | 3000 | largest score kept, in centipawns |
| `--max-positions` | 0 (all) | stop each month after this many |
| `--text` | | write datagen's `.txt` format instead, easier to inspect |
| `--delete-dumps` | | delete each dump once it's converted |
| `--workers` | cores - 1 | conversion processes |
| `--seed` | 1 | sampling seed |

- **Re-running:** months already converted are skipped, so you can run the same command again.
- **Stockfish's judgement:** the scores are Stockfish's, so a net trained on them learns
  Stockfish's evaluation. That's the quick way to a strong first net, but it isn't tiki's own.
  Some rating lists and events care where a net's data came from, so check their rules if you plan
  to enter. Retraining on tiki's self-play once the net is in search makes later nets tiki's own.

#### Downloading Lichess dumps only (`lichess_download.py`)

Downloads the monthly dumps without converting them, e.g. overnight, so you can choose the
sampling later. The dumps keep the names `lichess.py` looks for, so `lichess.py` with the same
`--download-dir` converts them without downloading them again.

```bash
python3 lichess_download.py --download-dir /mnt/f/lichess --months 2025-10:2026-09
```

| Option | Default | |
|---|---|---|
| `--download-dir` | required | where the dumps go, about 27 GB a month in 2025-26 |
| `--months` | required | `YYYY-MM`, or ranges `YYYY-MM:YYYY-MM` |
| `--retries` | 10 | retries of a failed download before moving on to the next month |
| `--wait` | 60 | seconds before the first retry; each retry waits longer (60, 120, 180...) |
| `--reserve-gb` | 10 | free space to leave on the disk |

- **Re-running:** months already downloaded are skipped, and a partial download resumes.
- **Disk space:** before each month, the dump's size is checked against the free space, and the
  run stops rather than fill the disk.
- **Unpublished months** (HTTP 404, e.g. the current month) are reported and skipped.

#### Leela Chess Zero's self-play (`lc0.py`)

Lc0 publishes its training games at https://storage.lczero.org/files/training_data under the Open
Database License (ODbL 1.0: a net trained on them should credit "Leela Chess Zero training data,
ODbL", see the `LICENSE.txt` there). Each run adds a `.tar` of games about every hour, so there is
far more of it than of analysed Lichess games. The script streams each tar and converts it as it
arrives, one output file per tar, `--out-dir/lc0-<run>-<YYYYMMDD>-<HHMM>.bin`.

```bash
python3 lc0.py --out-dir /mnt/f/lc0/data --download-dir /mnt/f/lc0/tars \
               --run test91 --dates 2026-01-01:2026-07-01 --per-day 2 --workers 4
```

| Option | Default | |
|---|---|---|
| `--out-dir` | required | where the converted data goes |
| `--run` | `test80` | the training run, a directory on the server |
| `--dates` | required | `YYYY-MM-DD`, or ranges `YYYY-MM-DD:YYYY-MM-DD` |
| `--per-day` | 2 | tars per day, spread over it (0: all, about 24) |
| `--download-dir` | | keep the tars too, rather than only streaming them |
| `--skip-missing` | | only convert tars already in `--download-dir`, download nothing |
| `--skip-plies` | 16 | opening plies dropped (lc0 plays them with some randomness) |
| `--sample` | 0.25 | fraction of positions kept |
| `--max-score` | 3000 | largest score kept, in centipawns |
| `--q` | `best` | the score: lc0's value of its best move, or `root` / `played` |
| `--workers` | cores - 1 | conversion processes |
| `--seed` | 1 | sampling seed |

- **Runs:** check which runs are still producing data. test80's 2026 tars are empty; test91 has
  data from 2025-12-20, at about 0.3 GB a tar.
- **Positions:** lc0's records (V6) are from the side to move's point of view, written as the same
  position with White to move, which tiki's network evaluates identically. The result comes from the
  game.
- **Scores:** lc0's Q (wins - losses, -1..1) is converted to centipawns on the trainer's scale,
  `400 × ln((1 + q) / (1 - q))`, so the trainer's `sigmoid(score / 400)` reads it back as lc0's
  expected result. lc0's own display conversion gives about a third of that; data converted with it
  (before this change) trains nets whose evals are far too small, and should be converted again.

#### Checking score scales (`score_scale.py`)

Before training on several sources together, check that their scores mean the same thing:

```bash
python3 score_scale.py /mnt/f/lichess/data-s015 /mnt/f/lc0/data
```

For each data set it fits the scale `s` in `result ~ sigmoid(score / s)` (the trainer assumes 400),
and shows the average result by score band side by side. Sets whose `s` differ by more than 10-20%
shouldn't be mixed without rescaling. Lichess's Stockfish scores fit at about 424; lc0 data converted
with lc0's own formula fit at 139.

#### Rescaling scores (`rescale.py`)

The same Lichess score means a different win chance in different months: most months of 2024-08 to
2026-07 fit `s` = 331-338, 2024-03 to 2024-07 fit 305-316, and 2026-08 to 2026-10 fit 395-429.
`rescale.py` fits each file's `s` (as `score_scale.py` does) and writes a copy with every score multiplied
by `--scale-to` / `s`, so all the months agree:

```bash
python3 rescale.py --fit-only /mnt/f/lichess2/data-2000-s100-tb          # each month's s and factor
python3 rescale.py --scale-to 335 /mnt/f/lichess2/data-2000-s100-tb /mnt/f/lichess2/data-2000-s100-tb-s335
```

`--scale-to` defaults to 400, the trainer's `sigmoid(score / 400)`. But that changes the network's eval
scale (by about 19% for Lichess), which the search's margins are tuned to. Rescaling to the scale most of
the data already has (335) evens out the months and keeps the eval scale. Only the scores change. Each
output goes via a `.part` file, existing outputs are skipped (`--force` rewrites them), and the table shows
`s` fitted again on each output, which should be the `--scale-to` value.

#### Mapping labels onto Stockfish's scale (`label_map.py`)

Even after `rescale.py`, Lichess's labels aren't on Stockfish 19's scale: they come from many Stockfish
versions and depths, slightly overstate small advantages and understate large ones (about 0.75 of
Stockfish 19 at 1M nodes above 150 cp, while Fishtest's labels match it). One factor can't fix a shortfall
that depends on the score's size, so `label_map.py` scores a sample with one engine at fixed settings and
fits a monotone curve from label to engine score:

```bash
python3 label_map.py sample /mnt/f/lichess2/data-2000-s100-tb-s335 --positions 50000 --out sample.jsonl
python3 label_map.py score sample.jsonl --out scored.jsonl --engine stockfish.exe --nodes 1000000 --workers 14
python3 label_map.py fit scored.jsonl --out lichess-map.json
python3 label_map.py apply /mnt/f/lichess2/data-2000-s100-tb-s335 /mnt/f/lichess2/data-2000-s100-tb-s335-mapped --map lichess-map.json
```

The curve is fitted as label = h(engine score), grouped by the engine's score, and inverted: grouping by the
label instead would pull noisy labels towards 0 (regression to the mean) and teach the net to understate
small evals. The candidates (a single factor, a bucket table, a monotone cubic through the buckets) are
fitted on one half of the sample and judged on the other by calibration: over positions the engine scores
at X, the mapped labels' mean win probability should be X's. Beyond the edges that 1% of the labels lie
outside, a label keeps the curve's factor at the edge. The target has to be 1M nodes: 100k and 200k score
large advantages 8-13% lower, and 1M is the scale Fishtest's labels match. Scoring runs about 5 positions
a second on 14 threads and resumes if stopped; `compare` sets two scored samples of the same positions
side by side.

The by-file table shows whether one curve fits every month. For the 2023-01 to 2026-10 data it didn't: from
2026-02 the labels are about 7% more compressed, so the scored sample was split into the two periods, each
fitted on its own (`fit early.jsonl --kind pchip --n 100`, `fit late.jsonl --kind pchip --n 50`) and each
month applied with its period's map. The reasoning and results are in
[docs/relabelling.md](../docs/relabelling.md).

#### Adding a Lichess month

Every month goes through the same three steps before it's trained on: convert, relabel with the Syzygy
tables, rescale to 335. The trainer reads only the last directory, so a month that skips a step is
missing from training, not mixed in unprocessed. In WSL, from `training/`:

```bash
M=2026-11
lichess_convert/lichess_convert --min-elo 2000 /mnt/f/lichess2/lichess_db_standard_rated_$M.pgn.zst \
        /mnt/f/lichess2/data-2000-s100/lichess-$M.bin
syzygy_relabel/syzygy_relabel --tb /mnt/f/syzygy/wdl /mnt/f/lichess2/data-2000-s100 /mnt/f/lichess2/data-2000-s100-tb
python3 rescale.py --scale-to 335 /mnt/f/lichess2/data-2000-s100-tb /mnt/f/lichess2/data-2000-s100-tb-s335
```

The relabeller and `rescale.py` skip outputs that already exist, so run over the whole directories they
process only the new month; the months already done are left as they are. Each month is rescaled by its
own fitted `s`, so a new month never needs the others redone. Check the new month's `s` in `rescale.py`'s
table: a jump like 2026-08's (395-429, against about 335 before) means Lichess's Stockfish scores changed
scale, which the rescale corrects, but it's worth knowing about. The relabeller maps the tables into
memory, so don't cap it with `ulimit -v`.

#### Decisive positions (`--decisive-only`)

The normal conversion leaves out every position Lichess scores as a mate or beyond `--max-score`, which
removes most won endings: in a sample of 2026-05, 43% of the positions with 6 pieces or fewer, 16% with
7-10. `lichess_convert --decisive-only N` writes only those positions, as a separate file, with made-up
scores: N for an eval beyond `--max-score`, and N + `--mate-step` (default 10) for each move a mate is
closer than 20, so the score rises as the mate nears (mate in 1: N + 190). Without the option the output
is unchanged (byte for byte). The scores are final, so these files are relabelled but not rescaled
(`rescale.py`'s fit needs ordinary evals):

```bash
lichess_convert/lichess_convert --min-elo 2000 --decisive-only 1000 \
        /mnt/f/lichess2/lichess_db_standard_rated_$M.pgn.zst /mnt/f/lichess2/decisive-2000/lichess-$M.bin
syzygy_relabel/syzygy_relabel --tb /mnt/f/syzygy/wdl /mnt/f/lichess2/decisive-2000 /mnt/f/lichess2/decisive-2000-tb
python3 decisive_scores.py /mnt/f/lichess2/decisive-2000-tb /mnt/f/lichess2/decisive-2000-tb-3000 --old-base 1000 --base 3000
```

At 1000 the trainer's target for these was a 92% win, below the mapped Lichess data near its 3000 cap, so
`decisive_scores.py` moves the made-up scores up to 3000 (a mate in 1 to 3190) and, within the tablebases
(6 pieces), makes each score follow the tablebase result: a draw scores 0. That is rare (327 of 16.3M
positions, and 110 with the wrong sign). With 7 pieces or more the result is the game's and disagrees with the
score in 10% of positions (3.9% drawn, 6.4% lost by the side the score favours), but Stockfish 19 at 1M nodes
sided with the score in every one of 3,000 such positions (90% it scored as mates), so those scores are kept.

A month gives about a twentieth as many positions as its normal conversion: about a third of them with 6
pieces or fewer, and a quarter with 15 or more (mostly mating attacks).

#### Fishtest games (`--fishtest`)

[Fishtest's game PGNs](https://huggingface.co/datasets/official-stockfish/fishtest_pgns) are Stockfish's own
long time control test games, about 60M of them in 2026, each move commented with the mover's search score and
depth (`{-0.92/19 0.323s}`, depth 14-22). `lichess_convert --fishtest` reads them: the comment of a move is the
score of the position it was played from, from the mover's point of view, so that position is written with it
(quiet moves only, as for Lichess). The opening book's plies count towards `--skip-plies`. A game gives about
97 positions, 95% of them distinct. The scores are Stockfish's centipawns, on the same scale as the rescaled
Lichess data (fitted against Stockfish at 1M nodes: 83 against 81), so they're neither rescaled nor relabelled.
`fishtest_convert.sh` downloads and converts a month at a time and deletes the PGNs after each:

```bash
training/fishtest_convert.sh 26 01 02 03 04 05 06 07 08 09 10 11     # -> /mnt/f/fishtest-data/fishtest-2026-MM.bin
```

`make -C lichess_convert test-fishtest PGN=<file.pgn.gz>` checks the conversion against python-chess.

#### Lichess's cloud evaluations (`lichess_evals.py`)

[mateuszgrzyb/lichess-stockfish-normalized](https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized)
holds Lichess's cloud evaluations, deduplicated: 316M positions in 10 parquet files (fen, depth, cp, mate,
White's view), CC BY 4.0. Most are positions people analysed, so many are tactical, mating or composed.
`lichess_evals.py` writes one `.bin` per parquet file, keeping centipawn scores (no mates) within 3000, not in
check, valid positions with 10 pieces or more. With no next move to check, `tiki quiet <depth>` decides whether a
position is quiet, by datagen's test: the best move of a search to that depth is neither a capture nor a
promotion. There are no game results, so every record is a draw: train on it with `--wdl 0`. It needs pyarrow
(Windows Python has it):

```bash
python lichess_evals.py F:/lichess-sf-eval F:/lichess-sf-eval-bin --tiki ../build-windows/engine/app/tiki.exe \
    --net <a .nnue file> --depth 4 --workers 14
```

Checked against Stockfish's best move (100k nodes) on 2,000 positions, 26% of which have a capture or promotion
as the best move: a rule from the board alone (the side to move can promote, or capture a more valuable or an
undefended piece) dropped 29% of positions, 44% of them wrongly, and still left 13.8% tactical among those kept.
`tiki quiet` (a 3-epoch test network) at depth 4 drops 26.5%, 22.5% wrongly, and leaves 7.6% (6.1% at depth 6,
four times slower), against 6.7% in the Lichess games data. Depth 4 takes about 0.45 ms a position, about 2 hours
for the whole dataset on 14 processes.

The scores are compressed like the Lichess game labels, so they go through `label_map.py` with their own
sample and curve.
- **Downloads:** with `--download-dir`, each tar is downloaded first (with a progress bar, resuming
  a partial `.part` file) and kept, so it can be converted again later with other options.
- **Re-running:** tars already converted are skipped, so you can run the same command again.
- **Checks:** it stops if more than 1% of a tar's records aren't valid positions, which would mean
  the records aren't V6. Some runs mix in Chess960 games; their later positions are ordinary chess
  positions, and they're kept.
- **Lc0's judgement:** as with Lichess's Stockfish scores, a net trained on lc0's scores learns
  lc0's evaluation, with the same caveat for rating lists and events.

### 3. Train

```bash
pip install -r training/requirements.txt
cd training
python3 train.py --data ../data/*.txt --out nets --epochs 20
```

Or use `run_training.sh`, which runs the tests first and then trains on every `.txt` and `.bin`
file in one or more data directories, passing any other options to the trainer:

```bash
training/run_training.sh --data-dir /mnt/f/lichess/data-s015 --out /mnt/f/tiki/nets/s015 \
                         --epochs 6 --lr-drop 3
```

| `run_training.sh` option | |
|---|---|
| `--data-dir DIR` | a directory of data files, can be given more than once (e.g. Lichess and lc0 data) |
| `--out DIR` | where the checkpoints, networks and `train.log` go |
| `--streaming` | train with `train_streaming.py` (below) rather than `train.py` |
| `--skip-tests` | go straight to training |
| anything else | passed to the trainer |

Set `TIKI_APP` to the `tiki` binary to include the engine cross-check in the tests.

| Trainer option | Default | |
|---|---|---|
| `--data` | required | data files (`.bin` or `.txt`); directories too for `train_streaming.py` |
| `--out` | `nets` | where the checkpoints, networks and `train.log` go |
| `--epochs` | 20 | |
| `--lr` | 1e-3 | learning rate |
| `--lr-schedule` | `step` | `step`: drop by 10x every `--lr-drop` epochs; `cosine`: fall smoothly from `--lr` to `--lr-min`, reaching it in the last epoch |
| `--lr-drop` | 10 | `step`: multiply the learning rate by 0.1 every N epochs |
| `--lr-min` | 1e-5 | `cosine`: the learning rate of the last epoch |
| `--wdl` | 0.3 | weight of the game result against the search score |
| `--loss-power` | 2 | exponent of the error between win probabilities: 2 is the MSE, above 2 weights large errors more (Stockfish uses 2.5). With a power other than 2 the log also gives the validation MSE, since losses at different powers don't compare; resuming with another power is allowed |
| `--hidden` | 768 | accumulator width per side (the engine's `NNUE_HIDDEN`) |
| `--factoriser` | off | train shared rows across the king buckets as well (see Network); a checkpoint resumes only with the setting it was trained with |
| `--threats` | off | add the threat features (format version 10, see Network); `--init` from a checkpoint without them starts them at zero, `--resume` needs the same setting |
| `--validation` | 0.02 | fraction held out for the validation loss, as whole games |
| `--batch-size` | 16384 | |
| `--workers` | 4 | processes converting `.txt` data to `.bin` |
| `--resume` | | a checkpoint (`.pt`) to continue from |
| `--device` | CUDA if available | |
| `--seed` | 1 | |

After each epoch this writes `<out>/tiki-<epoch>.pt` (a checkpoint, for `--resume`) and
`<out>/tiki-<epoch>.nnue` (the engine format). Progress bars show the loss, positions per second and
time remaining, and progress is also logged to `<out>/train.log` (every 10% of an epoch), so
`tail -f` it to check on a run from another terminal.

- **Binary data:** training reads `.bin` files (`tiki_nnue/binary.py`), 68 bytes per position:
  the pieces, the score, the result and the side to move. A `.txt` file is converted to a `.bin`
  beside it on first use, and again if the `.txt` changes. The features of each batch are computed
  on the GPU, so training never parses FENs.
- **Memory:** `train.py` loads all the data into memory, so 50M positions needs about 3.4 GB of RAM.
  Cap each month with `lichess.py --max-positions`, or stream it (below).
- **Validation:** it's held out in blocks of 4,096 consecutive positions, and the data files keep
  each game's positions together, so validation is whole games the network never trains on
  (positions from a game it trained on would make the validation loss look better than it is).
- **Choosing a net:** take the epoch with the lowest validation loss. Once the training loss keeps
  falling and the validation loss doesn't, more epochs won't help; more data will. On 71M Lichess
  positions, `--epochs 6 --lr-drop 3` was best at epoch 5, and the drop at epoch 3 gave the largest
  late gain.

#### Streaming (`train_streaming.py`)

`train_streaming.py` (or `run_training.sh --streaming`) trains on any amount of data with fixed
memory: months of Lichess data, lc0's and datagen's together.

```bash
python3 train_streaming.py --data /mnt/f/lichess/data /mnt/f/lc0/data --out nets --epochs 20
```

It takes the trainer options above, and:

| Option | Default | |
|---|---|---|
| `--buffer` | 8,000,000 | positions shuffled together (about 0.5 GB; two buffers are in memory) |
| `--epoch-positions` | 0 (a whole pass) | positions per epoch, for data too large to pass over often |
| `--validation-max` | 2,000,000 | positions validated after each epoch, at most (0: all held out) |
| `--init` | | a checkpoint (`.pt`) whose weights to start from, with a new optimiser and `--lr` schedule from epoch 1: fine-tuning (not with `--resume`, which continues the checkpoint's own schedule) |
| `--reference` | `reference/stockfish-1m.txt` | positions scored by Stockfish, checked after each epoch ('' for none) |
| `--reference-compare` | | an exported network (e.g. the current best) whose figures are shown once at the start, for comparison |

- `--data` takes files or directories (their `.bin` and `.txt` files; `.part` files of a
  conversion still running are left out).
- Each pass reads chunks of consecutive positions (about 17 MB) in a random order across all the
  files, and shuffles them in the buffer, so a batch mixes many games, months and sources. The next
  buffer is read in the background while the GPU trains. Reading from a Windows drive in WSL runs at
  over 1M positions a second, faster than training.
- Validation is whole games held out of each file, chosen from the file's name and `--seed`, so
  adding files later doesn't change what the others hold out.
- Checkpoints are the same as `train.py`'s, so either can `--resume` the other's.
- **The reference check:** the validation loss measures how well the net fits its own training
  target, so it can't show a target that is wrong. After each epoch, the net is also scored on
  6,000 positions (3,000 Lichess, 3,000 Fishtest) whose scores are Stockfish's at 1M nodes, and the
  log shows, by the size of Stockfish's score:
  - **scale:** the median |net| / |Stockfish|;
  - **rank:** the Spearman correlation with Stockfish;
  - **sign:** how often the net has Stockfish's sign when |score| ≥ 100;
  - **calib:** grouped by the size of the *net's* score instead, the median Stockfish / net (signed).

  Grouped by Stockfish's score, any net with errors looks too big near 0 and too small at large
  scores (regression to the mean), so scale exaggerates both ends. calib is about 1.0 in every band
  for a net whose scale is right on average: below 1 the net overstates scores of that size, above 1
  it understates them. Read the net's real scale from calib, and compare scale only with another
  net's scale.

  With `--reference-compare`, the comparison network's figures are shown once at the start, and
  each epoch adds the median |net| / |comparison|. A scale well away from the comparison network's
  (the search's margins were chosen with it), or a ranking that stays below it, is a reason to stop
  the run early. The check takes a fraction of a second per epoch (`tiki_nnue/reference.py`).
  - **Why it exists:** a run on Lichess + Fishtest data with `--wdl 0.3` had normal validation
    losses but lost an SPRT by about 50 Elo. Its evals near equality were 1.5 to 1.8 times
    Stockfish's, against 1.1 for the current net. In Fishtest games (Stockfish against itself at a
    long time control), +1.5 is won 99% of the time, so the game results pulled the evals up.

#### What worked: `tiki-2026-10-26.nnue`

12 months of Lichess games between players rated 2000 or more, every position kept (650M for
training, 13M held out), trained for about 1.85 passes with a cosine learning rate schedule:

```bash
python3 training/lichess.py --download-dir /mnt/f/lichess2 --out-dir /mnt/f/lichess2/data-2000-s100 \
                            --months 2025-10:2026-09 --min-elo 2000 --sample 1.0 --workers 14
./training/run_training.sh --streaming --skip-tests --data-dir /mnt/f/lichess2/data-2000-s100 \
                           --out /mnt/f/tiki/nets/lichess2-2000-s100-cos --epochs 12 \
                           --epoch-positions 100000000 --lr-schedule cosine --lr-min 1e-5 --buffer 16000000
```

- **Training:** about 45 minutes on an RTX 3070 Laptop GPU (400-850k positions a second, slowing as
  the GPU heated up). Validation loss fell every epoch, to 0.022483 at epoch 12, the net kept.
- **Cosine against a step drop:** the same data with `--lr-drop 9` (the rate held at 1e-3) stopped
  improving after about one pass, at 0.023473 (epoch 6), while the training loss kept falling. With
  cosine, the gap between training and validation loss closed as the rate fell (0.00117 at epoch 7,
  0.00032 at epoch 11).
- **In games:** +121.2 ± 22.7 Elo (nElo +173.4) against `tiki-2026-10-24.nnue` with the same
  binary, an SPRT [0, 5] that passed after 516 games (8+0.08, 8moves_v3).

### 4. Check a network

```bash
build/engine/app/tiki nnue-eval nets/tiki-20.nnue "<fen>"
```

This prints the evaluation from the side to move's point of view. The engine searches with the
network named by `TIKI_EVALFILE` (or the `EvalFile` UCI option), or the one built in:

```bash
TIKI_EVALFILE=nets/tiki-20.nnue build/engine/app/tiki bench
```

`tiki datagen` searches with it too, so self-play data then comes from tiki's own net.

`nnue_average.py` averages training checkpoints (.pt) weight by weight in float and exports one network, so
it's quantised once, optionally weighted: `python3 nnue_average.py tiki-77.pt tiki-78.pt -o out.nnue
--weights 1 3`. It only helps for nets from the same training lineage (checkpoints of one run, or fine-tunes
of the same parent); independently trained nets don't average. SPRT the result against the best of its
inputs.

`permute_net.py` reorders an exported network's first-layer inputs for speed, before it goes into `models/`.
The engine's first layer multiplies only the groups of four inputs that have a nonzero input, and the order of
the inputs is arbitrary, so this puts the inputs that are nonzero together into the same groups. It measures
them on positions from training data. The evaluation is exactly the same, so the bench must be too:

```bash
python3 permute_net.py nets/tiki-150.nnue nets/tiki-150-perm.nnue --data /mnt/f/fishtest-data/fishtest-2026-11.bin /mnt/f/lichess2/data-2000-s100-tb-s335-mapped/lichess-2026-10.bin
TIKI_EVALFILE=nets/tiki-150-perm.nnue build/engine/app/tiki bench
```

On tiki-150 the nonzero groups went from 36% to 28% (about 1% more nodes per second).

### 5. Test it in games

A lower validation loss doesn't by itself mean a stronger engine, so play the new net against the
current one. `scripts/match.bat` (Windows) and `scripts/match.sh` (Linux, WSL and macOS) run
[fastchess](https://github.com/Disservin/fastchess), downloading it and an opening book into
`tools/` the first time. Games and results go to `matches/`.

#### SPRT: the new net against the current one

The same engine on both sides, each with its own network. The test plays until it's clear whether
the new net is at least `ELO1` (default 5) Elo stronger or not stronger at all:

```bat
cd C:\Users\lewis\develop\tiki
set NEW_EVALFILE=C:\Users\lewis\develop\tiki\nnue_candidate\tiki-5.nnue
set BASE_EVALFILE=C:\Users\lewis\develop\tiki\models\tiki-2026-10-23.nnue
scripts\match.bat sprt build-windows\engine\app\tiki.exe build-windows\engine\app\tiki.exe
```

In fastchess's report:

| Field | Meaning |
|---|---|
| `Elo` | the new net's Elo difference from the base, ± the 95% margin |
| `LOS` | likelihood of superiority: the chance the new net is genuinely stronger |
| `Ptnml(0-2)` | opening pairs (each opening played with both colours) scoring 0, 0.5, 1, 1.5 and 2 points for the new net |
| `LLR` | log-likelihood ratio: the evidence so far, between "stronger" and "not stronger". It wanders up and down; the test passes at +2.94 and fails at -2.94 |

The first few hundred games' Elo is noisy and usually drifts down; go by the LLR. For example,
`tiki-5.nnue` (Lichess 2026-01 to 2026-05) passed against `tiki-2026-10-23.nnue` after 1,690 games
at +33.6 ± 12.3 Elo.

#### Gauntlet: tiki against other engines

A fixed number of games against each engine (UCI only), for an Elo difference against engines with
a known rating:

```bat
set TIKI_EVALFILE=C:\Users\lewis\develop\tiki\nnue_candidate\tiki-5.nnue
set GAMES=400
scripts\match.bat gauntlet build-windows\engine\app\tiki.exe C:\Users\lewis\Downloads\arena_3.5.1\Engines\AnMon\AnMon_5.75.exe
```

- **Pick opponents tiki scores 25-75% against.** Above about 90% the Elo can't be measured: tiki
  scored 97.75% against AnMon 5.75, which only says it's at least about 450 Elo stronger.
- **Average several opponents.** A single opponent can skew the result by 50 Elo or more.
- **Rating lists use longer time controls.** At 8+0.08, a modern engine gains more over an older
  one than at a list's time control, so treat a rating from these games as approximate.
- **Quieter output:** some engines make fastchess print warnings for every move (`PV continues
  after threefold repetition`, for one). To hide them, pipe the output through:

  ```bat
  scripts\match.bat gauntlet ... | findstr /v /b /c:"Warning;" /c:"Info;" /c:"Position;" /c:"Moves;"
  ```

#### Why tiki loses a match

`analyse_games.py` (the interface's **Analyse games** stage) looks at a match's games for where tiki went
wrong. A referee engine (Stockfish) scores every position of each game examined as tiki's expected score,
and the turning point is tiki's move that dropped it the most. Each one is then tallied:

- **Kind:** a loss, or a missed win: a game tiki drew or lost after the referee had it winning (expected
  score at least 0.8), whose turning point is the costliest move after that. Which games are examined is a
  choice. The default, **lost pairs**, takes the losses and missed wins only in the openings tiki scored
  under half in over both colours (both games of an opening share a Round): with an unbalanced book like
  UHO, losing the bad side of an opening that tiki then wins with the other colour says little. The others
  are losses and missed wins in every opening, losses only, or every game.
- **Phase:** opening (move 15 or earlier), endgame (at most 4 pieces besides kings and pawns), middlegame.
- **Cause:** tiki searches the position again, afresh, with the game's moves before it so repetitions
  count; a move that recovers at least half the drop (scored by the referee) solves it. First to the depth
  it reached in the game (Hash 16, as in the matches): if that solves it, the game's search went wrong for
  reasons of its own, such as what earlier moves left in the TT and histories or timing under load
  (**unreproduced**). Then for the search time (10 s by default): if only that solves it, more depth would
  have found it (**depth**); if neither does, the evaluation misled it (**eval**). A drop under 0.15 has no
  clear mistake (**gradual**).
- **Competitor** (optional): the opponent searches the same position for the same time. A turning point it
  solves where tiki doesn't is a concrete gap.

```bash
cd training
python3 analyse_games.py --pgn ../matches/gauntlet-20261114-100723.pgn --referee /path/to/stockfish     --tiki ../matches/bin/tiki.exe --opponent "/path/to/Leorik-3.2.1.exe" --out ../matches/leorik-analysis
```

It writes `positions.csv` (one row per game: the move, the drop, the phase and cause, tiki's and the
competitor's moves, the FEN) and `summary.json` after every game, so a run can be read while it goes. The
interface shows the tally, with another analysis beside it (**Compare with**, say the same build against
Eleanor), and the costliest turning points. A game takes about the scan (0.1 s a position) plus up to
two searches; with 3 workers a 300-game gauntlet's 60 or so losses and missed wins take 10-20 minutes.
Windows engines run from WSL as they are.

#### Settings

Set these in the environment first (`set NAME=value` in `cmd`, `NAME=value` before the command in
bash):

| Setting | Default | |
|---|---|---|
| `TC` | `8+0.08` | time control, seconds + increment |
| `CONCURRENCY` | physical cores - 1 | games at once |
| `HASH`, `THREADS` | 16, 1 | UCI options for every engine |
| `BOOK` | `tools/books/8moves_v3.pgn` | openings (`.epd` or `.pgn`) |
| `GAMES` | 200 | gauntlet: games against each engine |
| `ELO0`, `ELO1` | 0, 5 | SPRT bounds (normalized Elo) |
| `MAX_GAMES` | 20000 | SPRT: stop here if it's still undecided |
| `TIKI_EVALFILE` | the last network in `models/` by name | network for every tiki |
| `NEW_EVALFILE`, `BASE_EVALFILE` | | SPRT: a network for one side |

**Keep the machine otherwise idle**, or lower `CONCURRENCY`. At 8+0.08 a move gets a few tenths of
a second, and a busy machine (a data conversion running in WSL, say) makes engines lose on time for
reasons that have nothing to do with the network.

### 6. Promote it

Copy a net that passed its SPRT into `models/` with a dated name that sorts after the others, e.g.
`models/tiki-2026-10-24.nnue`. Embedded builds (`TIKI_EMBED_NETWORK`), the release workflow and
`match.bat` / `match.sh` all take the last network in `models/` by name. Keep the previous one as
the baseline for the next candidate.

### Tests

```bash
cd training
TIKI_APP=../build/engine/app/tiki python3 -m unittest discover -s tests
```

| Test | Checks |
|---|---|
| `test_features.py` | known indices (the same values the C tests use), range, uniqueness, and colour-flip and mirror symmetry |
| `test_model.py` | colour symmetry of the float model; converting white-relative scores to the side to move; the 32 output buckets (piece count, queens, from a FEN and from the trainer's features); each bucket using only its own layer stack; every bucket starting the same; the hidden layer as own plus shared, by hand; clipping the hidden weights' sums to int8; the file round trip (dtypes too) and rejecting older versions; the integer eval exactly the float model's on the quantised weights once the hidden inputs are rounded as the engine rounds them; the uint8 / int16 limits the engine's SIMD relies on; a small training run reducing the loss and training the buckets' own layers; `--loss-power` (2 is the MSE, other powers, a finite gradient at 0, rejecting powers below 1) and the validation MSE logged beside it; the factoriser: starting as the plain net, each feature adding its shared row, evaluating and exporting exactly as the folded plain net, clipping the sums, training the shared rows, and resuming only with the same setting |
| `test_threats.py` | the threat features: their count (59,808), every index distinct and in range, kings, pawn victims, sliders stopping at the first piece, same-type pairs counted once, colour-flip and mirror symmetry, at most 240 active, the batch version matching the reference (fixed positions and 300 from random games); a threat model with zero rows matching the plain one, its rows training, clipping, and the version 10 file round trip and integer evaluation |
| `test_cross_check.py` | exports random networks (with and without the factoriser, and with threat features) and checks that `tiki nnue-eval` gives exactly `quantised_eval()`, on fixed positions covering each queen combination and on 150 positions from random games (most of the 32 buckets); skipped unless `TIKI_APP` is set. Run it against a SIMD build and a plain C one (`-DTIKI_ARCH=general-64`) |
| `test_data.py` | the batch features computed from binary records match `parse_line` and `collate`, including on positions from random games; converting text to binary (blank lines, CRLF, a missing final newline, any number of workers) and loading the result; rejecting files that aren't binary data or are truncated |
| `test_lichess.py` | converts a small `.pgn.zst` built in the test: only analysed games are parsed; the quiet-position, mate-score, opening, Elo, score and sample filters; the output reads back in the trainer, and the binary output is the text output encoded. Skipped without `python-chess` or `zstandard` |
| `test_lichess_download.py` | retrying failed downloads with longer pauses, giving up after the retries, not retrying an unpublished month; counting a partial download towards the space needed |
| `test_stream.py` | training and validation cover every record of every file once, and validation stays the same when files are added; a pass yields every training record once, mixed across files, and the next pass reorders them; epochs of a fixed number of batches, and the validation limit; a small `train_streaming.py` run that trains and exports |
| `test_lc0.py` | lc0 records built as lc0 encodes them decode to the real position's features, for either side to move; the policy move table against lc0's published one; the quiet-position filter (captures, en passant, promotions, check) and the other filters; rejecting records that aren't positions or V6; scores on the trainer's scale; downloading, resuming, and a server that ignores the resume request |
| `test_score_scale.py` | fitting the scale recovers a known one; sampling across files in proportion to their sizes |
| `test_pipeline.py` | `tui.py`'s stages (`pipeline.py`): month ranges; Windows paths to WSL paths and back; each stage's commands from the settings; Prepare doing only the months that are missing; Train refusing to overwrite a run, and resuming from the last checkpoint; jobs running their steps in order, stopping at a failure, skipping outputs that exist, and reporting after a stop; reading progress from a job's log and from `train.log`; a run's losses by epoch from `train.log` (a new run or a resume in the same directory replacing the old epochs); the braille chart (`chart.py`: size, axis labels, a fixed x range, no data); the Analyse stage's command (its output beside the PGN by default, the competitor and limit only when set, required fields) and reading `summary.json`; and a headless run of the interface, its training graphs and analysis tally (skipped without `textual`). Runs on Linux and on Windows (jobs in WSL) |
| `test_analyse_games.py` | `analyse_games.py` without engines: tiki's colour and result; which games each scope examines, and reading them from a PGN (games without tiki left out, the limit); the turning point (only tiki's moves, a missed win's after it was first winning, draws only with every game); depth, eval and gradual; the phases; tiki's depth from fastchess's comments; the summary's counts, what the competitor solved, and the costliest turning points |
| `test_rescale.py` | rounding and clamping; files on different scales all fit 400 afterwards with only their scores changed; `.part` files left out; existing outputs skipped, the source never overwritten; `--fit-only` writes nothing |

### Next steps

- **lc0 data:** train on lc0's data alone and mixed with Lichess's, and SPRT each against the
  current net.
- **Data:**
  - multi-threaded datagen, writing the binary format directly;
  - a node limit instead of a depth limit.
- **Loss power 2.5** (Stockfish's exponent, `--loss-power 2.5`) against 2, on the same data: compare by SPRT,
  as the validation loss of a different power isn't comparable.
- **Bigger nets:** the second hidden layer and a 768 accumulator (format version 9) are in; 1024 once there is
  more data.
