# Tiki

<div align="center" style="display: flex; justify-content: center; align-items: center; gap: 20px;">
  <img src="docs/img/tiki.png" alt="Tiki logo" width="90">
</div>

A UCI chess engine in C (C23) with its own NNUE evaluation, for Linux, and Windows.

## Strength

Not on a rating list yet. Gauntlets with one thread each, UHO openings.

As of 29-Nov-26, Tiki is a little ahead of Eleanor 4.1 (3589, 80th on CCRL Blitz) and well ahead of Leorik 3.2.1.

| Opponent     | Time control (s) | Build and network                   | Games | Score | Elo       |
| ------------ | ---------------- | ----------------------------------- | ----- | ----- | --------- |
| Eleanor 4.1  | 40+0.4           | 29 Nov 2026, `tiki-2026-11-29.nnue` | 300   | 55.5% | +38 ± 23  |
| Leorik 3.2.1 | 40+0.4           | 29 Nov 2026, `tiki-2026-11-29.nnue` | 300   | 71.2% | +157 ± 21 |

## Network

```text
HalfKAv2_hm (22528) + threats (59808, to 256 of the 768) -> 768 x 2 -> pairwise products (384 x 2) -> [16 -> CReLU, SqrCReLU -> 32 -> CReLU, SqrCReLU -> 1] x 32 layer stacks
```

The accumulator's halves are multiplied pairwise into 768 inputs for two small hidden layers (the same shape as Stockfish's after its first), one of 32 layer stacks chosen by the number of pieces and which sides have a queen. Trained with tiki's own PyTorch trainer on 17B positions from public game data, including relabelled Lichess games between players rated 2000+, then fine-tuned with relabelled positions from tiki's own datagen (`tiki-2026-12-06.nnue`, +11.0 ± 6.0 Elo over the same fine-tune without them; `tiki-2026-12-14.nnue`, the same fine-tune with 11.7M of them instead of 6.6M, +14.2 ± 6.9 Elo over 12-06; `tiki-2026-12-20.nnue`, fine-tuned on 20M of them alone, +31.1 ± 10.3 Elo over 12-14). The current network, `tiki-2026-12-29.nnue`, adds threat features (which piece attacks which) and was trained from scratch on 20B positions, then fine-tuned on 39M from datagen. There's no hand-crafted evaluation.

Threat features are a well-known idea, and this is tiki's own implementation of it. The inputs are the same as in
other engines, but the network uses them differently: in Stockfish 19, for example, each one feeds the whole accumulator
(1024 wide), here only 256 of its 768 values, which makes them cheaper to update and their weights a quarter of the
size. Tiki also has no pawn-pair inputs. See [docs/nnue.md](docs/nnue.md#threat-features).

## Features

- **Search:** PVS with aspiration windows, a staged move picker, history, capture and continuation histories,
  correction history, null move, ProbCut, futility, late move and SEE pruning, late move reductions, singular
  extensions, and a shared bucketed transposition table with Lazy SMP.
- **Tablebases:** Syzygy probing in the search and at the root (through Fathom).
- **Evaluation:** NNUE with incremental, lazy accumulator updates, a refresh cache per king square, and SIMD
  code for each CPU level (SSE2 to AVX-512 VNNI).
- **Time management:** soft and hard limits, scaled by how stable the best move is and its share of the nodes.
- **Move generation:** bitboards with PEXT or magic lookups, tested against 6K+ perft positions.

Details in [docs/engine.md](docs/engine.md).

## Building

Needs CMake 3.24+ and Clang or GCC with C23 (on Windows, LLVM clang with the Visual Studio SDK).

```bash
make                                   # ./tiki, with the newest network in models/ built in
```

or, with the tests:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIKI_EMBED_NETWORK=ON
cmake --build build && (cd build && ctest -LE slow)
```

Options, Windows, and releases: [docs/building.md](docs/building.md).

## Usage

Any UCI GUI or tester can run `tiki` (`tiki.exe`) directly.

| UCI option         | Default   |                                                                                                   |
| ------------------ | --------- | ------------------------------------------------------------------------------------------------- |
| `Hash`             | 256       | transposition table, MB (1 to 65536)                                                              |
| `Threads`          | 1         | search threads (1 to 256)                                                                         |
| `Move Overhead`    | 30        | ms kept back from each move for GUI and transport delays                                          |
| `EvalFile`         | built in  | another network (`.nnue`)                                                                         |
| `SyzygyPath`       | `<empty>` | Syzygy tablebase directories, separated by `;` on Windows and `:` elsewhere                       |
| `SyzygyProbeDepth` | 1         | the depth from which the search probes positions with as many pieces as the largest tables        |
| `SyzygyProbeLimit` | 7         | probe positions with at most this many pieces (5 for tables on slow storage, such as a USB drive) |

| Command                                      |                                                                                        |
| -------------------------------------------- | -------------------------------------------------------------------------------------- |
| `tiki bench [depth]`                         | fixed benchmark: node count (a signature of the search and network) and speed          |
| `tiki datagen <file> [games] [depth] [seed]` | self-play training data: the trainer's binary format for a `.bin` file, text otherwise; options `--book`, `--random`, `--max-open`, `--max-nodes`, `--hard`, `--progress` ([training/py/README.md](training/py/README.md#self-play-tiki-datagen)) |
| `tiki nnue-eval <net> <fen>`                 | a network's evaluation of a position                                                   |
| `tiki quiet [depth]`                         | datagen's quiet test for FENs on stdin: `1` (quiet) or `0` per line, default depth 4    |

## Documentation

|                                        |                                                                                          |
| -------------------------------------- | ---------------------------------------------------------------------------------------- |
| [docs/engine.md](docs/engine.md)       | UCI, move generation, search, time management, evaluation                                |
| [docs/building.md](docs/building.md)   | build options, Windows, OpenBench's `make`, releases                                     |
| [docs/testing.md](docs/testing.md)     | bench, SPRTs and gauntlets, OpenBench and SPSA tuning                                    |
| [docs/nnue.md](docs/nnue.md)           | the network, its data and training (details in [training/app/README.md](training/app/README.md)) |
| [scripts/README.md](scripts/README.md) | the build, match and packaging scripts                                                   |

## Credits

- Maksim Korzh's Chess Engine in C (YouTube series), learning how Chess engines are built and core concepts.
- The [Lichess open database](https://database.lichess.org/) (CC0): games that tiki's network is initially
  trained on.
- [Fathom](https://github.com/jdart1/Fathom) (MIT licence) by Ronald de Man and Jon Dart, for probing
  Syzygy tablebases (`engine/third_party/fathom`).
- [Leorik](https://github.com/lithander/Leorik) by Thomas Jahn: a reference to how a modern engine is structured
  and written, studied not copied, different search and evaluation, and a benchmark opponent for tiki.
- [Stockfish](https://github.com/official-stockfish/Stockfish) by the Stockfish developers: a reference for search and
  time management ideas, the network's layers and threat features and the CPU build levels, its code studied not copied,
  and the source of the bench positions and of opening books tiki is tested with. Tiki's design differs where speed
  matters: Currently, for example, its threat features feed only 256 of the accumulator's 768 values, a part that planned pawn
  lever features will share, to limit the cost in nodes per second. Some work on-going re: using a 'big tiki' NNUE and distilling into a 'little tiki' net.
- [87flowers](https://87flowers.com/) for the blog post on
  [calculating threat features efficiently with SIMD](https://87flowers.com/threat-geometry/): tiki finds each move's
  threat changes with this technique, the board seen as rays from the changed square.

## Licence

GPL v3, see [LICENSE](LICENSE).
