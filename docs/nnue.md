# The network

tiki evaluates positions with an NNUE ("efficiently updatable neural network"): a network whose first and largest
layer is updated move by move rather than recomputed, so an evaluation costs a few hundred nanoseconds. This page
describes network format version 9, and the threat features version 11 adds to it: what it computes, how the engine computes it in integers, and why it's built
this way. Training is at the end, and in more detail in [training/README.md](../training/README.md).

![The version 9 network](img/nnue-architecture.png)

```text
HalfKAv2_hm (22528) -> 768 per side -> pairwise -> concat (768) -> 16 -> [CReLU, SqrCReLU] (32) -> 32
    -> [CReLU, SqrCReLU] (64) -> 1 over all 96 activations, + first layer sums 14 - 15 (skip)
                                                   \__ one of 32 layer stacks: piece count x queens __/
```

`models/tiki-2026-12-29.nnue` is version 11: version 9 with [threat features](#threat-features) as further inputs. `tiki-2026-12-20.nnue`, `tiki-2026-12-14.nnue`, `tiki-2026-12-06.nnue` and `tiki-2026-11-29.nnue` are version 9. The networks up to `tiki-2026-11-21.nnue` are version 6 (512 per
side, one hidden layer: 512 -> 16 -> CReLU -> 1) or older and need an engine from before version 9; versions 7 and 8 were the same layer
stack as 9 with PawnPairs features, 512 wide (not released). Builds that embed a network pass over every version
this engine does not read (CMake reads each file's version).

The examples and figures on this page come from a checkpoint of the first version 9 training run (epoch 25 of
150, so not a finished network), and every number in them is the engine's own: the worked example below was
recomputed in Python from the network file and matches `tiki nnue-eval` exactly on all 33 positions of the game
used.

## At a glance

| Part | Size | Parameters | Stored as |
|---|---|---|---|
| Inputs (HalfKAv2_hm) | 22,528 per side, about 30 active | – | – |
| Feature transformer (accumulator) | 768 per side | 17,302,272 | int16 |
| Pairwise products | 2 × 384 = 768 | – | uint8 |
| Layer stacks | 32, one used per position | 479,776 in all (14,993 each) | int8 / int16 / int32 |
| First hidden layer | 768 -> 16 | | int8 weights (two rows int16) |
| Second hidden layer | 32 -> 32 | | int8 weights |
| Output | 96 -> 1, plus the skip | | int16 weights |

The file is 35.1 MB, almost all of it the feature transformer. Per evaluation the engine touches one 768-wide
accumulator per side and one layer stack of about 15,000 weights.

## Inputs: HalfKAv2_hm

Every piece on the board is one input feature, seen twice: once from each side's point of view (its
*perspective*). For a perspective, a piece's feature number is

$$\text{feature} = 704 \cdot \text{king bucket} + 64 \cdot \text{kind} + \text{square}$$

- **Orientation.** Squares are seen from the perspective's side: as they are for White, with the ranks flipped
  for Black (tiki's square index has a8 = 0, so flipping is `sq ^ 56`). Both sides therefore see "their" pieces
  coming up the board, and one set of weights serves both.
- **Horizontal mirror ("_hm").** If the perspective's king is on files e-h, every square is mirrored (`sq ^ 7`)
  so that the king is always on files a-d. Chess is nearly symmetric left to right, so this halves the king
  positions the network has to learn without losing much: castling rights aren't inputs anyway.
- **King bucket.** The (oriented, mirrored) king square, 32 possibilities: the rank times 4 plus the file.
  Every feature is specific to where its own side's king stands, which is how the network learns king safety
  and piece placement relative to the king.

  ![King buckets](img/nnue-king-buckets.png)

- **Kind.** 11 piece kinds: own and enemy pawn, knight, bishop, rook and queen (`type * 2 + (colour !=
  perspective)`), and one kind shared by both kings ("A" in HalfKA: the enemy king is an input too, but needs no
  kind of its own, since the two kings are told apart by where the perspective's king bucket says it is).

That makes 32 buckets × 11 kinds × 64 squares = 22,528 features per perspective, of which a position has one
per piece, at most 32.

**An example.** Morphy's Opera Game (Paris, 1858), after 9...b5, White to move:

![After 9...b5](img/nnue-example.svg)

| Piece | Square | White's feature | Black's feature |
|---|---|---|---|
| K | e1 | 22,523 | 22,467 |
| Q | b3 | 22,382 | 22,422 |
| R | a1 | 22,271 | 22,279 |
| N | c3 | 21,997 | 22,037 |
| P | e4 | 21,859 | 21,915 |
| k | e8 | 22,467 | 22,523 |
| q | e7 | 22,411 | 22,387 |
| n | f6 | 22,034 | 21,994 |
| p | b5 | 21,918 | 21,862 |

(9 of the 28 pieces.) Both kings are on the e-file, so both perspectives are mirrored and both kings are in
bucket 31 (their own first rank, file d after mirroring): 31 × 704 = 21,824, and every feature of this position
lies between 21,824 and 22,527. White's king is kind 10 on mirrored square d1 (59): 21,824 + 640 + 59 = 22,523.
From Black's side the same king is the enemy king, still kind 10, on a square flipped and mirrored to d8 (3):
22,467. The position is nearly symmetric, and the table shows it: White's pawn on e4 is feature 21,859 for
White, and Black's pawn on e5 is the same 21,859 for Black (each is its own side's pawn on the fourth rank in
front of the king), while each is 21,915 for the other side.

## The accumulator

The first layer is a linear map from the 22,528 features to 768 values, computed for each perspective:

$$a = b + \sum_{f \in \text{active}} W_f$$

where $W_f$ is feature $f$'s row of 768 weights and $b$ the bias. With about 30 active features out of 22,528
this is a sum of about 30 rows, never a matrix product, and that is the "efficiently updatable" part: a move
changes only a few features, so the accumulator is updated by adding and subtracting a few rows rather than
summing them all again.

![10.Nxb5](img/nnue-incremental.svg)

**A normal move.** 10.Nxb5 (above) removes White's knight from c3, adds it on b5 and removes Black's pawn from
b5. For each perspective that is one row added and two subtracted: 3 × 768 int16 additions, a few dozen
SIMD instructions. Castling changes four features (king and rook, each moved), a capture three, a promotion
two or three; nothing changes more than four.

**A king move.** When a side's king moves, every one of *its* features changes, because they all depend on its
king bucket (and the mirror, if the king crosses between files d and e). 12.O-O-O below moves White's king from
e1 (mirrored: d1, bucket 31) to c1 (bucket 30), so White's accumulator is rebuilt; Black's only changes for the
king's and rook's two squares each, an ordinary update.

![12.O-O-O](img/nnue-king-move.svg)

The engine makes the refresh cheap with a **refresh cache** (often called a Finny table): for each perspective
and king square it keeps the accumulator it last computed there and the pieces it was computed from. A refresh
starts from that and applies only the pieces that differ, usually a few, rather than adding up to 32 rows.

**Lazily.** The search makes and unmakes far more moves than it evaluates (illegal moves, pruned moves), so
making a move only records which features it adds and removes. When a position is evaluated, each perspective
walks back to the nearest computed accumulator on the search path and applies the changes forward; if that
side's king moved on the way, it refreshes through the cache and fills in the positions back to the king move,
so the next evaluation below it needn't refresh again. A null move changes no pieces and records nothing.

The accumulator is int16 at scale QA = 255 (1.0 is 255). Training clips the weights to ±1.98, so 32 features plus
the bias can't overflow int16 (33 × 1.98 × 255 < 32,767), and the engine never needs to widen.

## Pairwise products

Each perspective's 768 values become 384 inputs to the hidden layer: the first half times the second, each
clamped to 0..1,

$$p_i = \text{clamp}(a_i, 0, 1) \cdot \text{clamp}(a_{i+384}, 0, 1), \qquad i < 384$$

The side to move's 384 come first, then the other side's: the network always sees the position from the side
whose turn it is, and the layer stacks know which half is which.

![Activations](img/nnue-activations.png)

The product is a smooth, square-like activation (like SCReLU's $\text{clamp}(x)^2$, but over two values), and it
halves the next layer's inputs: 768 accumulator values per side cost 384 inputs. It is also zero whenever either
value is, so most inputs are zero: over 20,000 training positions only 8.6% of the 768 are non-zero (quartiles
7.7%, 8.5%, 9.2%).

![Sparsity](img/nnue-sparsity.png)

In integers: with $x, y$ the clamped values (0..255), $p = (x \cdot y + 256) \gg 9$, 0..127, rounded. One
SIMD instruction does it: `pmulhrsw` of $x \ll 6$ and $y$ gives $(64xy + 2^{14}) \gg 15$, the same thing, and the
results pack to uint8 exactly. Most products are 0 (about 11% of the inputs are nonzero during a search), so
the first layer only reads the weights of groups of four inputs with a nonzero input: a compare of eight groups
at a time gives a mask, and a table turns the mask into the groups' indices. The order of the inputs doesn't
matter to the result, so `training/permute_net.py` reorders a trained network to put inputs that are nonzero
together into the same groups (on tiki-150, 28% of the groups are nonzero instead of 36%).

## Layer stacks

Everything after the accumulator exists 32 times, and each position uses one of these *layer stacks*, chosen by

$$\text{bucket} = 4 \cdot \left\lfloor \frac{\text{pieces} - 2}{4} \right\rfloor + 2 \cdot [\text{side to move has a queen}] + [\text{the other side has a queen}]$$

with the pieces counted including the kings (2-5 pieces is 0 ... 30-32 is 7), as Stockfish's SFNNv18 does. Both
perspectives share the accumulator; only the reading of it depends on the stage of the game and the queens. In
the example above, 28 pieces and both queens: 4 × 6 + 2 + 1 = bucket 27.

![Layer stack usage](img/nnue-buckets.png)

The training data covers the stacks very unevenly: positions without queens below 18 pieces and with both queens
above it are most of the data, and the one-queen stacks are rare. So each stack's first layer is trained as its
own layer *plus* one shared by all 32, folded together on export: a rare stack starts from what the common ones
learnt and only learns its difference.

## Hidden layers, activations and the output

For the chosen stack $b$, with $p$ the 768 pairwise inputs:

$$h_0 = W_1^{(b)} p + b_1^{(b)} \qquad (16)$$
$$a_0 = \text{CReLU}(h_0) \mathbin{\|} \text{SqrCReLU}(h_0) \qquad (32)$$
$$h_1 = W_2^{(b)} a_0 + b_2^{(b)} \qquad (32)$$
$$a_1 = \text{CReLU}(h_1) \mathbin{\|} \text{SqrCReLU}(h_1) \qquad (64)$$
$$y = w_3^{(b)} \cdot (a_0 \mathbin{\|} a_1) + b_3^{(b)} + h_0[14] - h_0[15], \qquad \text{eval} = 400 \, y \ \text{cp}$$

with $\text{CReLU}(x) = \text{clamp}(x, 0, 1)$ and $\text{SqrCReLU}(x) = \text{clamp}(x, 0, 1)^2 \cdot 127/128$ (the
127/128 is what the engine's integer square gives at the top of its range).

- **Both activations.** Each hidden sum is passed on twice, clamped and squared-and-clamped, so the next layer
  gets a linear and a curved version of every feature for free. This and the rest of the stack are the same
  shape as Stockfish's layers after its first, with a 16-wide first layer.
- **The output reads every layer.** The 96 output weights see the first layer's 32 activations as well as the
  second's 64, so the second layer only has to add what the first can't express.
- **The skip.** Two of the first layer's 16 sums, 14 and 15, also go straight to the output, as a difference
  and unclamped. They give the network a linear path from the inputs to the evaluation that no clamp can
  saturate, which is where large advantages (a piece up, a won ending) are carried; the activations then shape
  the rest. In the example below the skip contributes +275 cp and the activations −147.

## Quantisation

The engine computes everything in integers, at these scales:

| Value | Type | Scale (1.0 =) | Notes |
|---|---|---|---|
| Accumulator | int16 | QA = 255 | weights clipped to ±1.98 in training |
| Pairwise inputs | uint8 | QI = 127 | $(xy + 256) \gg 9$ |
| First and second layer weights | int8 | QW = 64 | clipped to ±127/64 |
| Skip rows (14, 15) | int16 | QS = 1024 | 16 times finer, back to QH by $(s + 8) \gg 4$ |
| Hidden sums and biases | int32 | QH = 8128 | QI × QW |
| Activations | uint8 | QU = 127 | CReLU $(x + 32) \gg 6$, SqrCReLU $(x^2 + 2^{18}) \gg 19$ |
| Output weights | int16 | QO = 2048 | bias at QU × QO |

and the evaluation is

$$\text{eval} = \frac{(\text{out} \cdot 64 + \text{skip} \cdot \text{QO}) \cdot 400}{\text{QH} \cdot \text{QO}}$$

in int64, truncated, where out is the output layer's integer sum and skip = $h_0[14] - h_0[15]$.

- **Rounded, not floored.** Stockfish floors the pairwise products and the activations. Here the skip passes two
  first-layer sums to the output unclamped, so a floor's bias there goes straight into the evaluation; on a first
  test network flooring gave a quantisation error of 13.7 cp (standard deviation, float model against engine
  over 6,000 positions), rounding 4.8 cp. The version 6 networks were at 4.4-5.1.
- **The skip rows at int16.** Their weights are small and feed the output directly, and at int8 they were the
  largest single quantisation error. In memory each is split into an int8 part, summed with the rest of the
  first layer for free, and a residual of −8..7 in a short second pass, which together give the int16 sum
  exactly.
- **Deterministic.** Every build, at every CPU level (SSE, AVX2, AVX-512, VNNI or scalar), gives the same
  evaluation, so `bench` is the same everywhere. The products can't saturate: `maddubs` adds pairs of
  127 × 128 at most into int16, and VNNI's `vpdpbusd` sums into int32 directly.

The SIMD layout follows from the sizes: the first layer's weights are stored in groups of four inputs × 16
units (64 bytes), so one broadcast of four inputs and one `vpdpbusd` (or `maddubs` + `madd`) adds them to all 16
sums at once, with no horizontal additions; the accumulator is processed in tiles of registers (12 with AVX-512)
so adds and subtracts stay in registers.

## A forward pass, step by step

The position after 9...b5 again (White to move), through the epoch-25 checkpoint:

1. **Bucket.** 28 pieces, both sides have queens: bucket 27.
2. **Accumulators.** 28 rows plus the bias, per perspective. White's values range from −4,790 to 2,687
   (−18.8 to 10.5 at 1.0 = 255): most are far outside 0..1 and clamp to 0 or 1 in the next step.
3. **Pairwise.** 80 of the 768 inputs are non-zero (10.4%).
4. **First layer.** 16 sums at QH = 8128: 8,474, −26,620, 18,992, −2,264, 23,434, −2,148, 23,445, −11,191,
   −24,827, −4,584, −32,697, 5,371, −27,950, 9,991, **7,901**, **2,308**. Eight are positive, so 16 of the 32
   activations are non-zero (a sum above 1.0, like 18,992, gives 127 and 126, the tops of the two activations).
5. **Second layer.** 32 sums, 6 of them positive.
6. **Output.** The 96 activations give out = −95,797: −95,797 × 400 / (127 × 2048) = **−147.3 cp**.
7. **Skip.** 7,901 − 2,308 = 5,593: 5,593 × 400 / 8128 = **+275.2 cp**.
8. **Evaluation.** −147.3 + 275.2 = 127.9, truncated: **+127 cp** for White, the side to move.

## What one evaluation sees

The network evaluates a position as it stands; finding tactics is the search's job. Through the same game, the
evaluation alone (no search) at every position:

![The Opera Game, static evaluation](img/nnue-opera-eval.png)

Through the opening it gives White a steady 70-160 cp. Where material is in flight it reads the position as it
stands: +396 after 10.Nxb5 (a pawn up, before ...cxb5 recaptures the knight), +928 after 13.Rxd7 (the rook has
just taken a knight; ...Rxd7 takes it back), and −889 after 16...Nxb8 (a queen down), one move before 17.Rd8#
mates. The search sees these
through, which is why the engine never uses this number without searching first.

## Speed

The `BM_Evaluate` micro-benchmark (one evaluation of its position 3, minimum wall time over interleaved runs)
takes about 416 ns on x86-64-bmi2 and 267 ns on x86-64-vnni512, against 345 / 221 ns for the version 6 layers
at the same 768 width: the second hidden layer, both activations and the skip cost about 70 ns and 45 ns. The
wider feature transformer (768 against 512) costs about 5% of nodes per second on bmi2 and 10% on vnni512.

## The file

Little endian, version 9:

```text
char  magic[8] = "TIKINNUE"
u32   version (9), inputs (22528), hidden (768)
i16   ft_weights[22528][768], ft_bias[768]
i8    l1_weights[32][16][768]     per stack and unit, the side to move's inputs first (rows 14, 15 zero)
i32   l1_bias[32][16]
i16   skip_weights[32][2][768]    units 14 and 15 at QS
i8    l2_weights[32][32][32]
i32   l2_bias[32][32]
i16   out_weights[32][96]
i32   out_bias[32]
```

Version 11 is version 9 with threat features (`nnue.h` defines them): the header has `u32 threat_inputs (59808)` and
`u32 threat_width (256)` after `hidden`, and `i8 threat_weights[59808][256]` (at QA) follow `ft_bias`. The file is
50.5 MB. (Version 10 had threat rows of the full 768 and isn't read.)

## Threat features

A threat is a piece that attacks a square and the piece standing on it: which piece attacks which, from where to
where, of either colour. Kings neither attack nor count as attacked here. There are 59,808 of them per perspective, at
most 240 active at once.

They are added to 256 of the accumulator's 768 values, the first 128 pairs. The engine keeps their part in a second
int16 accumulator, updated a move at a time from each move's threat changes (found from the move's pieces and the lines
through their squares when an evaluation first needs them), and adds it to the piece features' accumulator,
saturating, as the pairwise inputs are read. Everything after that is the same as in version 9.

Threat features are a well-known idea, and this is tiki's own implementation of it. The inputs are the same as in
other engines, but a threat's row covers only a third of the accumulator rather than all of it. The narrower row makes a
changed threat cheaper to add or subtract and the weights smaller in the cache (15.3 MB); the other 256 pairs see only
the pieces. Pawns attacking or defending pawns aren't among the threats: the network has those from the piece features.

Tiki's threat features cost about a fifth of the nodes per second (0.79 of `tiki-2026-12-20.nnue`'s on x86-64-vnni512, `bench 14`). The
`x86-64-avx512icl` build finds the threat changes faster and is about 6% quicker with this network than vnni512.

The engine side is `engine/core/src/nnue/` (`nnue.h` defines the features, quantisation and file format), the
trainer's `training/tiki_nnue/` (`model.py` the float network, `export.py` the quantisation). The trainer's
tests check that both compute the same features and the same integer evaluation.

## The current network

`models/tiki-2026-12-29.nnue` (format version 11) is the first network with threat features, trained from scratch:

- 20.34B positions from public game data: Lichess games between players rated 2000+ (2023-01 to 2026-11, relabelled and
  rescaled, with exact scores where the tablebases hold the position), decisive positions (0.1%) and public engine games
  (2025-01 to 2026-11, 88% of the total);
- 200 epochs of 170M positions (1.7 passes), learning rate 1e-3 falling to 1e-5 (cosine), `--wdl 0`, loss power 2, with
  the factoriser. Epoch 200 was the best, validation 0.002701, against 0.002946 for `tiki-2026-11-29.nnue` on the same
  positions;
- then fine-tuned on tiki's own self-play positions only, 39.0M of them, relabelled: 3 epochs of 40M, learning rate 1e-4
  falling to 1e-6. Validation 0.002441, 0.002413, 0.002410, against 0.002606 for the same fine-tune of the version 9
  network. Epoch 3 is the network, reordered by `training/py/permute_net.py` (nonzero groups 35% to 26%).

`tiki-2026-12-20.nnue` (format version 9) is `tiki-2026-11-29.nnue` (below; epoch 150, before its neurons
were reordered) fine-tuned on tiki's own self-play positions **only**, without the data 11-29 was trained on:

- 20.26M positions from `tiki datagen` games (110 files; depth 12, UHO openings), relabelled, with exact
  scores for the positions the tablebases hold, split by whole game
  (`training/split_datagen.py`) into 13.45M general and 6.40M middlegame positions (drawn in those proportions)
  and 410k held out; the trainer holds out a further 2% of games for its validation loss.
- 3 epochs of 20M positions (about 3 passes), learning rate 1e-4 falling to 1e-6 (cosine), `--wdl 0`, loss
  power 2. The validation loss was still falling at epoch 3 (0.002849, 0.002823, 0.002818); epoch 3 is the
  network, reordered by `training/permute_net.py` (nonzero groups 36% to 28%).

In an SPRT [0, 5] at
8+0.08 (UHO openings) it beat `tiki-2026-12-14.nnue` by **+31.1 ± 10.3 Elo** (1,402 games, both sides the same
engine, both networks reordered). The self-play positions all start from UHO openings, so the release check
against v0.0.9 uses balanced openings (8moves_v3) at 40/20. It hasn't played gauntlets yet; the
[README](../README.md#strength)'s are 11-29's.

`tiki-2026-12-14.nnue` (format version 9) is the same fine-tune as `tiki-2026-12-06.nnue` (below), with the
same settings and shares, from more self-play positions: 11.7M from `tiki datagen` (49 files) where 12-06 had
6.59M, scored and split the same way. Epoch 10, reordered by `training/permute_net.py` (nonzero groups 36% to
28%). In an SPRT [0, 5] at
8+0.08 it beat `tiki-2026-12-06.nnue` by **+14.2 ± 6.9 Elo** (3,202 games, both sides the same engine, both
networks reordered).

`tiki-2026-12-06.nnue` (format version 9) is `tiki-2026-11-29.nnue` (below; epoch 150, before its neurons
were reordered) fine-tuned with tiki's own self-play positions mixed in:

- 6.46M positions from `tiki datagen` games (depth 12, UHO openings), relabelled, with exact scores for the positions with 6 or fewer pieces the tablebases hold, split by
  whole game (`training/split_datagen.py`) into 4.37M general positions, 2.09M middlegame positions (non-pawn
  material 20+ and a score of at least 100) and 134k for validation;
- each of the two sets is 25% of the positions drawn (`--share`), the rest from 11-29's three sources below.

10 epochs of 30M positions, learning rate 1e-4 falling to 1e-6 (cosine), `--wdl 0`, loss power 2, epoch 10 is
the network, reordered by `training/permute_net.py` (nonzero groups 36% to 28%, about 1% fewer cycles). In an SPRT
[0, 5] at 8+0.08 it beat the same fine-tune without the datagen positions by **+11.0 ± 6.0 Elo** (4,516 games,
both sides the same engine, neither network reordered). 

`tiki-2026-11-29.nnue` (format version 9): 16.98B positions from public game data:

- 46 months of Lichess games (2023-01 to 2026-10) between players rated 2000+, Syzygy-corrected, each month
  rescaled to the same scale (`s` 335), and relabelled;
- the decisive positions of Lichess games from 2026-05 to 2026-10 (about 0.1%), scored 3000 and, with 6 pieces or
  fewer, set to the tablebase result;
- public engine games from 2025-06 to 2026-11, about six positions in seven, since positions are sampled uniformly.

Trained on the evaluations only (`--wdl 0`), with the factoriser, 150 epochs of 170M positions with a cosine
learning rate schedule and loss power 2; epoch 150 is the network (validation 0.003038), with the accumulator's
neurons then reordered by `training/permute_net.py` so the first hidden layer skips more zeros (the evaluation is
unchanged). At 100k nodes per move it beat the previous network by +30.3 ± 13.6 Elo (1,000 games), but it costs
about 12-13% in nodes per second, and an SPRT at 8+0.08 was stopped at +8.7 ± 14.7 after 800 games. In
gauntlets at 40+0.4 it scored +38 ± 23 against Eleanor 4.1 and +157 ± 21 against Leorik 3.2.1 (300 games each;
see the [README](../README.md#strength)).

Before it, `tiki-2026-11-21.nnue` (format version 6, 512 per side) was trained on the same kinds of data before
the Lichess relabelling (9.98B positions, engine games from 2026 only), also with `--wdl 0`: 100 epochs of 100M
positions, epoch 97 (validation 0.003057, on a different validation set). `tiki-2026-11-14.nnue` (version 6) used
2.34B positions from the same 46 months of Lichess games only, labelled with Lichess's evaluations (70%)
and the game results (30%), 100 epochs of 100M positions, epoch 95 (validation 0.020901). In gauntlets at 8+0.08
it scored +24 ± 25 against Eleanor 4.1 and +108 ± 27 against Leorik 3.2.1 (300 games each).

Before those, `tiki-2026-11-13.nnue` was the first network of this architecture (`tiki-2026-11-08.nnue`, 1.95B
positions from 38 months, 2023-09 to 2026-10, epoch 78 of 80, validation 0.021003 against 0.021329 for the
best epoch of the previous architecture on the same data) exported again with the finer output scale.
`tiki-2026-11-08.nnue` beat the previous network (`tiki-2026-11-07.nnue`: the same data, the version 2 architecture, 65 epochs) by
**+18.3 ± 8.3 Elo** (SPRT [0, 5] passed, 2,722 games at 8+0.08), although it searches about 6% fewer nodes per
second (that SPRT's builds were AVX2, without VNNI). Before it, `tiki-2026-11-07.nnue` had beaten
`tiki-2026-11-06.nnue` (1.71B positions, 2024-01 to 2026-09, no relabelling, rescaling or factoriser) by
+13.1 ± 6.8, which had beaten the one before it (1.1B positions, 2025-01 to 2026-09) by +24 ± 12.

## Training

[`training/README.md`](../training/README.md) has the details. In short:

```bash
python3 training/lichess_download.py --download-dir <dir> --months 2024-01:2026-09     # Lichess monthly dumps
training/lichess_convert/lichess_convert --min-elo 2000 <month>.pgn.zst <month>.bin
training/syzygy_relabel/syzygy_relabel --tb <tables> <data dir> <relabelled dir>
python3 training/rescale.py --scale-to 335 <relabelled dir> <rescaled dir>    # see training/README.md, "Adding a Lichess month"
python3 training/train_streaming.py --data <dirs> --out <nets> --epochs 150 --epoch-positions 170000000 \
        --hidden 768 --lr-schedule cosine --wdl 0 --loss-power 2 --factoriser
build/engine/app/tiki nnue-eval <nets>/tiki-150.nnue "<fen>"
```

- **Data sources:** Lichess's analysed games, public engine games, tiki's self-play (`tiki datagen`), and Leela
  Chess Zero's self-play (`training/lc0.py`, ODbL). A Leela-only network lost to the Lichess one, so Lichess is
  the default.
- **Syzygy relabelling:** replaces the game result of positions with 6 or fewer pieces with the tablebase result;
  about a third of them were wrong.
- **Relabelling:** Lichess's evaluations are compressed for large scores, so each period's labels are mapped onto
  one common scale.
- **Factoriser:** trains weights shared by all king buckets as well, added into each bucket on export (the network
  file is unchanged).
- **Hidden layer:** each bucket's hidden layer is trained as its own plus one shared by every bucket, folded together
  on export, so rare buckets (few pieces with queens, many pieces without) start from what the common ones learnt.
- **PSQT (removed):** a value per feature and output bucket added to the output, as Stockfish had until SFNNv17.
  Trained on the same recipe it was behind at every epoch (validation 0.021374 vs 0.021330) and -6 ± 20 Elo after
  340 games, so it was taken out (Stockfish also removed it, as worth nothing).
