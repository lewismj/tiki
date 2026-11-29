# Relabelling Lichess's scores

The Lichess training data is labelled with the Stockfish evaluations in Lichess's analysed games. Its scale is
not Stockfish 19's: small advantages are slightly overstated and large ones understated, by an amount that
depends on the size of the score. `training/label_map.py` puts every label on one engine's scale with a monotone
piecewise cubic, fitted to a sample that engine has scored itself. The commands are in
[training/README.md](../training/README.md#mapping-labels-onto-stockfishs-scale-label_mappy); this page is the
reasoning and the results.

## The problem

Fishtest's labels match Stockfish 19 at 1M nodes (0.94-1.00 of its score above 150 cp). Lichess's don't: above
150 cp they are about 0.75 of it. Lichess's evaluations come from many Stockfish versions searched to
different depths, and the records don't say which. `rescale.py` already gives every month one factor (`s` 335),
but one factor can't remove a shortfall that grows with the score, and the scale differs again between
periods (below).

A net trained on these labels learns the compressed scale for large evals, and mixing them with Fishtest's
labels gives it two scales for the same positions.

![Lichess labels against Stockfish 19 at 1M nodes, before and after mapping](img/relabel-compression.png)

The 50,000 positions are grouped by Stockfish's score into 50 groups of equal size, and each group's labels
averaged (in win probability, then back to centipawns). As converted, the labels fall away from the diagonal as
the score grows: about 600 where Stockfish says 800. Mapped, they follow it.

## What was rejected

- **Rescoring everything.** At about 5 positions a second at 1M nodes on 14 threads, 2.34B positions would
  take years.
- **Rescoring only the doubtful positions.** The idea was to find bad labels where a trained net (11-21)
  disagrees with them and rescore only those. On June 2025 (52.4M positions, 4,000 rescored, stratified by
  disagreement), Stockfish sided with the label 94-100% of the time, and the 5% of positions with the most
  disagreement held only 10.8% of the label error. The error is spread thinly over everything, so it is a
  scale problem, not a few bad labels.
- **A cheaper target.** At 100k and 200k nodes Stockfish scores large advantages 8-13% lower than at 1M
  (paired, same positions):

  | Nodes | 50-150 cp | 150-300 cp | 300-1000 cp | Best single factor |
  |---|---|---|---|---|
  | 100k / 1M | 0.98 | 0.92 | 0.87 | 1.163 |
  | 200k / 1M | 0.97 | 0.93 | 0.90 | 1.197 |
  | 1M | 1 | 1 | 1 | 1.287 |

  Mapping onto 100k nodes would leave the labels short of Fishtest's again, so the target is 1M nodes.
- **One factor.** It removes about 94% of the calibration error. A curve removes 99.9%.
- **Fitting the engine's score against the label.** Grouping positions by their label and averaging the
  engine's score pulls the map towards 0 by as much as the labels are noisy (regression to the mean): the
  positions with the largest labels include those whose label overshot, so Stockfish's average for them falls
  back. On this sample it shows at large labels, where the forward fit stretches far too little (label 1,000
  to about 1,000, against 1,500):

  ![The forward fit against the inverse fit](img/relabel-inverse.png)
- **Least-squares splines.** In the sparse tails they decreased, and a map that decreases reorders positions.

## The method

1. **Sample** 50,000 records at random over all 46 months, in proportion to each file's size (as the
   trainer's sampler sees them), and rebuild each position's FEN. The records keep no castling rights, so
   they are inferred from the king and rook squares. They also keep no en passant square or move counters.
2. **Score** each position with Stockfish 19 at 1M nodes, one thread, a fresh game each time. Mates are kept
   apart and left out of the fit, as are labels above 2,000 cp.
3. **Fit in win probability.** The trainer learns p = sigmoid(score / 400), so the fit is done in p, not
   centipawns. Positions are grouped into N equal-count buckets *by the engine's score*. In each bucket,
   the mean engine score is paired with the mean p of the labels, which averages out the labels' noise.
   Pool-adjacent-violators makes the means non-decreasing. The result is label = h(engine score), and the
   map is its inverse.
4. **Interpolate.** The candidates are a single factor, a piecewise linear table through the buckets, and a
   monotone piecewise cubic (PCHIP, `scipy.interpolate.PchipInterpolator`), each with N of 10, 25, 50, 100
   or 200. PCHIP passes through every bucket, has a continuous first derivative, never decreases where the
   buckets don't, and doesn't overshoot between them.
5. **Choose on held-out data.** Each curve is fitted on one half of the sample and measured on the other,
   then the other way round. The measure is calibration: in 50 equal-count groups by engine score, the
   squared difference between the mapped labels' mean p and the engine's mean p, averaged. A good map makes
   the labels right *on average* for a given engine score, which is what the trainer learns from them.
6. **The tails.** Beyond the range the buckets cover there are too few positions to fit. The curve ends
   where the last bucket does (about ±750-820 cp for these curves), and the 0.5% label quantiles at each end
   (about ±850-900 cp) bound it. A label beyond keeps the curve's factor at its end, so 2,000 cp is
   multiplied by the same ratio as 900. Continuing the cubic's slope instead mapped 2,000 cp to 5,377.
7. **Apply.** Every score in every file is replaced through the curve's table (one value per centipawn,
   -2,000 to 2,000, rounded), into a new folder. The pieces, result and side to move are checked unchanged.

### The maths

Scores become win probabilities as the trainer sees them:

$$p(s) = \frac{1}{1 + e^{-s/400}}$$

For positions $i$ with label $x_i$ and Stockfish score $e_i$, sort by $e_i$ and cut into $N$ buckets
$B_1, \dots, B_N$ of equal size. Each bucket gives a point

$$\bar e_k = \frac{1}{|B_k|} \sum_{i \in B_k} e_i, \qquad \bar q_k = \frac{1}{|B_k|} \sum_{i \in B_k} p(x_i)$$

the engine's average score and the labels' average win probability there. Averaging the labels within a
group of equal *engine* score is what removes their noise: the label is the engine's verdict plus noise, so
its average over a bucket estimates $h(\bar e_k)$, the label a position of that score gets on average. (Grouping
by the label instead conditions on the noise, the regression to the mean above.)

The $\bar q_k$ are made non-decreasing by pool-adjacent-violators, the weighted least-squares fit under the
order constraint:

$$\hat q = \arg\min_{q_1 \le \dots \le q_N} \sum_k |B_k| \, (q_k - \bar q_k)^2$$

and points where $\hat q$ doesn't strictly rise are dropped, so the curve can be inverted. The map is then the
interpolant $g$ through the points $(\hat q_k, \bar e_k)$, applied to the label's win probability:

$$m(x) = g\big(p(x)\big) \quad \text{for } \hat q_1 \le p(x) \le \hat q_N$$

$g$ is PCHIP (Fritsch-Carlson): a cubic between neighbouring points, with each point's slope the weighted
harmonic mean of the two secants beside it, or 0 where they differ in sign. That makes $g$ monotone wherever
the points are, continuous with a continuous first derivative, and never beyond its neighbours. Beyond the
last point at $x_e$ (each side has its own) the factor is kept:

$$m(x) = x \cdot \frac{m(x_e)}{x_e}$$

The candidates are judged on positions they weren't fitted on, by calibration over 50 equal groups $G_j$ by
engine score:

$$C = \frac{1}{50} \sum_{j=1}^{50} \Big( \frac{1}{|G_j|} \sum_{i \in G_j} p\big(m(x_i)\big) - \frac{1}{|G_j|} \sum_{i \in G_j} p(e_i) \Big)^2$$

the mean squared gap between what the mapped labels say on average and what the engine says, for positions
the engine scores alike. That is the quantity a net trained on the labels with a squared loss in $p$ inherits.

## Results

With one curve for all months, every band and every month came out right except the last nine: from
February 2026 the labels are about 7% more compressed (scale above 150 cp 0.67-0.73, against 0.74-0.79
before), in all nine months, a sharp break that is probably a change of Lichess's Stockfish version. One
curve left those months at 0.91-0.98 and the earlier ones at 1.01-1.08, so the two periods have a curve each:

| Months | Positions | Curve | Calibration (held out) | vs today's labels | Per-position error (p MSE) |
|---|---|---|---|---|---|
| 2023-01 to 2026-01 | 39,218 | PCHIP, N = 100 | 0.0000014 | 0.1% | 0.00187 -> 0.00061 |
| 2026-02 to 2026-10 | 10,521 | PCHIP, N = 50 | 0.0000049 | 0.2% | 0.00258 -> 0.00062 |

By |engine score| band, over all positions (held out):

| Band | Positions | Rank vs Stockfish | Scale before | Scale after | Error before | Error after |
|---|---|---|---|---|---|---|
| 0-50 | 16,226 | 0.902 | 1.17 | 1.03 | 0.00008 | 0.00008 |
| 50-150 | 8,769 | 0.947 | 0.97 | 1.01 | 0.00016 | 0.00024 |
| 150-300 | 5,861 | 0.929 | 0.81 | 1.00 | 0.00098 | 0.00069 |
| 300-1000 | 17,957 | 0.972 | 0.75 | 1.02 | 0.00482 | 0.00124 |

Each month's scale above 150 cp ends at 0.96-1.06, and each month ranks positions like Stockfish (0.99 over
the whole range). The remaining per-position error is noise in individual labels, which a map can't remove.
In the 50-150 band it rises a little, because that is where the curve stretches labels most for their
noise; their average there is still right.

The two curves, label -> mapped score (both sides are close to symmetric):

| Label | 20 | 50 | 100 | 200 | 300 | 500 | 750 | 900 | 1,200 | 2,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2023-01 to 2026-01 | 16 | 46 | 104 | 252 | 402 | 646 | 1,037 | 1,346 | 1,795 | 2,991 |
| 2026-02 to 2026-10 | 16 | 47 | 113 | 283 | 428 | 701 | 1,161 | 1,395 | 1,860 | 3,101 |

Labels below 50 cp shrink slightly, labels above 100 cp grow, by about 1.25 at 200 cp and 1.5 at 900 cp
(edge factors ×1.47 / ×1.50 for the early months, ×1.63 / ×1.55 for the late ones).

![The two curves as a factor, mapped score over label](img/relabel-factor.png)

As a factor the curves rise steadily from about 0.8 at 20 cp to 1.3-1.45 at 200-500 cp, then to the edge
factor where the buckets end (the vertical lines); the late months' curve lies above the early one from 50 cp
up, their extra compression. The small waves (a few percent) are bucket noise within a monotone curve. The
single factor (dotted) is right only around 200-500 cp: too large below, too small at the edges.

![Calibration before and after, in win probability](img/relabel-calibration.png)

In win probability, as the trainer sees the labels: grouped by Stockfish's score, the labels' average win
probability against Stockfish's own. As converted, the labels are too close to a draw at both ends (0.14
where Stockfish says 0.07, 0.87 where it says 0.93); mapped, every group lies on the diagonal.

For the late months the held-out measure preferred N = 200, but N = 50 to 200 were within noise of each other
(0.0000049 against 0.0000037) and with about 50 positions per bucket the N = 200 curve had a kink near
±800 cp (750 -> 1,041, 850 -> 1,574). N = 50 is smooth and its tails agree with the early months'.

## Cost

Scoring the 50,000 positions took about 2.8 hours on 14 threads, fitting a minute and writing the 46 months
(162.5 GB) about an hour. Refitting with different periods or curves needs no new scores.

## Adding a month or another source

A new Lichess month from the same period can use that period's curve. If the scale moves again, which the
by-file report shows, score a sample from that month and fit it as its own period. The Hugging Face
dataset [mateuszgrzyb/lichess-stockfish-normalized](https://huggingface.co/datasets/mateuszgrzyb/lichess-stockfish-normalized)
(316M positions from Lichess's cloud evaluations, CC BY 4.0) is compressed like the game labels (about 0.73
above 150 cp) and needs its own sample and curve once it is converted. Fishtest's labels are already on the target scale.
