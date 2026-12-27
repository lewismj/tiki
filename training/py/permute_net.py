"""Reorders an exported network's first-layer inputs so that the engine's sparse first layer skips more of them.

The engine multiplies the first layer's weights only for groups of 4 inputs with any nonzero input (nnue.c,
nonzero_groups). Input k of a perspective is the pairwise product of accumulator values k and k + hidden / 2,
and the order of the pairs is arbitrary: permuting them (the feature transformer's columns k and k + hidden / 2
together, and the first layer's and skip units' weights of input k in both perspectives' halves) gives exactly
the same evaluation. This finds an order that puts pairs which are rarely nonzero, or nonzero together, in the
same group, measured on positions from training data, and writes the reordered network. With threat features the
first THREAT_WIDTH / 2 pairs are the ones the threat rows add to, so those are reordered among themselves and the
rest among themselves (the threat rows' columns follow them):

    python permute_net.py tiki-150.nnue tiki-150-perm.nnue --data /mnt/f/fishtest-data/fishtest-2026-11.bin ...

Groups are filled one at a time, each slot taking the remaining pair that makes the fewest further sample
positions' group nonzero (the greedy order); the pairs sorted by how often they are nonzero, rarest together, is
the alternative (--method sorted). The share of nonzero groups is reported on positions held out from the fit,
before and after. The engine must give the same bench with the new network (TIKI_EVALFILE).
"""

import argparse
import os

import numpy as np

from tiki_nnue import binary
from tiki_nnue.binary import PAD
from tiki_nnue.export import hidden_inputs, read_network, write_network
from tiki_nnue.features import active_features
from tiki_nnue.model import THREAT_WIDTH, threat_columns
from tiki_nnue.threats import threat_features

GROUP = 4


def sample_records(paths, positions, seed):
    """'positions' records, an equal share from each file, picked at random."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, path in enumerate(paths):
        records = np.memmap(path, dtype=binary.RECORD, mode="r", offset=len(binary.MAGIC))
        share = positions // len(paths) + (i < positions % len(paths))
        parts.append(np.array(records[np.sort(rng.choice(len(records), min(share, len(records)), replace=False))]))
    return np.concatenate(parts)


def active_pairs(network, records):
    """Which pairs are nonzero (bool [2 * records, hidden / 2]): each record seen from both sides, as the engine's
    first-layer inputs are (the side to move's half, then the other side's: both use the same order of pairs)."""
    weights, bias = network["ft_weights"], network["ft_bias"].astype(np.int64)
    rows = []
    for record in records:
        pieces = [(int(v) >> 6, int(v) & 63) for v in record["pieces"] if v != PAD]
        for perspective in (0, 1):
            accumulator = bias + weights[active_features(pieces, perspective)].astype(np.int64).sum(axis=0)
            if "threat_weights" in network:
                accumulator[threat_columns(len(accumulator)).numpy()] += network["threat_weights"][
                    threat_features(pieces, perspective)].astype(np.int64).sum(axis=0)
            rows.append(hidden_inputs(accumulator) != 0)
    return np.array(rows)


def nonzero_group_share(active, order):
    """The share of groups of GROUP pairs, in 'order', that have any nonzero pair, over the samples."""
    groups = active[:, order].reshape(len(active), -1, GROUP)
    return float(groups.any(axis=2).mean())


def sorted_order(active):
    """The pairs from the most often nonzero to the least: the rare ones end up in the same groups."""
    return np.argsort(-active.sum(axis=0), kind="stable")


def greedy_order(active):
    """Each group filled slot by slot with the remaining pair that is nonzero in the fewest samples where the
    group is still all zero (ties: the rarer pair overall)."""
    pairs = active.shape[1]
    as_float = active.astype(np.float32)
    overall = active.sum(axis=0).astype(np.float64)
    remaining = np.ones(pairs, dtype=bool)
    order = []
    for _ in range(pairs // GROUP):
        live = np.zeros(len(active), dtype=bool)
        for _ in range(GROUP):
            cost = (~live).astype(np.float32) @ as_float
            cost = np.where(remaining, cost + overall / (overall.max() + 1.0), np.inf)
            chosen = int(np.argmin(cost))
            order.append(chosen)
            remaining[chosen] = False
            live |= active[:, chosen]
    return np.array(order)


def permuted(network, order):
    """The network with pair order[k] moved to position k: the same evaluation (see the module docstring)."""
    half = network["ft_bias"].shape[0] // 2
    columns = np.concatenate([order, order + half])     # Accumulator values, and first-layer inputs, alike.
    out = dict(network)
    out["ft_weights"] = network["ft_weights"][:, columns]
    out["ft_bias"] = network["ft_bias"][columns]
    if "threat_weights" in network:
        threat_pairs = order[:THREAT_WIDTH // 2]
        assert threat_pairs.max() < THREAT_WIDTH // 2, "threat pairs stay among the first THREAT_WIDTH / 2"
        out["threat_weights"] = network["threat_weights"][:, np.concatenate([threat_pairs, threat_pairs + len(threat_pairs)])]
    out["l1_weights"] = network["l1_weights"][:, :, columns]
    out["skip_weights"] = network["skip_weights"][:, :, columns]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("network", help="exported network (.nnue, version 9 or 11)")
    parser.add_argument("out", help="the reordered network")
    parser.add_argument("--data", nargs="+", required=True, help="training data (.bin) to sample positions from")
    parser.add_argument("--positions", type=int, default=100_000, help="positions to fit the order on")
    parser.add_argument("--held-out", type=int, default=20_000, help="further positions to measure it on")
    parser.add_argument("--method", choices=["greedy", "sorted"], default="greedy")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if os.path.abspath(args.out) == os.path.abspath(args.network):
        parser.error("write the reordered network to a new file")

    network = read_network(args.network)
    records = sample_records(args.data, args.positions + args.held_out, args.seed)
    np.random.default_rng(args.seed).shuffle(records)
    fit = active_pairs(network, records[:args.positions])
    held_out = active_pairs(network, records[args.positions:])
    method = greedy_order if args.method == "greedy" else sorted_order
    split = THREAT_WIDTH // 2 if "threat_weights" in network else 0     # Pairs the threat rows add to come first.
    order = np.concatenate([method(fit[:, :split]), split + method(fit[:, split:])]) if split else method(fit)
    identity = np.arange(fit.shape[1])
    print(f"{len(records):,} positions; nonzero pairs {held_out.mean():.1%}; nonzero groups of {GROUP} on the "
          f"held-out positions: {nonzero_group_share(held_out, identity):.1%} as trained, "
          f"{nonzero_group_share(held_out, order):.1%} reordered ({args.method})")
    write_network(permuted(network, order), args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
