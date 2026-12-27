"""Quantisation and the network file format (engine/core/src/nnue/nnue.h), version 9, or 11 with threat features:

    char magic[8] = "TIKINNUE", uint32 version, uint32 inputs, uint32 hidden,
    (version 11: uint32 threat_inputs, uint32 threat_width, then after ft_bias:
     int8 threat_weights[threat_inputs][threat_width] at QA, adding to the accumulator's values threat_columns)
    int16 ft_weights[inputs][hidden], int16 ft_bias[hidden],
    int8  l1_weights[OUTPUT_BUCKETS][L1][hidden], int32 l1_bias[OUTPUT_BUCKETS][L1],
    int16 skip_weights[OUTPUT_BUCKETS][2][hidden],
    int8  l2_weights[OUTPUT_BUCKETS][L2][2 * L1], int32 l2_bias[OUTPUT_BUCKETS][L2],
    int16 out_weights[OUTPUT_BUCKETS][OUT_INPUTS], int32 out_bias[OUTPUT_BUCKETS]

all little endian. Scales: the accumulator QA, the first hidden layer's inputs 0..127 ((x * y + 256) >> 9 of
the clamped halves, rounded), the hidden layers' weights QW and their sums QH (1.0), their activations 0..127
(1.0 = QU = 127: CReLU is (sum + 32) >> 6, SqrCReLU (sum * sum + 2^18) >> 19 of the sum clamped to 0..QH, both
rounded), the output layer's weights QO and its bias QU * QO. The skip rows (SKIP, 14 and 15 of l1) are in
skip_weights at QS (int16), their sums brought to QH by (sum + 8) >> 4; their int8 rows in l1_weights are
written as zeros (the engine doesn't read them). The output is out_sum / (QU * QO) plus the skip
(sums 14 - 15) / QH, computed as (out_sum * 64 + skip * QO) / (QH * QO), times SCALE.

Earlier versions (8, 7: the same layer stack with PawnPairs features; 6: one hidden layer, 512 -> 16 -> 1;
5 and older) are a different network and aren't read. quantised_eval() is a reference for what the engine
computes, integer arithmetic included, so the export can be checked against tiki (tests/test_cross_check.py).
"""

import struct

import numpy as np

from .features import INPUTS, OUTPUT_BUCKETS, active_features, parse_fen, position_bucket
from .model import L1, L2, OUT_INPUTS, QA, QH, QO, QS, QW, SCALE, SKIP, THREAT_WIDTH, threat_columns
from .threats import THREAT_INPUTS, threat_features

MAGIC = b"TIKINNUE"
VERSION = 9
THREAT_VERSION = 11         # Version 9 plus the threat features' rows (THREAT_WIDTH wide; 10 had full-width rows).
QU = 127                    # Hidden layer activations, 0..127 (u8 in the engine): 1.0 is 127.
SKIP_WEIGHT_MAX = 127 * 16  # The engine rejects a skip weight beyond this (nnue.h NNUE_SKIP_WEIGHT_MAX, 2032).


def quantise(model):
    """Returns the integer network as numpy arrays, the shared rows and layers folded in."""
    def to_int(tensor, scale, dtype):
        values = np.rint(tensor.detach().cpu().double().numpy() * scale)
        info = np.iinfo(dtype)
        if values.min() < info.min or values.max() > info.max:
            raise ValueError(f"weights out of range for {dtype} after quantisation, clip them in training")
        return values.astype(dtype)

    l1 = model.l1_weights()                                                 # [OUTPUT_BUCKETS, L1, hidden]
    l1_weights = to_int(l1, QW, np.int8)
    l1_weights[:, list(SKIP), :] = 0                                        # Read from skip_weights instead.
    skip_weights = to_int(l1[:, list(SKIP), :], QS, np.int16)               # [OUTPUT_BUCKETS, 2, hidden]
    if np.abs(skip_weights.astype(np.int64)).max() > SKIP_WEIGHT_MAX:
        raise ValueError("skip weights beyond the engine's range, clip them in training")
    network = {
        "ft_weights": to_int(model.feature_weights(), QA, np.int16),     # [INPUTS, hidden]
        "ft_bias": to_int(model.ft_bias, QA, np.int16),                   # [hidden]
        "l1_weights": l1_weights,
        "l1_bias": to_int(model.l1_biases(), QH, np.int32),               # [OUTPUT_BUCKETS, L1]
        "skip_weights": skip_weights,
        "l2_weights": to_int(model.l2_weight, QW, np.int8),               # [OUTPUT_BUCKETS, L2, 2 * L1]
        "l2_bias": to_int(model.l2_bias, QH, np.int32),                   # [OUTPUT_BUCKETS, L2]
        "out_weights": to_int(model.out_weight, QO, np.int16),            # [OUTPUT_BUCKETS, OUT_INPUTS]
        "out_bias": to_int(model.out_bias, QU * QO, np.int32),            # [OUTPUT_BUCKETS]
    }
    if model.threats:
        network["threat_weights"] = to_int(model.threat.weight, QA, np.int8)   # [THREAT_INPUTS, THREAT_WIDTH]
    return network


# The arrays of a network in file order: name, shape (hidden for the accumulator width), file dtype.
def _layout(hidden, threats=False):
    threat_rows = [("threat_weights", (THREAT_INPUTS, THREAT_WIDTH), "i1")] if threats else []
    return [("ft_weights", (INPUTS, hidden), "<i2"), ("ft_bias", (hidden,), "<i2"), *threat_rows,
            ("l1_weights", (OUTPUT_BUCKETS, L1, hidden), "i1"), ("l1_bias", (OUTPUT_BUCKETS, L1), "<i4"),
            ("skip_weights", (OUTPUT_BUCKETS, len(SKIP), hidden), "<i2"),
            ("l2_weights", (OUTPUT_BUCKETS, L2, 2 * L1), "i1"), ("l2_bias", (OUTPUT_BUCKETS, L2), "<i4"),
            ("out_weights", (OUTPUT_BUCKETS, OUT_INPUTS), "<i2"), ("out_bias", (OUTPUT_BUCKETS,), "<i4")]


def write_network(network, path):
    hidden = network["ft_bias"].shape[0]
    threats = "threat_weights" in network
    with open(path, "wb") as file:
        file.write(MAGIC)
        if threats:
            file.write(struct.pack("<IIIII", THREAT_VERSION, INPUTS, hidden, THREAT_INPUTS, THREAT_WIDTH))
        else:
            file.write(struct.pack("<III", VERSION, INPUTS, hidden))
        for name, shape, dtype in _layout(hidden, threats):
            if network[name].shape != shape:
                raise ValueError(f"{name} is {network[name].shape}, the format has {shape}")
            file.write(network[name].astype(dtype).tobytes())


def read_network(path):
    """The network at 'path' as numpy arrays (version 9, or 11 with "threat_weights")."""
    with open(path, "rb") as file:
        data = file.read()
    if data[:8] != MAGIC:
        raise ValueError("not a tiki network")
    version, inputs, hidden = struct.unpack_from("<III", data, 8)
    if version not in (VERSION, THREAT_VERSION) or inputs != INPUTS:
        raise ValueError(f"unsupported network: version {version}, {inputs} inputs (this trainer reads versions "
                         f"{VERSION} and {THREAT_VERSION}, {INPUTS} inputs)")
    threats = version == THREAT_VERSION
    offset = 20
    if threats:
        threat_inputs, threat_width = struct.unpack_from("<II", data, offset)
        if threat_inputs != THREAT_INPUTS or threat_width != THREAT_WIDTH:
            raise ValueError(f"unsupported network: {threat_inputs} threat inputs {threat_width} wide (this trainer "
                             f"has {THREAT_INPUTS}, {THREAT_WIDTH} wide)")
        offset += 8

    def take(shape, dtype):
        nonlocal offset
        count = int(np.prod(shape))
        values = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
        offset += count * np.dtype(dtype).itemsize
        return values.reshape(shape)

    network = {name: take(shape, dtype).astype(np.dtype(dtype).newbyteorder("="))
               for name, shape, dtype in _layout(hidden, threats)}
    if offset != len(data):
        raise ValueError("trailing data after the network")
    return network


def dequantise(network):
    """A float model with exactly the quantised weights (e.g. to fine-tune an exported network): the
    first hidden layer as the buckets' own layers (the skip rows from skip_weights), the shared one zero."""
    import torch
    from .model import TikiNNUE

    hidden = network["ft_bias"].shape[0]
    model = TikiNNUE(hidden=hidden, threats="threat_weights" in network)

    def f64(array, scale):
        return torch.from_numpy(array.astype(np.float64) / scale)

    l1 = network["l1_weights"].astype(np.float64) / QW
    l1[:, list(SKIP), :] = network["skip_weights"].astype(np.float64) / QS
    with torch.no_grad():
        model.ft.weight.copy_(f64(network["ft_weights"], QA))
        model.ft_bias.copy_(f64(network["ft_bias"], QA))
        model.l1.weight.copy_(torch.from_numpy(l1).reshape(OUTPUT_BUCKETS * L1, hidden))
        model.l1.bias.copy_(f64(network["l1_bias"], QH).reshape(OUTPUT_BUCKETS * L1))
        model.l1_shared.weight.zero_()
        model.l1_shared.bias.zero_()
        model.l2_weight.copy_(f64(network["l2_weights"], QW))
        model.l2_bias.copy_(f64(network["l2_bias"], QH))
        model.out_weight.copy_(f64(network["out_weights"], QO))
        model.out_bias.copy_(f64(network["out_bias"], QU * QO))
        if model.threats:
            model.threat.weight.copy_(f64(network["threat_weights"], QA))
    return model


def _trunc_div(a, b):
    """C integer division (truncates towards zero), Python's // floors."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def hidden_inputs(accumulator):
    """The engine's hidden layer inputs from one perspective's int accumulator (hidden values, hidden / 2
    inputs): the pairwise product of the clamped halves, (x * y + 256) >> 9 with x, y in 0..QA, rounded half up,
    0..127 (u8 in the engine, which computes it as mulhrs(x << 6, y))."""
    clamped = np.clip(accumulator.astype(np.int64), 0, QA)
    half = len(clamped) // 2
    return (clamped[:half] * clamped[half:] + 256) >> 9


def activations(sums):
    """A hidden layer's int sums (scale QH) to its u8 activations, CReLU then SqrCReLU, as the engine: the
    sum clamped to 0..QH, then (x + 32) >> 6 (0..127) and (x * x + 2^18) >> 19 (0..126), rounded half up."""
    x = np.clip(sums.astype(np.int64), 0, QH)
    return np.concatenate([(x + 32) >> 6, (x * x + (1 << 18)) >> 19])


def first_layer(network, a, bucket):
    """The first hidden layer's sums with their biases (scale QH) on the inputs 'a' (0..127): the skip rows
    from skip_weights at QS, brought to QH by (sum + 8) >> 4 (numpy's >> floors, as the engine's division)."""
    h0 = network["l1_weights"][bucket].astype(np.int64) @ a
    skip = network["skip_weights"][bucket].astype(np.int64) @ a
    h0[list(SKIP)] = (skip + 8) >> 4
    return h0 + network["l1_bias"][bucket].astype(np.int64)


def stack_output(network, a, bucket):
    """The layer stack of 'bucket' on the hidden layer inputs 'a' (0..127), in centipawns."""
    h0 = first_layer(network, a, bucket)
    a0 = activations(h0)
    h1 = network["l2_weights"][bucket].astype(np.int64) @ a0 + network["l2_bias"][bucket].astype(np.int64)
    a1 = activations(h1)
    out = int(np.concatenate([a0, a1]) @ network["out_weights"][bucket].astype(np.int64)) + int(network["out_bias"][bucket])
    skip = int(h0[SKIP[0]] - h0[SKIP[1]])
    return _trunc_div((out * (QH // QU) + skip * QO) * SCALE, QH * QO)


def quantised_eval(network, fen):
    """The engine's evaluation of 'fen' (centipawns, side to move), same integer arithmetic as nnue.c."""
    pieces, side = parse_fen(fen)

    def accumulator(perspective):
        acc = network["ft_bias"].astype(np.int64).copy()
        for feature in active_features(pieces, perspective):
            acc += network["ft_weights"][feature]
        if acc.min() < -32768 or acc.max() > 32767:
            raise ValueError("accumulator overflows int16")
        if "threat_weights" in network:
            # The engine's threat accumulator is int16 too, added to the piece features' saturating: the clamp to
            # 0..QA after it gives the same as this exact sum.
            threat = np.zeros(THREAT_WIDTH, dtype=np.int64)
            for feature in threat_features(pieces, perspective):
                threat += network["threat_weights"][feature]
            if threat.min() < -32768 or threat.max() > 32767:
                raise ValueError("threat accumulator overflows int16")
            acc[threat_columns(len(acc)).numpy()] += threat
        return acc

    bucket = position_bucket(pieces, side)
    a = np.concatenate([hidden_inputs(accumulator(side)), hidden_inputs(accumulator(side ^ 1))])
    return stack_output(network, a, bucket)


def export(model, path):
    write_network(quantise(model), path)
