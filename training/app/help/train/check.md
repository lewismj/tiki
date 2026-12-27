## Check against Stockfish's scores

After each epoch the trainer evaluates its reference positions and compares with Stockfish's scores of them, by how large those are.

- **Rank**: how well the network orders the positions, 1 being the same order. The chart shows it less the compared network's: above 0 is better than that network.
- **Scale** and **Calibration**: the size of the network's scores against Stockfish's, 1 being the same.

Unlike the loss, these can be compared between runs with different data.
