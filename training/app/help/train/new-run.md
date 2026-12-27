## New run

The settings of the trainer, in four tabs. They start as those of your newest full run, and are kept between sessions.

- **Run**: the name is the folder its networks go in. Start from a new network, from the weights of a checkpoint (a fine-tune, with a learning rate schedule of its own), or carry a run on from a checkpoint.
- **Data**: folders and files of training data, and *fixed shares*: files that make up a set part of the training positions, whatever their size.
- **Learning**: how long, and how fast. Numbers may be written 170M or 1.5e8. An epoch is also how often a network is saved and checked.
- **Checks**: what is held out, and the network to compare with.

The shuffle buffer and the device are on the **Compute** page.
