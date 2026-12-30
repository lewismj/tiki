# Tiki Training

An app to set up, run and watch the training of tiki's networks. It looks and works like
[Maui](https://github.com/lewismj/maui), and is written in Eta like it.

```sh
cd training/app
eta run
```

It needs Eta 0.6.2, with libtorch for the GPU. Training is Eta's too: no Python, and on Windows no Linux
CUDA. The jobs that make data are the scripts in `training/`; on Windows they run in WSL, set up as before.

| Page | |
| --- | --- |
| **Train** | Set up a run, start it or put it behind the current one; its losses, speed and check as it trains; stop it, and restart it from any saved epoch |
| **Compare** | The losses and checks of up to six runs, and the settings in which they differ |
| **Data** | Which months are ready, and the jobs that make training data |
| **Networks** | Average checkpoints, reorder a network, test the trainer |
| **Jobs** | What was started from the app, with its output |
| **Compute** | The shuffle buffer and device; what training uses now; the app's actors |
| **Folders** | Where the networks are |

Runs started in a terminal are shown, and can be stopped and restarted, too. Jobs are processes of
their own: they carry on when the app is closed. Every panel's ⓘ explains it.

## Files

The app reads `train.log` and the file names in each run's folder, and changes neither. Its settings, and the script and log of each job, are in `~/.config/tiki-training`
(or `TIKI_TRAINING_DIR`).

`src/trainer/` is the training itself, a program that a job runs (`src/tiki_trainer.eta`) and that can be run
by hand with the options of `train_streaming.py`:

```sh
etai src/tiki_trainer.eta -- --data F:/fishtest-data --out F:/tiki/nets/v12 --epochs 80 --factoriser --threats
```

The two hold out the same positions, and write the same log, checkpoints and networks, so either can resume the
other's runs. Only the order of the training positions differs.

The rest of `src/` is in layers: `common/`, `domain/` (pure: the log's reader, the form's checks, the jobs'
commands), `data/`, `actor/` (jobs, and what watches files and the machine), `tiki/` (Maui's buttons,
tables and look) and `ui/`.

`eta test` runs the tests. They start small jobs, in WSL on Windows, and a stand-in for the trainer
in the app's own; the trainer is tested by itself, on a few thousand positions.
