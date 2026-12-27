## Progress

A run, read from its `train.log`. The page opens on the one that is training, also if it was started in a terminal; choose another under *Runs*.

- **Loss**: validation after each epoch, and the training loss as the trainer reports it, ten times an epoch.
- **Stop after this epoch** waits until the epoch's network is saved and checked, then stops. It does so even if you close the app.
- **Stop now** loses what was trained since the last checkpoint. If a run does not stop, press it again: it insists more each time.
- **Restart** carries on from the end of any epoch whose checkpoint is still there, with the run's own settings. If the run is training it is stopped first. The epochs after the chosen one are trained again and their files written over. Checkpoints are saved at the end of an epoch, so nothing in between can be chosen: use smaller epochs to have more of them.
- **Change settings first** puts that restart in the form instead. The network's shape and the kind of schedule cannot change, and a cosine keeps the length it began with.
- **Fine-tune** fills the form for a new run from its weights, with the settings of your last fine-tune.
