## Runs

Press a run to show it above.

- **Clear old runs** takes every run off this list and the Compare page, but one that is training. No files are touched. **Show cleared runs** lists them again, and a cleared run is back by itself when it trains again.
- **Choose runs** is for some of them: press each to choose it or not, then clear those, clear the others, or bring cleared ones back.
- **Delete all but the last epoch** deletes the chosen runs' older checkpoints and networks, which is most of what a run takes. Its log and charts stay, and so does a file that another run began from or was compared with.
- **Delete these runs** deletes every file in their folders, the log too, and any network made from them there.

Deleting asks once more first, and cannot be undone. A run that is training is never deleted.
