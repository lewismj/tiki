## Settings

Saved, and used by the next run:

- **Shuffle buffer**: how many positions are mixed before they are split into batches. The next buffer is read while one is trained on, so it takes twice 68 bytes a position.
- **Threads for data jobs**: for converting and relabelling.

Restarting a run uses the settings in its own log, not these.
