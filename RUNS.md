# Run attempts

Every attempt to make the sealed run is written here, whether or not it produced a record. The claims and their bars
are in [CLAIMS.md](CLAIMS.md) and did not change between attempts.

| Attempt | Seal | What happened |
| --- | --- | --- |
| 1 | `7fe133eaee73` | Stopped after 85 min at dotcube seed 101 with "the network could not run"; no record. The WebGPU backend never freed a pooled buffer, so a long run's many shapes exhausted memory. Fixed in the second seal: the pool is capped at 192 MB and emptied between units, and the protocol records an error against a unit instead of stopping. |
| 2 | `f5bdb68eaa8b` | One long headless Chrome session; after about 25 min, at service seed 101, its page stopped answering (it could not even be paused by the debugger), with no error raised. No record. The machine was saturated by other jobs at the time (another session's training on about seven cores). |
| 3 | `f5bdb68eaa8b` | The same sealed code and the same units in the same order, each unit in a FRESH headless Chrome (`scripts/headless.mjs units`), written as it finishes (`data/run-units/`); a unit that does not finish in 45 min is run once more in a new browser, and its attempt count is kept in its record. `data/run.json` is assembled from the units in the protocol's order. |
