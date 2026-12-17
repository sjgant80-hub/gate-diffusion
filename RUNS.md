# Run attempts

## Round 2 (seal `b9bdfc7aadbc`, commit `726e6cc`)

One driver, `scripts/headless.mjs units2`, each unit in a fresh headless Chrome, written to `data/run2-units/` as it
finishes and assembled into `data/run2.json`. The claims and their bars did not change between attempts.

| What | What happened |
| --- | --- |
| `stranger2_build`, attempt 1 | Ran to the end, but its result was refused by the local record server: that server had been started before the stranger set was renamed (from a ruff-config set, which had too few distinct records, to compose build blocks), so its route still named the old set. The server was restarted; attempt 2 ran the unit again from the start and was recorded (its record says `attempts: 2`). |
| driver restart | After the first two stranger units the machine went quiet, while the driver was set to run every untimed unit first. The driver was stopped (losing the `stranger2_functions` unit in progress, which was later run again from the start) and restarted with a scheduler: a timed unit whenever the machine is quiet, an untimed unit otherwise. The mutation gate, which had been running beside the untimed units, was stopped at the same time and is run after the timed units, so it never shares the machine with a timing. |
| `real_js_101`, attempts 1 and 2 | Both stopped inside the unit with "Array buffer allocation failed" (the browser could not allocate a typed array) after about 9 minutes; the record of the failure is kept in `data/run2-attempts/`. The same sealed code, run outside the sealed run for diagnosis with the full 400 training steps, finished cleanly with its JavaScript heap flat at 63–141 MB, so the failure was memory pressure on the machine at that time (a local model server and other builds were running). The unit was run again, unchanged, as attempt 3. Attempt 2 also started at 60% CPU: the driver re-measures the load before a second attempt but does not wait for quiet; that unit's load is in its record. |
| `real_js_303`, attempt 1 | Stopped after 257 s, mid-training, with "Device was lost before MapAsync completed": the graphics chip was reset (the record is kept in `data/run2-attempts/`). The page returned the error as the unit's result, so the driver did not try it again on its own; it was run again, unchanged, as attempt 2. |
| `real_js_101` attempt 3 and `real_js_303` attempt 2 | Run again, unchanged, by `scripts/headless.mjs units2 real_js_101,real_js_303`, each on a quiet machine (CPU load 11% and 3% before it); both finished. That driver numbers the attempts it makes itself, so these records say `attempts: 1`; counted across the run they are attempt 3 and attempt 2. The mutation gate for the changed kernels was run after them. |

## Round 1

Every attempt to make the sealed run is written here, whether or not it produced a record. The claims and their bars
are in [CLAIMS.md](CLAIMS.md) and did not change between attempts.

| Attempt | Seal | What happened |
| --- | --- | --- |
| 1 | `7fe133eaee73` | Stopped after 85 min at dotcube seed 101 with "the network could not run"; no record. The WebGPU backend never freed a pooled buffer, so a long run's many shapes exhausted memory. Fixed in the second seal: the pool is capped at 192 MB and emptied between units, and the protocol records an error against a unit instead of stopping. |
| 2 | `f5bdb68eaa8b` | One long headless Chrome session; after about 25 min, at service seed 101, its page stopped answering (it could not even be paused by the debugger), with no error raised. No record. The machine was saturated by other jobs at the time (another session's training on about seven cores). |
| 3 | `f5bdb68eaa8b` | The same sealed code and the same units in the same order, each unit in a FRESH headless Chrome (`scripts/headless.mjs units`), written as it finishes (`data/run-units/`); a unit that does not finish in 45 min is run once more in a new browser, and its attempt count is kept in its record. `data/run.json` is assembled from the units in the protocol's order. |
