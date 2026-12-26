# Tests

## Run everything

```
.venv\Scripts\python.exe -m pytest
```

Seconds, no JVM. `pytest.ini` collects `tests/` only.

## What is here

Guards on the code the current system runs, grouped by what they protect:

| area | files |
| --- | --- |
| encoder layout and Java/Python agreement | `test_encoder_layout`, `test_java_layout_guard`, `test_parity_corpus`, `test_attachment_features`, `test_card_edges`, `test_format_pool` |
| net construction and conditioning | `test_net_io`, `test_serve_conditioning` |
| corpus reading and the on-policy invariant | `test_rnad` (corpus / feed part), `test_onpolicy_guard` |
| the trainers' arithmetic | `test_rollout_loss`, `test_rnad`, `test_vtrace_game`, `test_train_rnad_gate`, `test_anchor_mix`, `test_anchor_ramp`, `test_land_update`, `test_grad_snr` |
| the loop's resume and its eval scoring | `test_rnad_resume`, `test_eval_scoring` |
| libraries still used for data prep | `test_forge_paths`, `test_censoring`, `test_tokenizer_checkpoint` |

Tests for retired systems (search, the AlphaZero pipeline and Python recorder, the opponent model,
the bridge collectors, the Python drafter/builder serving path) were moved to `_retired/tests/`;
`_retired/MANIFEST.json` records each one and why. `_retired/` is untracked and excluded from
collection. The bridge scenario scripts that were `tools/test_*.py` went there with the HTTP bridge.

## Before adding a test

**Assert against the SHIPPED function, never a re-derivation of it.** A guard that recomputes the
formula agrees with itself whatever the code does.

**Make it bite.** A guard that has never fired is indistinguishable from one that cannot. Where it
is cheap, include the planted violation as its own test.

**Do not pin a named corpus or checkpoint.** `data/` and `checkpoints/` are local and get
regenerated; a test pinned to one artifact fails (or silently skips forever) on the next refresh.
Select an artifact by what it must satisfy (see `_current_corpus` in `test_rnad.py`) and skip, not
fail, when none exists.
