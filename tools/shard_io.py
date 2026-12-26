"""One definition of the sharded-output file layout, and of reading it back.

Every sharded collector here writes its own sidecar so N parallel workers never append to the same
file (interleaved partial lines on Windows are unrecoverable, and a shared file makes "which worker
stalled?" unanswerable). The layout is always the same:

    <stem>.shard<N><suffix>        e.g. results.shard3.jsonl beside results.jsonl

and reading a run back always means "the base file plus every `<stem>.shard*<suffix>` sibling,
deduped". That pattern was written out longhand in a dozen collectors and, as three separate
functions, in the two evaluators -- so a fix (or a subtlety, like the resume filter in
collect_forge_rr.load_results) only ever reached the copy someone happened to be editing.

*** THE DEDUPE KEY IS A PARAMETER, DELIBERATELY. ***
The callers do not agree on it and must not be made to: collect_forge_rr keys on the schedule's
`key` string (one row per scheduled game), while search_vs_policy keys on the integer `idx`, the
GLOBAL game index its shards stride over. Collapsing them onto one field would silently merge or
drop rows in whichever caller lost the argument, and both are resume paths -- a wrong dedupe there
does not raise, it just changes the number that gets reported.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


def shard_name(base: Path, shard_index: int) -> Path:
    """`<stem>.shard<N><suffix>`, unconditionally.

    Prefer `shard_path`, which leaves an unsharded run writing the plain base name. This is for the
    handful of collectors that suffix even at num_shards=1, whose already-collected data and merge
    globs are named that way.
    """
    return base.with_name(f"{base.stem}.shard{shard_index}{base.suffix}")


def shard_path(base: Path, num_shards: int, shard_index: int) -> Path:
    """Per-shard output file so parallel workers never append to the same file.

    A single-worker run keeps the plain base name (no `.shard0`), which is what every downstream
    reader and every hand-typed `--results` path assumes.
    """
    if num_shards <= 1:
        return base
    return shard_name(base, shard_index)


def shard_siblings(base: Path) -> list[Path]:
    """The base file first, then every `<stem>.shard*<suffix>` sidecar, in sorted order.

    Base-first ordering is load-bearing for the loaders below: later files win on a duplicate key,
    so a shard's record supersedes a stale row in a merged base file rather than the other way
    round. Non-existent paths are included; the readers skip them.
    """
    return [base, *sorted(base.parent.glob(f"{base.stem}.shard*{base.suffix}"))]


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Yield each decodable JSON object in `path`; missing file, blank lines and undecodable lines
    are skipped rather than raised on.

    These files are appended to live by running workers, so the last line of a file being read
    mid-run is routinely a half-written record. Tolerating that is what lets --summarize work
    against an in-progress run.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            yield rec


def load_keyed(
    path: Path,
    *,
    key: Callable[[dict], Any],
    keep: Callable[[dict], bool] | None = None,
) -> dict[Any, dict]:
    """One file -> {key(rec): rec}, last occurrence winning.

    `keep` filters records before keying (see collect_forge_rr.load_results for why a caller might
    need to reject rows that ARE valid JSON). A `key` that returns None, or raises KeyError /
    ValueError / TypeError on a malformed record, drops that record -- callers rely on this to skip
    rows missing the field they dedupe on instead of crashing a summary on one bad line.
    """
    out: dict[Any, dict] = {}
    for rec in iter_jsonl(path):
        if keep is not None and not keep(rec):
            continue
        try:
            k = key(rec)
        except (KeyError, ValueError, TypeError):
            continue
        if k is None:
            continue
        out[k] = rec
    return out


def load_sharded(
    base: Path,
    *,
    key: Callable[[dict], Any],
    keep: Callable[[dict], bool] | None = None,
) -> dict[Any, dict]:
    """The whole run: `base` plus every `.shard*` sidecar, merged and deduped on `key`."""
    merged: dict[Any, dict] = {}
    for path in shard_siblings(base):
        merged.update(load_keyed(path, key=key, keep=keep))
    return merged
