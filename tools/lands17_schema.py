"""Column lookups for the 17lands CSV dumps, tolerant of the ones whose header is damaged.

*** FIVE DUMPS ARE TAR-IN-GZ, AND MISSING THAT SILENTLY DROPS A CHUNK OF THE BUILDER CORPUS. ***
`game_data_public.{AFR,KHM,MID,STX,VOW}.*.csv.gz` are gzipped TAR archives rather than gzipped
CSVs. Decompressed, the stream opens with a 512-byte tar block and only then the real header line,
so `csv.reader` reads the tar block and the first column name as ONE field:

    'game_data_public.AFR.PremierDraft.csv\\x00\\x00...ustar  \\x00rob\\x00...user_win_rate_bucket'

Two things are wrong at once and each alone would be enough: the field is prefixed with binary
padding, and these older dumps name the column `user_win_rate_bucket` (the modern name is
`user_game_win_rate_bucket`). Every consumer does `header.index("user_game_win_rate_bucket")`,
raises ValueError, and takes its "no bucket column" branch -- which is silent.

The cost of that silence: those sets' builder shards have no bucket coverage and are dropped whole
by DeckBuildStore's coverage gate, and the drafter loses its returns for them too. Nothing errored; the sets simply were not there.

Every column here resolves by SUFFIX, so a name fused to a tar block still matches, and the older
spelling is accepted alongside the current one.
"""
from __future__ import annotations

# Ordered by preference: the modern name first, then the pre-2022 spelling.
BUCKET_NAMES = ("user_game_win_rate_bucket", "user_win_rate_bucket")


def find_column(header: list[str], *names: str) -> int | None:
    """Index of the first of `names` present in `header`, matching exactly or as a SUFFIX.

    Exact matches are preferred over suffix matches across the whole name list, so a file that has
    both a clean column and a mangled one cannot be captured by the damaged field.
    """
    for n in names:
        if n in header:
            return header.index(n)
    for n in names:
        for i, c in enumerate(header):
            if c.endswith(n):
                return i
    return None


def bucket_column(header: list[str]) -> int | None:
    """Index of user_game_win_rate_bucket, under any of its spellings. None if truly absent."""
    return find_column(header, *BUCKET_NAMES)
