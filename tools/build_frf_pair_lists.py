"""Which lists of a constructed format, paired how, does the wide eval and the full-pool self-play collection play?
Writes -Daz.decklist files with explicit, randomly ordered `pair i j` lines (SelfPlay plays pairing gi % n, so an
unshuffled round robin would walk deck 0 against every other deck first).

The pool is every CLUSTERED list (deck_archetypes.tsv: legal, Forge-resolved) except the --exclude archetypes (FRF:
the Chromanticore-Soulflayer cluster, a combo deck kept out on purpose). The wide eval also leaves out the gauntlet
lists (rep_decks.txt, when the format has one), so it measures play on lists the pilot never trained with; a format
the pilot never trained on has no gauntlet, and every list is unseen. Seeded: the same arguments always write the same
files. --eval-rest also writes every pool list NOT drawn for the eval: the field an opponent estimator is served for,
disjoint from the lists the eval scores on.

    python -m tools.build_frf_pair_lists --eval-lists 200 --eval-pairs 2160 --pool-pairs 400000
    python -m tools.build_frf_pair_lists --format-dir data/constructed/std_dgm_2013 --exclude --pool-pairs 0 --eval-rest

--loop-pairs K writes ONLY loop_pairs_archetypes.txt, the gameplay loop's deals: the eval-rest lists (wide_eval_rest.txt)
minus every list in cut_lists.txt, each seat an ARCHETYPE drawn uniformly, then a list uniformly within it. Uniform over
archetypes because the loop must learn every matchup, not the field's frequencies: drawn by list, a few big archetypes
took most of the seats and the rare ones' decisions got almost no rollout labels. A list of a small archetype plays more
games than one of a big archetype; that is the intent.

    python -m tools.build_frf_pair_lists --format-dir data/constructed/std_dgm_2013 --loop-pairs 300000 --seed 20261021

--mix FMT_DIR ... --mix-out FILE writes one gameplay list for a pilot learning several formats at once: each format's
own loop_pairs_archetypes.txt, decks concatenated and pairs INTERLEAVED one format at a time, so every run of
consecutive pairings -- each generation's games, each eval's deals -- holds every format equally. A pair never crosses
formats: both its decks come from one format's list.

    python -m tools.build_frf_pair_lists --mix data/constructed/std_som_2010 data/constructed/std_isd_2011 \
        data/constructed/std_dgm_2013 data/constructed/std_frf_2015 --mix-out data/constructed/multi4_loop_pairs.txt
"""
import argparse
import csv
import random
from pathlib import Path

# every path here is written into a deck file a JVM reads, so it lives under the space-free junction
J = Path(r"C:/Users/nadav/Documents/MagicAI")
FMT = J / "data" / "constructed" / "std_frf_2015"
EXCLUDE_ARCHETYPES = {"Chromanticore-Soulflayer"}     # FRF's combo cluster: the --exclude default


def write(fmt: Path, path: Path, decks: list[str], pairs: list[tuple[int, int]], note: str) -> None:
    with open(path, "w", encoding="utf8", newline="\n") as fh:
        fh.write("# %s\n" % note)
        for d in decks:
            fh.write("%s/dck/%s.dck\n" % (fmt.as_posix(), d))
        for i, j in pairs:
            fh.write("pair %d %d\n" % (i, j))
    print("wrote %s: %d decks, %d pairs" % (path, len(decks), len(pairs)), flush=True)


def random_pairs(n: int, k: int, rng: random.Random) -> list[tuple[int, int]]:
    out = []
    while len(out) < k:
        i, j = rng.randrange(n), rng.randrange(n)
        if i != j:
            out.append((i, j))
    return out


def archetype_pairs(lists: list[str], arch: dict, k: int, rng: random.Random) -> list[tuple[int, int]]:
    """k ordered pairs of indices into `lists`: each seat's archetype uniform, then its list uniform within the
    archetype; never a list against itself."""
    by = {}
    for i, d in enumerate(lists):
        by.setdefault(arch[d], []).append(i)
    groups = [by[n] for n in sorted(by)]
    out = []
    while len(out) < k:
        i, j = rng.choice(rng.choice(groups)), rng.choice(rng.choice(groups))
        if i != j:
            out.append((i, j))
    return out


def write_loop_pairs(fmt: Path, arch: dict, k: int, rng: random.Random) -> None:
    rest = [Path(l.strip()).stem for l in open(fmt / "wide_eval_rest.txt", encoding="utf8") if l.strip()]
    cutf = fmt / "cut_lists.txt"
    cut = {l.strip() for l in open(cutf, encoding="utf8") if l.strip() and not l.startswith("#")} if cutf.exists()         else set()
    lists = [d for d in rest if d not in cut]
    pairs = archetype_pairs(lists, arch, k, rng)
    n = len({arch[d] for d in lists})
    write(fmt, fmt / "loop_pairs_archetypes.txt", lists, pairs,
          "gameplay loop: %d lists (wide_eval_rest minus cut_lists.txt), each seat a uniform archetype of %d, then a "
          "uniform list within it" % (len(lists), n))


def read_pair_list(path: Path) -> tuple[list[str], list[tuple[int, int]]]:
    """A -Daz.decklist file's deck paths and its `pair i j` lines."""
    decks, pairs = [], []
    for line in open(path, encoding="utf8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("pair "):
            _, i, j = s.split()
            pairs.append((int(i), int(j)))
        else:
            decks.append(s)
    return decks, pairs


def write_mix(fmts: list[Path], out: Path) -> None:
    decks, per = [], []
    for fmt in fmts:
        d, pr = read_pair_list(fmt / "loop_pairs_archetypes.txt")
        off = len(decks)
        decks += d
        per.append([(off + i, off + j) for i, j in pr])
    n = min(len(pr) for pr in per)                     # equal shares: every format contributes the same count
    pairs = [per[f][k] for k in range(n) for f in range(len(fmts))]
    with open(out, "w", encoding="utf8", newline="\n") as fh:
        fh.write("# gameplay loop, %d formats interleaved one pairing at a time (%s), %d pairs each; a pair never "
                 "crosses formats\n" % (len(fmts), ", ".join(f.name for f in fmts), n))
        for d in decks:
            fh.write(d + "\n")
        for i, j in pairs:
            fh.write("pair %d %d\n" % (i, j))
    print("wrote %s: %d decks, %d pairs (%d per format)" % (out, len(decks), len(pairs), n), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-lists", type=int, default=200)
    ap.add_argument("--eval-pairs", type=int, default=2160)
    ap.add_argument("--pool-pairs", type=int, default=400_000, help="0 writes no pool_pairs.txt")
    ap.add_argument("--seed", type=int, default=20261013)
    ap.add_argument("--format-dir", type=Path, default=FMT,
                    help="the format's directory (archetypes.tsv, deck_archetypes.tsv, dck/, rep_decks.txt if any); "
                         "a relative path is taken from the repo root")
    ap.add_argument("--exclude", nargs="*", default=sorted(EXCLUDE_ARCHETYPES),
                    help="archetype names left out of every list (none: --exclude with no names)")
    ap.add_argument("--loop-pairs", type=int, default=0,
                    help="write ONLY loop_pairs_archetypes.txt with this many archetype-uniform pairs (see above)")
    ap.add_argument("--eval-rest", action="store_true",
                    help="also write wide_eval_rest.txt: every pool list not drawn for the eval")
    ap.add_argument("--mix", type=Path, nargs="*", default=None,
                    help="format directories whose loop_pairs_archetypes.txt to interleave into --mix-out (see above)")
    ap.add_argument("--mix-out", type=Path, default=None)
    a = ap.parse_args()
    if a.mix:
        if a.mix_out is None:
            raise SystemExit("--mix needs --mix-out")
        write_mix([m if m.is_absolute() else J / m for m in a.mix],
                  a.mix_out if a.mix_out.is_absolute() else J / a.mix_out)
        return
    fmt = a.format_dir if a.format_dir.is_absolute() else J / a.format_dir
    excl = set(a.exclude)
    left_out = "/".join(sorted(excl)) or "nothing"
    names = {r[0]: r[1] for r in csv.reader(open(fmt / "archetypes.tsv", encoding="utf8"), delimiter="\t")}
    arch = {r[0]: names.get(r[1], r[1]) for r in csv.reader(open(fmt / "deck_archetypes.tsv", encoding="utf8"),
                                                            delimiter="\t") if r and r[0] != "id"}
    # *** A LIST IS PLAYED ONLY IF IT IS A LEGAL CONSTRUCTED DECK: 60+ main, at most 15 in the sideboard. *** A site's
    # export can come back blank or truncated; a blank main has no library, so its seat mulligans forever and the game
    # runs to the cap.
    sizes = {r["id"]: (int(r["main"]), int(r["side"])) for r in csv.DictReader(open(fmt / "decks.tsv", encoding="utf8"),
                                                                                  delimiter="	")}
    legal_size = {d for d, (m, s) in sizes.items() if m >= 60 and s <= 15}
    pool = sorted(d for d, n in arch.items() if n not in excl and d in legal_size and (fmt / "dck" / (d + ".dck")).exists())
    reps = fmt / "rep_decks.txt"
    gauntlet = {Path(l.strip()).stem for l in open(reps, encoding="utf8") if l.strip()} if reps.exists() else set()
    rng = random.Random(a.seed)
    if a.loop_pairs > 0:
        write_loop_pairs(fmt, arch, a.loop_pairs, rng)
        return
    unseen = [d for d in pool if d not in gauntlet]
    ev = sorted(rng.sample(unseen, a.eval_lists))
    write(fmt, fmt / "wide_eval_decks.txt", ev, random_pairs(len(ev), a.eval_pairs, rng),
          "wide eval: %d unseen lists (no gauntlet list, no %s), random ordered pairs" % (len(ev), left_out))
    if a.pool_pairs > 0:
        write(fmt, fmt / "pool_pairs.txt", pool, random_pairs(len(pool), a.pool_pairs, rng),
              "full-pool self-play: %d lists (no %s), random ordered pairs" % (len(pool), left_out))
    if a.eval_rest:
        drawn = set(ev)
        rest = [d for d in pool if d not in drawn]
        (fmt / "wide_eval_rest.txt").write_text("".join("%s/dck/%s.dck\n" % (fmt.as_posix(), d) for d in rest),
                                                encoding="utf8")
        print("wrote %s: %d lists" % (fmt / "wide_eval_rest.txt", len(rest)), flush=True)
    with open(fmt / "wide_eval_decks.archetypes.tsv", "w", encoding="utf8", newline="\n") as fh:
        fh.write("deck\tarchetype\n")
        for d in ev:
            fh.write("%s\t%s\n" % (d, arch[d]))


if __name__ == "__main__":
    main()
