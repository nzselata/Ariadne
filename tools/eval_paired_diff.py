"""Did agent B beat agent A on the SAME Forge deals, per deal? Paired difference of two evals, with its se and z.

Two evals scored on identical deals (same `--gen` deal set and `--seed`, e.g. eval_vs_forge.py or
rnad_loop's in-loop evals with --eval-deals-gen) share every deal's luck, so the per-deal difference of
the paired scores (+1 won both / 0 split / -1 lost both) cancels it. That is far tighter than comparing
the two headline scores, because the shared deal luck drops out of the difference.

Reads the per-leg batch logs `<logs>/<tag>_a.log` and `<tag>_b.log` (the "game N: winner=S" lines;
leg a has the net on seat 0, leg b on seat 1). Only deals present in both evals are compared, so an
eval with more pairs on the same deal set is compared on the common prefix.

    python tools/eval_paired_diff.py logs clonesolver_eval5 arm_clone_roll4_eval25 arm_clone_roll4_eval20
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtg_az.pair_score import deal_map, deal_scores, game_decks, winners  # noqa: E402,F401  (callers import them here)


def deal_sets(logs: Path, tag: str) -> dict[int, str]:
    """deal -> set name, read from the leg-a `<tag>_a.games.tsv` (label `selfplay-N`, `decks` column).

    *** PER SET, NEVER POOLED (standing order). *** A multi-set deck list pairs decks WITHIN a set, so
    one pooled score averages six different games and can hide a set that moved the other way. The
    set is the deck's `d<k>` group, named from the deck list's header ("... from <run>\\<SET>\\dump, ...")
    in order. Returns {} when there is no games.tsv (a single-deck-list eval has nothing to split).
    """
    out, names = {}, None
    for gi, decks in game_decks(Path(logs) / (tag + "_a.games.tsv")).items():
        deck = decks.split(";")[0].replace("\\", "/")
        g = re.search(r"/d(\d+)_pod", deck)
        if not g:
            continue
        if names is None:
            hdr = Path(deck).parent.parent / "decklist.txt"
            names = (re.findall(r"/(M?[A-Z0-9]{2,4})/dump", hdr.read_text(errors="replace").splitlines()[0]
                                .replace("\\", "/")) if hdr.exists() else [])
        k = int(g.group(1))
        out[gi] = names[k] if k < len(names) else "d%d" % k
    # a subset eval numbers its games by position in its deal list: name them by the deal they stand for, as
    # deal_scores does, or the deck check below compares different deals
    deals, _ = deal_map(logs, tag)
    if deals is not None:
        out = {deals[g]: s for g, s in out.items()}
    return out


def arm_scores(logs: Path, tag: str, base_tag: str, base: dict) -> tuple[dict, int | None]:
    """The arm's per-deal scores over every deal of `base`, and how many deals it replayed itself (None for a full eval).

    *** A DEAL THAT OPENED NO WINDOW IS THE BASE'S GAME. *** An arm that replayed only the deals whose base games opened
    its search's window (eval_vs_forge --window-deals) plays every other deal identically with the search on, so its
    result there is the base's and its difference is exactly 0 -- in the mean, the se and 'same', as if replayed.
    """
    s = deal_scores(logs, tag)
    _, sub_base = deal_map(logs, tag)
    if sub_base != base_tag:
        return s, None
    n_played = len(s)
    return {**{g: base[g] for g in base if g not in s}, **s}, n_played


def diff_line(label: str, base: dict, s: dict, keys) -> str:
    d = np.array([s[g] - base[g] for g in keys], dtype=float)
    if len(d) < 2:
        return "%-30s pairs %d  (too few)" % (label, len(d))
    se = d.std(ddof=1) / np.sqrt(len(d))
    same = np.mean([s[g] == base[g] for g in keys])
    return ("%-30s pairs %4d  base %+.4f  arm %+.4f  diff %+.4f (se %.4f, z %+.2f)  same %.3f"
            % (label, len(d), np.mean([base[g] for g in keys]), np.mean([s[g] for g in keys]),
               d.mean(), se, d.mean() / se if se > 0 else 0.0, same))


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    logs, base_tag = Path(sys.argv[1]), sys.argv[2]
    base = deal_scores(logs, base_tag)
    print("%-30s pairs %d  score %+.4f" % (base_tag, len(base), np.mean(list(base.values()))))
    sets = deal_sets(logs, base_tag)
    for tag in sys.argv[3:]:
        s, n_played = arm_scores(logs, tag, base_tag, base)
        if n_played is not None:
            print("  (%s replayed %d deals with a window; the other %d are the base's games)" % (tag, n_played,
                                                                                            len(s) - n_played))
        common = sorted(set(base) & set(s))
        d = np.array([s[g] - base[g] for g in common], dtype=float)
        se = d.std(ddof=1) / np.sqrt(len(d))
        same = np.mean([s[g] == base[g] for g in common])
        print("%-30s pairs %d  score %+.4f  diff vs %s %+.4f (se %.4f, z %+.2f)  same pair outcome %.3f"
              % (tag, len(common), np.mean([s[g] for g in common]), base_tag, d.mean(), se, d.mean() / se, same))
        # The arm's own games.tsv must name the same set for every deal, or the two evals were not
        # played on the same deals and nothing above is paired.
        other = deal_sets(logs, tag)
        clash = sum(1 for g in common if g in sets and g in other and sets[g] != other[g])
        if clash:
            print("  !! %d common deals have DIFFERENT decks in the two evals -- not the same deal set" % clash)
        if sets:
            print("  PER SET:")
            for name in sorted(set(sets[g] for g in common if g in sets)):
                print("  " + diff_line(name, base, s, [g for g in common if sets.get(g) == name]))


if __name__ == "__main__":
    main()
