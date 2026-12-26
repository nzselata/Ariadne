"""What did this generation's decks and marker cards do? One appended row per generation, unattended.

*** WHY THIS EXISTS. *** `--keep-gens` deletes a generation's corpora a couple of generations later
and the DUMPS go with them. A metric you recompute by hand is a metric you have for the last two
generations only -- so a collapse that starts earlier than that cannot be attributed after the
fact. This records the series as it happens.

Reads the -Daz.dumpdir decklists, so it runs shortly after a generation's decks are built rather
than waiting for the corpora to close (which needs the set's games to finish). Appends to
<work>/nightly.tsv and never rewrites a row it already has.

*** deck_top2 HERE IS NOT THE deck_top2 IN THE JOURNAL OR THE `gen N [SET]` LOG LINE. ***
Two definitions are live and the gap between them is comparable to the distance to a collapse
threshold -- read the wrong one and you abort a healthy run.

    card count, basics EXCLUDED  (THIS FILE)
    pip share,  basics EXCLUDED
    card count, basics included
    pip share,  basics included  (journal, log)

On the same decks, card-count vs pip-share barely matters; almost the whole gap is the 17 BASICS,
which `draft_rnad_loop.attach_pips` counts as one pip of their colour. A splash brings its fixing
with it -- a WU deck splashing black plays one black spell and two Swamps -- so basics multiply a
splash's footprint. This file counts the builder's DECISION (off-colour spells chosen); the journal
counts the decision plus its mana consequence, so it always reads LOWER.

Collapse thresholds on deck_top2 / cols_deck are set on THIS scale. The journal's number sits
lower, and its worst SET lower still, so comparing either of those to a threshold set here fires
far too early. Always take the threshold from nightly.tsv.

    .venv\\Scripts\\python.exe -m tools.p5r_nightly --work data/az/p5r          # all new gens
    .venv\\Scripts\\python.exe -m tools.p5r_nightly --work data/az/p5r --gen g015
"""
import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys                                                            # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.splash_pips import COST_FIELD                              # noqa: E402

SETS = ["M10", "M11", "M12", "M13", "M14", "M15"]
MARKERS = ["Thragtusk", "Sutured Ghoul", "Mind Control", "Unholy Strength",
           "Siege Mastodon", "Platinum Angel"]
MAIN_SOURCES = 5
BASICS = {"Plains": 0, "Island": 1, "Swamp": 2, "Mountain": 3, "Forest": 4}
COLS = ["pool_top2", "deck_top2", "off_top2", "cols_deck", "pct3col", "splash1", "splash2",
        "pip_ratio", "uncast", "decks"] + [f"{m.split()[0][:5]}_{k}" for m in MARKERS for k in ("play", "n")]


def card_tables():
    cat = json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))
    items = cat.items() if isinstance(cat, dict) else [(c.get("name"), c) for c in cat]
    col, pips = {}, {}
    for k, c in items:
        if not isinstance(c, dict):
            continue
        nm = c.get("name", k)
        seg = c.get("segment", "").split("|")
        fld = seg[0].strip() if len(seg) > 1 else ""
        if not COST_FIELD.match(fld):        # no mana cost -> a land. colourless, zero pips.
            col[nm], pips[nm] = frozenset(), (0,) * 5
            continue
        cost = re.sub(r"\{(\d+|X)\}", "", fld)
        col[nm] = frozenset(ch for ch in "WUBRG" if ch in cost)
        pips[nm] = tuple(cost.count(ch) for ch in "WUBRG")
    return col, pips


def dumpdir(work: Path, gen: str, st: str, si: int):
    for p, multi in ((work / gen / st / "s0" / "dump", False),
                     (work / gen / st / "dump", False),
                     (work / gen / "s0" / "dump", True)):
        if p.exists():
            return p, multi
    return None, False


def measure(work: Path, gen: str) -> dict | None:
    col, pips = card_tables()
    t2, nc, off, ncol3, pool_t2 = [], [], [], [], []
    reqs = []
    mk = {m: [0, 0] for m in MARKERS}          # [played on-colour, on-colour seats]
    for si, st in enumerate(SETS):
        d, multi = dumpdir(work, gen, st, si)
        if d is None:
            continue
        for f in sorted(d.glob("pod*_seat*.deck.txt")):
            pod = int(f.name[3:f.name.index("_")])
            if multi and pod % 6 != si:
                continue
            body = f.read_text(encoding="utf-8")
            main = body.split("# POOL")[0]
            pool = body.split("# POOL")[1] if "# POOL" in body else ""
            # *** POOL TOP-2 COMES FROM THE DUMP TOO, SO IT NEED NOT WAIT FOR THE GAMES. ***
            # pool_concentration reads the draft CORPUS, which does not close until a set's games
            # finish -- so the metric this probe exists to watch would arrive long after the deck
            # metrics. Every dump carries its seat's 45-card `# POOL` block, and the value from it
            # matches the corpus series.
            pc = collections.Counter()
            for line in pool.splitlines():
                nm2 = re.sub(r"^\d+\s+", "", line.strip().lstrip("#").strip())
                if not nm2 or nm2.startswith("POOL"):
                    continue
                for ch in col.get(nm2, ()):
                    pc[ch] += 1
            ptot = sum(pc.values())
            if ptot:
                pool_t2.append(sum(v for _, v in pc.most_common(2)) / ptot)
            cnt = collections.Counter()
            src = [0] * 5
            cards, indeck = [], set()
            for line in main.splitlines():
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"^(\d+)\s+(.+?)\s*$", line)
                if not m:
                    continue
                q, nm = int(m.group(1)), m.group(2)
                if nm in BASICS:
                    src[BASICS[nm]] += q
                    continue
                indeck.add(nm)
                cards.append((q, nm))
                for ch in col.get(nm, ()):
                    cnt[ch] += q
            tot = sum(cnt.values())
            if not tot:
                continue
            top2 = {c for c, _ in cnt.most_common(2)}
            t2.append(sum(v for _, v in cnt.most_common(2)) / tot)
            nc.append(len(cnt))
            ncol3.append(len(cnt) >= 3)
            off.append(sum(q for q, nm in cards if col.get(nm) and not col[nm] <= top2))
            for q, nm in cards:
                for c in range(5):
                    if pips.get(nm, (0,) * 5)[c] > 0:
                        reqs.append((pips[nm][c], src[c]))
            for m in MARKERS:
                need = col.get(m, frozenset())
                if not (m in indeck or m in pool):
                    continue
                if need and not need <= top2:
                    continue                    # off-colour seat: not a fair denominator
                mk[m][1] += 1
                mk[m][0] += int(m in indeck)
    if not t2:
        return None
    p = np.array([r[0] for r in reqs]); s = np.array([r[1] for r in reqs])
    spl = (s >= 1) & (s < MAIN_SOURCES)
    one, hv = p == 1, p >= 2
    out = {"pool_top2": float(np.mean(pool_t2)) if pool_t2 else float("nan"),
           "deck_top2": np.mean(t2), "off_top2": np.mean(off), "cols_deck": np.mean(nc),
           "pct3col": 100 * np.mean(ncol3),
           "splash1": 100 * spl[one].mean() if one.any() else float("nan"),
           "splash2": 100 * spl[hv].mean() if hv.any() else float("nan"),
           "pip_ratio": (spl[hv].mean() / spl[one].mean()) if one.any() and spl[one].mean() else float("nan"),
           "uncast": 100 * (s == 0).mean(), "decks": len(t2)}
    for m in MARKERS:
        key = m.split()[0][:5]
        out[f"{key}_play"] = 100 * mk[m][0] / mk[m][1] if mk[m][1] else float("nan")
        out[f"{key}_n"] = mk[m][1]
    return out


PICK_COLS = ["seen", "taken", "take_pct", "mean_pick"]


def picks(work: Path, gen: str) -> dict | None:
    """Per-marker SIGHTINGS from the draft corpus: seen, taken, mean pick index.

    *** THIS IS THE ONLY METRIC WITH USABLE n FOR A RARE. *** A single-copy rare reaches only a
    handful of decks a generation, so every deck-side rate (played / on-colour) moves by a large
    step per deck and is noise. But the card is SEEN several times more often, because it passes
    around the table and each pass is an observation -- a pass is exactly as informative as a take.
    Needs the draft corpus, which does not close until the set's games finish, so this backfills a
    generation or two behind the dump-based columns.

    *** take_pct AND mean_pick ARE THE SAME NUMBER: take_pct = 1/mean_pick. *** Not a correlation,
    an identity -- a card sits in the pack being seen once per pick until someone takes it, so a
    card taken at pick k contributed exactly k sightings, and summed over takes `seen = sum(picks)`.
    Both are kept because the reciprocal is easier to read at opposite ends (take% for bombs,
    pick for chaff), and a rule of thumb falls out of it -- take% > 50% <=> pick < 2, i.e.
    effectively a first pick. Do NOT report them as two pieces of evidence, and do not read `seen`
    as an exposure count independent of them: taking a card EARLIER shrinks its own denominator, so
    a bomb's sighting count falls as the drafter improves.
    """
    from tools.gen_play_rate import load_universe, load_columns
    uni = load_universe(ROOT / "data/az/draft_universe.bin", ROOT / "data/az/card_matrix.bin")
    out = {m: [0, 0, []] for m in MARKERS}            # seen, taken, pick positions
    any_read = False
    for st in SETS:
        d = next((p for p in (work / gen / st / "d", work / gen / "s0" / "d" / st) if p.exists()), None)
        if d is None:
            continue
        try:
            c = load_columns(d)
        except Exception:
            continue                                   # corpus still open: header says shape (0,)
        any_read = True
        names = list(uni[st].names)
        idx = {n: i for i, n in enumerate(names)}
        off = np.cumsum(np.concatenate([[0], np.asarray(c["n_cand"]).astype(np.int64)]))
        want = {idx[m]: m for m in MARKERS if m in idx}
        if not want:
            continue
        for r in range(len(c["chosen"])):
            cand = c["cand_card"][off[r]:off[r + 1]]
            ch = int(cand[int(c["chosen"][r])])
            pos = int(c["pick_index"][r]) % 15 + 1
            for i in set(cand.tolist()) & want.keys():
                out[want[i]][0] += 1
                if ch == i:
                    out[want[i]][1] += 1
                    out[want[i]][2].append(pos)
    if not any_read:
        return None
    res = {}
    for m in MARKERS:
        k = m.split()[0][:5]
        s, t, p = out[m]
        res[f"{k}_seen"] = s
        res[f"{k}_taken"] = t
        res[f"{k}_take_pct"] = 100 * t / s if s else float("nan")
        res[f"{k}_mean_pick"] = float(np.mean(p)) if p else float("nan")
    return res


def write_picks(work: Path) -> None:
    out = work / "nightly_picks.tsv"
    cols = [f"{m.split()[0][:5]}_{c}" for m in MARKERS for c in PICK_COLS]
    have = set()
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines()[1:]:
            have.add(ln.split("\t")[0])
    else:
        out.write_text("gen\t" + "\t".join(cols) + "\n", encoding="utf-8")
    for g in sorted(p.name for p in work.glob("g[0-9][0-9][0-9]") if p.is_dir()):
        if g in have:
            continue
        try:
            m = picks(work, g)
        except Exception as e:
            print(f"{g} picks: {type(e).__name__}: {e}", flush=True)
            continue
        if not m:
            continue                                   # corpus not closed yet; retry next run
        with out.open("a", encoding="utf-8") as f:
            f.write(g + "\t" + "\t".join(
                f"{m[c]:.2f}" if isinstance(m[c], float) else str(m[c]) for c in cols) + "\n")
        print(f"{g} picks: Sutured Ghoul seen {m['Sutur_seen']} take {m['Sutur_take_pct']:.1f}% "
              f"pick {m['Sutur_mean_pick']:.2f} | Unholy {m['Unhol_seen']} "
              f"{m['Unhol_take_pct']:.1f}% {m['Unhol_mean_pick']:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "data/az/p5r")
    ap.add_argument("--gen", default=None, help="one generation; default = every new one")
    a = ap.parse_args()
    out = a.work / "nightly.tsv"
    have = set()
    if out.exists():
        for ln in out.read_text(encoding="utf-8").splitlines()[1:]:
            have.add(ln.split("\t")[0])
    else:
        out.write_text("gen\t" + "\t".join(COLS) + "\n", encoding="utf-8")
    gens = [a.gen] if a.gen else sorted(p.name for p in a.work.glob("g[0-9][0-9][0-9]") if p.is_dir())
    for g in gens:
        if g in have:
            continue
        try:
            m = measure(a.work, g)
        except Exception as e:                  # a readout must never stop the loop
            print(f"{g}: {type(e).__name__}: {e}", flush=True)
            continue
        if not m:
            continue
        with out.open("a", encoding="utf-8") as f:   # append per row, flushed: a killed run keeps its rows
            f.write(g + "\t" + "\t".join(
                f"{m[c]:.4f}" if isinstance(m[c], float) else str(m[c]) for c in COLS) + "\n")
        print(f"{g}: POOL {m['pool_top2']:.4f}  deck_top2 {m['deck_top2']:.4f}  off_top2 {m['off_top2']:.2f}  "
              f"pip_ratio {m['pip_ratio']:.2f}  cols {m['cols_deck']:.2f}", flush=True)
    write_picks(a.work)


if __name__ == "__main__":
    main()
