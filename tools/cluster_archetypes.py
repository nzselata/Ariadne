"""Which archetypes does a format's decklist record hold? Cluster the merged decks by card overlap and name each cluster.

Sites name decks inconsistently ("Abzan Midrange" / "Abzan Control" / "Abzan"), and MTGGoldfish names MTGO decks by
colour alone ("WBG"), so a site's label cannot be the archetype. A deck is its MAIN deck: square-rooted copies of each
nonbasic card, weighted by inverse document frequency (a card in every deck says nothing about which deck this is),
unit length.

*** WARD, NOT AVERAGE LINKAGE. *** Builds of one colour family share their best cards and mana base (every Abzan deck
runs Siege Rhino, Abzan Charm and the same lands), and average linkage chains them into one cluster even where the
builds play opposite roles (Abzan Aggro and Abzan Control are different matchups). Ward splits a large, tight group
by its internal structure. Its cost is that it forces every one-off brew into some cluster, so a deck whose similarity
to its cluster's centre is below --min-sim is assigned to "other" (-1) rather than allowed to blur an archetype.

A cluster is named by the most common paper label among its decks when that label covers at least a third of them
and no larger cluster holds it; otherwise by its colours and top NONLAND signature card (largest centre weight). A
name a person gave in <root>/archetype_names.tsv (archetype id -> name) overrides both. Its colours
are those of the nonland cards most of its decks play; its cohesion is the mean similarity of its decks to its
centre, and a low one marks a grab-bag. Writes archetypes.tsv (largest first) and deck_archetypes.tsv (deck id ->
cluster, similarity to the centre).

Each list's ANCHOR (deck_anchors.tsv), the card its archetype is built around: the non-land main-deck card that adds
most to the list's similarity to its archetype's centre (its weight in the list times its weight in the centre), so a
card every build of the archetype plays, and few other archetypes do, wins over a card the whole format plays. An
outlier ("other") has no archetype centre, so it is scored against the centre of the Ward cluster it was cut from.

    .venv\\Scripts\\python.exe -m tools.cluster_archetypes --root data/constructed/std_frf_2015
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.card_play_rates import COST_FIELD, card_colours  # noqa: E402

BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
WUBRG = "WUBRG"
MTGO_EVENT = re.compile(r"Daily|Champs|Challenge|PTQ #|MTGO")


def read_dck(p: Path, section: str = "Main") -> Counter:
    main, part = Counter(), None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            part = line.strip("[]")
            continue
        m = re.match(r"(\d+)\s+(.+)$", line)
        if m and part == section:
            main[m.group(2)] += int(m.group(1))
    return main


def is_land(names) -> np.ndarray:
    """From each card's type line in data/catalog.json: field 1 of its segment, or field 0 when it has no cost."""
    import json
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    seg = {c["name"]: c.get("segment", "") for c in cat if isinstance(c, dict) and c.get("name")}
    out = np.zeros(len(names), dtype=bool)
    for i, nm in enumerate(names):
        f = [x.strip() for x in seg.get(nm, "").split("|")]
        typ = f[1] if COST_FIELD.match(f[0]) and len(f) > 1 else f[0]
        out[i] = "Land" in typ.split()
    return out


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="holds decks.tsv and dck/ from merge_constructed_decks")
    ap.add_argument("--clusters", type=int, default=30, help="Ward clusters, before outliers are set aside")
    ap.add_argument("--min-sim", type=float, default=0.3,
                    help="a deck less similar than this to its cluster's centre is 'other', not the archetype")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader((a.root / "decks.tsv").open(encoding="utf-8"), delimiter="\t")
            if not r["illegal"]]
    decks = [read_dck(a.root / "dck" / f"{r['id']}.dck") for r in rows]
    vocab = sorted({c for d in decks for c in d if c not in BASICS})
    col = {c: i for i, c in enumerate(vocab)}
    X = np.zeros((len(decks), len(vocab)), dtype=np.float64)
    for i, d in enumerate(decks):
        for c, q in d.items():
            if c in col:
                X[i, col[c]] = np.sqrt(q)
    df = (X > 0).sum(0)
    X *= np.log(len(decks) / np.maximum(df, 1))[None, :]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    print(f"{len(decks)} legal decks, {len(vocab)} distinct nonbasic cards", flush=True)

    from scipy.cluster.hierarchy import fcluster, linkage
    raw = fcluster(linkage(X, method="ward"), t=a.clusters, criterion="maxclust")
    # outliers out, then centres from the decks that stay
    sim = np.zeros(len(decks))
    for c in np.unique(raw):
        idx = np.flatnonzero(raw == c)
        sim[idx] = X[idx] @ unit(X[idx].sum(0))
    ward = raw.copy()
    raw = np.where(sim >= a.min_sim, raw, -1)
    order = [c for c, _ in Counter(raw[raw >= 0].tolist()).most_common()]   # largest cluster first
    final = np.array([order.index(c) if c >= 0 else -1 for c in raw], dtype=np.int64)
    n_arch = final.max() + 1

    colours = {c: v for c, v in zip(vocab, card_colours(vocab))}
    land = is_land(vocab)
    out = (a.root / "archetypes.tsv").open("w", encoding="utf-8")
    out.write("archetype\tname\tcolours\tdecks\tpaper\tmtgo\tcohesion\tpaper_labels\tsignature\n")
    da = (a.root / "deck_archetypes.tsv").open("w", encoding="utf-8")
    da.write("id\tarchetype\tsimilarity\n")
    is_paper = np.array([not MTGO_EVENT.search(r["event"]) for r in rows])
    n_paper_all, n_mtgo_all = int(is_paper.sum()), int((~is_paper).sum())
    print(f"\n{n_arch} archetypes (Ward, {a.clusters} clusters, outliers below similarity {a.min_sim}); "
          f"shares of paper / MTGO decks; cohesion = mean similarity to the centre:", flush=True)
    used = set()
    # <root>/archetype_names.tsv (archetype id -> name): names a person gave, kept across re-runs. Only valid while the
    # clustering is unchanged -- a re-run that moves clusters must have its names checked again.
    nf = a.root / "archetype_names.tsv"
    given = ({int(r["archetype"]): r["name"] for r in csv.DictReader(nf.open(encoding="utf-8"), delimiter="\t")}
             if nf.exists() else {})
    for g in list(range(n_arch)) + [-1]:
        idx = np.flatnonzero(final == g)
        if not len(idx):
            continue
        v = unit(X[idx].sum(0))
        sims = X[idx] @ v
        for i, s in zip(idx, sims):
            da.write(f"{rows[i]['id']}\t{g}\t{s:.3f}\n")
        use = np.zeros(5)
        for i in idx:
            cs = np.zeros(5, dtype=bool)
            for c in decks[i]:
                if c in colours:
                    cs |= colours[c]
            use += cs
        cols = "".join(WUBRG[b] for b in range(5) if use[b] > 0.5 * len(idx)) or "C"
        paper = [rows[i] for i in idx if is_paper[i]]
        # MTGTop8 sometimes files a deck under its event's placing ("GRAND PRIX MEMPHIS TOP 8"), not a deck name
        labels = Counter(r["archetype"] for r in paper if not re.search(r"(?i)\btop\s*\d+\b", r["archetype"])
                         ).most_common(3)
        # the signature names the deck, so it is its NONLAND cards: a control cluster's heaviest centre weights are
        # often its dual lands, and "WUB Drowned Catacomb" says nothing about what the deck is
        sig = [vocab[j] for j in np.argsort(-v) if not land[j]][:6]
        if g < 0:
            name = "other"
        elif labels and labels[0][1] >= len(paper) / 3 and labels[0][0] not in used:
            name = labels[0][0]
        else:
            name = f"{cols} {sig[0]}"
        name = given.get(g, name)
        used.add(name)
        n_p, n_m = len(paper), len(idx) - len(paper)
        out.write(f"{g}\t{name}\t{cols}\t{len(idx)}\t{n_p}\t{n_m}\t{sims.mean():.3f}\t"
                  f"{'; '.join(f'{l} {n}' for l, n in labels)}\t{'; '.join(sig)}\n")
        print(f"  {g:2d} {cols:5s} {name[:28]:28s} paper {100 * n_p / max(n_paper_all, 1):5.1f}%  "
              f"MTGO {100 * n_m / max(n_mtgo_all, 1):5.1f}%  coh {sims.mean():.2f} | {', '.join(sig[:4])}",
              flush=True)
    out.close()
    da.close()

    # each list's anchor, against its archetype's centre (an outlier: its Ward cluster's)
    na = (a.root / "deck_anchors.tsv").open("w", encoding="utf-8")
    na.write("id\tarchetype\tanchor\tshare\n")
    centre = {}
    for i in range(len(decks)):
        key = (int(final[i]), int(ward[i])) if final[i] < 0 else (int(final[i]), -1)
        if key not in centre:
            idx = np.flatnonzero(final == final[i]) if final[i] >= 0 else np.flatnonzero(ward == ward[i])
            centre[key] = unit(X[idx].sum(0))
        contrib = np.where(land, 0.0, X[i] * centre[key])
        j = int(np.argmax(contrib))
        # share: the anchor's part of the list's whole similarity to that centre
        na.write(f"{rows[i]['id']}\t{final[i]}\t{vocab[j]}\t{contrib[j] / max(float(X[i] @ centre[key]), 1e-12):.3f}\n")
    na.close()
    print(f"wrote {a.root / 'deck_anchors.tsv'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
