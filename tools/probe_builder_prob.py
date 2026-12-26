"""What probability does a BUILDER checkpoint assign a named card, on real states?

For questions like "why is this card's probability RISING when a loss term is explicitly pushing
it down?". Play rate is a thresholded readout (the builder fills a fixed number
of slots, so a card only changes status when it crosses others) and `mu` in the corpus is the
chosen action's probability only -- neither shows what the net thinks of a card it did not pick.
This runs the net over a build corpus's actual states and reads pi for the card directly, so two
checkpoints can be compared on IDENTICAL states.

Served exactly as training serves it (factored_build.scores), because serving a net differently
from how it was trained is the costliest bug class in this repo.

    .venv\\Scripts\\python.exe -m tools.probe_builder_prob \\
        --nets a=/tmp/wwdab/on/builder_spell.pt b=/tmp/wwdab/off/builder_spell.pt \\
        --corpus data/az/p5/g021/M10/b --cards "Unholy Strength" "Mind Control" "Doom Blade"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import factored_build as FB                                  # noqa: E402
from tools.draft_state import FactoredBuildBatcher, load_columns, load_universe   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nets", nargs="+", required=True, help="label=path ...")
    ap.add_argument("--corpus", type=Path, required=True, help="a build corpus dir (…/b)")
    ap.add_argument("--cards", nargs="+", required=True)
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--device", default="cpu", help="cpu by default: a live training run owns the GPU")
    ap.add_argument("--detail", action="store_true",
                    help="with the FIRST net, per named card and per deck it was available to: did it make the deck, "
                         "its rank among the legal options at each step, and what was chosen over it -- over every deck "
                         "and over decks whose chosen spells are mostly in the card's colours")
    a = ap.parse_args()

    cols = load_columns(a.corpus)
    fmt = json.loads((a.corpus / "format.json").read_text())
    uni = load_universe(a.universe, a.matrix)[fmt["set"]]
    dev = torch.device(a.device)
    batcher = FactoredBuildBatcher(cols, fmt, uni, dev)
    names = list(uni.names)
    idx = {c: names.index(c) for c in a.cards if c in names}
    missing = [c for c in a.cards if c not in idx]
    if missing:
        print(f"not in {fmt['set']}: {', '.join(missing)}", flush=True)
    if not idx:
        raise SystemExit("no requested card is in this set's universe")

    if a.detail:
        detail(a, batcher, names, idx, uni, dev)
        return
    out: dict[str, dict[str, list[float]]] = {}
    for spec in a.nets:
        label, _, path = spec.partition("=")
        role = FB.Role("spell", Path(path), uni.static_dim, dev, trainable=False)
        acc = {c: [] for c in idx}
        with torch.no_grad():
            for t in range(len(batcher)):
                seat = batcher.seat(t, dev)
                _, logp, legal, _, _ = FB.scores(role, batcher, seat)
                p = logp.exp()
                for c, ci in idx.items():
                    # only steps where the card was actually a legal option
                    m = legal[:, ci]
                    if bool(m.any()):
                        acc[c].extend(p[m, ci].tolist())
        out[label] = acc
        print(f"{label}: {path}", flush=True)

    print()
    labels = list(out)
    w = max(len(c) for c in idx)
    print(f"{'card':<{w}}  " + "  ".join(f"{l:>14}" for l in labels) + "   delta")
    for c in idx:
        means = [float(np.mean(out[l][c])) if out[l][c] else float("nan") for l in labels]
        n = len(out[labels[0]][c])
        cells = "  ".join(f"{1000*m:>10.3f} " for m in means)
        d = (means[-1] - means[0]) * 1000 if len(means) > 1 else float("nan")
        print(f"{c:<{w}}  {cells}   {d:+.3f}   (n={n} legal steps)")
    print("\nvalues are pi x 1000, averaged over every step where the card was legal", flush=True)


def _pips(names) -> np.ndarray:
    """(n, 5) WUBRG: the colours in each card's printed mana cost (catalog segment), by name."""
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    seg = {}
    for e in (cat if isinstance(cat, list) else cat.values()):
        if isinstance(e, dict) and e.get("name"):
            n = e["name"].strip('"').lower()
            seg.setdefault(n, e.get("segment", ""))
            if " // " in n:
                seg.setdefault(n.split(" // ")[0], e.get("segment", ""))
    out = np.zeros((len(names), 5))
    for i, n in enumerate(names):
        cost = seg.get(n.lower(), "").split("|")[0]
        for k, ch in enumerate("WUBRG"):
            out[i, k] = ch in cost.replace("}", "").replace("{", "")
    return out


def detail(a, batcher, names, idx, uni, dev) -> None:
    """Per named card: over the decks it was legal in, made the deck or not, its rank at each legal step, and the cards
    chosen over it -- all decks, and decks whose chosen spells are mostly in the card's colours."""
    from collections import Counter
    label, _, path = a.nets[0].partition("=")
    role = FB.Role("spell", Path(path), uni.static_dim, dev, trainable=False)
    pips = _pips(names)
    stats = {c: {"all": Counter(), "on": Counter(), "rank_on": [], "p_on": [], "p_taken_on": [], "over": Counter()}
             for c in idx}
    with torch.no_grad():
        for t in range(len(batcher)):
            seat = batcher.seat(t, dev)
            _, logp, legal, chosen, _ = FB.scores(role, batcher, seat)
            p = logp.exp().cpu().numpy()
            lg = legal.cpu().numpy().astype(bool)
            ch = chosen.cpu().numpy().astype(int).reshape(-1)
            taken = set(ch.tolist())
            col = pips[sorted(taken)].sum(0) if taken else np.zeros(5)
            for c, ci in idx.items():
                steps = np.flatnonzero(lg[:, ci])
                if not steps.size:
                    continue
                cc = pips[ci].astype(bool)
                # "in the card's colours": every colour of the card is among the deck's two most-used spell colours
                on = bool(cc.any()) and set(np.flatnonzero(cc)) <= set(np.argsort(-col)[:2].tolist())
                made = ci in taken
                s = stats[c]
                s["all"]["decks"] += 1
                s["all"]["made"] += made
                if on:
                    s["on"]["decks"] += 1
                    s["on"]["made"] += made
                    for k in steps:
                        if ch[k] == ci:
                            continue
                        row = p[k][lg[k]]
                        s["rank_on"].append(int((row > p[k, ci]).sum()) + 1)
                        s["p_on"].append(float(p[k, ci]))
                        s["p_taken_on"].append(float(p[k, ch[k]]))
                        if not made:
                            s["over"][names[ch[k]]] += 1
    print(f"{label}: {path}\n")
    for c, s in stats.items():
        d, m = s["all"]["decks"], s["all"]["made"]
        do, mo = s["on"]["decks"], s["on"]["made"]
        print(f"{c}: legal in {d} decks, made {m} ({m / max(d, 1):.0%}); in decks of its colours {do}, made {mo} "
              f"({mo / max(do, 1):.0%})")
        if s["rank_on"]:
            r = np.array(s["rank_on"])
            print(f"   at the steps it was legal and NOT taken (decks of its colours): median rank {int(np.median(r))} of "
                  f"the legal options, mean p {np.mean(s['p_on']):.3f} against the taken card's {np.mean(s['p_taken_on']):.3f}")
            print("   chosen over it most often (decks of its colours it missed): "
                  + ", ".join(f"{n} {k}" for n, k in s["over"].most_common(12)))


if __name__ == "__main__":
    main()
