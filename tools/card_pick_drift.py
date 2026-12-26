"""Which CARDS does the drafter take higher than it used to, and higher than Forge?

Reads one generation's draft corpus (the real pack/pool contexts the actor drafted in), scores every
pick with two drafter checkpoints, and reports per card how often each net takes it and where each
net ranks it inside its pack. Three questions in one table:

  * what has TRAINING moved -- current vs the warm start (or any --ref checkpoint), paired on the
    identical contexts, with a standard error, so a small wobble is not read as a preference;
  * what the net LIKES in absolute terms -- its implied M10 pick order;
  * where we DISAGREE with Forge -- our order against res/draft/rankings/<set>.rnk, which is
    essentially 17lands' ordering.

*** THE UNIT IS "BEATS%", NOT MEAN PROBABILITY. *** A card's mean pick probability depends on what
else was in its packs and on how committed the pool already was, so it ranks cards by the company
they kept. `beats%` is the fraction of the OTHER legal cards in the same pack the net ranked below
it, averaged over that card's packs -- a card-vs-card comparison that survives aggregation and is
directly comparable to a rank order. Both are printed; only beats% is sorted on.

The net is served exactly as `train_draft_rnad` serves it: rows grouped by `absent_key` first (a
batch may not mix rows where the actor SKIPPED the seen/sequence modules with rows where it applied
them) and the same masked log-softmax over the candidate axis.

    .venv\\Scripts\\python.exe -m tools.card_pick_drift --draft-corpus data/az/p4/g028/d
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

from mtg_deckbuild.draft_net import DraftNet                      # noqa: E402
from tools.draft_state import (DraftBatcher, load_columns,        # noqa: E402
                               load_universe)
from tools import forge_paths                                     # noqa: E402


def score(net, batcher, cols, n_rows, device, batch_size):
    """Per (row, candidate): the net's probability, and the fraction of the pack it beats."""
    n_cand = np.asarray(cols["n_cand"]).astype(np.int64)
    cand_off = np.concatenate([[0], np.cumsum(n_cand)])
    prob = np.zeros(int(cand_off[-1]), dtype=np.float64)
    beats = np.zeros(int(cand_off[-1]), dtype=np.float64)
    key = batcher.absent_key(np.arange(n_rows))
    net.eval()
    with torch.no_grad():
        for k in (0, 1):
            rows_k = np.flatnonzero(key == k)
            for lo in range(0, len(rows_k), batch_size):
                rows = rows_k[lo:lo + batch_size]
                state, legal, _ = batcher.batch(rows, device)
                logits, _ = net(**state)
                # Exactly the trainer's line: forward already masked, mask again rather than
                # diverge from the code path that produced the policy being compared.
                p = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1).exp()
                p = (p * legal).cpu().numpy()
                lg = logits.masked_fill(legal <= 0, float("-inf")).cpu().numpy()
                for b, r in enumerate(rows):
                    k_r = int(n_cand[r])
                    o = int(cand_off[r])
                    prob[o:o + k_r] = p[b, :k_r]
                    v = lg[b, :k_r]
                    # Fraction of the OTHER cards in the pack this one outranks. A singleton pack
                    # (the last card) carries no comparison: 0.5, not 1.0.
                    beats[o:o + k_r] = (0.5 if k_r < 2 else
                                        ((v[:, None] > v[None, :]).sum(1) - 0) / (k_r - 1))
    return prob, beats, cand_off


def per_card(prob, beats, cand_off, cand_card, n_cards):
    """Sum each per-candidate quantity onto its card."""
    n = np.zeros(n_cards)
    sp = np.zeros(n_cards)
    sb = np.zeros(n_cards)
    np.add.at(n, cand_card, 1.0)
    np.add.at(sp, cand_card, prob)
    np.add.at(sb, cand_card, beats)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, sp / n, sb / n


def forge_ranks(set_code: str) -> dict[str, int]:
    p = forge_paths.RANKINGS_DIR / f"{set_code.lower()}.rnk"
    out: dict[str, int] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) >= 2:
            out[parts[1].strip()] = int(parts[0][1:])
    return out


def card_groups(names: list[str]) -> dict[str, list[str]]:
    """Colour and creature/non-creature, from the catalog's `segment` (cost | type | text | P/T)."""
    seg = {}
    for row in json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8")):
        seg.setdefault(row["name"], row.get("segment", ""))
    groups: dict[str, list[str]] = {}
    for nm in names:
        parts = seg.get(nm, "").split("|")
        cost, typ = (parts[0] if parts else ""), (parts[1] if len(parts) > 1 else "")
        cols = sorted({ch for ch in "WUBRG" if "{" + ch + "}" in cost})
        key = "".join(cols) if cols else ("land" if "Land" in typ else "colourless")
        groups.setdefault(key if len(key) <= 1 else "multicolour", []).append(nm)
        groups.setdefault("creature" if "Creature" in typ else "non-creature", []).append(nm)
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft-corpus", type=Path, required=True, help="a generation's d/ directory")
    ap.add_argument("--drafter", type=Path, default=ROOT / "data/az/p4/drafter.pt")
    ap.add_argument("--ref", type=Path, default=ROOT / "data/az/p4/warm/drafter.pt",
                    help="the checkpoint to measure drift AGAINST (default: the warm start, so the "
                         "delta is everything the loop has learned)")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--device", default="cpu", help="cpu by default: this is a few seconds of work "
                                                    "and the GPU belongs to whatever is training")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-packs", type=int, default=40,
                    help="cards seen in fewer packs than this are listed but never ranked")
    ap.add_argument("--out", type=Path, default=None, help="write the full table as TSV")
    a = ap.parse_args()

    cols = load_columns(a.draft_corpus)
    fmt = json.loads((a.draft_corpus / "format.json").read_text())
    u = load_universe(a.universe, a.matrix)[fmt["set"]]
    device = torch.device(a.device)
    batcher = DraftBatcher(cols, fmt, u, device)
    n_rows = len(cols["chosen"])
    cand_card = np.asarray(cols["cand_card"]).astype(np.int64)

    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = DraftNet(static_dim=u.static_dim, d_model=ck["d_model"])
        net.load_state_dict(ck["model_state_dict"])
        return net.to(device)

    print(f"{fmt['set']}: {n_rows:,} picks, {len(cand_card):,} card-in-pack sightings, "
          f"{u.n_cards} cards\n  cur {a.drafter}\n  ref {a.ref}", flush=True)
    pc, bc, off = score(load(a.drafter), batcher, cols, n_rows, device, a.batch)
    pr, br, _ = score(load(a.ref), batcher, cols, n_rows, device, a.batch)

    n, p_cur, b_cur = per_card(pc, bc, off, cand_card, u.n_cards)
    _, p_ref, b_ref = per_card(pr, br, off, cand_card, u.n_cards)
    # Paired: the two nets saw the identical sightings, so the delta's error is the sd of the
    # per-sighting difference, not of either net's own spread across packs.
    d = bc - br
    sd = np.zeros(u.n_cards)
    s2 = np.zeros(u.n_cards)
    np.add.at(sd, cand_card, d)
    np.add.at(s2, cand_card, d * d)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_d = sd / n
        se = np.sqrt(np.maximum(s2 / n - mean_d ** 2, 0) / np.maximum(n - 1, 1))

    fr = forge_ranks(fmt["set"])
    ok = n >= a.min_packs
    order = np.full(u.n_cards, -1)
    order[np.argsort(-np.where(ok, b_cur, -np.inf))] = np.arange(u.n_cards)
    # Forge ranks every card in the set; restrict its order to the cards WE ranked, so the two
    # orders count the same population and a rank difference means a disagreement, not a gap.
    fr_ours = sorted((fr.get(u.names[i], 10 ** 6), i) for i in range(u.n_cards) if ok[i])
    forge_pos = {i: k for k, (_, i) in enumerate(fr_ours)}

    rows = []
    for i in range(u.n_cards):
        if not ok[i]:
            continue
        rows.append(dict(card=u.names[i], packs=int(n[i]), pick=100 * p_cur[i],
                         beats=100 * b_cur[i], beats_ref=100 * b_ref[i], d=100 * mean_d[i],
                         se=100 * se[i], ours=int(order[i]) + 1,
                         forge=forge_pos.get(i, -1) + 1))

    def table(rs, title, keys=("packs", "pick", "beats", "d", "ours", "forge")):
        print(f"\n{title}")
        print(f"  {'card':<28}{'packs':>6}{'pick%':>7}{'beats%':>8}{'d beats%':>10}"
              f"{'ours':>6}{'forge':>6}")
        for r in rs:
            print(f"  {r['card'][:28]:<28}{r['packs']:>6}{r['pick']:>7.1f}{r['beats']:>8.1f}"
                  f"{r['d']:>+8.1f}+-{r['se']:<4.1f}{r['ours']:>4}{r['forge']:>6}")

    by_d = sorted(rows, key=lambda r: -r["d"])
    table(by_d[:a.top], f"LEARNED TO TAKE HIGHER (vs {a.ref.parent.name}/{a.ref.name})")
    table(by_d[::-1][:a.top], "LEARNED TO TAKE LOWER")
    by_b = sorted(rows, key=lambda r: -r["beats"])
    table(by_b[:a.top], "THE NET'S OWN TOP OF THE PICK ORDER")
    table(by_b[::-1][:a.top], "THE NET'S OWN BOTTOM OF THE PICK ORDER")
    have_forge = [r for r in rows if r["forge"] > 0]
    if have_forge:
        for r in have_forge:
            r["vs_forge"] = r["forge"] - r["ours"]          # + = we take it higher than Forge does
        by_f = sorted(have_forge, key=lambda r: -r["vs_forge"])
        table(by_f[:a.top], "WE RATE HIGHER THAN FORGE (by rank positions)")
        table(by_f[::-1][:a.top], "WE RATE LOWER THAN FORGE")
        o = np.array([r["ours"] for r in have_forge], dtype=float)
        f = np.array([r["forge"] for r in have_forge], dtype=float)
        rho = np.corrcoef(o, f)[0, 1]
        print(f"\nrank correlation with Forge over {len(have_forge)} cards: rho {rho:+.3f}")

    # Card lists are easy to over-read one name at a time; the roll-up says whether a preference is
    # about a handful of cards or about a whole colour. Weighted by SIGHTINGS, so it is the drift in
    # what the drafter actually faced, not an average over the set list.
    by_name = {r["card"]: r for r in rows}
    print(f"\n{'group':<14}{'cards':>6}{'sightings':>10}{'beats% cur':>12}{'d beats%':>10}")
    gs = card_groups(u.names[:u.n_cards])
    for g, members in sorted(gs.items(), key=lambda kv: -sum(
            by_name[m]["packs"] for m in kv[1] if m in by_name)):
        ms = [by_name[m] for m in members if m in by_name]
        if not ms:
            continue
        w = np.array([m["packs"] for m in ms], dtype=float)
        print(f"  {g:<12}{len(ms):>6}{int(w.sum()):>10}"
              f"{np.average([m['beats'] for m in ms], weights=w):>12.1f}"
              f"{np.average([m['d'] for m in ms], weights=w):>+10.1f}")

    if a.out:
        cols_out = ["card", "packs", "pick", "beats", "beats_ref", "d", "se", "ours", "forge"]
        a.out.write_text("\n".join(["\t".join(cols_out)] + [
            "\t".join(str(round(r[c], 4) if isinstance(r[c], float) else r[c]) for c in cols_out)
            for r in sorted(rows, key=lambda r: r["ours"])]), encoding="utf-8")
        print(f"\nfull table -> {a.out}")


if __name__ == "__main__":
    main()
