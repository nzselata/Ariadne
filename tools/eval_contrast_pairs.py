"""Score strength checkpoints on CETERIS-PARIBUS card pairs -- the metric held-out r cannot see.

*** WHY held-out r IS THE WRONG SCOREBOARD FOR THIS CHANGE ***
The held-out split is by CARD, but the cards are drawn from the same 17lands population, and every
one of them sits at its DESIGNED cost. So "expensive -> stronger" is not effect noise on that test
set, it is a real and stable regularity (designers price better effects higher), and a model that
exploits it scores better while a model that prices mana CAUSALLY scores worse. Anchoring the
castability slopes therefore costs held-out r by construction, and that drop is the expected
signature of the change, not evidence against it.

This tool builds the test the population split cannot: pairs of cards with IDENTICAL normalised
oracle text that differ in cost or body. Within such a pair the effect is held constant, so the
observed strength difference is close to a ceteris-paribus contrast, and ordering it correctly is
exactly what the anchored slopes are supposed to buy.

READ THE SUBSETS, NOT THE HEADLINE. Pair labels carry the targets' own noise, which is comparable to
or larger than the true per-mana effect, so on ALL pairs the signal is buried and every arm scores
about the same. Restricting to a real cost gap and well-measured targets is what makes the contrast
visible. Check significance (McNemar) before reading a subset difference as established.

Note also that large enough lambdas order pairs IDENTICALLY: once beta dominates g(), scaling it
further cannot change a ranking, so the contrast benefit saturates and a larger lambda only costs
extra fit.

    python -m tools.eval_contrast_pairs --ckpt checkpoints/frontier/lambda_0/checkpoint-best.pt \
        checkpoints/prior/w_0.01/checkpoint-best.pt
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
from math import comb
from pathlib import Path

import numpy as np
import torch

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_embed.light_encoder import LightCardEncoder, MtgTokenizer
from mtg_embed.parse import oracle_text_only
from mtg_embed.train_light_strength import TARGETS, StrengthHead, castability_vector

ROOT = Path(__file__).resolve().parent.parent


def norm_text(t: str, name: str) -> str:
    t = t.replace(name, "CARDNAME")
    t = re.sub(r"\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def build_pairs(catalog: Path, strength: Path, target: str):
    feats = CardFeatureTable(catalog)
    tgt = {}
    for line in strength.open(encoding="utf-8"):
        r = json.loads(line)
        tgt[r["card"].lower()] = r
    rows = {}
    for c in json.loads(catalog.read_text(encoding="utf-8")):
        nm = c.get("name", "")
        if "//" in nm:                       # DFC parses as a vanilla body at the wrong cost
            continue
        r = tgt.get(nm.lower())
        if not r or r.get(target) is None:
            continue
        v = feats.vector(nm)
        if v[0] <= 0:
            continue
        seg = c.get("segment", "")
        rows[nm] = dict(name=nm, text=oracle_text_only(seg), seg=seg, v=v,
                        mv=float(v[0] * 10), y=r[target], se=r.get(f"{target}_se", 9.0))
    groups = collections.defaultdict(list)
    for nm, d in rows.items():
        p = [x.strip() for x in d["seg"].split(" | ")]
        coarse = p[1].split("—")[0].strip().lower() if len(p) > 1 else ""
        groups[(coarse, norm_text(d["text"], nm))].append(d)
    pairs = [(a, b) for v in groups.values() for a, b in itertools.combinations(v, 2)
             if a["mv"] != b["mv"] and a["y"] != b["y"]]
    return list(rows.values()), pairs


def load(ckpt: Path, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    tok = MtgTokenizer(ck["vocab"], numeric=bool(ck.get("numeric", False)))
    enc = LightCardEncoder(tok.vocab_size, embedding_dim=ck["embedding_dim"], d_model=ck["d_model"],
                           n_layers=ck["n_layers"], max_len=ck["max_len"],
                           numeric_channel=tok.numeric).to(device).eval()
    enc.load_state_dict(ck["encoder_state_dict"])
    b = ck.get("beta")
    # slope_flex MUST come from the checkpoint. This loader drops state-dict keys the head does not
    # have, so rebuilding a flexible head as a rigid one would silently discard `delta.*` and score
    # a model that never existed -- with no error anywhere.
    head = StrengthHead(ck["embedding_dim"],
                        beta=None if b is None else np.array(b, np.float32),
                        slope_flex=float(ck.get("slope_flex", 0.0)),
                        colour_identity=bool(ck.get("colour_identity", False))).to(device).eval()
    # A run with --prior-weight saves beta as a learned Parameter plus beta_prior/beta_prec. This
    # head is built non-learnable (beta is a buffer, and ck["beta"] already holds the LEARNED
    # value), so drop the keys it does not have rather than failing on them.
    sd = {k: v for k, v in ck["strength_head_state_dict"].items() if k in head.state_dict()}
    head.load_state_dict(sd, strict=True)
    return ck, tok, enc, head


@torch.no_grad()
def score(ck, tok, enc, head, cards, ti, device):
    out = []
    for i in range(0, len(cards), 256):
        b = cards[i:i + 256]
        emb = enc(tok.batch([d["text"] for d in b], ck["max_len"], device))
        f = torch.tensor(np.stack([d["v"] for d in b]), dtype=torch.float32, device=device)
        if head.anchored:
            c = torch.tensor(np.stack([castability_vector(d["seg"], d["v"]) for d in b]),
                             dtype=torch.float32, device=device)
            out.append(head(emb, f, c)[:, ti].cpu().numpy())
        else:
            out.append(head(emb, f)[:, ti].cpu().numpy())
    return np.concatenate(out)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided sign test on the DISCORDANT pairs. Python ints throughout -- 2**n overflows
    silently on a numpy int64 once n > 62 and reports p = 1.0."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return min(2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--strength", type=Path, default=ROOT / "data/17lands/strength_targets.jsonl")
    ap.add_argument("--target", default="gih", choices=list(TARGETS))
    ap.add_argument("--reference", type=int, default=0,
                    help="index into --ckpt used as the McNemar baseline")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cards, pairs = build_pairs(args.catalog, args.strength, args.target)
    ix = {d["name"]: i for i, d in enumerate(cards)}
    print(f"{len(cards)} cards with cost + {args.target}; {len(pairs)} same-text MV-differing pairs")

    ti = TARGETS.index(args.target)
    S, labels = {}, []
    for p in args.ckpt:
        lab = p.parent.name
        labels.append(lab)
        S[lab] = score(*load(p, device), cards, ti, device)

    # *** BODY MUST BE HELD FIXED OR THIS METRIC IS NOT CETERIS-PARIBUS. ***
    # Grouping on normalised TEXT puts every vanilla creature in one bucket (empty text), so
    # "Isamaru {W} 2/2 vs a 7/2 for {1}{B}{B}" counts as a same-text pair -- most pairs are
    # vanilla-vs-vanilla with the body free to differ wildly. An anchored head carries strong
    # mass/kink terms, so it can win those on BODY while telling you nothing about mana. Requiring
    # identical power/toughness leaves cost as the only difference; it cuts the pair count sharply
    # and the effect gets BIGGER, i.e. the contaminated bulk dilutes a real signal toward nothing.
    def same_body(a, b):
        return (a["v"][23], a["v"][24]) == (b["v"][23], b["v"][24])

    subsets = [(0.0, 9.9, False, "all MV-differing (CONTAMINATED)"),
               (0.0, 9.9, True, "body fixed: cost is the only diff"),
               (1.0, 1.0, True, "  ...and |dMV|>=1, se<1.0"),
               (2.0, 1.0, True, "  ...and |dMV|>=2, se<1.0")]
    print(f"\n{'subset':22s} {'n':>5s} " + " ".join(f"{l:>16s}" for l in labels))
    ref = labels[args.reference]
    for dm, se, body, nm in subsets:
        sub = [(a, b) for a, b in pairs if abs(a["mv"] - b["mv"]) >= dm
               and (a["se"] ** 2 + b["se"] ** 2) ** 0.5 < se
               and (same_body(a, b) if body else True)]
        cells = []
        for lab in labels:
            s = S[lab]
            ok = n = 0
            for a, b in sub:
                pa, pb = s[ix[a["name"]]], s[ix[b["name"]]]
                if pa == pb:
                    continue
                ok += (pa > pb) == (a["y"] > b["y"])
                n += 1
            acc = 100 * ok / max(n, 1)
            if lab == ref:
                cells.append(f"{acc:15.1f}%")
            else:
                bb = cc = 0
                sr = S[ref]
                for a, b in sub:
                    t = a["y"] > b["y"]
                    r0 = (sr[ix[a["name"]]] > sr[ix[b["name"]]]) == t
                    r1 = (s[ix[a["name"]]] > s[ix[b["name"]]]) == t
                    bb += r0 and not r1
                    cc += r1 and not r0
                cells.append(f"{acc:9.1f}% p={mcnemar(bb, cc):.2f}")
        print(f"{nm:22s} {len(sub):5d} " + " ".join(cells))
    print(f"\nMcNemar p is vs '{ref}'. Direction matters more than the headline: on ALL pairs the "
          f"label noise buries the contrast.")


if __name__ == "__main__":
    main()
