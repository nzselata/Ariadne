"""Export a mulligan-v2 checkpoint for the Java MulliganHead, with parity fixtures.

The per-card MLP (card_proj) depends only on the card, so its 192-d output is PRECOMPUTED here for
every card in the pool, and so is the format vector; Java does the rest -- deck attention pooling,
deck_proj, the deck/format-queried hand pooling, and the head -- and the V(k) rule itself.

Text format (tabs, because card names contain spaces):
    MULLV2 1
    meta <key> <value>                   skill, is_bo3, max_deck, attn_dim ...
    card <name> <is_land> <cmc> <pipW..pipG x5> <192 floats>
    vec  <name> <n> <floats>             fmt, deck_query
    mat  <name> <rows> <cols> <floats>   row-major, PyTorch (out, in) weight; then its bias as vec
    test <k> <bottom> <on_play> <expected_logit> <hand names |-joined> <deck names |-joined>
    vtarget <sorted deck names |-joined> <on_play> <logit>   empirical P(win | mulligan), V(0) in Java

--all-cards also writes <out>.allcards.bin, every catalog card's struct and card_proj vector, so the Java head reads
ANY card, not only the pools' (the per-card MLP depends on the card alone; an unlisted name was a fallback to Forge):
    b"MULLCARDS1" int32 n int32 dim, then per card: int32 len, utf-8 name, 7 float32 (is_land, cmc, 5 pips), dim float32

The fixtures are real held-out hands scored through MulliganPolicy.score -- the exact serving path,
scalars included -- so Java is checked against what Python would decide, not a re-derivation.

    python tools/export_mulligan_v2.py --ckpt data/az/mulligan_v2_forge.pt --out data/az/mulligan_v2_forge.mull.txt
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
from mtg_az.mulligan_features import CMC_SLOT, LAND_SLOT, MAX_DECK   # noqa: E402
from mtg_az.mulligan_v2_serving import build_policy   # noqa: E402

MAIN_AZ = Path(r"C:\Users\Nadav\Documents\Magic AI\data\az")
PIP_SLOT = 2


def fl(a) -> str:
    return "\t".join("%.9g" % float(x) for x in np.asarray(a, dtype=np.float64).ravel())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--pool", type=Path, nargs="+",
                    default=[ROOT / "data" / "az" / "forge_mulligan_holdout" / "M19W.Forge.pool.json"],
                    help="pool json(s); the export carries every card in their UNION (an unknown card is a Java "
                         "fallback to the policy, so a format's cards must all be here)")
    ap.add_argument("--fixtures", type=Path, default=ROOT / "data" / "az" / "forge_mulligan_holdout" / "M19W.Forge.npz")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data" / "catalog.json")
    ap.add_argument("--embed", type=Path, default=MAIN_AZ / "card_embeddings_script365.bin")
    ap.add_argument("--n-fixtures", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-cards", action="store_true",
                    help="also write <out>.allcards.bin with every catalog card (Java reads it beside the export)")
    ap.add_argument("--empirical-mull", type=Path, default=None,
                    help="corpus dir whose post-mulligan win rate per (deck, play/draw) becomes V(0) in Java "
                         "(`vtarget` records; tools/gate_mulligan_forge.py --empirical-mull is the same rule)")
    ap.add_argument("--empirical-tag", default="M19W", help="set tag of the --empirical-mull corpus")
    ap.add_argument("--vshift", type=Path, default=None,
                    help="gate_mulligan_forge --fit-shift output: `vshift <on_play> <logit>` records, applied in Java "
                         "to every deck WITHOUT a vtarget (the format-level calibration)")
    a = ap.parse_args()

    dev = torch.device("cpu")
    extra = sorted({c for pp in a.pool[1:] for c in json.loads(pp.read_text(encoding="utf-8"))["cards"]})
    if a.all_cards:
        cat = json.loads(a.catalog.read_text(encoding="utf-8"))
        extra = sorted(set(extra) | {it["name"].strip('"') for it in cat if isinstance(it, dict) and "segment" in it})
    pol, table = build_policy(a.ckpt, a.catalog, a.embed, a.pool[0], extra_names=extra, device=dev)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = pol.net
    if net.n_query_scalars:
        raise SystemExit("n_query_scalars > 0 is not supported by the Java port")
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    pool = []
    for pp in a.pool:
        for c in json.loads(pp.read_text(encoding="utf-8"))["cards"]:
            if c not in pool:
                pool.append(c)
    with torch.no_grad():
        cv = net.card_proj(pol.card_feats[:-1]).cpu().numpy()        # (V, 192), pad row dropped
    skill = float(ck.get("skill_mean", 0.5461))
    lines = ["MULLV2\t1",
             "meta\tskill\t%.9g" % skill, "meta\tis_bo3\t1", "meta\tmax_deck\t%d" % MAX_DECK,
             "meta\tattn_dim\t%d" % net.card_dim, "meta\tmax_mulligans\t4",
             "meta\tckpt\t%s" % a.ckpt.name]
    for n in pool:
        i = table.name_to_id[n]
        s = table.struct[i]
        lines.append("card\t%s\t%d\t%s\t%s\t%s" % (n, int(s[LAND_SLOT] > 0.5), "%.9g" % s[CMC_SLOT],
                                                  fl(s[PIP_SLOT:PIP_SLOT + 5]), fl(cv[i])))
    lines.append("vec\tfmt\t%d\t%s" % (pol.fmt_vec.numel(), fl(pol.fmt_vec.cpu().numpy())))
    lines.append("vec\tdeck_query\t%d\t%s" % (sd["deck_pool.query"].size, fl(sd["deck_pool.query"])))
    for name, key in (("deck_proj", "deck_proj.0"), ("hand_query", "hand_pool.to_query"),
                      ("head0", "head.0"), ("head2", "head.2"), ("head4", "head.4")):
        w, b = sd[key + ".weight"], sd[key + ".bias"]
        lines.append("mat\t%s\t%d\t%d\t%s" % (name, w.shape[0], w.shape[1], fl(w)))
        lines.append("vec\t%s_b\t%d\t%s" % (name, b.size, fl(b)))

    if a.empirical_mull is not None:
        from tools.gate_mulligan_forge import empirical_targets
        for (key, op), lg in sorted(empirical_targets(a.empirical_mull, a.empirical_tag).items()):
            lines.append("vtarget\t%s\t%d\t%.9g" % (key, op, lg))
    if a.vshift is not None:
        for op, rec in sorted(json.loads(a.vshift.read_text()).items()):
            lines.append("vshift\t%d\t%.9g" % (int(op), rec["shift"]))

    z = np.load(a.fixtures)
    zpool = json.loads(a.fixtures.with_name(a.fixtures.name.replace(".npz", ".pool.json")).read_text(
        encoding="utf-8"))["cards"]
    lut = np.array([table.name_to_id[n] for n in zpool], dtype=np.int64)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(z["won"]), a.n_fixtures, replace=False)
    for j, r in enumerate(pick):
        h = z["hand"][r]
        h = lut[h[h >= 0]]
        d = z["deck_cards"][z["deck_ref"][r]]
        d = lut[d[d >= 0]]
        # vary k / bottom across fixtures so every scalar path is exercised, not just the corpus's
        k = int(j % 4)
        bottom = int(k if j % 2 == 0 else 0)
        op = float(z["on_play"][r])
        exp = float(pol.score(h[None, :], d, bottom, k, op, skill, 1.0)[0])
        lines.append("test\t%d\t%d\t%d\t%.9g\t%s\t%s" % (k, bottom, int(op), exp,
                                                        "|".join(table.names[x] for x in h),
                                                        "|".join(table.names[x] for x in d)))
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.all_cards:
        import struct
        side = a.out.with_name(a.out.name + ".allcards.bin")
        with open(side, "wb") as fh:
            fh.write(b"MULLCARDS1" + struct.pack("<ii", len(table.names), cv.shape[1]))
            for i, n in enumerate(table.names):
                b = n.encode("utf-8")
                st = table.struct[i]
                fh.write(struct.pack("<i", len(b)) + b)
                fh.write(np.asarray([float(st[LAND_SLOT] > 0.5), st[CMC_SLOT], *st[PIP_SLOT:PIP_SLOT + 5]],
                                    dtype="<f4").tobytes())
                fh.write(np.asarray(cv[i], dtype="<f4").tobytes())
        print("wrote %s: %d cards" % (side, len(table.names)), flush=True)
    print("wrote %s: %d cards, %d fixtures, skill %.4f" % (a.out, len(pool), a.n_fixtures, skill))


if __name__ == "__main__":
    main()
