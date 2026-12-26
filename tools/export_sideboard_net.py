"""Export the sideboarder (mtg_deckbuild.sideboard_net.SideboardNet) for the Java port, with the card projection of
every catalog card and parity fixtures Java must reproduce before it loads.

Three files beside --out:
  <out>          "SBNET1", int32 feat_dim d heads our_blocks, int32 tensor count, then per tensor: int32 name length,
                 utf-8 name, int32 ndim, int32 dims, float32 data (row-major, PyTorch layout).
  <out>.cards    "SBCARDS1", int32 n, int32 d, then per card: int32 name length, utf-8 name, d float32 -- card_proj of
                 the card's features (depends on the card alone, so precomputed: Java reads ANY catalog card).
  <out>.fixtures one line per fixture, tab-separated: our cards (name:main:side|...), their cards (name:w:rev|...),
                 on_play, game, expected values (|-joined) -- real end-of-game estimate rows through the PyTorch forward.

    .venv\\Scripts\\python.exe -m tools.export_sideboard_net --ckpt checkpoints/sideboard/kernel_v2.pt \\
        --eog data/az/eog_estimates_pool50.npz --out checkpoints/sideboard/kernel_v2.sbnet
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.mulligan_features import LAND_SLOT, MulliganCardTable  # noqa: E402
from mtg_deckbuild.sideboard_net import SideboardNet  # noqa: E402
from tools.train_sideboarder import FMT, read_75  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--eog", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--fixtures", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = SideboardNet(**ck["cfg"])
    net.load_state_dict(ck["state"])
    net.eval()
    cfg = ck["cfg"]
    sd = {k: v.detach().float().numpy() for k, v in net.state_dict().items()}
    with open(a.out, "wb") as fh:
        fh.write(b"SBNET1" + struct.pack("<4i", cfg["feat_dim"], cfg["d"], cfg["heads"], cfg["our_blocks"]))
        fh.write(struct.pack("<i", len(sd)))
        for k, v in sd.items():
            b = k.encode("utf-8")
            fh.write(struct.pack("<i", len(b)) + b + struct.pack("<i", v.ndim) + struct.pack(f"<{v.ndim}i", *v.shape))
            fh.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
    print(f"wrote {a.out}: {len(sd)} tensors", flush=True)

    # every catalog card's card_proj output
    cat = json.loads(a.catalog.read_text(encoding="utf-8"))
    names = sorted({it["name"].strip('"') for it in cat if isinstance(it, dict) and "segment" in it})
    table = MulliganCardTable(names, a.catalog, Path(ck["embed"]))
    feats = torch.from_numpy(np.concatenate([table.embed, table.struct], axis=1).astype(np.float32))
    with torch.no_grad():
        proj = torch.cat([net.card_proj(feats[s:s + 8192]) for s in range(0, len(names), 8192)]).numpy()
    side = a.out.with_name(a.out.name + ".cards")
    with open(side, "wb") as fh:
        fh.write(b"SBCARDS1" + struct.pack("<2i", len(names), proj.shape[1]))
        for n, v in zip(names, proj):
            b = n.encode("utf-8")
            fh.write(struct.pack("<i", len(b)) + b + np.asarray(v, dtype="<f4").tobytes())
    print(f"wrote {side}: {len(names):,} cards", flush=True)

    # the main-deck prior's opponent: the format's average deck (name, average copies)
    # T, the price of a nat of the main-deck prior (learned with the sideboarder); the board reads it from here
    a.out.with_name(a.out.name + ".temp").write_text(f"{float(ck.get('T', 0.005)):.9g}\n", encoding="utf-8")
    # beta, the main-deck prior's weight in the board's logits (the fading warm start); 1 for a net trained before it
    a.out.with_name(a.out.name + ".prior").write_text(f"{float(ck.get('prior_weight', 1.0)):.9g}\n", encoding="utf-8")
    field = ck.get("field")
    if field is not None:
        fpath = a.out.with_name(a.out.name + ".field.tsv")
        fpath.write_text("".join(f"{c}\t{w_:.9g}\n" for c, w_ in zip(field, ck["field_w"])), encoding="utf-8")
        print(f"wrote {fpath}: {len(field)} cards", flush=True)
    # fixtures: real rows, through the same forward the trainer and the readout use
    cid = {n: i for i, n in enumerate(names)}
    is_land = table.struct[:, LAND_SLOT] > 0.5
    eog = dict(np.load(a.eog))
    proper = {it["name"].strip('"').lower(): it["name"].strip('"') for it in cat if isinstance(it, dict) and "name" in it}
    vnames = [proper.get(str(v), str(v)) for v in eog["vocab"]]
    rng = np.random.default_rng(0)
    lines = []
    for r in rng.choice(len(eog["my_deck"]), a.fixtures, replace=False):
        l75 = read_75(FMT / "dck" / f"{eog['my_deck'][r]}.dck")
        cs = [c for c in sorted(l75) if c in cid and not is_land[cid[c]]]
        ev = eog["est_val"][r]
        keep = ev > 0
        th = [vnames[i] for i in eog["est_idx"][r][keep]]
        th_w = ev[keep].astype(np.float32)
        seen = set(eog["seen_idx"][r][eog["seen_val"][r] > 0].tolist())
        th_r = np.array([float(i in seen) for i in eog["est_idx"][r][keep]], np.float32)
        th_keep = [j for j, n in enumerate(th) if n in cid]
        th, th_w, th_r = [th[j] for j in th_keep], th_w[th_keep], th_r[th_keep]
        on_play, game = int(rng.integers(2)), 2
        # a board-policy step: some copies of each card already placed, the rest of its copies still available
        cap = [min(l75[c][0] + l75[c][1], 4) for c in cs]
        pl = [int(rng.integers(cap_ + 1)) for cap_ in cap]
        with torch.no_grad():
            m = net(feats[[cid[c] for c in cs]].unsqueeze(0),
                    torch.tensor([[[l75[c][0] / 4, l75[c][1] / 4, float(l75[c][0] > 0), float(l75[c][0] == 0)]
                                   for c in cs]]),
                    torch.ones(1, len(cs), dtype=torch.bool), feats[[cid[n] for n in th]].unsqueeze(0),
                    torch.from_numpy(th_w).unsqueeze(0), torch.from_numpy(th_r).unsqueeze(0),
                    torch.tensor([[float(on_play), float(game - 2)]]),
                    placed=torch.tensor([[[p_ / 4, (c_ - p_) / 4] for p_, c_ in zip(pl, cap)]]))[0].numpy()
            pol = ""
            if field is not None:
                ff = feats[[cid[c] for c in field]].unsqueeze(0)
                fw = torch.tensor([ck["field_w"]], dtype=torch.float32)
                pool = torch.tensor([[c_ / 4 for c_ in cap]])
                lg = net(feats[[cid[c] for c in cs]].unsqueeze(0),
                         torch.stack([torch.zeros_like(pool), pool, torch.zeros_like(pool), torch.zeros_like(pool)], -1),
                         torch.ones(1, len(cs), dtype=torch.bool), ff, fw, torch.zeros_like(fw),
                         torch.tensor([[float(on_play), -1.0]]),
                         placed=torch.tensor([[[p_ / 4, (c_ - p_) / 4] for p_, c_ in zip(pl, cap)]]),
                         head="policy")[0].numpy()
                pol = "|".join(f"{x:.9g}" for x in lg)
        lines.append("\t".join([
            "|".join(f"{c}:{l75[c][0]}:{l75[c][1]}" for c in cs),
            "|".join(f"{n}:{w:.9g}:{int(rv)}" for n, w, rv in zip(th, th_w, th_r)),
            str(on_play), str(game), "|".join(f"{x:.9g}" for x in m),
            "|".join(f"{p_}:{c_ - p_}" for p_, c_ in zip(pl, cap)), pol]))
    # each list's usual copies: its archetype's average main-deck copies of each card (the board rule's cut cost)
    import csv as _csv
    names_a = {r[0]: r[1] for r in _csv.reader(open(FMT / "archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = {r[0]: names_a.get(r[1], r[1]) for r in _csv.reader(open(FMT / "deck_archetypes.tsv", encoding="utf-8"),
                                                               delimiter="\t") if r and r[0] != "id"}
    by_a: dict[str, list[str]] = {}
    for dpath in sorted((FMT / "dck").glob("*.dck")):
        by_a.setdefault(arch.get(dpath.stem, "?"), []).append(dpath.stem)
    with open(a.out.with_name(a.out.name + ".usual.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        for f, ds in sorted(by_a.items()):
            ls = {dd: read_75(FMT / "dck" / f"{dd}.dck") for dd in ds}
            cs_ = sorted({c for l_ in ls.values() for c in l_})
            mean = {c: float(np.mean([l_.get(c, [0, 0])[0] for l_ in ls.values()])) for c in cs_}
            for dd, l_ in ls.items():
                for c in l_:
                    fh.write(f"{dd}\t{c}\t{mean[c]:.4f}\n")
    print(f"wrote {a.out.name}.usual.tsv: usual copies for {sum(len(v) for v in by_a.values()):,} lists", flush=True)
    fx = a.out.with_name(a.out.name + ".fixtures")
    fx.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {fx}: {len(lines)} fixtures", flush=True)


if __name__ == "__main__":
    sys.exit(main())
