"""How does the constructed spell fill change with the land count it is told to build for? For a few anchors and a
range of forced land counts L, fill 60 - L spells around the anchor with a spell net that reads the land count
(DeckBuilderNet.land_proj, tools/train_constructed_builder.py --land-input), and report the curve, the colours and how
close each fill stays to the anchor's own real lists.

The question is the coupling the land count is meant to have -- a little more land, a little more expensive spells --
and where it breaks: an aggro anchor told to build for midrange land counts may stop being its archetype at all.

The decode is NetBuilder.apportionRequery's: the spell net re-queried before every spell, the spell drawn by
share^(1/T) among the top (spells still needed + --topk) legal cards (T=0: the best). Per (anchor, L, build) one row in
<out>/fills.tsv, flushed as it is written; a summary per (anchor, L) at the end.

    .venv\\Scripts\\python.exe -m tools.forced_land_fill --nets data/constructed/std_frf_2015/builder/imit_v2 \\
        --out data/constructed/std_frf_2015/builds/forced_L_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import factored_build as FB  # noqa: E402
from tools.card_play_rates import COST_FIELD, card_colours  # noqa: E402
from tools.draft_state import FactoredBuildBatcher  # noqa: E402
from tools.train_constructed_builder import DECK, FMT, base_state, load_format, load_lists  # noqa: E402


def mana_values(names) -> np.ndarray:
    """Each card's mana value from its cost in data/catalog.json ({X} counts 0, a hybrid or Phyrexian symbol 1)."""
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    seg = {c["name"]: c.get("segment", "") for c in cat if isinstance(c, dict) and c.get("name")}
    out = np.zeros(len(names), np.float32)
    for i, n in enumerate(names):
        f = seg.get(n, "").split("|")[0].strip()
        if COST_FIELD.match(f):
            out[i] = sum(int(t) if t.isdigit() else (0 if t == "X" else 1) for t in re.findall(r"\{([^}]+)\}", f))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nets", type=Path, required=True, help="holds builder_spell.pt with the land-count input")
    ap.add_argument("--fmt", type=Path, default=FMT)
    ap.add_argument("--universe", type=Path, default=FMT / "builder" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=FMT / "builder" / "card_matrix.bin")
    ap.add_argument("--set", default="STD_FRF")
    ap.add_argument("--anchors", default="Mardu Scout,Abzan Charm,Mantis Rider,Dissolve")
    ap.add_argument("--lands", default="19,21,23,25,27")
    ap.add_argument("--builds", type=int, default=10)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=4, help="NetBuilder.SPELL_TOPK")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print("args: " + " ".join(f"{k}={v}" for k, v in sorted(vars(a).items())), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    u, land = load_format(a.universe, a.matrix, a.set)
    slots = len(u.names)
    ids, deck, anchor = load_lists(a.fmt, u)
    sp_real = deck * ~land
    names_a = {r["archetype"]: r["name"] for r in csv.DictReader(open(a.fmt / "archetypes.tsv", encoding="utf-8"),
                                                                 delimiter="\t")}
    arch_of = {r["id"]: names_a.get(r["archetype"], "other")
               for r in csv.DictReader(open(a.fmt / "deck_archetypes.tsv", encoding="utf-8"), delimiter="\t")}
    arch = np.array([arch_of.get(i, "?") for i in ids])
    mv = mana_values(u.names)
    col = card_colours(u.names)
    role = FB.Role("spell", a.nets / "builder_spell.pt", u.static_dim, dev, trainable=False)
    if not role.net.land_input:
        raise SystemExit(f"{a.nets / 'builder_spell.pt'} does not read the land count")
    T = lambda x: torch.as_tensor(x, device=dev)
    lim, land_t = T(u.limits), T(land)
    base = base_state(u, dev)
    fctx = role.net.encode_format(base["format_static"])
    sid = {n.lower(): i for i, n in enumerate(u.names)}
    anchors = [s.strip() for s in a.anchors.split(",")]
    Ls = [int(x) for x in a.lands.split(",")]

    fh = open(a.out / "fills.tsv", "w", encoding="utf-8", newline="\n")
    fh.write("anchor\tlands\tbuild\tmean_mv\tcolours\tsame_anchor_overlap\tnearest_archetype\tnearest_overlap\tspells\n")
    summary = []
    for an in anchors:
        s0 = sid[an.lower()]
        mine = np.flatnonzero(anchor == s0)
        for L in Ls:
            B, n = a.builds, DECK - L - 1
            counts = torch.zeros(B, slots, device=dev)
            counts[:, s0] = 1.0
            with torch.no_grad():
                for step in range(n):
                    st = FactoredBuildBatcher.spell_state(base, lim, counts)
                    st.pop("format_static")
                    logits, _ = role.net(**st, format_ctx=fctx, land_count=torch.full((B,), float(L), device=dev))
                    grp = st["cand_legal"] & ~land_t
                    share = torch.softmax(logits.masked_fill(~grp, float("-inf")), -1)
                    top = share.topk(min(n - step + a.topk, int(grp.sum(-1).min())), -1)
                    if a.temp <= 1e-6:
                        k = top.indices[:, 0]
                    else:
                        w = top.values.clamp(min=1e-30) ** (1.0 / a.temp)
                        k = top.indices.gather(1, torch.multinomial(w, 1)).squeeze(1)
                    counts[torch.arange(B, device=dev), k] += 1.0
            c = counts.cpu().numpy()
            rows = []
            for b in range(B):
                ov = np.minimum(sp_real, c[b]).sum(1) / c[b].sum()
                j = int(ov.argmax())
                cs = "".join(ch for q, ch in enumerate("WUBRG") if (c[b] * col[:, q]).sum() > 0) or "C"
                m = float((c[b] * mv).sum() / c[b].sum())
                same = float(ov[mine].max()) if len(mine) else float("nan")
                spells = "|".join(f"{int(c[b, i])} {u.names[i]}" for i in np.flatnonzero(c[b]))
                fh.write(f"{an}\t{L}\t{b}\t{m:.3f}\t{cs}\t{same:.3f}\t{arch[j]}\t{ov[j]:.3f}\t{spells}\n")
                fh.flush()
                rows.append((m, cs, same, arch[j]))
            real_mv = (float((sp_real[mine] * mv).sum() / sp_real[mine].sum()) if len(mine) else float("nan"))
            cs_mode, cs_n = Counter(r[1] for r in rows).most_common(1)[0]
            ar_mode, ar_n = Counter(r[3] for r in rows).most_common(1)[0]
            line = dict(anchor=an, lands=L, mean_mv=float(np.mean([r[0] for r in rows])), real_mv=real_mv,
                        colours=f"{cs_mode} {cs_n}/{B}", same_anchor_overlap=float(np.mean([r[2] for r in rows])),
                        nearest_archetype=f"{ar_mode} {ar_n}/{B}")
            summary.append(line)
            print(f"  {an[:20]:20s} L={L:2d}: spell mean MV {line['mean_mv']:.2f} (the anchor's real lists "
                  f"{real_mv:.2f}), colours {line['colours']}, overlap with its real lists "
                  f"{line['same_anchor_overlap']:.2f}, nearest archetype {line['nearest_archetype']}", flush=True)
    fh.close()
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
