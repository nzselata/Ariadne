"""In what order should the loop finder sweep a card pool's pairs? Ranks every pair of a format by the combo ranker.

Scores every unordered pair of the pool's cards (a Forge format file's sets, basic lands dropped) with a checkpoint of
tools/train_combo_ranker.py, then writes:

- <out>/ranked.tsv: the top --top pairs, best first (rank, score, card, card), flushed as written;
- <out>/cases.tsv: the same pairs as a tools/loop_finder.py case file, in rank order;
- <out>/known.tsv: where every Commander Spellbook loop combo inside the pool landed, and every pair the ranker
  held out of training (its HOLDOUT): rank, rank as a fraction of all pairs, whether that pair trained the ranker.

    .venv/Scripts/python.exe -m tools.rank_pool_pairs --ranker checkpoints/combo_ranker/r1/ranker_best.pt \\
        --format-file "C:/Users/Nadav/Documents/Forge-2.0.14/res/formats/Archived/Standard/2017-01-20.txt" \\
        --out logs/loops/aer_standard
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

from mtg_az.rnad_feed import load_card_matrix                                    # noqa: E402
from tools.merge_constructed_decks import legal_cards                            # noqa: E402
from tools.train_combo_ranker import PairRanker, is_two_card_combo, load_index, row_of     # noqa: E402

BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranker", type=Path, required=True)
    ap.add_argument("--format-file", type=Path, required=True)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "vc15" / "universe" / "card_matrix.bin")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--combos", type=Path, default=ROOT / "data" / "loops" / "spellbook_2card.jsonl")
    ap.add_argument("--top", type=int, default=20000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ranker, map_location="cpu", weights_only=False)
    index, _ = load_index(a.card_index)
    mat, sig = load_card_matrix(a.matrix)
    if sig != ck["matrix_sig"]:
        raise SystemExit(f"the ranker was trained on matrix {ck['matrix_sig']}, {a.matrix} is {sig}")
    cfg = ck["config"]
    model = PairRanker(mat.shape[1], int(cfg["hidden"]), int(cfg["emb"]), 0.0).to(a.device)
    model.load_state_dict(ck["state"])
    model.eval()

    names_by_norm, sets = legal_cards(a.format_file)
    pool, rows, unresolved = [], [], []
    for nm in sorted(set(names_by_norm.values())):
        if nm.lower() in BASICS:
            continue
        r = row_of(nm, index)
        if r is None:
            unresolved.append(nm)
            continue
        pool.append(nm)
        rows.append(r)
    n = len(pool)
    total = n * (n - 1) // 2
    print(f"pool {a.format_file.name}: sets {sets}; {n} cards ({len(unresolved)} without a matrix row), "
          f"{total:,} pairs", flush=True)

    x = torch.as_tensor((mat[rows] - ck["mu"]) / ck["sd"], dtype=torch.float32, device=a.device)
    with torch.no_grad():
        e = model.enc(x)
        scores = torch.empty(total, dtype=torch.float32, device=a.device)
        iu = torch.triu_indices(n, n, offset=1, device=a.device)
        for s in range(0, total, 1 << 20):
            i, j = iu[0, s:s + (1 << 20)], iu[1, s:s + (1 << 20)]
            ea, eb = e[i], e[j]
            scores[s:s + i.shape[0]] = model.head(torch.cat([ea + eb, ea * eb, (ea - eb).abs()], -1)).squeeze(-1)
        order = torch.argsort(scores, descending=True)
        rank_of = torch.empty_like(order)
        rank_of[order] = torch.arange(total, device=a.device)

    def pair_index(p: int, q: int) -> int:
        i, j = min(p, q), max(p, q)
        return i * n - i * (i + 1) // 2 + (j - i - 1)

    top = order[:a.top].cpu().numpy()
    ii, jj = iu[0].cpu().numpy(), iu[1].cpu().numpy()
    sc = scores.cpu().numpy()
    with open(a.out / "ranked.tsv", "w", encoding="utf-8") as f, \
            open(a.out / "cases.tsv", "w", encoding="utf-8") as c:
        f.write("rank\tscore\tcard_a\tcard_b\n")
        c.write(f"# {a.format_file.name}, ranked by {a.ranker}; best first\n")
        for r, k in enumerate(top, 1):
            f.write(f"{r}\t{sc[k]:.4f}\t{pool[ii[k]]}\t{pool[jj[k]]}\n")
            c.write(f"r{r:06d}\t{pool[ii[k]]};{pool[jj[k]]}\n")

    pos = {nm.lower(): p for p, nm in enumerate(pool)}
    held = [frozenset(h) for h in ck.get("holdout", [])]
    known = []
    for ln in a.combos.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        v = json.loads(ln)
        names = [cd["name"] for cd in v["cards"]]
        ps = [pos.get(nm.lower(), pos.get(nm.lower().split("//")[0].strip())) for nm in names]
        if None in ps or ps[0] == ps[1] or not is_two_card_combo(v):
            continue
        k = pair_index(ps[0], ps[1])
        rk = int(rank_of[k]) + 1
        is_held = frozenset(nm.lower() for nm in names) in held
        known.append((rk, names, is_held, v["produces"][:3]))
    known.sort()
    with open(a.out / "known.tsv", "w", encoding="utf-8") as f:
        f.write("rank\tfraction\theld_out\tcard_a\tcard_b\tproduces\n")
        for rk, names, is_held, prod in known:
            f.write(f"{rk}\t{rk / total:.6f}\t{is_held}\t{names[0]}\t{names[1]}\t{'; '.join(prod)}\n")
    print(f"{len(known)} Spellbook loop combos inside the pool:", flush=True)
    for rk, names, is_held, prod in known:
        print(f"  rank {rk:>9,} ({rk / total:.4%}){'  HELD OUT' if is_held else ''}  {names[0]} + {names[1]}", flush=True)
    print(f"wrote {a.out / 'ranked.tsv'}, {a.out / 'cases.tsv'} (top {a.top:,}), {a.out / 'known.tsv'}", flush=True)


if __name__ == "__main__":
    main()
