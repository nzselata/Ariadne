"""Head to head at pack 1 pick 1: which card does the drafter take, for every PAIR of cards?

*** THE PICKS A DRAFT ACTUALLY MADE CANNOT RANK CARDS. *** A card's observed pick rate moves with
what else was in its packs, how committed the pool already was, how many copies the packs opened
(every card in a booster is taken by someone, so the raw count is SUPPLY, not preference) and how
often it wheeled. Across a few generations those confounds can swamp the signal: `taken` moves
on supply alone and play rate bounces on the few dozen picks a single card gets.

This asks the net directly instead. One real pack-1 pick-1 row supplies every conditioning input --
empty pool, position 0, the format table, skill/rank -- and only the PACK is replaced, by the two
cards under test. So the comparison holds everything fixed except the pair, is deterministic, and is
identical across checkpoints, which is what makes two nets comparable at all.

The score is COPELAND: the fraction of the other cards this card is preferred to. That is a total
order from pairwise preferences, it needs no probability calibration, and it is unchanged by a
monotone rescaling of the logits -- so it compares two checkpoints without their sharpness
confounding the answer.

*** THIS IS A PROBE, NOT THE POLICY. *** A two-card pack at pick 0 never occurs in a real draft.
The number says what the net thinks of cards stripped of context; it deliberately cannot see the
conditional value that `cond_value` exists to model (an off-colour bomb late is worth ~nothing).
Read it for card-quality drift and for disagreement with Forge, never as a claim about play.

    .venv\\Scripts\\python.exe -m tools.draft_p1p1_matrix --corpus data/az/p4/g048/d \\
        --drafter data/az/p4/drafter.pt [--ref <other.pt>] [--out logs/p1p1.tsv]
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

from mtg_deckbuild.draft_net import DraftNet                       # noqa: E402
from tools.draft_state import DraftBatcher, load_columns, load_universe   # noqa: E402


def load_drafter(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DraftNet(static_dim=ck["static_dim"], d_model=ck["d_model"])
    net.load_state_dict(ck["model_state_dict"])
    return net.to(device).eval()


def copeland(net, batcher, row: int, n_cards: int, device, batch: int = 4096) -> np.ndarray:
    """(n_cards,) Copeland score: the share of opponents this card is preferred to.

    One forward pass per chunk of pairs. The base state is built ONCE from a real row and its
    non-pack tensors are re-expanded per chunk, so every pair sees byte-identical conditioning.
    """
    base, _, _ = batcher.batch(np.array([row]), device)
    stat = torch.from_numpy(batcher.u.statics[:n_cards]).to(device)
    iu, ju = np.triu_indices(n_cards, k=1)
    wins = np.zeros(n_cards)
    played = np.zeros(n_cards)
    for s in range(0, len(iu), batch):
        a = torch.as_tensor(iu[s:s + batch], device=device)
        b = torch.as_tensor(ju[s:s + batch], device=device)
        B = len(a)
        st = {}
        for k, v in base.items():
            st[k] = v.expand(B, *v.shape[1:]) if torch.is_tensor(v) and v.shape[0] == 1 else v
        pair = torch.stack([a, b], dim=1)                       # (B, 2)
        st["pack_static"] = stat[pair]
        ones_b = torch.ones(B, 2, dtype=torch.bool, device=device)
        st["pack_valid"] = ones_b
        st["cand_legal"] = ones_b
        st["pack_counts"] = torch.zeros(B, 2, device=device)
        st["pack_limits"] = torch.ones(B, 2, device=device)
        with torch.no_grad():
            logits, _ = net(**st)
        take_a = (logits[:, 0] > logits[:, 1]).cpu().numpy()
        ia, ib = iu[s:s + batch], ju[s:s + batch]
        np.add.at(wins, ia[take_a], 1.0)
        np.add.at(wins, ib[~take_a], 1.0)
        np.add.at(played, ia, 1.0)
        np.add.at(played, ib, 1.0)
    return wins / np.maximum(played, 1.0)


def forge_ranks(set_code: str) -> dict[str, int]:
    """Forge's own draft ranking (essentially 17lands' ordering).

    Lifted verbatim from tools/card_pick_drift.py rather than re-derived: the ranked lines are the
    COMMENTED ones and the rank is parts[0] with its leading '#' stripped, which is exactly the
    shape a hand-rolled parser gets wrong (reading the uncommented lines silently returns nothing,
    so every Forge column prints '-').
    """
    from tools import forge_paths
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="a draft corpus dir (…/d)")
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None, help="a second checkpoint to diff against")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--cards", default="", help="comma-separated names to always print")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--universe", type=Path, default=ROOT / "data" / "az" / "draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "card_matrix.bin")
    a = ap.parse_args()

    device = torch.device(a.device)
    cols = load_columns(a.corpus)
    fmt = json.loads((a.corpus / "format.json").read_text())
    u = load_universe(a.universe, a.matrix)[fmt["set"]]
    batcher = DraftBatcher(cols, fmt, u, device)
    # A REAL pack-1 pick-1 row: empty pool, position 0. Its conditioning is what the actor saw.
    p0 = np.flatnonzero(np.asarray(cols["pick_index"]).ravel() == 0)
    if not len(p0):
        raise SystemExit("no pick_index == 0 row in this corpus")
    row = int(p0[0])
    n = u.n_cards
    print(f"{fmt['set']}: {n} cards, {n * (n - 1) // 2:,} pairs, from row {row} (pick 0)", flush=True)

    cur = copeland(load_drafter(a.drafter, device), batcher, row, n, device)
    ref = copeland(load_drafter(a.ref, device), batcher, row, n, device) if a.ref else None
    fr = forge_ranks(fmt["set"])

    order = np.argsort(-cur)
    rank_cur = np.empty(n, dtype=int)
    rank_cur[order] = np.arange(1, n + 1)
    rows = []
    for i in range(n):
        rows.append({"card": u.names[i], "copeland": float(cur[i]), "rank": int(rank_cur[i]),
                     "d": float(cur[i] - ref[i]) if ref is not None else float("nan"),
                     "forge": fr.get(u.names[i], 0)})
    if a.out:
        import csv
        with a.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            for r in sorted(rows, key=lambda r: r["rank"]):
                w.writerow(r)
        print(f"full table -> {a.out}")

    def line(r):
        return (f"{r['card'][:28]:<28}{100 * r['copeland']:>8.1f}{r['rank']:>7}"
                + (f"{100 * r['d']:>+9.1f}" if r['d'] == r['d'] else f"{'-':>9}")
                + (f"{r['forge']:>8}" if r['forge'] else f"{'-':>8}"))
    s = sorted(rows, key=lambda r: r["rank"])
    print(f"\n{'card':<28}{'beats%':>8}{'rank':>7}{'d beats%':>9}{'forge':>8}")
    print("  --- top ---")
    for r in s[:a.top]:
        print(line(r))
    print("  --- bottom ---")
    for r in s[-a.top:]:
        print(line(r))
    if ref is not None:
        mv = sorted(rows, key=lambda r: -r["d"])
        print("  --- biggest RISERS since the ref checkpoint ---")
        for r in mv[:a.top]:
            print(line(r))
        print("  --- biggest FALLERS ---")
        for r in mv[-a.top:]:
            print(line(r))
    want = [c.strip() for c in a.cards.split(",") if c.strip()]
    if want:
        by = {r["card"]: r for r in rows}
        print("  --- asked for ---")
        for c in want:
            print(line(by[c]) if c in by else f"{c[:28]:<28}{'(not in universe)':>24}")
    if fr:
        have = [r for r in rows if r["forge"]]
        rho = np.corrcoef(np.array([r["rank"] for r in have], dtype=float),
                          np.array([r["forge"] for r in have], dtype=float))[0, 1]
        print(f"\nrank correlation with Forge over {len(have)} cards: rho {rho:+.3f}")


if __name__ == "__main__":
    main()
