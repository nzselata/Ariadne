"""Which card pairs should the loop finder try first? Trains a pair ranker on Commander Spellbook's two-card combos.

The ranker reads the card matrix (the vector the nets read: Forge's card-script parse and its structured block) and
scores an unordered pair: a shared encoder per card, then a symmetric head over (a + b, a * b, |a - b|), so
score(a, b) == score(b, a) by construction. Positives are the two-card combos tools/fetch_spellbook_combos.py wrote
whose result GROWS (an "Infinite ..." feature that is not merely a repeated trigger, untap or permission -- see
NEEDS_PAYOFF -- or a win); negatives are drawn fresh every epoch on the device,
half a combo piece with a random card (so a piece alone is not enough to score high) and half two random cards.

*** HELD-OUT COMBOS NEVER TRAIN. *** HOLDOUT lists pairs reserved as end-to-end tests of the sweep (Saheeli Rai + Felidar
Guardian: found in the Aether Revolt Standard pool). They are dropped from every split here and the drop is asserted on
the tensors that train, not on the filter. Validation is a further 10% of positive PAIRS, scored by the percentile of
each positive among a fixed set of negatives that share one of its cards or none.

Writes <out>/ranker_s<epoch>.pt for every evaluated epoch and <out>/ranker_best.pt, plus <out>/train.log (flushed per
line) and <out>/config.json (every resolved flag).

    .venv/Scripts/python.exe -m tools.train_combo_ranker --out checkpoints/combo_ranker/r1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(r"C:\Users\nadav\Documents\trainkit")))

import trainkit                                               # noqa: E402
from mtg_az.rnad_feed import load_card_matrix                 # noqa: E402

# reserved end-to-end tests: never a training or validation row (see the module docstring)
HOLDOUT = [frozenset({"saheeli rai", "felidar guardian"})]


def load_index(path: Path) -> tuple[dict[str, int], str]:
    """card name (lowercased) -> matrix row, and the matrix signature the index was written for."""
    sig, rows = "", {}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("# matrix"):
            sig = ln.split()[-1]
        if not ln or ln.startswith("#"):
            continue
        r, name = ln.split("\t", 1)
        rows[name.strip().strip('"').lower()] = int(r)
    return rows, sig


def row_of(name: str, index: dict[str, int]) -> int | None:
    n = name.lower()
    if n in index:
        return index[n]
    if "//" in n:
        return index.get(n.split("//")[0].strip())
    return None


# A result that only REPEATS something -- triggers, enters and leaves, untaps, permission to produce mana -- grows nothing
# on its own: it is a three-card combo until a payoff harnesses it, not a two-card one.
NEEDS_PAYOFF = ("trigger", " etb", " ltb", "blinking", "untap of", "can produce", "storm count", "self-mill",
                "self-discard", "looting", "rummaging", "scry", "cascade", "casts of", "commander casts",
                "copies of instant and sorcery spells")


def is_growth(feature: str) -> bool:
    f = feature.lower()
    if "win the game" in f:
        return True
    return f.startswith("infinite") and not any(w in f for w in NEEDS_PAYOFF)


def is_loop(produces: list[str]) -> bool:
    """Something in what it produces grows without end (mana, tokens, damage, life, cards, ...)."""
    return any(is_growth(p) for p in produces)


# a one-time event the loop finder's nudge cards supply
NUDGE_PREREQS = ("you have a way to gain life", "you have a way to draw a card", "you have a way to deal damage",
                 "you have a way to sacrifice")
# conditions on the board or the combat beyond the two cards, even when one of the two is named
OUTSIDE_PREREQS = ("block", "attack", "opponent", "you control at least", "you control an", "you control a ",
                   "life total", "city's blessing", "another", "other ")


def self_contained(v: dict) -> bool:
    """
    *** "TWO CARDS" MEANS NOTHING ELSE ON THE BOARD. *** Spellbook lists a pair as a two-card combo even when it needs
    six other creatures or an opponent who cannot block (Lightning Runner + Aetherwind Basker). A prerequisite is
    accepted only if it is about the two cards' own state (Saheeli Rai's loyalty, Power Artifact on Basalt Monolith, no
    summoning sickness) or a one-time nudge (a way to gain life, to draw a card).
    """
    names = [c["name"].lower() for c in v["cards"]]
    for text in (v.get("easy_prerequisites", ""), v.get("notable_prerequisites", "")):
        for line in (ln.strip().lower() for ln in text.split("\n")):
            if not line:
                continue
            if any(line.startswith(n) for n in NUDGE_PREREQS) or line.startswith("{"):
                continue                          # a nudge, or only mana (the finder floats a pool)
            if any(n in line or n.split(",")[0] in line for n in names) and not any(w in line for w in OUTSIDE_PREREQS):
                continue
            return False
    return True


def is_two_card_combo(v: dict) -> bool:
    """A positive: the pair alone (a nudge at most) makes something grow without end."""
    return is_loop(v["produces"]) and self_contained(v)


def load_pairs(jsonl: Path, index: dict[str, int]) -> tuple[list[tuple[int, int]], dict]:
    stats = {"variants": 0, "loop": 0, "unresolved": 0, "holdout_dropped": 0}
    pairs = set()
    for ln in jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        v = json.loads(ln)
        stats["variants"] += 1
        if not is_two_card_combo(v):
            continue
        stats["loop"] += 1
        names = [c["name"] for c in v["cards"]]
        if frozenset(n.lower() for n in names) in HOLDOUT:
            stats["holdout_dropped"] += 1
            continue
        rows = [row_of(n, index) for n in names]
        if None in rows or rows[0] == rows[1]:
            stats["unresolved"] += 1
            continue
        pairs.add(tuple(sorted(rows)))
    return sorted(pairs), stats


class PairRanker(nn.Module):
    """score(a, b) from the two cards' rows; symmetric in a and b by construction."""

    def __init__(self, dim_in: int, hidden: int = 256, emb: int = 128, dropout: float = 0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, emb))
        self.head = nn.Sequential(nn.Linear(3 * emb, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        ea, eb = self.enc(xa), self.enc(xb)
        return self.head(torch.cat([ea + eb, ea * eb, (ea - eb).abs()], dim=-1)).squeeze(-1)


def negatives(pos: torch.Tensor, n_per: int, n_cards: int, gen: torch.Generator) -> torch.Tensor:
    """n_per negatives per positive: half keep one of its cards with a random partner, half are two random cards."""
    dev = pos.device
    reps = pos.repeat_interleave(n_per, dim=0)
    half = n_per // 2
    keep_piece = (torch.arange(reps.shape[0], device=dev) % n_per) < half
    side = torch.randint(0, 2, (reps.shape[0],), device=dev, generator=gen)
    piece = torch.where(side == 0, reps[:, 0], reps[:, 1])
    r1 = torch.randint(0, n_cards, (reps.shape[0],), device=dev, generator=gen)
    r2 = torch.randint(0, n_cards, (reps.shape[0],), device=dev, generator=gen)
    a = torch.where(keep_piece, piece, r1)
    return torch.stack([a, r2], dim=1)


@torch.no_grad()
def percentiles(model: PairRanker, x: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, n_per: int) -> np.ndarray:
    """For each positive: the fraction of ITS negatives it outscores (1.0 = ranked above all of them)."""
    model.eval()
    sp = model(x[pos[:, 0]], x[pos[:, 1]])
    sn = model(x[neg[:, 0]], x[neg[:, 1]]).view(pos.shape[0], n_per)
    model.train()
    return ((sn < sp[:, None]).float().mean(dim=1)).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combos", type=Path, default=ROOT / "data" / "loops" / "spellbook_2card.jsonl")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data" / "az" / "vc15" / "universe" / "card_matrix.bin")
    ap.add_argument("--card-index", type=Path, default=ROOT / "data" / "card_index.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--neg-per-pos", type=int, default=20)
    ap.add_argument("--val-neg-per-pos", type=int, default=400)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=10, help="evaluations without a better validation score")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    log = open(a.out / "train.log", "a", encoding="utf-8")

    def say(s: str) -> None:
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    trainkit.setup(a.device)
    index, idx_sig = load_index(a.card_index)
    mat, sig = load_card_matrix(a.matrix)
    if idx_sig and idx_sig != sig:
        raise SystemExit(f"{a.card_index} was written for matrix {idx_sig}, {a.matrix} is {sig}")
    n_cards = mat.shape[0] - 1                                  # the last row is the pad
    mu, sd = mat[:n_cards].mean(0), mat[:n_cards].std(0) + 1e-6
    x = torch.as_tensor((mat - mu) / sd, dtype=torch.float32, device=a.device)

    pairs, stats = load_pairs(a.combos, index)
    say(f"RANKER config {json.dumps({k: str(v) for k, v in vars(a).items()})}")
    say(f"combos: {stats}; {len(pairs)} distinct loop pairs train/val; matrix {mat.shape} sig {sig}")
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pairs))
    n_val = int(len(pairs) * a.val_frac)
    arr = np.array(pairs, dtype=np.int64)
    val = torch.as_tensor(arr[perm[:n_val]], device=a.device)
    tr = torch.as_tensor(arr[perm[n_val:]], device=a.device)
    held = {tuple(sorted(row_of(n, index) for n in h)) for h in HOLDOUT}
    for t in (tr, val):
        present = {tuple(r) for r in t.cpu().tolist()}
        assert not (present & held), f"a held-out pair reached the tensors: {present & held}"
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    val_neg = negatives(val, a.val_neg_per_pos, n_cards, gen)
    say(f"train {tr.shape[0]} positives x {a.neg_per_pos} negatives/epoch; val {val.shape[0]} positives x "
        f"{a.val_neg_per_pos} fixed negatives; held out {len(HOLDOUT)} pair(s), absent from both (asserted)")

    model = PairRanker(x.shape[1], a.hidden, a.emb, a.dropout).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    keeper = trainkit.CheckpointKeeper(str(a.out / "ranker"), lambda: {
        "state": model.state_dict(), "mu": mu, "sd": sd, "matrix_sig": sig, "config": vars(a) | {"out": str(a.out)},
        "holdout": [sorted(h) for h in HOLDOUT]})
    stopper = trainkit.EarlyStopper(patience=a.patience, min_delta=1e-4)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        neg = negatives(tr, a.neg_per_pos, n_cards, gen)
        rows = torch.cat([tr, neg])
        y = torch.cat([torch.ones(tr.shape[0], device=a.device), torch.zeros(neg.shape[0], device=a.device)])
        order = torch.randperm(rows.shape[0], device=a.device, generator=gen)
        tot = torch.zeros((), device=a.device)
        for s in range(0, rows.shape[0], a.batch):
            b = order[s:s + a.batch]
            logit = model(x[rows[b, 0]], x[rows[b, 1]])
            loss = F.binary_cross_entropy_with_logits(logit, y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * b.shape[0]
        pct = percentiles(model, x, val, val_neg, a.val_neg_per_pos)
        score = 1.0 - float(pct.mean())                          # lower is better: the mean fraction outranking it
        better = stopper.update(ep, score)
        keeper.save(ep)
        if better:
            keeper.mark_best(ep)
        say(f"epoch {ep:3d} train loss {float(tot) / rows.shape[0]:.4f} | val mean percentile {pct.mean():.4f}, "
            f"median {np.median(pct):.4f}, top-1% {np.mean(pct >= 0.99):.3f}{' *' if better else ''} | "
            f"{time.time() - t0:.0f}s")
        if stopper.should_stop:
            say(f"early stop: best epoch {stopper.best_step}, val 1-percentile {stopper.best:.4f}")
            break
    say(f"best checkpoint {keeper.best_path} (epoch {stopper.best_step})")


if __name__ == "__main__":
    main()
