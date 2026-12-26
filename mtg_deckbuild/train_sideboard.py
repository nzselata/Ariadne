"""Train the sideboard head: (pool, current deck, context) -> which cards to bring IN / OUT.

Context is 8-d: opponent colours (5) + PREVIOUS GAME RESULT + which decision this is (pre-game-2 vs
pre-game-3) + player skill. Boarding happens before game 2 AND game 3, so the input is the previous
game's result, not "game 1's" -- and that result matters far more than opponent colours do
(players board much more often after a loss than after a win).

*** PREDICTS THE DIFF, NOT THE POST-BOARD DECK. ***
Most matches do not change the deck at all, and when they do it is only a card or two each way. A
head trained to emit the whole game-2 deck would score near-perfectly by copying game 1 and learn
nothing. So each pool card gets two logits -- bring in, take out -- and the no-change matches are
real targets, not dropped rows. Boarding is frequently wrong.

*** ONLY THE BASE MODEL'S sb_head AND opp_proj TRAIN. ***
Everything else is frozen. The builder already knows what cards are and how a pool relates to a
deck; this is a head bolted onto that, and letting the trunk move would degrade the main build
policy for a much weaker signal.

*** WHAT THIS CAN AND CANNOT LEARN. ***
Opponent DECKS are never recorded in 17lands -- only `opp_colors`. The human boarded knowing the
actual list; the model sees two colours. So WHICH cards to board is learnable only as the
COLOUR-CONDITIONAL AVERAGE plan ("what do people bring in against WB here"), marginalised over the
decks inside that colour pair. WHETHER to board is much better determined, because the previous
game's result is fully observed. It is a floor for self-play to beat, not a substitute for it.

    python -m mtg_deckbuild.train_sideboard --steps 4000
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mtg_deckbuild.card_features import CardFeatureTable
from mtg_deckbuild.net import DeckBuilderNet
from mtg_deckbuild.train_deckbuild_limited import CardCache

ROOT = Path(__file__).resolve().parent.parent
WUBRG = "WUBRG"


class SideboardStore:
    """One .npz per set from tools/build_sideboard_data.py, materialised per batch."""

    def __init__(self, cache_dir: Path, sets=None, exclude=None, min_bucket: float = 0.0):
        self.shards = []
        for p in sorted(Path(cache_dir).glob("*.npz")):
            sc = p.stem
            if (sets and sc not in sets) or (exclude and sc in exclude):
                continue
            z = np.load(p, allow_pickle=True)
            el = z["entry_len"].astype(np.int64)
            buck = z["bucket"].astype(np.float64)
            keep = np.nonzero(np.isnan(buck) | (buck >= min_bucket))[0] if min_bucket > 0 \
                else np.arange(len(el))
            self.shards.append({
                "set": sc, "names": [str(x) for x in z["names"]],
                "off": np.concatenate([np.zeros(1, np.int64), np.cumsum(el)]),
                "entries": z["entries"], "pool": z["pool_cnt"],
                "g1": z["g1_cnt"], "g2": z["g2_cnt"],
                "opp": z["opp_colors"], "bucket": buck, "keep": keep,
                "prev_won": z["won_g1"] if "won_g1" in z.files else np.zeros(len(el), np.uint8),
                "transition": (z["transition"] if "transition" in z.files
                               else np.ones(len(el), np.uint8)),
            })
        if not self.shards:
            raise FileNotFoundError(f"no sideboard shards in {cache_dir}")
        self.index = [(si, int(k)) for si, sh in enumerate(self.shards) for k in sh["keep"]]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, k = self.index[i]
        sh = self.shards[si]
        lo, hi = int(sh["off"][k]), int(sh["off"][k + 1])
        idx = sh["entries"][lo:hi]
        names = [sh["names"][int(j)] for j in idx]
        oc = int(sh["opp"][k])
        bk = sh["bucket"][k]
        ctx = np.array([(oc >> b) & 1 for b in range(5)] +
                       [float(sh["prev_won"][k]),
                        1.0 if int(sh["transition"][k]) == 2 else 0.0,
                        float(bk) if np.isfinite(bk) else 0.5], dtype=np.float32)
        return {"names": names, "pool": sh["pool"][lo:hi].astype(np.float32),
                "g1": sh["g1"][lo:hi].astype(np.float32), "g2": sh["g2"][lo:hi].astype(np.float32),
                "opp": ctx, "set_code": sh["set"]}


def make_batch(store, idxs, cache, device):
    exs = [store[i] for i in idxs]
    rows_l, keep_l = [], []
    for ex in exs:
        rr, kk = [], []
        for j, nm in enumerate(ex["names"]):
            r = cache.row(nm)
            if r is not None:
                rr.append(r); kk.append(j)
        rows_l.append(rr); keep_l.append(kk)
    max_p = max(len(r) for r in rows_l)
    B, dim = len(exs), rows_l[0][0].shape[0]
    static = torch.zeros(B, max_p, dim, device=device)
    pool = torch.zeros(B, max_p, device=device)
    g1 = torch.zeros(B, max_p, device=device)
    t_in = torch.zeros(B, max_p, device=device)
    t_out = torch.zeros(B, max_p, device=device)
    valid = torch.zeros(B, max_p, dtype=torch.bool, device=device)
    opp = torch.zeros(B, 8, device=device)
    for b, (ex, rr, kk) in enumerate(zip(exs, rows_l, keep_l)):
        n = len(rr)
        static[b, :n] = torch.stack(rr)
        pool[b, :n] = torch.from_numpy(ex["pool"][kk]).to(device)
        g1[b, :n] = torch.from_numpy(ex["g1"][kk]).to(device)
        d = ex["g2"][kk] - ex["g1"][kk]
        t_in[b, :n] = torch.from_numpy((d > 0).astype(np.float32)).to(device)
        t_out[b, :n] = torch.from_numpy((d < 0).astype(np.float32)).to(device)
        valid[b, :n] = True
        opp[b] = torch.from_numpy(ex["opp"]).to(device)
    # A card can only be brought IN if the pool still has a spare copy, and only taken OUT if it is
    # currently in the deck. Scoring the rest would train the head on impossible actions.
    m_in = valid & (pool - g1 > 0)
    m_out = valid & (g1 > 0)
    state = dict(deck_static=static, deck_counts=g1, deck_limits=pool, deck_valid=g1 > 0,
                 pool_static=static, pool_counts=g1, pool_limits=pool, pool_valid=valid,
                 cand_legal=valid, opp_colors=opp)
    return state, t_in, t_out, m_in, m_out


def masked_bce(logit, target, mask):
    if not mask.any():
        return torch.zeros((), device=logit.device)
    return F.binary_cross_entropy_with_logits(logit[mask], target[mask])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/17lands/sideboard")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--embed-matrix", type=Path, default=ROOT / "data/az/card_embeddings.bin")
    ap.add_argument("--init", type=Path, required=True, help="trained deckbuilder to bolt onto")
    ap.add_argument("--out", type=Path, default=ROOT / "data/deckbuild/sideboard_net.pt")
    ap.add_argument("--exclude-sets", nargs="*", default=["FDN"])
    ap.add_argument("--min-bucket", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    features = CardFeatureTable(a.catalog)
    from mtg_az.embeddings import MatrixEmbeddingTable
    cache = CardCache(MatrixEmbeddingTable(a.embed_matrix, device), features, device)
    store = SideboardStore(a.data, exclude=a.exclude_sets, min_bucket=a.min_bucket)
    print(f"sideboard store: {len(store)} transitions from {len(store.shards)} sets "
          f"(excluded {a.exclude_sets})", flush=True)

    payload = torch.load(a.init, map_location=device, weights_only=False)
    net = DeckBuilderNet(static_dim=payload["static_dim"],
                         d_model=payload.get("d_model", 256)).to(device)
    missing, unexpected = net.load_state_dict(payload["model_state_dict"], strict=False)
    real = [k for k in missing if not (k.startswith("opp_proj") or k.startswith("sb_head"))]
    if real or unexpected:
        raise SystemExit(f"incompatible init: missing {real}, unexpected {list(unexpected)}")
    print(f"loaded builder from {a.init}", flush=True)

    # Freeze everything except the sideboard path.
    trainable = []
    for n_, p_ in net.named_parameters():
        if n_.startswith("sb_head") or n_.startswith("opp_proj"):
            trainable.append(p_)
        else:
            p_.requires_grad_(False)
    print(f"training {sum(p.numel() for p in trainable)} params "
          f"({len(trainable)} tensors); trunk frozen", flush=True)

    rng = random.Random(0)
    split = random.Random(42)
    idx = list(range(len(store)))
    split.shuffle(idx)
    n_val = max(a.batch, int(len(idx) * a.val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    print(f"split: {len(train_idx)} train, {len(val_idx)} val", flush=True)

    opt = torch.optim.Adam(trainable, lr=a.lr)
    torch.manual_seed(0)
    best = float("inf")
    log_every = max(1, a.steps // 20)
    val_rng = random.Random(1)
    fixed_val = [val_idx[val_rng.randrange(len(val_idx))] for _ in range(min(512, len(val_idx)))]

    for step in range(a.steps):
        batch = [train_idx[rng.randrange(len(train_idx))] for _ in range(a.batch)]
        state, t_in, t_out, m_in, m_out = make_batch(store, batch, cache, device)
        _, _, sb_in, sb_out = net(**state, return_sideboard=True)
        loss = masked_bce(sb_in, t_in, m_in) + masked_bce(sb_out, t_out, m_out)
        opt.zero_grad(); loss.backward(); opt.step()

        if step % log_every == 0 or step == a.steps - 1:
            net.eval()
            with torch.no_grad():
                vl = 0.0
                for i in range(0, len(fixed_val), a.batch):
                    st, ti, to, mi, mo = make_batch(store, fixed_val[i:i + a.batch], cache, device)
                    _, _, si, so = net(**st, return_sideboard=True)
                    vl += (masked_bce(si, ti, mi) + masked_bce(so, to, mo)).item()
                vl /= max(1, (len(fixed_val) + a.batch - 1) // a.batch)
            net.train()
            mark = ""
            if vl < best:
                best = vl
                a.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": net.state_dict(),
                            "static_dim": payload["static_dim"],
                            "d_model": payload.get("d_model", 256)}, a.out)
                mark = " *best*"
            print(f"step {step:5d}  loss={loss.item():.4f}  |  v_loss={vl:.4f}{mark}", flush=True)
    print(f"best -> {a.out}  (v_loss={best:.4f})")


if __name__ == "__main__":
    main()
