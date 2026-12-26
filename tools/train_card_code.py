"""What small code describes a card well enough that its worth can be read off it without memorising card text? Learned
from every card's script and from which cards real decks played together, then frozen for tools/train_card_worth.

THE CODE: an encoder maps a card's features (card_values.card_features: Forge's script parse -- labels, effect numbers --
and the structured cost / type / body block) to --dim numbers. Two objectives shape it:
  MASKED LABELS, over EVERY card Forge has a script for (cards printed after the decklist corpus included): each step a
    fraction --mask of a card's script labels is hidden from the encoder and the decoder predicts the card's whole label
    set, numbers and body from the code. Labels that appear with the same neighbours (scry, surveil; "draw a card") must
    come out alike, because the code is too small to keep every label apart.
  CO-PLAY (tools/train_card_embedding's card-vs-card objective), over the pre-THS decks: an anchor card is pulled toward
    another card of its deck and away from cards played in other decks of its era and legal cards nothing played. The
    co-play vector is a LINEAR map of the code per format family, so everything co-play learns has to live in the code.
*** THE CODE IS NARROW AND THE HEADS ARE LINEAR. *** A wide code or a deep head gives each card room to store its own
play record; this one must describe 33,000 cards' text in --dim shared numbers.

HELD-OUT CARDS (tools/train_card_embedding's name-hash split) never enter co-play, so their codes come from text alone and
the downstream held-out scores stay honest. Scored every --eval-every steps, flushed to <out>/eval.tsv:
    recon_held / recon_train   masked-label loss on the TEXT hold-out (5% of cards, another name hash, never in the
                               masked labels) and on trained cards; the labels hidden as in training
    coplay                     the co-play loss on a fixed batch of trained decks (falls as the code memorises too)
    rank_held                  HELD-OUT CO-PLAY: in decks holding a held-out card, its percentile among its era's legal
                               cards by closeness to the deck's other cards
The step with the best rank_held is kept (only held-out scores choose; without co-play, the text hold-out): <out>/best.pt, <out>/code.npy (one row per card, unit-free) and
<out>/code_names.txt. <out>/neighbours.txt lists each probe card's nearest cards by code. A killed run resumes from
<out>/last.pt.

    .venv\\Scripts\\python.exe -m tools.train_card_code --out checkpoints/card_code/c1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.train_card_embedding import FAMILIES, load  # noqa: E402

PROBES = ("opt", "preordain", "lightning bolt", "lightning strike", "siege rhino", "goblin rabblemaster",
          "hero's downfall", "thoughtseize", "grizzly bears", "giant growth", "notion rain", "consider",
          "tormod's crypt", "courser of kruphix")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from mtg_az import train_speed
    from mtg_embed.script_features import ScriptFeatureTable, load_scripts
    from tools import card_values as cv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/decklists/history")
    ap.add_argument("--scripts", type=Path, default=ROOT / "data/card_scripts_fx.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=32, help="the code's width")
    ap.add_argument("--hidden", type=int, default=256, help="the encoder's and decoder's hidden width")
    ap.add_argument("--min-cards", type=int, default=5, help="a script label is a column if this many cards carry it")
    ap.add_argument("--mask", type=float, default=0.3, help="share of a card's script labels hidden each step")
    ap.add_argument("--coplay-weight", type=float, default=1.0)
    ap.add_argument("--max-pos-weight", type=float, default=10.0,
                    help="a label's positives weigh (1 - rate) / rate in the masked loss, capped here: uncapped, labels on "
                         "a handful of cards dominate a loss no unseen card can lower")
    ap.add_argument("--batch-cards", type=int, default=4096, help="cards per masked-label step")
    ap.add_argument("--batch", type=int, default=512, help="decks per co-play step")
    ap.add_argument("--neg-played", type=int, default=64)
    ap.add_argument("--neg-unplayed", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--held-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    train_speed.add_args(ap)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) for k, v in vars(a).items()}
    if (a.out / "run_config.json").exists():
        old = json.loads((a.out / "run_config.json").read_text(encoding="utf-8"))
        if old != cfg:
            raise SystemExit(f"{a.out}/run_config.json differs from these flags: a run resumes with its own settings")
    (a.out / "run_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log("train_card_code: " + json.dumps(cfg))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- every scripted card, its features, and which columns are script labels ----
    scripts = load_scripts(a.scripts)
    decks, pools = load(a.corpus)
    names = sorted(set(scripts) | {c for _, _, m in decks for c in m} | set().union(*pools.values()))
    feats = cv.card_features(names, a.scripts, a.min_cards)
    tab = ScriptFeatureTable(scripts, prune_to=names, min_cards=a.min_cards)    # the same layout card_features built
    X = np.stack([feats[c] for c in names]).astype(np.float32)
    n_lab = tab._n_set
    assert X.shape[1] == tab.dim + (X.shape[1] - tab.dim) and n_lab < X.shape[1]
    labels = (X[:, :n_lab] > 0).astype(np.float32)
    rest = X[:, n_lab:].astype(np.float64)
    sd = rest.std(0)
    keep = sd > 1e-6
    rest = ((rest[:, keep] - rest[:, keep].mean(0)) / sd[keep]).astype(np.float32)
    C = len(names)
    idx = {c: i for i, c in enumerate(names)}
    held = np.array([zlib.crc32(c.encode()) % 1000 < a.held_frac * 1000 for c in names])
    has_lab = labels.sum(1) > 0
    log(f"{C} cards ({int(has_lab.sum())} with script labels); {n_lab} label columns, {rest.shape[1]} other columns; "
        f"{int(held.sum())} held out")

    # ---- co-play tensors (tools/train_card_embedding's, held-out cards removed) ----
    fam_ids = {f: i for i, f in enumerate(FAMILIES)}
    eras = sorted({e for _, e, _ in decks if e in pools})
    era_i = {e: i for i, e in enumerate(eras)}
    dk = [(fam_ids[f], era_i[e], [idx[c] for c in m if c in idx and not held[idx[c]]]) for f, e, m in decks
          if e in era_i]
    dk = [x for x in dk if len(x[2]) >= 2]
    # (family, era, the deck's trained cards, a held-out card it plays): the held-out co-play test
    held_in = [(fam_ids[f], era_i[e], [idx[c] for c in m if c in idx and not held[idx[c]]], idx[h])
               for f, e, m in decks if e in era_i for h in m if h in idx and held[idx[h]]]
    held_in = [x for x in held_in if len(x[2]) >= 2]
    held_in = [held_in[j] for j in rng.choice(len(held_in), size=min(2000, len(held_in)), replace=False)]
    M = max(len(x[2]) for x in dk)
    D_ids = np.full((len(dk), M), C, np.int64)
    for i, (_, _, ids) in enumerate(dk):
        D_ids[i, :len(ids)] = ids
    D_fam = np.array([x[0] for x in dk])
    D_era = np.array([x[1] for x in dk])
    played = [set() for _ in eras]
    for _, e, ids in dk:
        played[e] |= set(ids)

    def padded(lists):
        L = max(1, max(len(x) for x in lists))
        out = np.full((len(lists), L), C, np.int64)
        n = np.zeros(len(lists), np.int64)
        for i, x in enumerate(lists):
            out[i, :len(x)] = x
            n[i] = len(x)
        return out, n
    P_ids, P_n = padded([sorted(played[j]) for j in range(len(eras))])
    U_ids, U_n = padded([sorted(idx[c] for c in pools[e] if c in idx and not held[idx[c]] and idx[c] not in played[j])
                         for j, e in enumerate(eras)])
    co_decks = np.flatnonzero((P_n[D_era] > 1) & (U_n[D_era] > 0))
    pool_ids = [np.array(sorted(idx[c] for c in pools[e] if c in idx), np.int64) for e in eras]
    log(f"co-play: {len(co_decks)} decks, {len(eras)} eras")

    T = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
    Lt, Rt = T(labels), T(rest)
    D_ids_t, D_fam_t, D_era_t = T(D_ids, torch.long), T(D_fam, torch.long), T(D_era, torch.long)
    P_ids_t, P_n_t, U_ids_t, U_n_t = T(P_ids, torch.long), T(P_n, torch.long), T(U_ids, torch.long), T(U_n, torch.long)
    co_t = T(co_decks, torch.long)
    # *** THE PLAY HOLD-OUT IS NOT A TEXT HOLD-OUT. *** Held-out cards keep their play data out of co-play; their text
    # trains the code like every card's. A separate few per cent of cards (another salt) is kept out of the masked
    # labels only, to see whether the code describes text it never saw.
    text_held = np.array([zlib.crc32(("text:" + c).encode()) % 1000 < 50 for c in names])
    tr_cards = T(np.flatnonzero(~text_held & has_lab), torch.long)
    he_cards = T(np.flatnonzero(text_held & has_lab), torch.long)
    pos_w = T(np.clip((1 - labels.mean(0)) / np.maximum(labels.mean(0), 1e-6), 1.0, a.max_pos_weight))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            h, d = a.hidden, a.dim
            self.enc = nn.Sequential(nn.Linear(n_lab + rest.shape[1], h), nn.GELU(), nn.Linear(h, d))
            self.dec = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, n_lab + rest.shape[1]))
            self.fam = nn.Embedding(len(FAMILIES), d)
            self.co = nn.ModuleList(nn.Linear(2 * d, d) for _ in FAMILIES)   # linear: co-play lives in the code

        def code(self, lab, oth):
            return self.enc(torch.cat([lab, oth], -1))

        def zf(self, code, fam):
            """Unit co-play vectors of `code` rows under families `fam` (same leading shape)."""
            x = torch.cat([code, F.embedding(fam, self.fam.weight)], -1)
            out = torch.stack([h(x) for h in self.co], 0)
            pick = F.one_hot(fam, len(self.co)).to(out.dtype).movedim(-1, 0).unsqueeze(-1)
            return F.normalize((out * pick).sum(0), dim=-1)

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def recon(ids, keep_mask):
        """Masked-label loss on cards `ids`: the encoder sees the labels keep_mask leaves; the decoder predicts every
        label (weighted toward the rare positives) and the other columns."""
        lab, oth = Lt[ids], Rt[ids]
        out = net.dec(net.code(lab * keep_mask, oth))
        bce = F.binary_cross_entropy_with_logits(out[:, :n_lab], lab, pos_weight=pos_w, reduction="none").sum(1)
        mse = ((out[:, n_lab:] - oth) ** 2).sum(1)
        return (bce + mse).mean() / (n_lab + rest.shape[1]) * 100.0

    def loss_fn(ids, keep_mask, fam, anchor, cand, bad):
        rl = recon(ids, keep_mask)
        if a.coplay_weight <= 0:
            return rl
        allc = net.code(Lt, Rt)
        allc = torch.cat([allc, torch.zeros_like(allc[:1])])           # row C: padding
        za = net.zf(F.embedding(anchor, allc), fam)
        zc = net.zf(F.embedding(cand, allc), fam[:, None].expand_as(cand))
        sc = ((zc * za[:, None]).sum(-1) / a.temperature).masked_fill(bad, -1e4)
        co = F.cross_entropy(sc, torch.zeros(len(sc), dtype=torch.long, device=sc.device))
        return rl + a.coplay_weight * co

    step_fn = train_speed.compiled(loss_fn, enabled=a.compile, name="card code step")
    B_, K1, K2 = a.batch, a.neg_played, a.neg_unplayed

    def co_batch(g=None):
        """tools/train_card_embedding's card-vs-card sample."""
        r = lambda *s: torch.rand(*s, device=dev, generator=g)
        d_ = co_t[(r(B_) * len(co_t)).long()]
        ids = D_ids_t[d_]
        valid = (ids < C).float()
        a_slot = torch.multinomial(valid, 1, generator=g)
        p_slot = torch.multinomial(valid.scatter(1, a_slot, 0.0), 1, generator=g)
        anchor, pos = ids.gather(1, a_slot).squeeze(1), ids.gather(1, p_slot)
        er = D_era_t[d_]
        pn = P_ids_t[er].gather(1, (r(B_, K1) * P_n_t[er, None]).long())
        un = U_ids_t[er].gather(1, (r(B_, K2) * U_n_t[er, None]).long().clamp_max(U_n_t[er, None] - 1).clamp_min(0))
        cand = torch.cat([pos, pn, un], 1)
        bad = (cand[:, 1:, None] == ids[:, None, :]).any(-1)
        bad = torch.cat([torch.zeros(B_, 1, dtype=torch.bool, device=dev), bad], 1)
        return D_fam_t[d_], anchor, cand, bad

    def card_batch(pool, g=None):
        ids = pool[torch.randint(len(pool), (min(a.batch_cards, len(pool)),), device=dev, generator=g)]
        keep_mask = (torch.rand(len(ids), n_lab, device=dev, generator=g) >= a.mask).float()
        return ids, keep_mask

    # fixed evaluation batches, drawn once
    ge = torch.Generator(device=dev)
    ge.manual_seed(12345)
    ev_tr, ev_he, ev_co = card_batch(tr_cards, ge), card_batch(he_cards, ge), co_batch(ge)

    @torch.no_grad()
    def evaluate():
        net.eval()
        out = {"recon_train": float(recon(*ev_tr)), "recon_held": float(recon(*ev_he))}
        if a.coplay_weight > 0:
            out["coplay"] = float(loss_fn(ev_tr[0][:1], ev_tr[1][:1], *ev_co) - recon(ev_tr[0][:1], ev_tr[1][:1]))
        else:
            out["coplay"] = 0.0
        codet = net.code(Lt, Rt)
        code = codet.float().cpu().numpy()
        # HELD-OUT CO-PLAY: a held-out card's percentile, among its era's legal cards, by closeness to the mean vector
        # of its deck's other cards (tools/train_card_embedding's rank_held). A code that memorised play cannot place a
        # card whose play it never saw.
        if a.coplay_weight > 0 and held_in:
            Zf = [net.zf(codet, torch.full((C,), f, dtype=torch.long, device=dev)).float().cpu().numpy()
                  for f in range(len(FAMILIES))]
            pct = []
            for f, e, ctx, h in held_in:
                pool = np.union1d(pool_ids[e], [h])
                s_ = Zf[f][pool] @ Zf[f][ctx].mean(0)
                pct.append(float((s_ < s_[np.searchsorted(pool, h)]).mean()))
            out["rank_held"] = float(np.mean(pct))
        else:
            out["rank_held"] = float("nan")
        net.train()
        return out, code

    def neighbours(code) -> str:
        u = code / np.maximum(np.linalg.norm(code, axis=1, keepdims=True), 1e-9)
        lines = []
        for p in PROBES:
            if p not in idx:
                continue
            s = u @ u[idx[p]]
            nn_ = [names[j] for j in np.argsort(-s)[1:9]]
            lines.append(f"{p}{' (held)' if held[idx[p]] else ''}: " + ", ".join(nn_))
        return "\n".join(lines) + "\n"

    step, best, since = 0, float("inf"), 0
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        step, best, since = ck["step"], ck["best"], ck["since"]
        log(f"resumed at step {step}")
    ev_path = a.out / "eval.tsv"
    fresh = not ev_path.exists() or ev_path.stat().st_size == 0
    ev = open(ev_path, "a", encoding="utf-8", newline="\n")
    if fresh:
        ev.write("step\trecon_train\trecon_held\tcoplay\trank_held\tsec\n")
        ev.flush()
    t0, run_loss = time.time(), 0.0
    while step < a.steps and since < a.patience:
        cb = co_batch() if a.coplay_weight > 0 else ev_co
        loss = step_fn(*card_batch(tr_cards), *cb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run_loss += float(loss)
        if step % a.eval_every:
            continue
        m, code = evaluate()
        ev.write(f"{step}\t{m['recon_train']:.5f}\t{m['recon_held']:.5f}\t{m['coplay']:.5f}\t{m['rank_held']:.5f}\t"
                 f"{time.time() - t0:.0f}\n")
        ev.flush()
        log(f"step {step}: loss {run_loss / a.eval_every:.4f}  recon train {m['recon_train']:.4f} held "
            f"{m['recon_held']:.4f}  coplay {m['coplay']:.4f}  held-out co-play rank {m['rank_held']:.4f}")
        run_loss = 0.0
        # *** ONLY HELD-OUT SCORES CHOOSE THE STEP. *** The trained-deck co-play loss keeps falling as the code
        # memorises; the held-out card's rank among its era's cards does not. Without co-play, the text hold-out.
        score = -m["rank_held"] if a.coplay_weight > 0 else m["recon_held"]
        if score < best - 1e-5:
            best, since = score, 0
            torch.save({"net": net.state_dict(), "names": names, "step": step, "metrics": m}, a.out / "best.pt")
            np.save(a.out / "code.npy.tmp.npy", code.astype(np.float32))
            (a.out / "code.npy.tmp.npy").replace(a.out / "code.npy")
            (a.out / "code_names.txt").write_text("".join(n + "\n" for n in names), encoding="utf-8")
            (a.out / "neighbours.txt").write_text(neighbours(code), encoding="utf-8")
        else:
            since += 1
        tmp = a.out / "last.pt.tmp"
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "since": since}, tmp)
        tmp.replace(last)
    log(f"done at step {step}; best score {best:.4f}")
    if (a.out / "neighbours.txt").exists():
        log("nearest cards by code (best step):\n" + (a.out / "neighbours.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
