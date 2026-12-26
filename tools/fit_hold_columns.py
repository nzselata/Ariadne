"""What weights on the HOLD columns make a gameplay net reproduce, as "hold X until their W", the timing its own
self-play already played?

The warm start for HoldOptions. Everything in the net is FROZEN except the hold columns of the candidate scorer's first
layer (CandidateFeatures.HOLD_NAMES; --fit-cols picks which: a net that already trained some keeps them), fitted by cross-entropy on tools/hold_relabel.py's targets: at each
relabelled decision the recorded candidates plus the hold candidates Java would offer there (each its representative
candidate's row with the hold columns set), the target the hold the policy effectively played, or its recorded choice.

*** EXACT ONLY AGAINST THE NET THE CORPUS WAS PLAYED BY, ZERO-EXPANDED. *** The corpus predates the land-unlock
columns and the top library zones; they are read as zeros (RnadCorpus pad_narrower_cand; the library zones padded
empty here), which is exactly what a net whose weights on them are zero computes anyway (tools/add_lib_zones.py).
Against a net that has LEARNED those weights the zeros would be wrong inputs: fit on a corpus that recorded them.

--suppress fits the opposite: the fitted columns are trained only to take probability AWAY from their candidates on
every relabelled row (targets ignored), so a new kind of option starts by losing every greedy comparison and the policy
plays exactly as before it existed; rollout deviations to it (-Daz.rollholdother) then raise it only where it wins.
A positive warm start is a guess about where holding is right that the frozen net cannot localise, and a wrong guess
plays: a hold built on pass plus the card did not see that a haste creature cast now attacks.

--just-under M works on a corpus that RECORDED the fitted kinds (played with them offered): each one is fitted to sit M
nats below the best other option of its row, and is penalised hard whenever it comes within a quarter nat of it, so the
greedy pick never changes while the option is close enough for probability-drawn deviations to try it and for the
relabelled pairs to move it past the pick where it wins. Its own report: rows where a fitted kind is the greedy pick
(must stay zero), its margin below the best other option, and the recorded choices' NLL with and without it.

Reports, before and after, on held-out games: the hold-target rows' agreement (argmax = the hold) and the NLL over all
relabelled rows. Writes the checkpoint (bf16-rounded like every other save) and its .bin.

    .venv/Scripts/python.exe -m tools.fit_hold_columns --corpus data/az/c_frf2vfit_c0* \\
        --init checkpoints/frf2/gen035_x.pt --out checkpoints/frf2/gen035_h.pt
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_az.candidate_layout import cand_feat_dim  # noqa: E402
from mtg_az.net_io import build_net_from_payload  # noqa: E402
from mtg_az.rnad_corpus import RnadCorpus  # noqa: E402
from mtg_az.rnad_feed import NetFeed  # noqa: E402
from tools.add_lib_zones import expand_cand  # noqa: E402
from tools.export_weights import matrix_dim  # noqa: E402
from tools.train_rnad import round_big_bf16_  # noqa: E402

HOLD_NAMES = ("is_hold", "hold_early", "hold_combat", "hold_answer", "hold_end", "hold_main2", "pass_turn")
HOLD_COLS = len(HOLD_NAMES)   # the LAST candidate columns (append-only); window w is column 1 + w
PASS_TURN = 5                 # a window index that is not a hold: is_hold stays 0 on it
CAND_KEYS = ("cand_primary", "cand_secondary", "cand_tslot", "cand_owned", "cand_is_player", "cand_pfeat",
             "cand_sfeat", "cand_feat")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


MAIN2 = 4
# A second-main hold is the PASS candidate with the held card as its primary (HoldOptions.holdMain2): the
# representative's primary keys, everything else the pass's. On the card's cast option it scored as high as the cast
# exactly where casting was the recorded choice, and no hold column could pull the two apart.
MAIN2_FROM_PASS = True
PRIMARY_KEYS = ("cand_primary", "cand_pfeat")


def augment(d: dict, rows: np.ndarray, rel: dict, dim: int) -> tuple[dict, torch.Tensor]:
    """The batch with each row's hold candidates appended after the batch's widest candidate list, and the targets."""
    B, K = d["cand_mask"].shape
    holds = [rel[int(r)] for r in rows]
    H = max(len(h[0]) for h in holds)
    dev = d["cand_mask"].device
    rep = torch.zeros(B, H, dtype=torch.long, device=dev)
    win = torch.zeros(B, H, dtype=torch.long, device=dev)
    hm = torch.zeros(B, H, device=dev)
    tgt = d["chosen"].clone()
    for i, (hl, t) in enumerate(holds):
        if hl:
            rep[i, :len(hl)] = torch.as_tensor([k for k, _ in hl], device=dev)
            win[i, :len(hl)] = torch.as_tensor([w for _, w in hl], device=dev)
            hm[i, :len(hl)] = 1.0
        if t >= 0:
            tgt[i] = K + t
    out = dict(d)
    bi = torch.arange(B, device=dev).unsqueeze(1).expand(B, H)
    src = rep
    if MAIN2_FROM_PASS:
        is_pass = (d["cand_feat"][:, :, 0] > 0.5) & (d["cand_feat"][:, :, dim - HOLD_COLS] < 0.5) & (d["cand_mask"] > 0)
        pidx = is_pass.float().argmax(1, keepdim=True).expand(B, H)
        src = torch.where(win == MAIN2, pidx, rep)
    for k in CAND_KEYS:
        x = d[k]
        out[k] = torch.cat([x, x[bi, rep if k in PRIMARY_KEYS else src]], dim=1)
    f = out["cand_feat"]
    f[:, K:, dim - HOLD_COLS:] = 0.0
    f[:, K:, dim - HOLD_COLS] = hm * (win != PASS_TURN)             # is_hold
    f[torch.arange(B, device=dev).unsqueeze(1).expand(B, H), K + torch.arange(H, device=dev).expand(B, H),
      dim - HOLD_COLS + 1 + win] = hm                                  # the window
    out["cand_mask"] = torch.cat([d["cand_mask"], hm], dim=1)
    return out, tgt


def forward(net, feed, d, dim):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=d["scalars"].is_cuda):
        lib = feed.lib_zones(d)
        if lib.shape[1] < net.num_lib_zones:                           # the empty top zones of an older corpus
            lib = torch.cat([lib, lib.new_zeros((lib.shape[0], net.num_lib_zones - lib.shape[1]) + lib.shape[2:])],
                            dim=1)
        hidden, per_card, _ = net.encode_state(feed.zones(d), d["scalars"], lib_zones=lib,
                                               card_edges=feed.card_edges(d), return_cards=True)
        tv = net.target_slot_vectors(per_card, d["cand_tslot"]) if net.target_slot_proj is not None else None
    hidden = hidden.float()
    tv = tv.float() if tv is not None else None
    return net.score_candidates(hidden, target_vec=tv, **feed.candidate_args(d))


def just_under(a, net, w, opt, dev, rng, dim, fit, payload) -> None:
    """--just-under: see the module docstring. Rows are the corpus's own, its fitted-kind candidates recorded in them."""
    cols = [dim - HOLD_COLS + j for j in fit if j > 0]
    parts = []
    for g in a.corpus:
        for path in sorted(glob.glob(g)):
            c = RnadCorpus(path, opp_view=a.opp_view, pad_narrower_cand=True)
            d = Path(path)
            fnnz = np.load(d / "cand_feat_nnz.npy").astype(np.int64)
            frow = np.repeat(np.arange(len(fnnz)), fnnz)
            fi = np.load(d / "cand_feat_idx.npy").astype(np.int64)
            fv = np.load(d / "cand_feat_val.npy")
            has = np.zeros(len(fnnz), bool)
            has[frow[np.isin(fi, cols) & (fv > 0.5)]] = True
            nc = np.load(d / "n_cand.npy").astype(np.int64)
            rows = np.nonzero(np.add.reduceat(has.astype(np.int64), np.r_[0, np.cumsum(nc)][:-1]) > 0)[0]
            game = c.game[rows]
            held = (np.abs((game.astype(np.int64) * 2654435761) % 1_000_003) % 1000) < a.heldout * 1000
            parts.append((c, NetFeed(torch, a.device, c, a.matrix), rows[~held], rows[held]))
            log(f"{d.name}: {len(rows):,} rows offering the fitted kinds; train {int((~held).sum()):,} held-out "
                f"{int(held.sum()):,}")

    def kinds(d):
        return (d["cand_feat"][:, :, cols] > 0.5).any(-1) & (d["cand_mask"] > 0)

    def gaps(lg, k):
        other = lg.masked_fill(k, float("-inf")).max(1).values
        return lg - other.unsqueeze(1), other

    def evaluate(tag):
        n = greedy = 0
        nll_w = nll_wo = 0.0
        g_all = []
        with torch.no_grad():
            for c, f, _, te in parts:
                for b in c.iter_batches(te, a.batch, shuffle=False):
                    d = b.to_torch(torch, a.device)
                    lg = forward(net, f, d, dim).masked_fill(d["cand_mask"] <= 0, float("-inf"))
                    k = kinds(d)
                    gp, _ = gaps(lg, k)
                    g_all.append(gp[k].cpu())
                    greedy += int(k.gather(1, lg.argmax(1, keepdim=True)).sum())
                    t = d["chosen"]
                    nll_w += float(-torch.log_softmax(lg, 1).gather(1, t.unsqueeze(1)).sum())
                    nll_wo += float(-torch.log_softmax(lg.masked_fill(k, float("-inf")), 1).gather(1, t.unsqueeze(1)).sum())
                    n += len(t)
        g = torch.cat(g_all) if g_all else torch.zeros(1)
        log(f"{tag}: {n:,} held-out rows; fitted kinds the greedy pick on {greedy}; their margin below the best other "
            f"option: median {float(g.median()):+.2f}, 10th pct {float(g.quantile(0.1)):+.2f}, 90th {float(g.quantile(0.9)):+.2f}, "
            f"max {float(g.max()):+.2f}; recorded choice NLL {nll_w / max(n, 1):.4f} with them vs {nll_wo / max(n, 1):.4f} without")

    evaluate("BEFORE")
    step = 0
    for ep in range(a.epochs):
        for c, f, tr, _ in parts:
            run, kk = 0.0, 0
            for b in c.iter_batches(rng.permutation(tr), a.batch, shuffle=False):
                d = b.to_torch(torch, a.device)
                lg = forward(net, f, d, dim).masked_fill(d["cand_mask"] <= 0, float("-inf"))
                k = kinds(d)
                gp, _ = gaps(lg, k)
                g = gp[k]
                loss = ((g + a.just_under) ** 2).mean() + 10.0 * (torch.relu(g + 0.25) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run += float(loss)
                kk += 1
                step += 1
                if step % 200 == 0:
                    log(f"  epoch {ep + 1} step {step} loss {run / kk:.4f}")
                    run, kk = 0.0, 0
        evaluate(f"EPOCH {ep + 1}")
    w.requires_grad_(False)
    changes = round_big_bf16_(net)
    evaluate("AFTER bf16 rounding")
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    payload.setdefault("hold_fit", []).append({"corpora": a.corpus, "epochs": a.epochs, "lr": a.lr,
                                               "just_under": a.just_under, "fit_cols": a.fit_cols})
    torch.save(payload, a.out)
    log(f"wrote {a.out} (bf16 rounding, largest change {max(changes.values()) if changes else 0:.2e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", nargs="+", required=True)
    ap.add_argument("--init", type=Path, required=True, help="the zero-expanded net the corpus was played by")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opp-view", default="estimate_hand")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--fit-cols", default=",".join(HOLD_NAMES),
                    help="the hold columns to fit (names); the rest stay as the init has them")
    ap.add_argument("--neg-ratio", type=float, default=10.0,
                    help="relabelled rows WITHOUT a hold target sampled per hold row; each is weighted so the two kinds "
                         "keep their natural proportion (subsampling must not teach that holding is common)")
    ap.add_argument("--just-under", type=float, default=None, metavar="M",
                    help="fit the columns' candidates to sit M nats below each row's best other option (recorded corpus)")
    ap.add_argument("--suppress", action="store_true",
                    help="train the fitted columns' candidates DOWN on every row until none wins a greedy pick")
    ap.add_argument("--neg-weight", type=float, default=1.0,
                    help="extra weight on rows without a hold target: protects the recorded choices the warm start "
                         "must not move, at the cost of reproducing fewer holds")
    ap.add_argument("--heldout", type=float, default=0.1, help="share of games held out (by game)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    dim = cand_feat_dim()

    payload = torch.load(a.init, map_location="cpu", weights_only=False)
    add = dim - int(payload["cand_feat_dim"])
    if not 0 <= add <= HOLD_COLS:
        raise SystemExit(f"{a.init} has {payload['cand_feat_dim']} candidate columns; the layout has {dim}: expected "
                         f"at most the {HOLD_COLS} hold columns to add")
    if add:
        expand_cand(payload, add)
    fit = [HOLD_NAMES.index(c) for c in a.fit_cols.split(",")]
    net = build_net_from_payload(payload, card_dim=matrix_dim(a.matrix), device=dev)
    net.load_state_dict(payload["model_state_dict"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    w = net.candidate_scorer[0].weight
    col0 = w.shape[1] - HOLD_COLS
    w.requires_grad_(True)
    mask = torch.zeros_like(w)
    mask[:, [col0 + j for j in fit]] = 1.0
    w.register_hook(lambda g: g * mask)
    opt = torch.optim.Adam([w], lr=a.lr)

    if a.just_under is not None:
        just_under(a, net, w, opt, dev, rng, dim, fit, payload)
        return
    parts = []
    for g in a.corpus:
        for path in sorted(glob.glob(g)):
            c = RnadCorpus(path, opp_view=a.opp_view, pad_narrower_cand=True)
            z = np.load(Path(path) / "hold_relabel.npz")
            rows, offs, rep, win, tgt = z["rows"], z["offsets"], z["rep"], z["window"], z["target_hold"]
            rel = {int(r): ([(int(rep[j]), int(win[j])) for j in range(offs[i], offs[i + 1])], int(tgt[i]))
                   for i, r in enumerate(rows)}
            game = c.game[rows]
            held = (np.abs((game.astype(np.int64) * 2654435761) % 1_000_003) % 1000) < a.heldout * 1000
            pos = rows[tgt >= 0]
            neg_all = rows[tgt < 0]
            neg = rng.choice(neg_all, min(len(neg_all), int(a.neg_ratio * len(pos))), replace=False)
            w_neg = a.neg_weight * len(neg_all) / max(len(neg), 1)
            sel = np.sort(np.concatenate([pos, neg]))
            hsel = np.isin(rows, sel)
            tr = np.sort(rows[hsel & ~held])
            te = np.sort(rows[hsel & held])
            parts.append((c, NetFeed(torch, a.device, c, a.matrix), rel, tr, te, w_neg))
            log(f"{Path(path).name}: {len(rows):,} relabelled rows, {len(pos):,} hold targets; train {len(tr):,} "
                f"held-out {len(te):,}")

    fit_mask_cols = [dim - HOLD_COLS + j for j in fit if j > 0]       # the fitted windows' one-hot columns

    def fitted_kind(d2):
        f = d2["cand_feat"]
        return (f[:, :, fit_mask_cols] > 0.5).any(-1) & (d2["cand_mask"] > 0)

    def evaluate(tag):
        n = nll = hold_n = hold_ok = 0
        sup_rows = sup_win = 0
        sup_pmax = sup_psum = 0.0
        neg_n = neg_with = neg_without = 0.0
        cast_n = cast_with = cast_without = 0.0
        with torch.no_grad():
            for c, f, rel, _, te, _w in parts:
                for b in c.iter_batches(te, a.batch, shuffle=False):
                    d = b.to_torch(torch, a.device)
                    d2, t = augment(d, b.row, rel, dim)
                    lg = forward(net, f, d2, dim).masked_fill(d2["cand_mask"] <= 0, float("-inf"))
                    lp = torch.log_softmax(lg, 1)
                    fk = fitted_kind(d2)
                    pk = (lp.exp() * fk).sum(1)
                    sup_rows += len(t)
                    sup_win += int(fk.gather(1, lg.argmax(1, keepdim=True)).sum())
                    sup_pmax = max(sup_pmax, float(pk.max()))
                    sup_psum += float(pk.sum())
                    nll += float(-lp.gather(1, t.unsqueeze(1)).sum())
                    n += len(t)
                    K = d["cand_mask"].shape[1]
                    isk = t >= K
                    hold_n += int(isk.sum())
                    hold_ok += int((lg.argmax(1)[isk] == t[isk]).sum())
                    # rows the policy did NOT hold: what offering the holds costs the recorded choice
                    nk = ~isk
                    if nk.any():
                        lp0 = torch.log_softmax(lg[:, :K], 1)
                        neg_with += float(-lp[nk].gather(1, t[nk].unsqueeze(1)).sum())
                        neg_without += float(-lp0[nk].gather(1, t[nk].unsqueeze(1)).sum())
                        neg_n += int(nk.sum())
                        # of those, the rows whose recorded choice is a CAST (not a pass the new holds refine)
                        ck = nk & (d["cand_feat"][torch.arange(len(t), device=t.device), t.clamp(max=K - 1), 0] < 0.5)
                        if ck.any():
                            cast_with += float(-lp[ck].gather(1, t[ck].unsqueeze(1)).sum())
                            cast_without += float(-lp0[ck].gather(1, t[ck].unsqueeze(1)).sum())
                            cast_n += int(ck.sum())
        log(f"{tag}: held-out NLL {nll / max(n, 1):.4f} over {n:,} rows; hold targets reproduced "
            f"{hold_ok / max(hold_n, 1):.3f} ({hold_n:,}); rows without a hold: NLL of the recorded choice "
            f"{neg_with / max(neg_n, 1):.4f} with holds offered vs {neg_without / max(neg_n, 1):.4f} without "
            f"({int(neg_n):,}); of them recorded CASTS {cast_with / max(cast_n, 1):.4f} vs "
            f"{cast_without / max(cast_n, 1):.4f} ({int(cast_n):,}); fitted kinds: greedy winner on "
            f"{sup_win:,} of {sup_rows:,} rows, probability mean {sup_psum / max(sup_rows, 1):.4f} max {sup_pmax:.4f}")

    evaluate("BEFORE (hold columns zero)")
    step = 0
    for ep in range(a.epochs):
        for c, f, rel, tr, _, w_neg in parts:
            run, k, t0 = 0.0, 0, time.time()
            for b in c.iter_batches(rng.permutation(tr), a.batch, shuffle=False):
                d = b.to_torch(torch, a.device)
                d2, t = augment(d, b.row, rel, dim)
                lg = forward(net, f, d2, dim).masked_fill(d2["cand_mask"] <= 0, float("-inf"))
                if a.suppress:
                    lse_all = torch.logsumexp(lg, 1)
                    lse_k = torch.logsumexp(lg.masked_fill(~fitted_kind(d2), float("-inf")), 1)
                    p_k = torch.exp(lse_k - lse_all).clamp(max=1 - 1e-6)
                    loss = -torch.log1p(-p_k[torch.isfinite(lse_k)]).mean()
                else:
                    ce = torch.nn.functional.cross_entropy(lg, t, reduction="none")
                    wt = torch.where(t >= d["cand_mask"].shape[1], 1.0, w_neg)
                    loss = (ce * wt).sum() / wt.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run += float(loss)
                k += 1
                step += 1
                if step % 200 == 0:
                    log(f"  epoch {ep + 1} step {step} loss {run / k:.4f} ({k / (time.time() - t0):.1f} batches/s)")
                    run, k, t0 = 0.0, 0, time.time()
        evaluate(f"EPOCH {ep + 1}")

    w.requires_grad_(False)
    changes = round_big_bf16_(net)
    payload["model_state_dict"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    payload.setdefault("hold_fit", []).append({"corpora": a.corpus, "epochs": a.epochs, "lr": a.lr,
                                               "neg_ratio": a.neg_ratio, "fit_cols": a.fit_cols})
    torch.save(payload, a.out)
    log(f"wrote {a.out} (bf16 rounding, largest change {max(changes.values()) if changes else 0:.2e})")


if __name__ == "__main__":
    main()
