"""Which sideboard swaps won for us, and how should the builder's sideboard head move toward them?

Reads a generation's sideboard deviations (DraftRollout -Daz.rolloutboard: `<shard>/deviations.tsv.board_devs.tsv`) and
updates the SPELL net's sideboard path (sb_head, opp_proj, sb_wwd_proj) in the work dir's builder_spell.pt. The trunk
and every build head are untouched: the build update (train_draft_rollout) owns them.

*** THE LABEL. *** Each scored row played one seat's policy board and its other board on the same deal, the deck
slot-held, so the pair differs only by the board. The advantage is ALT minus POLICY for that seat: the result
difference `adv_outcome` by default, as the draft/build deviations train (a changed card often sits in the opening
hand, so a value read a few turns after the games diverge is read early in the game); `--no-outcome-adv` takes the
graded `adv`. A "keep" row's alternative dropped the policy's swaps, so the policy's swaps are worth -adv; a "swap"
row's alternative made the head's likeliest swap, worth +adv.
Each swap (in, out) with worth v moves log p_in(in) + log p_out(out) by v: a policy gradient on the head's own
per-card probabilities, the quantities its decode sums.

*** THE SAME UPDATE AS EVERY OTHER LEARNER (mtg_az.rollout_loss). *** -A/2 (log pi(alt) - log pi(greedy)) plus eta
KL(pi || pi_anchor), pi being each card's independent in/out Bernoulli. The anchor MOVES: the caller re-snapshots
it every few generations, as phase4_loop does the drafter's and builders'. Nothing pulls toward a fixed start.

*** THE INPUTS ARE REBUILT AS NetBuilder.board SAW THEM. *** The deck being boarded (game 1's from the pod dump; for a
game-3 row, that plus the seat's game-2 swaps from board_games), the pool with the five basics at the universe's cap,
the sideboard context [opp colours shown, won the last game, game 3 next, the head's skill bucket], and the
within-set win-when-drawn z the head is served (tools/export_sideboard_wwd.py, from the same value filter).

    .venv\\Scripts\\python.exe -m tools.train_sideboard_from_devs --work data/az/p5r --gdir data/az/p5r/gen054
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az.rnad_feed import load_card_matrix  # noqa: E402
from tools.draft_state import load_universe  # noqa: E402
from tools.sideboard_common import (BASIC_LIMIT, BASICS, SELFPLAY_IS_TRADITIONAL, SELFPLAY_SKILL,  # noqa: E402
                                    land_rows, load_index, other_gpu_users, resolve, wwd_z)
from tools.train_builder_sideboard import load_spell  # noqa: E402

HEAD_SKILL = 0.65          # BoardRebuild.HEAD_SKILL
HEAD = ("sb_head.", "opp_proj.", "sb_wwd_proj.")


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def parse_swaps(s: str) -> tuple[list[str], list[str]]:
    if not s or s == "-":
        return [], []
    m = re.match(r"in:(.*)\|out:(.*)", s)
    split = lambda x: [t for t in x.split("+") if t]
    return split(m.group(1)), split(m.group(2))


def valued_swaps(r: dict) -> tuple[list[str], list[str]]:
    """The swap the pair tests, as (in, out): the net difference between its two boards, whose swap strings are both
    relative to the deck boarded from. A "swap" row's alternative has one swap more than the policy's board, so the
    valued swap is what the alternative adds; a "keep" row's has one fewer, so it is what the policy's board adds."""
    pin, pout = parse_swaps(r["policy_swaps"])
    ain, aout = parse_swaps(r["alt_swaps"])
    delta = {}                                   # alternative deck minus policy deck, card by card
    for names, sign in ((ain, 1), (pout, 1), (pin, -1), (aout, -1)):
        for n in names:
            delta[n] = delta.get(n, 0) + sign
    gains = [n for n, v in delta.items() for _ in range(v) if v > 0]
    losses = [n for n, v in delta.items() for _ in range(-v) if v < 0]
    return (gains, losses) if r["kind"] == "swap" else (losses, gains)


def read_dump(path: Path) -> tuple[dict, dict]:
    deck, pool, in_pool = {}, {}, False
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("# POOL"):
            in_pool = True
        elif in_pool and ln.startswith("# "):
            n = ln[2:].strip()
            pool[n] = pool.get(n, 0) + 1
        elif not in_pool and re.match(r"^\d+ ", ln):
            c, n = ln.split(" ", 1)
            deck[n.strip()] = deck.get(n.strip(), 0) + int(c)
    return deck, pool


def samples(gdir: Path, label: str = "adv_outcome") -> list[dict]:
    """Every scored sideboard deviation of the generation, with the deck it boarded and the swaps it values."""
    out = []
    for devp in sorted(gdir.rglob("deviations.tsv.board_devs.tsv")):
        sdir = devp.parent
        games = read_tsv(sdir / "deviations.tsv.board_games.tsv") if (sdir / "deviations.tsv.board_games.tsv").exists() else []
        g2 = {(r["pod"], r["gi"]): r for r in games if r["game"] == "2"}
        for r in read_tsv(devp):
            if r["outcome"] != "scored":
                continue
            dump = sdir / "dump" / f"pod{r['pod']}_seat{r['seat']}.deck.txt"
            if not dump.exists():
                continue
            deck, pool = read_dump(dump)
            if r["game"] == "3":
                prev = g2.get((r["pod"], r["gi"]))
                if prev is None:
                    continue
                col = "swaps_a" if prev["a"] == r["seat"] else "swaps_b"
                ins, outs = parse_swaps(prev[col])
                for n in ins:
                    deck[n] = deck.get(n, 0) + 1
                for n in outs:
                    deck[n] = deck.get(n, 0) - 1
            adv = float(r[label])
            zs = valued_swaps(r)
            worth = -adv if r["kind"] == "keep" else adv
            if not zs[0] or len(zs[0]) != len(zs[1]):
                continue
            opp = int(r["opp_shown"])
            ctx = [float((opp >> i) & 1) for i in range(5)] + [float(r["prev_won"]), float(r["game"] == "3"),
                                                              HEAD_SKILL]
            out.append(dict(set=r["set"], deck=deck, pool=pool, ctx=ctx, ins=zs[0], outs=zs[1], worth=worth))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gdir", type=Path, required=True, help="the generation dir the draft step wrote")
    ap.add_argument("--also", type=Path, nargs="*", default=[],
                    help="earlier generations' dirs whose pairs join this update: a pair measures a swap on a deal, "
                         "whichever head chose it, so older pairs are still labels for the head's own logits")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eta", type=float, default=0.2, help="KL to the anchor, as train_draft_rollout")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--anchor", type=Path, default=None,
                    help="pi_anchor: a spell checkpoint (default <work>/anchor/builder_spell.pt, which the loop "
                         "re-snapshots every few generations; absent: the head as this update starts)")
    ap.add_argument("--min-rows", type=int, default=20, help="fewer scored rows than this: no update")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--index", type=Path, default=ROOT / "data/card_index.txt")
    ap.add_argument("--catalog", type=Path, default=ROOT / "data/catalog.json")
    ap.add_argument("--journal", type=Path, default=None)
    ap.add_argument("--outcome-adv", action=argparse.BooleanOptionalAction, default=True,
                    help="train on the pair's result difference (adv_outcome); --no-outcome-adv: the graded value read")
    ap.add_argument("--dry-run", action="store_true", help="compute the update, do not write builder_spell.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    label = "adv_outcome" if a.outcome_adv else "adv"
    rows = samples(a.gdir, label)
    for extra in a.also:
        rows += samples(extra, label)
    rec = {"gdir": str(a.gdir), "rows": len(rows)}
    print(f"sideboard deviations scored: {len(rows)} in {a.gdir}", flush=True)
    if len(rows) < a.min_rows:
        print(f"fewer than {a.min_rows}: no update", flush=True)
        rec["updated"] = False
        if a.journal:
            with open(a.journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"sideboard": rec}) + "\n")
        return
    spell = a.work / "builder_spell.pt"
    ck, net = load_spell(spell, dev)
    if not net.sb_wwd:
        raise SystemExit(f"{spell} has no sideboard value input; install the head first")
    mat, sig = load_card_matrix(a.matrix)
    M = torch.from_numpy(mat).to(dev)
    index = load_index(a.index)
    keys = list(index)
    unis = load_universe(a.universe, a.matrix)
    vf = json.loads((a.work / "value_filter.json").read_text())["cards"]
    val = {n.lower(): cd["pw"] for n, cd in vf.items() if cd["n"] > 0}
    fmt, zt = {}, {}
    with torch.no_grad():
        for code, u in unis.items():
            rws = [resolve(n, index, keys) for n in u.names[:u.n_cards]]
            fmt[code] = net.encode_format(M[torch.tensor(rws, device=dev)][None])
            zt[code] = wwd_z({n.lower(): val[n.lower()] for n in u.names[:u.n_cards] if n.lower() in val})
    basic_rows = [index[b] for b in BASICS]
    is_land = land_rows(index, a.catalog)

    def build(smp):
        names = [n for n in smp["pool"] if n.lower() not in BASICS]
        rr = [resolve(n, index, keys) for n in names] + basic_rows
        lim = [float(smp["pool"][n]) for n in names] + [BASIC_LIMIT] * 5
        cnt = [float(smp["deck"].get(n, 0)) for n in names] + [
            float(sum(v for n, v in smp["deck"].items() if n.lower() == b)) for b in BASICS]
        z = zt[smp["set"]]
        wf = [[z.get(n.lower(), 0.0), 0.0 if n.lower() in z else 1.0] for n in names] + [[0.0, 1.0]] * 5
        pos = {n: i for i, n in enumerate(names)}
        # SPELLS ONLY: the head swaps spell for spell and the mana net rebuilds the lands after, so a land in the
        # swap string is the mana net's answer, not the head's decision.
        spell = lambda n: n.lower() not in BASICS and (resolve(n, index, keys) is None
                                                       or not is_land[resolve(n, index, keys)])
        return (rr, lim, cnt, wf, [pos.get(n, -1) for n in smp["ins"] if spell(n)],
                [pos.get(n, -1) for n in smp["outs"] if spell(n)])

    built = [build(s) for s in rows]
    keep = [i for i, b in enumerate(built) if None not in b[0] and -1 not in b[4] and -1 not in b[5]
            and (b[4] or b[5])]
    rows, built = [rows[i] for i in keep], [built[i] for i in keep]
    P = max(len(b[0]) for b in built)
    B = len(built)
    pad = lambda xs, v: [x + [v] * (P - len(x)) for x in xs]
    rowsT = torch.tensor(pad([b[0] for b in built], 0), device=dev)
    lim = torch.tensor(pad([b[1] for b in built], 0.0), device=dev)
    cnt = torch.tensor(pad([b[2] for b in built], 0.0), device=dev)
    wf = torch.tensor([b[3] + [[0.0, 1.0]] * (P - len(b[3])) for b in built], device=dev)
    ctx = torch.tensor([s["ctx"] for s in rows], device=dev)
    fctx = torch.cat([fmt[s["set"]] for s in rows])
    worth = torch.tensor([s["worth"] for s in rows], device=dev)
    def padded(lists):
        k = max(1, max(len(x) for x in lists))
        idx = torch.tensor([x + [0] * (k - len(x)) for x in lists], device=dev)
        msk = torch.tensor([[1.0] * len(x) + [0.0] * (k - len(x)) for x in lists], device=dev)
        return idx, msk
    in_idx, in_msk = padded([b[4] for b in built])
    out_idx, out_msk = padded([b[5] for b in built])
    stat = M[rowsT]
    land_t = torch.as_tensor(is_land, device=dev)[rowsT]
    in_legal = ((lim > 0) & (lim - cnt > 0) & ~land_t).float()     # NetBuilder.board's candidates: spells only
    out_legal = ((cnt > 0) & ~land_t).float()
    anchor_path = a.anchor or (a.work / "anchor" / "builder_spell.pt")
    anchor = None
    if anchor_path.exists():
        _, anchor = load_spell(anchor_path, dev)
        if anchor.sb_wwd != net.sb_wwd:
            print(f"{anchor_path} predates the sideboard head's inputs: not an anchor for it", flush=True)
            anchor = None
    if anchor is not None:
        anchor.eval()
    else:
        print(f"no usable anchor at {anchor_path}: the head as it starts this update is the anchor", flush=True)
        anchor = copy.deepcopy(net).eval()
    rec["anchor"] = str(anchor_path) if anchor is not None and anchor_path.exists() else "start of step"

    def heads(model, ix):
        n = len(ix)
        _, _, li, lo = model(deck_static=stat[ix], deck_counts=cnt[ix], deck_limits=lim[ix], deck_valid=cnt[ix] > 0,
                             pool_static=stat[ix], pool_counts=cnt[ix], pool_limits=lim[ix], pool_valid=lim[ix] > 0,
                             cand_legal=lim[ix] > 0, format_ctx=fctx[ix],
                             skill=torch.full((n,), SELFPLAY_SKILL, device=dev),
                             is_traditional=torch.full((n,), SELFPLAY_IS_TRADITIONAL, device=dev), opp_colors=ctx[ix],
                             return_sideboard=True, sb_wwd=wf[ix])
        return li, lo

    def log_ratio(li, lo, ix):
        """log pi(board with the valued swaps) - log pi(board without them): each card's in/out is an independent
        Bernoulli (the head's BCE semantics; its decode takes the top of each ranking), so the ratio is the sum of the
        swapped cards' logits."""
        return (li.gather(1, in_idx[ix]) * in_msk[ix]).sum(1) + (lo.gather(1, out_idx[ix]) * out_msk[ix]).sum(1)

    def bern_kl(x, y, mask):
        """KL(Bernoulli(sigmoid x) || Bernoulli(sigmoid y)) summed over the legal cards: masked_kl for this policy."""
        ls = torch.nn.functional.logsigmoid
        p = torch.sigmoid(x)
        return ((p * (ls(x) - ls(y)) + (1 - p) * (ls(-x) - ls(-y))) * mask).sum(1)

    all_ix = torch.arange(B, device=dev)
    with torch.no_grad():
        before = torch.cat([log_ratio(*heads(net, ix), ix) for ix in all_ix.split(a.batch)])
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    gen = torch.Generator(device="cpu").manual_seed(0)
    steps, pg_s, kl_s = 0, 0.0, 0.0
    net.train()
    for _ in range(a.epochs):
        for ix in torch.randperm(B, generator=gen).to(dev).split(a.batch):
            if steps % 25 == 0 and other_gpu_users():
                print(f"step {steps}: GPU in use; waiting", flush=True)
                while other_gpu_users():
                    import time
                    time.sleep(30)
            li, lo = heads(net, ix)
            with torch.no_grad():
                ai, ao = heads(anchor, ix)
            # worth = A for the valued swaps (swap rows: alt made them; keep rows: alt undid them), so this is
            # pairwise_pg's -A/2 (log pi(alt) - log pi(greedy)) written for the board that contains the swaps
            pg = -(0.5 * worth[ix] * log_ratio(li, lo, ix)).mean()
            kl = (bern_kl(li, ai, in_legal[ix]) + bern_kl(lo, ao, out_legal[ix])).mean()
            loss = pg + a.eta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
            opt.step()
            steps += 1
            pg_s += float(pg)
            kl_s += float(kl)
    net.eval()
    with torch.no_grad():
        after = torch.cat([log_ratio(*heads(net, ix), ix) for ix in all_ix.split(a.batch)])
        kls = []
        for ix in all_ix.split(a.batch):
            (li, lo), (ai, ao) = heads(net, ix), heads(anchor, ix)
            kls.append(bern_kl(li, ai, in_legal[ix]) + bern_kl(lo, ao, out_legal[ix]))
        kl_end = torch.cat(kls).mean()
    rec.update(steps=steps, pg=round(pg_s / max(1, steps), 6), kl=round(kl_s / max(1, steps), 6),
               kl_to_anchor_after=round(float(kl_end), 6))
    moved = (after - before)
    corr = float(np.corrcoef(moved.cpu().numpy(), worth.cpu().numpy())[0, 1]) if B > 2 else float("nan")
    rec.update(updated=not a.dry_run, used=B, mean_worth=float(worth.mean()), pos=int((worth > 0).sum()),
               neg=int((worth < 0).sum()), corr_logp_move_vs_worth=corr,
               mean_abs_logp_move=float(moved.abs().mean()))
    print(f"used {B} rows ({rec['pos']} positive, {rec['neg']} negative, mean worth {rec['mean_worth']:+.4f}); "
          f"log-ratio of the valued swaps moved by |{rec['mean_abs_logp_move']:.4f}| on average (KL to the anchor "
          f"{rec['kl_to_anchor_after']:.4f}), corr with worth "
          f"{corr:+.3f}", flush=True)
    if not a.dry_run:
        out = copy.copy(ck)
        sd = dict(ck["model_state_dict"])
        for k2, v in net.state_dict().items():
            if k2.startswith(HEAD):
                sd[k2] = v.detach().cpu()
        out["model_state_dict"] = sd
        tmp = spell.with_suffix(".sbtmp")
        torch.save(out, tmp)
        tmp.replace(spell)
        print(f"wrote the sideboard path into {spell}", flush=True)
    if a.journal:
        with open(a.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps({"sideboard": rec}) + "\n")


if __name__ == "__main__":
    main()
