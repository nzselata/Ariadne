"""Can the policy run unchanged on a value-trained trunk? Swap the trunk in and distil only the policy side onto it.

The STUDENT is the teacher's checkpoint with the encoder and value head of another net put in its place: the zone and
library queries, the per-card projection, the card-edge layers, the query context, the trunk layers and the value head
(--trunk, e.g. a solver value net fitted with its trunk free). Those stay FROZEN. Only the policy side trains -- the
policy head, the candidate scorer, the target-slot projection and the target embeddings -- to reproduce the TEACHER's
candidate distribution (masked KL over the legal candidates) on the same states.

*** WHY ONLY THE POLICY SIDE. *** The swapped-in trunk carries features the policy's own training never taught it (a
value fit on many games does). Training the trunk here would let the KL pull it back toward the teacher's
representation; frozen, it keeps them, and the distillation only teaches the policy head to read them.

*** WHAT A GOOD RUN LOOKS LIKE. *** Held-out KL falling toward zero and the argmax agreement toward 1 on a corpus held
out whole (--held-corpus). A run that plateaus well short means the swapped trunk lost something the policy needs that
the value did not, and only a trunk-unfrozen distillation can restore it; the paired gameplay eval against the teacher
is the verdict either way.

Readouts every --log-every steps (flushed), checkpointed there, so a killed run resumes. Writes <out>.pt and its .bin.

    .venv/Scripts/python.exe -m tools.distill_policy_onto_trunk --teacher checkpoints/p6edge/gen006.pt \\
        --trunk checkpoints/value/solverfit_p6e006_c216k_trunk2_ep1.pt --corpus data/az/c_svp6e_s0 ... \\
        --held-corpus data/az/c_svp6e_s6 --matrix <lock-in card_matrix.bin> --out checkpoints/p6dist/gen000.pt
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the encoder and the value head: taken from --trunk and frozen
SWAPPED = ("zone_query", "lib_query", "card_proj.", "edge_proj.", "edge_rel_embed.", "query_ctx.", "lib_ctx.", "trunk.",
           "value_head.")
# the policy side: kept from the teacher and trained
TRAINED = ("policy_head.", "candidate_scorer.", "target_slot_proj.", "self_target_embed", "opponent_target_embed")


def main() -> None:
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.net_io import build_net_from_payload
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed, load_card_matrix
    from tools.distill_representation import masked_kl
    from tools.train_rnad import heads, round_big_bf16_
    from tools.train_value import block_order

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--trunk", type=Path, required=True, help="checkpoint whose encoder and value head are swapped in")
    ap.add_argument("--corpus", type=Path, nargs="+", required=True)
    ap.add_argument("--held-corpus", type=Path, required=True, help="a corpus held out whole")
    ap.add_argument("--held-rows", type=int, default=50000)
    ap.add_argument("--matrix", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--block-rows", type=int, default=64, help="training order: tools.train_value.block_order")
    ap.add_argument("--max-cand", type=int, default=64,
                    help="rows offering more candidates are left out: one such row pads its whole batch to its width")
    ap.add_argument("--bf16", action="store_true", help="forwards under bf16 autocast; held-out readouts stay fp32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    if dev.type == "cuda":
        # On Windows an allocation past the card spills into shared system memory instead of failing, and the
        # allocator keeps reusing those pages: every later step then crawls over PCIe. Fail loudly instead.
        torch.cuda.set_per_process_memory_fraction(0.95, dev.index or 0)
    log_path = a.out.with_suffix(".log")
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    m, sig = load_card_matrix(a.matrix)
    ck_t = torch.load(a.teacher, map_location="cpu", weights_only=False)
    ck_k = torch.load(a.trunk, map_location="cpu", weights_only=False)
    tnet = build_net_from_payload(ck_t, card_dim=m.shape[1], device=dev)
    tnet.load_state_dict(ck_t["model_state_dict"])
    tnet.eval()
    for p in tnet.parameters():
        p.requires_grad_(False)
    snet = build_net_from_payload(ck_t, card_dim=m.shape[1], device=dev)
    sd = dict(ck_t["model_state_dict"])
    swapped = [k for k in sd if k.startswith(SWAPPED)]
    missing = [k for k in swapped if k not in ck_k["model_state_dict"]]
    if missing:
        raise SystemExit(f"--trunk lacks {len(missing)} encoder tensors, e.g. {missing[:3]}")
    for k in swapped:
        if ck_k["model_state_dict"][k].shape != sd[k].shape:
            raise SystemExit(f"shape mismatch at {k}: teacher {tuple(sd[k].shape)} trunk "
                             f"{tuple(ck_k['model_state_dict'][k].shape)}")
        sd[k] = ck_k["model_state_dict"][k]
    snet.load_state_dict(sd)
    params = []
    for name, p in snet.named_parameters():
        p.requires_grad_(name.startswith(TRAINED))
        if p.requires_grad:
            params.append(p)
    log(f"student: {len(swapped)} tensors swapped in from {a.trunk.name} (frozen); "
        f"{len(params)} policy-side tensors trained, {sum(p.numel() for p in params):,} parameters")

    def open_corpus(p):
        c = RnadCorpus(p, expect_layout_hash=LAYOUT_HASH)
        return c, NetFeed(torch, dev, c, a.matrix), len(c.game)

    train = [open_corpus(p) for p in a.corpus]
    held_c, held_f, held_n = open_corpus(a.held_corpus)
    rng = np.random.default_rng(0)
    held_ok = np.flatnonzero(held_c.n_cand <= a.max_cand)
    held_rows = np.sort(rng.choice(held_ok, min(a.held_rows, len(held_ok)), replace=False))
    log(f"rows over {a.max_cand} candidates left out: "
        f"{sum(int((t[0].n_cand > a.max_cand).sum()) for t in train):,} train, {held_n - len(held_ok):,} held corpus")
    log(f"train rows {sum(t[2] for t in train):,} in {len(train)} corpora; held-out {len(held_rows):,} rows of "
        f"{a.held_corpus.name}")

    def kl_of(feed, d, train_mode, autocast):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            tl, _ = heads(tnet, feed, d)
        snet.train(train_mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            sl, _ = heads(snet, feed, d)
        return masked_kl(tl.float(), sl.float(), d["cand_mask"] > 0)

    def readout():
        kls, agrees = [], []
        with torch.no_grad():
            for b in held_c.iter_batches(held_rows, a.batch):
                d = b.to_torch(torch, dev)
                kl, agree = kl_of(held_f, d, False, False)
                kls.append(kl.cpu())
                agrees.append(agree.cpu())
        kl = torch.cat(kls)
        return {"kl": round(float(kl.mean()), 5), "kl_p99": round(float(kl.quantile(0.99)), 4),
                "agree": round(float(torch.cat(agrees).mean()), 4)}

    weights = np.array([t[2] for t in train], float)
    weights /= weights.sum()
    iters = [None] * len(train)

    def next_batch(i):
        c, _, n = train[i]
        while True:
            if iters[i] is None:
                # shuffle=False keeps the block order but also skips the loader's width bucketing, so it is applied
                # here: without it every batch pads its candidates to the widest row among a thousand.
                ok = np.flatnonzero(c.n_cand <= a.max_cand)
                rows = c._bucket_by_width(block_order(ok, a.block_rows, 1, rng), a.batch, 64, rng)
                iters[i] = c.iter_batches(rows, a.batch, shuffle=False)
            try:
                return next(iters[i])
            except StopIteration:
                iters[i] = None

    opt = torch.optim.Adam(params, lr=a.lr)
    partial = a.out.with_suffix(".partial.pt")
    start = 1
    if partial.exists():
        st = torch.load(partial, map_location="cpu", weights_only=False)
        snet.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = int(st["step"]) + 1
        log(f"RESUMED at step {start - 1}")
    else:
        log("before: " + json.dumps(readout()))
    t0 = time.time()
    for step in range(start, a.steps + 1):
        i = int(rng.choice(len(train), p=weights))
        d = next_batch(i).to_torch(torch, dev)
        kl, _ = kl_of(train[i][1], d, True, a.bf16)
        loss = kl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % a.log_every == 0 or step == a.steps:
            log(f"step {step} loss {float(loss):.5f} ({time.time() - t0:.0f} s) held " + json.dumps(readout()))
            tmp = partial.with_suffix(".tmp")
            torch.save({"step": step, "model": snet.state_dict(), "opt": opt.state_dict()}, tmp)
            tmp.replace(partial)
    round_big_bf16_(snet)
    log("after bf16 rounding: " + json.dumps(readout()))
    out = dict(ck_t)
    out["model_state_dict"] = snet.state_dict()
    out["card_matrix"] = sig
    out.pop("optimizer_state_dict", None)        # moments of the teacher's training, not of this net
    out["distilled_onto_trunk"] = {"teacher": str(a.teacher), "trunk": str(a.trunk), "steps": a.steps, "lr": a.lr,
                                   "swapped": list(SWAPPED), "trained": list(TRAINED)}
    torch.save(out, a.out)
    partial.unlink(missing_ok=True)
    log(f"wrote {a.out}")
    rc = subprocess.run([sys.executable, str(ROOT / "tools" / "export_weights.py"), "--model", str(a.out),
                         "--out", str(a.out.with_suffix(".bin"))], cwd=ROOT).returncode
    log(f"export {a.out.with_suffix('.bin')} exit {rc}")
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
