"""Does a net remapped onto a new card vector still compute what it computed on the old one, and if not, distil it until it does?

*** WHY. *** tools/remap_checkpoint.py carries every trained weight across a card-vector change BY COLUMN NAME, so a
card whose vector did not change gets byte-identical inputs and the remapped net is the identical function on it. A
card whose vector DID change (new labels, a corrected amount) now reaches the net as something it never saw, and the
net answers arbitrarily there. Distillation makes the remapped net (the STUDENT, fed the NEW matrix / universe) match
the net as it was served (the TEACHER, the pre-remap checkpoint fed the OLD matrix / universe) on the same states, so
the representation change reaches play only through what training later learns from it, not as a shock.

*** EVERY CONSUMER OF THE CARD VECTOR, EACH AGAINST ITS OWN TEACHER. *** A net left undistilled pulls the others back:
an anchor or KL reference evaluated at the same state is a regulariser toward the shocked function.
    pilot     PolicyValueNet  candidate-policy KL + value MSE       (pilot, its anchor, the clone reference)
    value     PolicyValueNet  value MSE only                        (the combat solver's value head)
    drafter   DraftNet        pick KL over legal + value MSE        (live, anchor, warm)
    builder   DeckBuilderNet  slot KL over the role's group + value (land / spell / mana, each live, anchor, warm)

*** WHAT A HEALTHY RUN LOOKS LIKE. *** The held-out rows are split into TOUCHED (some card in the state has a changed
vector) and UNTOUCHED. Before distilling, UNTOUCHED must read zero (the remap is exact there; anything else means the
teacher and student are not being served the same state) and TOUCHED carries the whole shock. Distillation should
drive TOUCHED toward zero without moving UNTOUCHED off it. That holds for the game nets only: the drafter and builder
also read the whole set's static table (format_static), so every one of their states sees every changed card, and
their split (by the candidates and the pool) is a readout, not a zero check.

Writes `<stem>.distilled.pt` beside each student and never touches the student; --install then moves the student to
`<stem>.remapped.pt` and the distilled file into its place.

    .venv\\Scripts\\python.exe -m tools.distill_representation pilot --student checkpoints/p5pilot/gen079.pt \\
        --game-corpus data/az/c_glv_g047_eval1_a data/az/c_p5pilot_g080 --held-corpus data/az/c_p5pilot_g085
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OLD_MATRIX = ROOT / "data/az/card_matrix.pre_dyn.bin"
NEW_MATRIX = ROOT / "data/az/card_matrix.bin"
OLD_UNIVERSE = ROOT / "data/az/draft_universe.pre_dyn.bin"
NEW_UNIVERSE = ROOT / "data/az/draft_universe.bin"
COLMAP = ROOT / "data/az/card_matrix_dyn.colmap.json"
# A regenerated matrix re-rounds carried columns by an ulp or so; a change below this is not a different card.
TOL = 1e-6


TEACHER_SUFFIX = ".pre_dyn"


def teacher_of(student: Path) -> Path:
    return student.with_name(student.stem + TEACHER_SUFFIX + ".pt")


def out_of(student: Path) -> Path:
    return student.with_name(student.stem + ".distilled.pt")


def new_to_old(colmap, width: int) -> list[int]:
    """The column map: each new column's old index (-1 = new). `identity` when both nets read the same matrix layout,
    as when a distillation carries a net across a change in its own weights rather than in the card vector."""
    if str(colmap) == "identity":
        return list(range(width))
    return [int(x) for x in json.loads(Path(colmap).read_text(encoding="utf-8"))["new_to_old"]]


def changed_rows(old_m: np.ndarray, new_m: np.ndarray, colmap: Path) -> np.ndarray:
    """Global card rows whose vector changed: a carried column moved, or a new column is nonzero."""
    n2o = new_to_old(colmap, new_m.shape[1])
    assert len(n2o) == new_m.shape[1], (len(n2o), new_m.shape)
    ch = np.zeros(new_m.shape[0], dtype=bool)
    for j, o in enumerate(n2o):
        ch |= np.abs(new_m[:, j] - (old_m[:, o] if o >= 0 else 0.0)) > TOL
    return ch


def masked_kl(t_logits, s_logits, mask):
    """Per-row KL(teacher || student) over the mask, and whether the two argmaxes agree."""
    neg = torch.finfo(t_logits.dtype).min
    t = torch.log_softmax(t_logits.masked_fill(~mask, neg), -1)
    s = torch.log_softmax(s_logits.masked_fill(~mask, neg), -1)
    pt = t.exp() * mask
    kl = (pt * (t - s)).sum(-1)
    agree = (t.masked_fill(~mask, neg).argmax(-1) == s.masked_fill(~mask, neg).argmax(-1)).float()
    return kl, agree


class Meter:
    """Held-out readout, split by whether the state holds a changed card."""

    def __init__(self):
        self.r = {k: [] for k in ("kl", "agree", "vse", "touched")}

    def add(self, kl, agree, vse, touched):
        for k, v in (("kl", kl), ("agree", agree), ("vse", vse), ("touched", touched)):
            self.r[k].append(v.detach().float().cpu())

    def read(self) -> dict:
        r = {k: torch.cat(v).numpy() for k, v in self.r.items()}
        out = {}
        for name, m in (("touched", r["touched"] > 0), ("untouched", r["touched"] == 0)):
            if m.any():
                out[name] = dict(n=int(m.sum()), kl=float(r["kl"][m].mean()), agree=float(r["agree"][m].mean()),
                                 v_rmse=float(np.sqrt(r["vse"][m].mean())))
        return out


def fmt_read(d: dict) -> str:
    return "  ".join(f"{k}: n {v['n']} KL {v['kl']:.5f} top1 {v['agree']:.4f} v_rmse {v['v_rmse']:.4f}"
                     for k, v in d.items())


def partial_of(student: Path) -> Path:
    return student.with_name(student.stem + ".distilling.pt")


def train_loop(step_fn, eval_fn, params, args, tag: str, log, model=None, partial: Path | None = None
               ) -> tuple[dict, dict]:
    """*** CHECKPOINTED AT EVERY LOG STEP. *** A run killed at 90% resumes from its last readout (weights, Adam
    moments and step) instead of starting over; the partial file is removed once the run completes."""
    opt = torch.optim.Adam(params, lr=args.lr)
    start = 1
    if partial is not None and model is not None and partial.exists():
        st = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = int(st["step"]) + 1
        before = st["before"]
        log(f"[{tag}] RESUMED from {partial.name} at step {start - 1}")
    else:
        before = eval_fn()
        log(f"[{tag}] before: {fmt_read(before)}")
    t0 = time.time()
    for step in range(start, args.steps + 1):
        loss = step_fn()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps:
            log(f"[{tag}] step {step} loss {float(loss):.5f} ({time.time() - t0:.0f}s)  held {fmt_read(eval_fn())}")
            if partial is not None and model is not None:
                tmp = partial.with_suffix(".tmp")
                torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "before": before}, tmp)
                tmp.replace(partial)
    after = eval_fn()
    if partial is not None:
        partial.unlink(missing_ok=True)
    return before, after


# ------------------------------------------------------------------ PolicyValueNet (pilot, clone, solver value)

def run_pvn(args, log) -> dict:
    from mtg_az.layout import LAYOUT_HASH
    from mtg_az.net_io import build_net_from_payload
    from mtg_az.rnad_corpus import RnadCorpus
    from mtg_az.rnad_feed import NetFeed, load_card_matrix
    from tools.train_rnad import heads, round_big_bf16_

    dev = torch.device(args.device)
    old_m, _ = load_card_matrix(OLD_MATRIX)
    new_m, new_sig = load_card_matrix(NEW_MATRIX)
    changed = torch.as_tensor(changed_rows(old_m, new_m, COLMAP), device=dev)
    log(f"card rows with a changed vector: {int(changed.sum())} of {len(changed)}")

    def open_corpus(p):
        c = RnadCorpus(p, expect_layout_hash=LAYOUT_HASH)
        want = c.fmt.get("card_matrix")
        c.fmt["card_matrix"] = None         # the teacher is fed the OLD matrix on purpose; rows index both identically
        f_old = NetFeed(torch, dev, c, OLD_MATRIX)
        f_new = NetFeed(torch, dev, c, NEW_MATRIX)
        c.fmt["card_matrix"] = want
        n = len(c.game)
        log(f"  {p}: {n} rows, written with matrix {want}")
        return c, f_old, f_new, n

    train = [open_corpus(p) for p in args.game_corpus]
    held_c, held_old, held_new, held_n = open_corpus(args.held_corpus)
    rng = np.random.default_rng(0)
    held_rows = np.sort(rng.choice(held_n, min(args.held_rows, held_n), replace=False))

    def touched(feed, d):
        g = lambda x: feed.local_to_global[x.clamp(min=0, max=len(feed.local_to_global) - 1)]
        z = changed[g(d["zone_slot"])].flatten(1).any(1) | changed[g(d["lib_card"])].flatten(1).any(1)
        c = changed[g(d["cand_primary"])] | changed[g(d["cand_secondary"])]
        return z | (c & (d["cand_mask"] > 0)).any(1)

    results = {}
    for student_path in args.student:
        student_path = Path(student_path)
        tpath = teacher_of(student_path)
        ck_t = torch.load(tpath, map_location="cpu", weights_only=False)
        ck_s = torch.load(student_path, map_location="cpu", weights_only=False)
        tnet = build_net_from_payload(ck_t, card_dim=old_m.shape[1], device=dev)
        tnet.load_state_dict(ck_t["model_state_dict"])
        tnet.eval()
        for p in tnet.parameters():
            p.requires_grad_(False)
        snet = build_net_from_payload(ck_s, card_dim=new_m.shape[1], device=dev)
        snet.load_state_dict(ck_s["model_state_dict"])
        pol_w = 0.0 if args.kind == "value" else 1.0

        def outputs(feed_o, feed_n, d, train_mode):
            with torch.no_grad():
                tl, tv = heads(tnet, feed_o, d)
            snet.train(train_mode)
            sl, sv = heads(snet, feed_n, d)
            mask = d["cand_mask"] > 0
            kl, agree = masked_kl(tl, sl, mask)
            return kl, agree, (sv - tv) ** 2

        weights = np.array([t[3] for t in train], float)
        weights /= weights.sum()
        iters = [None] * len(train)

        def next_batch(i):
            c = train[i][0]
            while True:
                if iters[i] is None:
                    iters[i] = c.iter_batches(np.arange(train[i][3]), args.batch, shuffle=True,
                                              rng=np.random.default_rng(int(rng.integers(1 << 30))))
                try:
                    return next(iters[i])
                except StopIteration:
                    iters[i] = None

        def step_fn():
            i = int(rng.choice(len(train), p=weights))
            d = next_batch(i).to_torch(torch, dev)
            kl, _, vse = outputs(train[i][1], train[i][2], d, True)
            return pol_w * kl.mean() + args.value_weight * vse.mean()

        def eval_fn():
            m = Meter()
            with torch.no_grad():
                for b in held_c.iter_batches(held_rows, args.batch):
                    d = b.to_torch(torch, dev)
                    kl, agree, vse = outputs(held_old, held_new, d, False)
                    m.add(kl, agree, vse, touched(held_new, d))
            snet.eval()
            return m.read()

        tag = student_path.name
        before, after = train_loop(step_fn, eval_fn, [p for p in snet.parameters() if p.requires_grad],
                                   args, tag, log, model=snet, partial=partial_of(student_path))
        round_big_bf16_(snet)
        rounded = eval_fn()
        log(f"[{tag}] after bf16 rounding: {fmt_read(rounded)}")
        ck_s["model_state_dict"] = snet.state_dict()
        ck_s["card_matrix"] = new_sig
        ck_s["distilled_from"] = {"teacher": str(tpath), "old_matrix": str(OLD_MATRIX), "new_matrix": str(NEW_MATRIX),
                                  "kind": args.kind, "steps": args.steps, "lr": args.lr}
        ck_s.pop("optimizer_state_dict", None)   # moments of the pre-distillation function
        torch.save(ck_s, out_of(student_path))
        log(f"[{tag}] wrote {out_of(student_path)}")
        results[str(student_path)] = dict(before=before, after=after, rounded=rounded)
        del tnet, snet
        torch.cuda.empty_cache()
    return results


# ------------------------------------------------------------------ drafter / builder

def load_unis():
    from tools.draft_state import load_universe
    uo = load_universe(OLD_UNIVERSE, OLD_MATRIX)
    un = load_universe(NEW_UNIVERSE, NEW_MATRIX)
    for s in un:
        assert list(uo[s].names) == list(un[s].names), f"{s}: the two universes order their cards differently"
    return uo, un


def static_changed(uo, un, colmap: Path) -> dict:
    """Per set: which universe slots have a changed card vector."""
    out = {}
    for s in un:
        # a universe's static table IS its cards' card-matrix rows
        a, b = np.asarray(uo[s].statics), np.asarray(un[s].statics)
        n2o = new_to_old(colmap, b.shape[1])
        assert b.shape[1] == len(n2o), (b.shape, len(n2o))
        ch = np.zeros(a.shape[0], dtype=bool)
        for j, o in enumerate(n2o):
            ch |= np.abs(b[:, j] - (a[:, o] if o >= 0 else 0.0)) > TOL
        out[s] = ch
    return out


def run_drafter(args, log) -> dict:
    from tools.draft_state import DraftBatcher, load_columns
    from tools.train_draft_rollout import grouped, load_drafter

    dev = torch.device(args.device)
    uo, un = load_unis()
    sets = []
    for p in args.draft_corpus:
        p = Path(p)
        cols = load_columns(p)
        fmt = json.loads((p / "format.json").read_text())
        s = fmt["set"]
        bo, bn = DraftBatcher(cols, fmt, uo[s], dev), DraftBatcher(cols, fmt, un[s], dev)
        pod = np.asarray(cols["pod"]).ravel()
        rows = np.arange(len(pod))
        held = pod % 10 == 0
        sets.append(dict(set=s, bo=bo, bn=bn, tr=rows[~held], va=rows[held],
                         cand=np.asarray(cols["cand_card"]), off=bo.cand_off))
        log(f"  {p}: {len(rows)} picks ({s}), {int(held.sum())} held")
    ch = static_changed(uo, un, COLMAP)
    rng = np.random.default_rng(0)
    results = {}
    for student_path in map(Path, args.student):
        tpath = teacher_of(student_path)
        s0 = sets[0]["set"]
        tnet, _ = load_drafter(tpath, uo[s0].static_dim, dev, trainable=False)
        snet, ck_s = load_drafter(student_path, un[s0].static_dim, dev, trainable=True)

        def outputs(st, rows, train_mode):
            state_o, legal, _ = st["bo"].batch(rows, dev)
            state_n, legal_n, _ = st["bn"].batch(rows, dev)
            with torch.no_grad():
                tl, tv = tnet(**state_o)
            snet.train(train_mode)
            sl, sv = snet(**state_n)
            kl, agree = masked_kl(tl, sl, legal > 0)
            return kl, agree, ((sv - tv) ** 2).reshape(len(rows), -1).mean(-1)

        def touched(st, rows):
            c = ch[st["set"]]
            out = []
            for r in rows:
                cands = st["cand"][st["off"][r]:st["off"][r] + int(st["bo"].c["n_cand"][r])]
                pool = st["bo"].prefix[r]
                out.append(bool(c[cands].any() or (len(pool) and c[pool].any())))
            return torch.tensor(out)

        w = np.array([len(st["tr"]) for st in sets], float)
        w /= w.sum()

        def step_fn():
            st = sets[int(rng.choice(len(sets), p=w))]
            rows = np.sort(rng.choice(st["tr"], min(args.batch, len(st["tr"])), replace=False))
            b = grouped(st["bn"], rows, args.batch)[0]
            kl, _, vse = outputs(st, b, True)
            return kl.mean() + args.value_weight * vse.mean()

        def eval_fn():
            m = Meter()
            with torch.no_grad():
                for st in sets:
                    for b in grouped(st["bn"], st["va"], args.batch):
                        kl, agree, vse = outputs(st, b, False)
                        m.add(kl, agree, vse, touched(st, b))
            snet.eval()
            return m.read()

        tag = f"{student_path.parent.name}/{student_path.name}"
        before, after = train_loop(step_fn, eval_fn, list(snet.parameters()), args, tag, log,
                                   model=snet, partial=partial_of(student_path))
        ck_s["model_state_dict"] = snet.state_dict()
        ck_s.pop("optim_state_dict", None)
        ck_s["distilled_from"] = {"teacher": str(tpath), "steps": args.steps, "lr": args.lr}
        torch.save(ck_s, out_of(student_path))
        log(f"[{tag}] wrote {out_of(student_path)}")
        results[str(student_path)] = dict(before=before, after=after)
    return results


def run_builder(args, log) -> dict:
    from tools import factored_build as FB
    from tools.factored_build import stack_states as stack
    from tools.draft_state import FactoredBuildBatcher, load_columns

    dev = torch.device(args.device)
    uo, un = load_unis()
    ch = static_changed(uo, un, COLMAP)
    by_set = {}
    for p in map(Path, args.build_corpus):
        fmt = json.loads((p / "format.json").read_text())
        cols = {k: np.array(v) for k, v in load_columns(p).items()}
        s = fmt["set"]
        bo, bn = FactoredBuildBatcher(cols, fmt, uo[s], dev), FactoredBuildBatcher(cols, fmt, un[s], dev)
        pod = np.asarray(cols["pod"]).ravel()
        n = 0
        for t in range(len(bn)):
            so, sn = bo.seat(t, dev), bn.seat(t, dev)
            by_set.setdefault(s, []).append(dict(o=so, n=sn, held=int(pod[bn.traj[t][0]]) % 10 == 0))
            n += 1
        log(f"  {p}: {n} seats ({s})")
    rng = np.random.default_rng(0)
    results = {}
    for student_path in map(Path, args.student):
        role = student_path.name.split(".")[0].replace("builder_", "")
        assert role in ("land", "spell"), student_path
        tpath = teacher_of(student_path)
        s0 = next(iter(by_set))
        teacher = FB.Role(role, tpath, uo[s0].static_dim, dev, trainable=False)
        student = FB.Role(role, student_path, un[s0].static_dim, dev, trainable=True)
        skey = "state"

        def mask_of(seat):
            if role == "land":
                return (seat["lim"] > 0).unsqueeze(0)
            return seat["spell_group"].unsqueeze(0)

        def outputs(seats, train_mode):
            with torch.no_grad():
                tl, tv = teacher.net(**stack([s["o"][skey] for s in seats]))
            student.net.train(train_mode)
            sl, sv = student.net(**stack([s["n"][skey] for s in seats]))
            mask = torch.cat([mask_of(s["n"]) for s in seats])
            kl, agree = masked_kl(tl, sl, mask)
            return kl, agree, ((sv - tv) ** 2).reshape(len(seats), -1).mean(-1)

        def touched(s_code, seats):
            c = torch.as_tensor(ch[s_code], device=dev)
            return torch.stack([(c & (s["n"]["lim"] > 0)).any() for s in seats])

        tr = {s: [x for x in v if not x["held"]] for s, v in by_set.items()}
        va = {s: [x for x in v if x["held"]] for s, v in by_set.items()}
        codes = list(tr)
        w = np.array([len(tr[s]) for s in codes], float)
        w /= w.sum()

        def step_fn():
            s = codes[int(rng.choice(len(codes), p=w))]
            idx = rng.choice(len(tr[s]), min(args.batch, len(tr[s])), replace=False)
            kl, _, vse = outputs([tr[s][i] for i in idx], True)
            return kl.mean() + args.value_weight * vse.mean()

        def eval_fn():
            m = Meter()
            with torch.no_grad():
                for s, seats in va.items():
                    for i in range(0, len(seats), args.batch):
                        b = seats[i:i + args.batch]
                        kl, agree, vse = outputs(b, False)
                        m.add(kl, agree, vse, touched(s, b))
            student.net.eval()
            return m.read()

        tag = f"{student_path.parent.name}/{student_path.name}"
        before, after = train_loop(step_fn, eval_fn, list(student.net.parameters()), args, tag, log,
                                   model=student.net, partial=partial_of(student_path))
        ck_s = torch.load(student_path, map_location="cpu", weights_only=False)
        ck_s["model_state_dict"] = student.net.state_dict()
        ck_s.pop("optim_state_dict", None)
        ck_s["distilled_from"] = {"teacher": str(tpath), "steps": args.steps, "lr": args.lr}
        torch.save(ck_s, out_of(student_path))
        log(f"[{tag}] wrote {out_of(student_path)}")
        results[str(student_path)] = dict(before=before, after=after)
    return results


def install(paths) -> None:
    """student -> <stem>.remapped.pt (a later round: <stem>.distillN.pt), <stem>.distilled.pt -> student."""
    paths = [Path(p) for p in paths]
    missing = [p for p in paths if not out_of(p).exists()]
    if missing:
        raise SystemExit(f"no distilled file for: {missing}")
    for p in paths:
        # A second round starts from the first round's output: keep the remap AND every earlier round.
        keep = p.with_name(p.stem + ".remapped.pt")
        k = 1
        while keep.exists():
            keep = p.with_name(f"{p.stem}.distill{k}.pt")
            k += 1
        shutil.move(str(p), str(keep))
        shutil.move(str(out_of(p)), str(p))
        print(f"installed {p} (previous kept as {keep.name})", flush=True)


def main() -> None:
    global OLD_MATRIX, NEW_MATRIX, OLD_UNIVERSE, NEW_UNIVERSE, COLMAP, TEACHER_SUFFIX
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("pilot", "value", "drafter", "builder", "install"))
    ap.add_argument("--student", nargs="+", required=True, help="remapped checkpoints; each teacher is <stem>.pre_dyn.pt")
    ap.add_argument("--game-corpus", nargs="*", default=[])
    ap.add_argument("--held-corpus", default=None, help="pilot/value: a corpus held out whole")
    ap.add_argument("--held-rows", type=int, default=20000)
    ap.add_argument("--draft-corpus", nargs="*", default=[])
    ap.add_argument("--build-corpus", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--log", type=Path, default=None, help="also append every line here, flushed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # The representation pair being bridged. Defaults are the dyn install's; a later change names its own.
    ap.add_argument("--old-matrix", type=Path, default=OLD_MATRIX)
    ap.add_argument("--new-matrix", type=Path, default=NEW_MATRIX)
    ap.add_argument("--old-universe", type=Path, default=OLD_UNIVERSE)
    ap.add_argument("--new-universe", type=Path, default=NEW_UNIVERSE)
    ap.add_argument("--colmap", default=COLMAP,
                    help="the card-vector column map (new_to_old json), or 'identity' when teacher and student read "
                         "the same matrix and only the student's weights or column stamps differ")
    ap.add_argument("--teacher-suffix", default=TEACHER_SUFFIX, help="each teacher is <stem><suffix>.pt")
    args = ap.parse_args()
    OLD_MATRIX, NEW_MATRIX, OLD_UNIVERSE, NEW_UNIVERSE, COLMAP, TEACHER_SUFFIX = (
        args.old_matrix, args.new_matrix, args.old_universe, args.new_universe, args.colmap, args.teacher_suffix)
    if args.kind == "install":
        install(args.student)
        return
    fh = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if fh:
            fh.write(line + "\n")
            fh.flush()

    torch.manual_seed(0)
    run = {"pilot": run_pvn, "value": run_pvn, "drafter": run_drafter, "builder": run_builder}[args.kind]
    res = run(args, log)
    log("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
