"""What must the spell net answer at a partial deck so the re-query decode starts exactly where the old decode was?

Warm-starts the factored builder's SPELL net for the re-query decode: what it does today, at every partial deck.

*** WHY THIS EXISTS: A NET QUERIED WHERE IT WAS NEVER TRAINED ANSWERS ARBITRARILY. ***
-Daz.buildspellrequery asks the spell net again before every spell step, with the spells already placed as its deck.
Every generation before it trained the spell net at the EMPTY prefix only, so partial decks are states its weights
were never fitted to; flipping the switch alone would replace the run's policy with an untrained one.

So: distil. Teacher = each checkpoint at the seat's EMPTY prefix, the policy the run has been improving. At a partial
deck the old decode drew among the still-legal spells by that share, so the student's share there is fitted to the
teacher's share RESTRICTED to the spells still legal (KL), and its value to the teacher's empty-prefix value (MSE).
A student that fits exactly makes the re-query decode draw exactly as the old one did: the same candidates in the same
order with the same probabilities. R-NaD can then learn to use what the partial deck shows.

The states are real partial decks: every spell row of the given build corpora (any spell_query) at its recorded
counts, the step-0 row (the empty prefix itself) included, so the student keeps the teacher's first query.

*** THE ANCHOR TOO. *** R-NaD's KL evaluates the anchor at the same states as the net, so an undistilled anchor would
pull the warm-started net straight back toward the arbitrary answer. Each file is distilled against its OWN empty-prefix
policy. Defaults: <work>/builder_spell.pt and <work>/anchor/builder_spell.pt (the loop stages the latter as
builder_spell.anchor.pt before each outcome step); --also adds more (e.g. <work>/warm/builder_spell.pt if the rollout
keep-KL is on).

    .venv\\Scripts\\python.exe -m tools.distill_spell_requery --work <loop work dir> --corpus <work>\\g074\\M10\\b ...

Rewrites each file in place (optimiser state and every other field kept) after copying it to <name>.pre_requery.pt.
Run it only with the loop STOPPED, then run with -Daz.buildspellrequery on.
"""
import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mtg_az import train_speed  # noqa: E402
from tools import factored_build as FB  # noqa: E402
from tools.draft_state import FactoredBuildBatcher, load_columns, load_universe  # noqa: E402

KEYS = ("deck_static", "deck_counts", "deck_limits", "deck_valid", "pool_static", "pool_counts", "pool_limits",
        "pool_valid", "cand_legal", "format_static", "skill", "is_traditional")
EXPANDED = ("deck_static", "pool_static", "format_static")


def cat_states(states):
    """Concatenate per-seat state dicts of ONE set along the batch axis; the static tables are shared expands."""
    out = {}
    n = sum(s["deck_counts"].shape[0] for s in states)
    for k in KEYS:
        if k in EXPANDED:
            out[k] = states[0][k][:1].expand(n, *states[0][k].shape[1:])
        else:
            out[k] = torch.cat([s[k] for s in states], 0)
    return out


def load_seats(corpora, uni, device):
    """{set: [seat]} where a seat carries its empty-prefix state, its spell rows' states and its spell group."""
    by_set = {}
    for c in corpora:
        fmt = json.loads((c / "format.json").read_text())
        u = uni[fmt["set"]]
        b = FactoredBuildBatcher({k: np.array(v) for k, v in load_columns(c).items()}, fmt, u, device)
        if not b.spell_rank:
            raise SystemExit(f"{c}: the re-query decode is defined for the rank spell decode only")
        b.spell_query = "each"                    # the spell rows' counts are real partial decks: build their states
        pods = np.asarray(load_columns(c)["pod"]).ravel()
        for t in range(len(b)):
            s = b.seat(t, device)
            if "state_s" not in s:
                continue
            by_set.setdefault(fmt["set"], []).append(dict(
                state=s["state"], state_s=s["state_s"], group=s["spell_group"], u=u.static_dim,
                pod=(str(c), int(pods[b.traj[t][0]]))))
        print(f"  {c}: {len(b)} seats ({fmt['set']})", flush=True)
    return by_set


def forward(net, st: dict):
    """net(**st) with the format context encoded ONCE for the batch and passed as format_ctx (the forward's own
    short-circuit, as factored_build.scores_many does). Every row of a batch is one set, so its format table is one
    table: encoding it per row gives the same value per row while holding a whole format's activations per row for the
    backward pass, which filled the GPU's memory and paged it out. Inside the graph, so the student's format encoder
    still trains."""
    st = dict(st)
    fs = st.pop("format_static")
    return net(**st, format_ctx=net.encode_format(fs[:1]))


def teacher_targets(net, seats, batch):
    """Per seat: (S, n) the teacher's empty-prefix spell share restricted to each row's legal spells, and its value."""
    with torch.no_grad():
        for i in range(0, len(seats), batch):
            chunk = seats[i:i + batch]
            st = cat_states([s["state"] for s in chunk])
            lg, v = forward(net, st)
            g = torch.stack([s["group"] for s in chunk])
            share = torch.softmax(lg.masked_fill(~g, float("-inf")), -1)          # (k, n)
            for j, s in enumerate(chunk):
                legal = s["state_s"]["cand_legal"] & s["group"].unsqueeze(0)       # (S, n)
                p = share[j].unsqueeze(0) * legal
                s["target"] = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
                s["legal"] = legal
                s["tv"] = v[j].expand(legal.shape[0])


def loss_on(net, chunk):
    st = cat_states([s["state_s"] for s in chunk])
    lg, v = forward(net, st)
    legal = torch.cat([s["legal"] for s in chunk])
    p = torch.cat([s["target"] for s in chunk])
    lq = torch.log_softmax(lg.masked_fill(~legal, float("-inf")), -1)
    kl = torch.where(p > 0, p * (torch.log(p.clamp_min(1e-30)) - lq), torch.zeros_like(p)).sum(-1)
    tv = torch.cat([s["tv"] for s in chunk])
    return kl.mean(), ((v - tv) ** 2).mean()


def distill(path: Path, by_set, device, args, log) -> dict:
    static_dim = next(iter(by_set.values()))[0]["u"]
    teacher = FB.Role("spell", path, static_dim, device, trainable=False, speed=args)
    student = FB.Role("spell", path, static_dim, device, trainable=True, speed=args)
    for seats in by_set.values():
        teacher_targets(teacher.net, seats, args.batch)
    # held out BY POD: a pod's seats drafted from the same packs
    rng = np.random.default_rng(0)
    pods = sorted({s["pod"] for seats in by_set.values() for s in seats})
    held = set(map(tuple, (pods[i] for i in rng.permutation(len(pods))[:max(1, int(len(pods) * args.holdout))])))
    tr = {k: [s for s in v if s["pod"] not in held] for k, v in by_set.items()}
    va = {k: [s for s in v if s["pod"] in held] for k, v in by_set.items()}

    def evaluate():
        student.net.eval()
        ks, vs, ws = [], [], []
        with torch.no_grad():
            for seats in va.values():
                for i in range(0, len(seats), args.batch):
                    k, v = loss_on(student.net, seats[i:i + args.batch])
                    ks.append(float(k))
                    vs.append(float(v))
                    ws.append(len(seats[i:i + args.batch]))
        student.net.train()
        w = np.asarray(ws, float)
        return float(np.dot(ks, w) / w.sum()), float(np.dot(vs, w) / w.sum())

    k0, v0 = evaluate()
    print(f"    {path.name}: held-out KL {k0:.5f}  value MSE {v0:.5f} before", flush=True)
    log.write(json.dumps({"file": str(path), "step": 0, "heldout_kl": k0, "value_mse": v0}) + "\n")
    log.flush()
    params = [p for p in student.net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sets = [k for k, v in tr.items() if v]
    weights = np.asarray([len(tr[k]) for k in sets], float)
    student.net.train()
    t0 = time.time()
    for step in range(args.steps):
        k = sets[rng.choice(len(sets), p=weights / weights.sum())]
        idx = rng.choice(len(tr[k]), size=min(args.batch, len(tr[k])), replace=False)
        kl, vl = loss_on(student.net, [tr[k][i] for i in idx])
        opt.zero_grad(set_to_none=True)
        (kl + args.value_weight * vl).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            hk, hv = evaluate()
            print(f"    step {step + 1:5d}  train KL {float(kl):.5f}  held-out KL {hk:.5f}  value MSE {hv:.5f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
            log.write(json.dumps({"file": str(path), "step": step + 1, "train_kl": float(kl),
                                  "heldout_kl": hk, "value_mse": hv}) + "\n")
            log.flush()
    k1, v1 = evaluate()
    student.net.eval()
    backup = path.with_name(path.stem + ".pre_requery.pt")
    if not backup.exists():
        shutil.copyfile(path, backup)
    ck = copy.deepcopy(teacher.ck)                    # keeps optim_state_dict and every other field
    ck["model_state_dict"] = {k: t.detach().cpu() for k, t in student.net.state_dict().items()}
    ck["spell_query"] = "each"
    torch.save(ck, path)
    return dict(file=str(path), seats=sum(len(v) for v in by_set.values()), heldout_kl_before=k0,
                heldout_kl_after=k1, value_mse_before=v0, value_mse_after=v1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True, help="the loop's work directory (builder_spell.pt, anchor/)")
    ap.add_argument("--corpus", type=Path, nargs="+", required=True, help="build corpora supplying real seats")
    ap.add_argument("--also", type=Path, nargs="*", default=[], help="further spell-net checkpoints to distil")
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16, help="seats per step (each carries its 40-L spell rows)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.1, help="share of PODS held out")
    ap.add_argument("--log-every", type=int, default=100)
    train_speed.add_args(ap)
    args = ap.parse_args()
    print("  args:", json.dumps({k: str(v) for k, v in vars(args).items()}), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    uni = load_universe(args.universe, args.matrix)
    by_set = load_seats(args.corpus, uni, device)
    files = [FB.role_path(args.work, "spell")]
    if not args.no_anchor:
        files.append(FB.role_path(args.work / "anchor", "spell"))
    files += list(args.also)
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    out = args.work / "distill_spell_requery.jsonl"
    with out.open("a", encoding="utf-8") as log:
        for f in files:
            print(f"  distilling {f} over {sum(len(v) for v in by_set.values())} seats", flush=True)
            rep = distill(f, by_set, device, args, log)
            log.write(json.dumps({"done": rep}) + "\n")
            log.flush()
            print("   ", rep, flush=True)


if __name__ == "__main__":
    main()
