"""Fold the land role's learned OFFSET into the land net: same L_hat on every pool, offset frozen at 0 afterwards.

L_hat = 40 x (the land net's land-slot share) + offset. The offset was a fast intercept (its own Adam group, lr 0.03):
it started the land count at the human total (above the warm start's basics habit) and held lands up while NeuRD was
biasing the net's share down. Once the net takes the exact update that signal goes away -- and with beta1 = 0 Adam still
takes a full lr-sized step on noise, so the offset random-walks on a level the net can also express.

So: distil. Teacher = the checkpoint as it is (net + offset); student = the same net weights, trained so that
40 x share_student = 40 x share_teacher + offset on real pools (MSE, plus the value head held). The land role's only
output is L_hat, so matching it matches the whole policy. The checkpoint then carries offset 0 and
"land_offset_frozen": factored_build.Role leaves the offset out of the optimiser, and its Adam state is dropped here.
The ANCHORS are folded the same way, each with its own offset, so R-NaD's KL term compares like with like.

    .venv\\Scripts\\python.exe -m tools.fold_land_offset --work data\\az\\m10f2 --corpus <build corpus> [...]

Rewrites builder_land.pt and its anchors in place (each first copied to <name>.pre_fold.pt). Loop STOPPED; re-export
builder_land_cur.bin afterwards. No Java change: NetBuilder reads the offset from the bin, and 0 is a valid offset.
"""
import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import factored_build as FB  # noqa: E402
from tools.factored_build import stack_states as stack  # noqa: E402
from tools.draft_state import FactoredBuildBatcher, load_columns, load_universe  # noqa: E402


def lhat_of(role, states, groups, deck_size, offset):
    lg, v = role.net(**stack(states))
    p = torch.softmax(lg.masked_fill(~stack(states)["pool_valid"], float("-inf")), -1)
    return (p * groups).sum(-1) * deck_size + offset, v


def fold(path: Path, seats, static_dim, deck_size, device, args) -> dict:
    teacher = FB.Role("land", path, static_dim, device, trainable=False)
    if teacher.offset_frozen:
        raise SystemExit(f"{path} is already folded (land_offset_frozen)")
    student = FB.Role("land", path, static_dim, device, trainable=True)
    off_t = float(teacher.land_offset)
    groups = torch.stack([s["land_group"] for s in seats]).float()
    states = [s["state"] for s in seats]
    with torch.no_grad():
        tl, tv = zip(*[lhat_of(teacher, states[i:i + args.batch], groups[i:i + args.batch], deck_size, off_t)
                       for i in range(0, len(seats), args.batch)])
        tl, tv = torch.cat(tl), torch.cat(tv)
    perm = torch.randperm(len(seats), generator=torch.Generator().manual_seed(0)).tolist()
    n_val = max(1, int(len(seats) * args.holdout))
    val, tr = perm[:n_val], perm[n_val:]

    def loss_on(idx):
        lh, v = lhat_of(student, [states[i] for i in idx], groups[idx], deck_size, 0.0)
        return ((lh - tl[idx]) ** 2).mean(), ((v - tv[idx]) ** 2).mean()

    def evaluate():
        student.net.eval()
        with torch.no_grad():
            ls, vs = zip(*[loss_on(val[i:i + args.batch]) for i in range(0, len(val), args.batch)])
        student.net.train()
        return float(np.sqrt(np.mean([float(x) for x in ls]))), float(np.mean([float(x) for x in vs]))

    r0, v0 = evaluate()
    opt = torch.optim.Adam(student.net.parameters(), lr=args.lr)
    # cosine to 0: a regression target in LANDS needs a fine finish (a higher lr at a small batch plateaus well short of it)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    rng = np.random.default_rng(0)
    student.net.train()
    for step in range(args.steps):
        idx = rng.choice(tr, size=min(args.batch, len(tr)), replace=False).tolist()
        ll, vl = loss_on(idx)
        opt.zero_grad()
        (ll + args.value_weight * vl).backward()
        torch.nn.utils.clip_grad_norm_(student.net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % args.log_every == 0:
            r, v = evaluate()
            print(f"    step {step + 1:5d}  held-out L_hat RMSE {r:.4f} lands  value MSE {v:.5f}", flush=True)
    r1, v1 = evaluate()
    student.net.eval()
    with torch.no_grad():
        sl = torch.cat([lhat_of(student, states[i:i + args.batch], groups[i:i + args.batch], deck_size, 0.0)[0]
                        for i in range(0, len(seats), args.batch)])
    backup = path.with_name(path.stem + ".pre_fold.pt")
    if not backup.exists():
        shutil.copyfile(path, backup)
    ck = copy.deepcopy(teacher.ck)
    ck["model_state_dict"] = {k: t.detach().cpu() for k, t in student.net.state_dict().items()}
    ck["land_offset"] = 0.0
    ck["land_offset_folded_from"] = off_t
    ck["land_offset_frozen"] = True
    sd = ck.get("optim_state_dict")
    if sd is not None:
        # the offset is the LAST parameter (Role.params: net, then sigma, then offset); drop it and its moments
        last = max(i for g in sd["param_groups"] for i in g["params"])
        for g in sd["param_groups"]:
            g["params"] = [i for i in g["params"] if i != last]
        sd["param_groups"] = [g for g in sd["param_groups"] if g["params"]]
        sd["state"].pop(last, None)
    torch.save(ck, path)
    return dict(file=path.name, seats=len(seats), offset_folded=off_t,
                heldout_rmse_before=r0, heldout_rmse_after=r1, value_mse_before=v0, value_mse_after=v1,
                mean_lhat_teacher=float(tl.mean()), mean_lhat_student=float(sl.mean()),
                max_abs_diff=float((sl - tl).abs().max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, nargs="+", required=True, help="build corpora supplying real pools")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--no-anchors", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    uni = load_universe(args.universe, args.matrix)
    seats, static_dim, deck_size = [], None, None
    for c in args.corpus:
        fmt = json.loads((c / "format.json").read_text())
        u = uni[fmt["set"]]
        static_dim = u.static_dim
        b = FactoredBuildBatcher({k: np.array(v) for k, v in load_columns(c).items()}, fmt, u, device)
        deck_size = b.deck_size
        seats += [b.seat(t, device) for t in range(len(b))]
        print(f"  {c}: {len(b)} seats ({fmt['set']})")
    files = [FB.role_path(args.work, "land")]
    if not args.no_anchors:
        files += [p for p in (args.work / "builder_land.anchor.pt", args.work / "builder_land.anchor_prev.pt")
                  if p.exists()]
    report = []
    for f in files:
        print(f"  folding {f.name} over {len(seats)} pools")
        report.append(fold(f, seats, static_dim, deck_size, device, args))
        print("   ", report[-1])
    (args.work / "fold_land_offset.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
