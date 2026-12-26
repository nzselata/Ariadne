"""Which drafter and builder checkpoints score with the residual pick scorer, and how is one switched on?

`pick_on` (DraftNet and DeckBuilderNet alike, mtg_deckbuild.net.add_pick_head) decides whether
g([t; P(ctx); t * P(ctx)]) is added to the pointer logit. A checkpoint written before the head existed
loads with it OFF, and stays off until switched on here: loading new code must never change what a
resumed run computes. A builder checkpoint is recognised by carrying no pick-sequence encoder.

    show   PATH...          print pick_on and the size of the head's last layer for each checkpoint
    on     PATH... [--yes]  switch the head on, in place (a .pre_pick copy is kept beside each file)

Switching on changes nothing the net computes at once: the head's last layer is still zero, so the
next export drafts bit-identically. It changes what the trainers may move from then on. An
optimiser state saved before the head existed is fitted (`pad_optim_state`) so the next training
step keeps its Adam moments. A builder's head takes its own optimiser group when the trainer
builds it (tools/factored_build.Role.optimizer), so a builder's saved state needs no change here.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_net import DraftNet   # noqa: E402
from mtg_deckbuild.net import DeckBuilderNet, has_board, has_sb_wwd, pad_optim_state   # noqa: E402


def load(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    static_dim = int(ck.get("static_dim") or sd["card_proj.0.weight"].shape[1] - 3)
    d_model = int(ck.get("d_model", 256))
    if any(k.startswith("seq_encoder.") for k in sd):
        net = DraftNet(static_dim=static_dim, d_model=d_model)
    else:
        net = DeckBuilderNet(static_dim=static_dim, d_model=d_model, use_meta="meta_pool.query" in sd,
                             board=has_board(sd), sb_wwd=has_sb_wwd(sd))
    net.load_state_dict(sd)
    return ck, net


def show(path: Path) -> None:
    ck, net = load(path)
    last = net.pick_mlp[-1]
    mag = float(last.weight.abs().max().item()) if last.weight.numel() else 0.0
    present = any(k.startswith("pick_") for k in ck["model_state_dict"])
    print(f"{path}: {type(net).__name__} pick_on={int(net.pick_on.item())}  head {'saved' if present else 'absent (older checkpoint)'}"
          f"  max|last layer|={mag:.3e}  optimiser state {'yes' if 'optim_state_dict' in ck else 'no'}",
          flush=True)


def switch_on(path: Path) -> None:
    ck, net = load(path)
    if int(net.pick_on.item()) == 1:
        print(f"{path}: already on", flush=True)
        return
    backup = path.with_suffix(".pre_pick" + path.suffix)
    if backup.exists():
        raise SystemExit(f"{backup} exists; refusing to overwrite the only copy of the pre-switch checkpoint")
    shutil.copyfile(path, backup)
    net.pick_on.fill_(1)
    ck["model_state_dict"] = net.state_dict()
    if "optim_state_dict" in ck and isinstance(net, DraftNet):
        ck["optim_state_dict"] = pad_optim_state(net, ck["optim_state_dict"])
    torch.save(ck, path)
    print(f"{path}: pick head ON (was off; copy at {backup.name})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("show", "on"))
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--yes", action="store_true", help="required by 'on', which rewrites the checkpoints in place")
    a = ap.parse_args()
    if a.cmd == "on" and not a.yes:
        raise SystemExit("'on' rewrites the checkpoints in place; pass --yes")
    for p in a.paths:
        (show if a.cmd == "show" else switch_on)(p)


if __name__ == "__main__":
    main()
