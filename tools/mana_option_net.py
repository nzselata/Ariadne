"""Which of the mana teacher's options should this constructed deck play? The option net: a softmax over ManaSim's
teacher options (curve, no_confluence, life_cap) for a deck's spells, scored from each option's recorded features.

    python -m tools.mana_option_net init   --work W            # a fresh net: W/mana_option.pt, W/mana_option.bin
    python -m tools.mana_option_net export --work W            # W/mana_option.pt -> W/mana_option.bin (AZO1)
    python -m tools.mana_option_net train  --work W --corpus C.. --rewards R [--rewards-centred] --eta E --lr L --epochs N

*** THE FEATURES ARE JAVA'S. *** NetBuilder computes each option's features at build time (goldfish mana spent and life
paid per game; the deck's mean Q with that option's lands and its tied-name reference part, both centred on the
options' mean; the option's land make-up as shares; the option's one-hot) and records them in the corpus
(mana_options.tsv); this trainer reads them back, so the two can never compute different features.

*** Q IS A WARM START THAT FADES. *** logit = wq x (centred Q total) + mlp(features), wq starting so Q's preferred
option starts likely and the mlp's output layer at zero; the R-NaD update (match rewards, KL to an anchor that is
refreshed with the builder's) moves both, so Q's say lasts only as long as the results support it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAGIC = b"AZO1"
N_FEAT = 14          # the width NetBuilder.manaOptionFeatures writes; Java refuses a blob of another width
HIDDEN = 16
Q_FEAT = 2           # the centred Q total's index in the features
WQ_INIT = 10.0       # the warm start: a centred Q gap (summed over the 60) of g starts as a logit gap of WQ_INIT x g


class ManaOptionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Parameter(torch.tensor(WQ_INIT))
        self.l0 = nn.Linear(N_FEAT, HIDDEN)
        self.l1 = nn.Linear(HIDDEN, 1)
        nn.init.zeros_(self.l1.weight)
        nn.init.zeros_(self.l1.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., options, N_FEAT) -> (..., options) logits."""
        return self.wq * x[..., Q_FEAT] + self.l1(torch.nn.functional.gelu(self.l0(x))).squeeze(-1)


def _pstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _tensor(name: str, t) -> bytes:
    a = torch.as_tensor(t).detach().float().contiguous().cpu()
    out = _pstr(name) + struct.pack("<i", a.dim())
    for d in a.shape:
        out += struct.pack("<i", int(d))
    return out + a.view(-1).numpy().astype("<f4").tobytes()


def export(net: ManaOptionNet, out: Path) -> str:
    ts = [("wq", net.wq.reshape(1)), ("l0.weight", net.l0.weight), ("l0.bias", net.l0.bias),
          ("l1.weight", net.l1.weight), ("l1.bias", net.l1.bias)]
    blob = b"".join(_tensor(n, t) for n, t in ts)
    sig = hashlib.sha256(blob).hexdigest()[:16]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(MAGIC + _pstr(sig) + struct.pack("<iii", N_FEAT, HIDDEN, Q_FEAT) + struct.pack("<i", len(ts))
                    + blob)
    tmp.replace(out)
    return sig


def load(path: Path) -> ManaOptionNet:
    net = ManaOptionNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state"])
    return net


def save(net: ManaOptionNet, path: Path, opt=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "optim": None if opt is None else opt.state_dict()}, path)


def read_options(corpus: Path) -> dict:
    """(pod, seat) -> {"feats": (options, N_FEAT), "castable": (options,) bool, "chosen": int, "mu": float} from a
    corpus's mana_options.tsv. castable: the option's lands cast every spell (NetBuilder masks the others out of its
    softmax; a record without the column predates the rule and is refused)."""
    f = corpus / "mana_options.tsv"
    if not f.exists():
        return {}
    by: dict = {}
    for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"):
        key = (int(r["pod"]), int(r["seat"]))
        if "castable" not in r:
            raise SystemExit(f"{f}: no castable column (written before uncastable options were masked)")
        d = by.setdefault(key, {"feats": [], "castable": [], "chosen": None, "mu": None, "lands": {}})
        o = int(r["option"])
        while len(d["feats"]) <= o:
            d["feats"].append(None)
            d["castable"].append(None)
        d["feats"][o] = [float(r[f"f{k}"]) for k in range(N_FEAT)]
        d["castable"][o] = bool(int(r["castable"]))
        if int(r["chosen"]):
            d["chosen"], d["mu"] = o, float(r["mu"])
            d["lands"] = {int(kv.split("=")[0]): int(kv.split("=")[1]) for kv in r["lands"].split(";") if kv}
    for key, d in by.items():
        if d["chosen"] is None or any(x is None for x in d["feats"]):
            raise SystemExit(f"{f}: seat {key} has no chosen option or a missing option row")
        d["feats"] = np.asarray(d["feats"], np.float32)
        d["castable"] = np.asarray(d["castable"], bool)
        if not d["castable"][d["chosen"]]:
            raise SystemExit(f"{f}: seat {key} chose an option marked uncastable")
    return by


def cmd_init(a) -> None:
    pt, bn = a.work / "mana_option.pt", a.work / "mana_option.bin"
    if pt.exists():
        raise SystemExit(f"{pt} exists: init never overwrites a trained option net")
    torch.manual_seed(a.seed)
    net = ManaOptionNet()
    save(net, pt)
    sig = export(net, bn)
    (a.work / "anchor").mkdir(parents=True, exist_ok=True)
    save(net, a.work / "anchor" / "mana_option.pt")
    print(f"mana option net: fresh, wq {WQ_INIT}, -> {pt}, {bn} (signature {sig})", flush=True)


def cmd_export(a) -> None:
    sig = export(load(a.work / "mana_option.pt"), a.work / "mana_option.bin")
    print(f"mana option net exported: {a.work / 'mana_option.bin'} (signature {sig})", flush=True)


def cmd_train(a) -> None:
    """The R-NaD update on match rewards: per seat, the exact policy gradient of the recorded choice at its recorded
    probability (factored_build.pick_exact_loss, the builder roles' own), against an anchor the loop refreshes."""
    from tools import factored_build as FB
    from tools.train_draft_rnad import build_rewards_table
    table = build_rewards_table(a.rewards)
    X, ch, mu, adv, L = [], [], [], [], []
    for c in a.corpus:
        opts = read_options(c)
        for key, d in opts.items():
            if key not in table:
                raise SystemExit(f"{c}: no reward for (pod, seat) {key}: a seat without a result is an error, not a zero")
            X.append(d["feats"]); ch.append(d["chosen"]); mu.append(d["mu"]); adv.append(table[key])
            L.append(d["castable"])
    if not X:
        raise SystemExit("mana option net: no recorded option choices in the corpora")
    adv = np.asarray(adv, np.float64)
    if not a.rewards_centred:
        adv = adv - adv.mean()
    net = load(a.work / "mana_option.pt")
    anchor = load(a.work / "anchor" / "mana_option.pt")
    ck = torch.load(a.work / "mana_option.pt", map_location="cpu", weights_only=False)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    if ck.get("optim"):
        opt.load_state_dict(ck["optim"])
    Xt = torch.as_tensor(np.stack(X))
    cht = torch.as_tensor(ch)
    # the options NetBuilder offered: those whose lands cast every spell (its softmax runs over these alone)
    legal = torch.as_tensor(np.stack(L))
    masked = lambda z: torch.log_softmax(z.masked_fill(~legal, -1e9), -1)
    with torch.no_grad():
        lreg = masked(anchor(Xt))
        p0 = masked(net(Xt)).exp()
    for ep in range(a.epochs):
        logp = masked(net(Xt))
        loss = FB.pick_exact_loss(logp, legal, cht, adv, np.asarray(mu, np.float64), lreg, a.eta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p1 = masked(net(Xt)).exp()
    save(net, a.work / "mana_option.pt", opt)
    sig = export(net, a.work / "mana_option.bin")
    out = {"seats": len(X), "epochs": a.epochs, "wq": float(net.wq), "loss": float(loss),
           "mean_p_before": p0.mean(0).tolist(), "mean_p_after": p1.mean(0).tolist(),
           "chosen_share": np.bincount(np.asarray(ch), minlength=Xt.shape[1]).tolist(), "signature": sig}
    print("mana option net: " + json.dumps(out), flush=True)
    if a.journal:
        with open(a.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--work", type=Path, required=True); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("export"); p.add_argument("--work", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True)
    p.add_argument("--rewards", type=Path, required=True)
    p.add_argument("--rewards-centred", action="store_true")
    p.add_argument("--eta", type=float, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--journal", type=Path, default=None)
    a = ap.parse_args()
    {"init": cmd_init, "export": cmd_export, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
