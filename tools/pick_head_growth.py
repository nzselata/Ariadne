"""How much does each net's residual pick scorer move its scores, generation by generation?

The pick head (mtg_deckbuild.net.add_pick_head) starts as an exact zero, so what matters is how far training takes it.
For the drafter and the spell builder net this records, per generation:

  weights   |W2| (the zero-init last layer), |b2|, and how far pick_proj and the first MLP layer have moved from their
            fixed init (the head is built from its own seed, so the init is reconstructed exactly)
  function  on FIXED probe states (a sample of one generation's own corpora: draft rows; build seats at each spell
            row's state), the residual = logits with the head minus without it, over the
            legal candidates: its sd relative to the pointer logits' sd, mean |residual|, the share of states whose
            argmax it changes, and KL(with || without)

    scan   --work W [--gen N]   one row now, for the nets currently in W (tagged generation N, default: the last one
                                the loop's journal has finished)
    watch  --work W             a row after every generation the journal finishes, until stopped
    moves  --work W [--gen N]   per-module movement of each generation's nets (<work>/nets/gNNN) since the generation
                                before and since the start (<net>.pre_pick.pt): <work>/pick_net_moves.tsv, so the
                                head's growth can be read against how much the rest of the net moves

Rows are appended, one per net per generation, flushed, to <work>/pick_head_growth.tsv, and each generation's head
weights are kept in <work>/pick_head_snapshots/ (the loop keeps nets only at its eval generations). CPU only, so it
never competes with the loop for the GPU. The probe states come from --probe-gen's corpora (default 74) and the card
representation the loop is using now, so a later row also reflects any change in that representation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtg_deckbuild.draft_net import DraftNet  # noqa: E402
from mtg_deckbuild.net import PICK_HEAD_PREFIXES, DeckBuilderNet, has_board, has_sb_wwd  # noqa: E402
from tools.draft_state import DraftBatcher, FactoredBuildBatcher, load_columns, load_universe  # noqa: E402

COLS = ["gen", "net", "pick_on", "w2_norm", "b2", "proj_drift", "w1_drift", "probe_states", "resid_sd_ratio",
        "resid_abs_mean", "argmax_changed", "kl_on_off", "time"]


def load_net(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    static_dim = int(ck.get("static_dim") or sd["card_proj.0.weight"].shape[1] - 3)
    d = int(ck.get("d_model", 256))
    if any(k.startswith("seq_encoder.") for k in sd):
        net = DraftNet(static_dim=static_dim, d_model=d)
    else:
        net = DeckBuilderNet(static_dim=static_dim, d_model=d, use_meta="meta_pool.query" in sd,
                             board=has_board(sd), sb_wwd=has_sb_wwd(sd))
    init = {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith(PICK_HEAD_PREFIXES)}
    net.load_state_dict(sd)
    return net.eval(), init


def weight_stats(net, init) -> dict:
    p = dict(net.named_parameters())
    drift = lambda pre: float(sum(((p[n] - init[n]) ** 2).sum() for n in init if n.startswith(pre)) ** 0.5)
    return dict(pick_on=int(net.pick_on), w2_norm=float(net.pick_mlp[2].weight.norm()),
                b2=float(net.pick_mlp[2].bias[0]), proj_drift=drift("pick_proj."), w1_drift=drift("pick_mlp.0."))


def compare(net, batches) -> dict:
    """batches: list of (state kwargs, legal (R, P) bool). Residual = logits with the head minus without it."""
    was = int(net.pick_on)
    sd_r, sd_p, absr, changed, kls, n = [], [], [], 0, [], 0
    with torch.no_grad():
        for state, legal in batches:
            net.pick_on.fill_(1)
            on, _ = net(**state)
            net.pick_on.fill_(0)
            off, _ = net(**state)
            for i in range(on.shape[0]):
                m = legal[i] & torch.isfinite(off[i])
                if int(m.sum()) < 2:
                    continue
                a, b = on[i][m].double(), off[i][m].double()
                r = a - b
                sd_r.append(float(r.std()))
                sd_p.append(float(b.std()))
                absr.append(float(r.abs().mean()))
                changed += int(int(a.argmax()) != int(b.argmax()))
                la, lb = torch.log_softmax(a, 0), torch.log_softmax(b, 0)
                kls.append(float((la.exp() * (la - lb)).sum()))
                n += 1
    net.pick_on.fill_(was)
    if n == 0:
        return dict(probe_states=0, resid_sd_ratio=float("nan"), resid_abs_mean=float("nan"),
                    argmax_changed=float("nan"), kl_on_off=float("nan"))
    return dict(probe_states=n, resid_sd_ratio=float(np.mean(sd_r) / max(np.mean(sd_p), 1e-12)),
                resid_abs_mean=float(np.mean(absr)), argmax_changed=changed / n, kl_on_off=float(np.mean(kls)))


class Probes:
    """Fixed probe states from one generation's corpora, rebuilt against the CURRENT representation each scan."""

    def __init__(self, gdir: Path, n_rows: int, n_seats: int, seed: int = 0):
        self.gdir = gdir
        self.sets = sorted(p.name for p in self.gdir.iterdir() if (p / "d" / "format.json").exists())
        if not self.sets:
            raise SystemExit(f"{self.gdir} holds no corpora to probe with")
        self.n_rows, self.n_seats, self.seed = n_rows, n_seats, seed

    def build(self, uni):
        dev = torch.device("cpu")
        rng = np.random.default_rng(self.seed)
        draft, spell = [], []
        for st in self.sets:
            c = self.gdir / st / "d"
            fmt = json.loads((c / "format.json").read_text())
            cols = load_columns(c)
            bat = DraftBatcher(cols, fmt, uni[fmt["set"]], dev)
            rows = np.sort(rng.choice(len(np.asarray(cols["pod"]).ravel()), self.n_rows // len(self.sets),
                                      replace=False))
            key = bat.absent_key(rows)
            for k in np.unique(key):
                for i in range(0, int((key == k).sum()), 64):
                    state, legal, _ = bat.batch(rows[key == k][i:i + 64], dev)
                    draft.append((state, legal > 0))
            c = self.gdir / st / "b"
            fmt = json.loads((c / "format.json").read_text())
            bb = FactoredBuildBatcher({k: np.array(v) for k, v in load_columns(c).items()}, fmt, uni[fmt["set"]], dev)
            bb.spell_query = "each" if bb.spell_rank else bb.spell_query
            for t in rng.choice(len(bb), min(self.n_seats // len(self.sets), len(bb)), replace=False):
                s = bb.seat(int(t), dev)
                if "state_s" in s:
                    st_s = s["state_s"]
                    spell.append((st_s, st_s["cand_legal"] & s["spell_group"].unsqueeze(0)))
        return {"drafter": draft, "builder_spell": spell}


def finished_gen(work: Path) -> int:
    """The last generation the loop's journal records as finished, -1 if none."""
    j = work / "journal.jsonl"
    last = -1
    if j.exists():
        for line in j.read_text(encoding="utf-8").splitlines():
            try:
                g = json.loads(line).get("p4", {}).get("gen")
            except ValueError:
                continue
            if isinstance(g, int):
                last = max(last, g)
    return last


def scan(work: Path, gen: int, probes: Probes, args) -> None:
    uni = load_universe(args.universe, args.matrix)
    batches = probes.build(uni)
    out = work / "pick_head_growth.tsv"
    new = not out.exists()
    snap = work / "pick_head_snapshots"
    snap.mkdir(exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(COLS) + "\n")
            f.flush()
        for name, path in (("drafter", work / "drafter.pt"), ("builder_spell", work / "builder_spell.pt")):
            net, init = load_net(path)
            torch.save({n: p.detach().clone() for n, p in net.named_parameters() if n.startswith(PICK_HEAD_PREFIXES)}
                       | {"pick_on": net.pick_on.clone()}, snap / f"g{gen:03d}_{name}.pt")
            row = dict(gen=gen, net=name, **weight_stats(net, init), **compare(net, batches[name]),
                       time=time.strftime("%Y-%m-%d %H:%M:%S"))
            f.write("\t".join(f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c]) for c in COLS) + "\n")
            f.flush()
            print("  ".join(f"{c}={row[c]:.4g}" if isinstance(row[c], float) else f"{c}={row[c]}" for c in COLS),
                  flush=True)


MOVE_COLS = ["gen", "net", "module", "norm", "step", "step_rel", "drift", "drift_rel"]
NETS = ("drafter", "builder_spell")


def _state(path: Path) -> dict:
    net, _ = load_net(path)
    return {k: v.detach().double() for k, v in net.state_dict().items() if v.is_floating_point()}


def module_moves(gen: int, name: str, cur: dict, prev: dict, start: dict) -> list:
    """Per top-level module: its norm now, how far it moved since `prev` and since `start`, absolute and relative to
    its own norm there. The pick head's modules show up as pick_proj / pick_mlp beside the rest of the net."""
    groups = {}
    for k in cur:
        groups.setdefault(k.split(".")[0], []).append(k)
    rows = []
    for mod in sorted(groups):
        ks = groups[mod]
        n = float(sum((cur[k] ** 2).sum() for k in ks) ** 0.5)
        st = float(sum(((cur[k] - prev[k]) ** 2).sum() for k in ks) ** 0.5)
        dr = float(sum(((cur[k] - start[k]) ** 2).sum() for k in ks) ** 0.5)
        pn = float(sum((prev[k] ** 2).sum() for k in ks) ** 0.5)
        sn = float(sum((start[k] ** 2).sum() for k in ks) ** 0.5)
        rows.append(dict(gen=gen, net=name, module=mod, norm=n, step=st, step_rel=st / pn if pn > 0 else float("nan"),
                         drift=dr, drift_rel=dr / sn if sn > 0 else float("nan")))
    return rows


def moves(work: Path, gen: int) -> None:
    """Module movement of generation `gen`'s nets (the loop's <work>/nets/gNNN) against the generation before (or the
    start, <net>.pre_pick.pt, for the first) and against the start. Appended to <work>/pick_net_moves.tsv."""
    out = work / "pick_net_moves.tsv"
    new = not out.exists()
    with out.open("a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(MOVE_COLS) + "\n")
            f.flush()
        for name in NETS:
            cur_p = work / "nets" / f"g{gen:03d}" / f"{name}.pt"
            start_p = work / f"{name}.pre_pick.pt"
            if not (cur_p.exists() and start_p.exists()):
                print(f"  moves: gen {gen} {name}: missing {cur_p if not cur_p.exists() else start_p}", flush=True)
                continue
            prev_p = work / "nets" / f"g{gen - 1:03d}" / f"{name}.pt"
            cur, start = _state(cur_p), _state(start_p)
            prev = _state(prev_p) if prev_p.exists() else start
            for row in module_moves(gen, name, cur, prev, start):
                f.write("\t".join(f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c])
                                  for c in MOVE_COLS) + "\n")
            f.flush()
            print(f"  moves: gen {gen} {name} written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("scan", "watch", "moves"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gen", type=int, default=None, help="scan: the generation to tag the row with")
    ap.add_argument("--probe-gen", type=int, default=74)
    ap.add_argument("--probe-dir", type=Path, default=None,
                    help="the generation directory holding the probe corpora (default <work>/g<probe-gen>). The loop "
                         "deletes old generation directories, so a long watch should name one that stays")
    ap.add_argument("--rows", type=int, default=1200, help="draft probe rows, split over the sets")
    ap.add_argument("--seats", type=int, default=60, help="build probe seats, split over the sets")
    ap.add_argument("--poll", type=int, default=120, help="watch: seconds between journal checks")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    a = ap.parse_args()
    torch.set_num_threads(4)
    probes = None if a.cmd == "moves" else Probes(a.probe_dir or a.work / f"g{a.probe_gen:03d}", a.rows, a.seats)
    if a.cmd == "moves":
        gens = [a.gen] if a.gen is not None else sorted(int(p.name[1:]) for p in (a.work / "nets").glob("g[0-9]*"))
        for g in gens:
            moves(a.work, g)
        return
    if a.cmd == "scan":
        scan(a.work, finished_gen(a.work) if a.gen is None else a.gen, probes, a)
        return
    done = finished_gen(a.work)
    print(f"watching {a.work}: generation {done} already finished; a row follows each one after it", flush=True)
    while True:
        g = finished_gen(a.work)
        if g > done:
            for attempt in range(3):
                try:
                    scan(a.work, g, probes, a)
                    moves(a.work, g)
                    break
                except Exception as e:            # a file mid-write: try again shortly, never stop watching
                    print(f"  gen {g}: scan failed ({e!r}); retrying", flush=True)
                    time.sleep(30)
            done = g
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
