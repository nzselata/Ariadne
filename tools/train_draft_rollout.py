"""Train the DRAFTER and the factored BUILDER on single-deviation rollouts -- the gameplay pilot's update, same formula.

Draft -> build -> play is one policy, and every part learns from rollouts, not from the outcome gradient (the
drafter's outcome policy gradient is mostly noise). A generation drafts, builds and plays every pod GREEDILY (the base), then DraftPlay's rollout mode tests deviations:

    kind    decision                         alt vs greedy                             state the policy sees
    pick    one pick of one seat             a plausible other card vs the greedy pick  the pick state (draft corpus row)
    spell   the spell net's card choice      a bench card IN vs a played card OUT       the spell net's build state
    mana    the mana net's land choice       a land IN vs a land OUT                    the mana net's state (after spells)
    land    the land-count decision          L +- 1 vs the greedy L                     the land net's state

A pick deviation re-drafts the whole pod from that pick (every seat's later picks follow its own policy, so
colour commitment is in the counterfactual) and rebuilds EVERY seat: the seat's games are replayed against the
COUNTERFACTUAL FIELD (draft Fireball over Shivan and your neighbour has Shivan), kept if any deck in its games
changed. A build deviation changes only its own deck, against the base opponents. Slots are held for every changed
deck (a swapped card takes the removed card's library slot), so paired games are identical until a changed card is
seen; a replay is only played if a changed card is in the top 7, or top 15 without a mulligan. At T=1 the "greedy"
column is the SAMPLED choice (common random numbers keep the pod otherwise identical). The advantage is GRADED -- the
pilot's value head two turns after the first changed card is seen, replay minus base -- averaged over the seat's
INFORMATIVE pairs (games where no changed card was seen are exactly 0 and are skipped).

Every row then trains on mtg_az.rollout_loss, the pilot's own expressions:

    loss = -A/2 (log pi(alt|s) - log pi(greedy|s)) + eta KL(pi || pi_anchor)

with pi the net's T=1 distribution over what the decision chooses among (a pack; a spell or land group's share;
the offered land counts). The only pull is R-NaD's KL to the ANCHOR, re-snapshotted every few generations. There is
no KL to the warm start: a permanent pull toward the 17lands imitation is a prior the rollouts contradict.

THE DEVIATIONS FILE (tab-separated, header row; DraftPlay's rollout mode writes it):
    kind  pod  seat  pick  alt  greedy  pairs  adv  adv_outcome
pick: `pick` = the seat's pick index (0-based, the draft corpus's pick_index); alt/greedy = universe card
slots. spell/mana: alt = the card slot IN, greedy = the card slot OUT, pick = -1. land: alt/greedy = land
counts. pairs = informative paired games; adv = mean graded advantage over them, in [-2, 2]; adv_outcome = mean
outcome difference. OUTCOME TRAINS BY DEFAULT: for deck deviations the graded advantage is only weakly
related to outcomes and, for the land count, opposite in sign (see --outcome-adv); --no-outcome-adv for graded.

    .venv\\Scripts\\python.exe tools\\train_draft_rollout.py --draft-corpus <d> --build-corpus <b> --deviations <tsv>
        --drafter <pt> --builder-work <dir> --out-drafter <pt> --out-builder-work <dir>
        [--drafter-anchor <pt> --builder-anchor-work <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mtg_az import train_speed                                                    # noqa: E402
from mtg_az.rollout_loss import finite_ref, gap_readout, masked_kl, pairwise_pg   # noqa: E402
from mtg_deckbuild.draft_net import DraftNet                                      # noqa: E402
from tools import factored_build as FB                                             # noqa: E402
from tools.draft_state import DraftBatcher, FactoredBuildBatcher, load_columns, load_universe   # noqa: E402

KINDS = ("pick", "pickwwd", "spell", "land", "splash", "twocolour")
# pickwwd retakes a draft pick (DraftRollout.pickWwdDevs): it trains the drafter as a pick deviation does.
PICK_KINDS = ("pick", "pickwwd")
# The builder role a deviation kind trains. SPLASH (DraftRollout.splashDev: every off-top-2-colour spell cut, the
# on-colour bench in, lands rebuilt) writes one row per (in, out) spell pair, all with the deviation's advantage.
ROLE_OF = {"spell": "spell", "land": "land", "splash": "spell", "twocolour": "spell"}


# ------------------------------------------------------------------ deviations

def load_deviations(tsv: Path) -> list[dict]:
    out = []
    with tsv.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["kind"] not in KINDS:
                raise SystemExit(f"{tsv}: unknown deviation kind {r['kind']!r}")
            out.append({"kind": r["kind"], "pod": int(r["pod"]), "seat": int(r["seat"]), "pick": int(r["pick"]),
                        "alt": int(r["alt"]), "greedy": int(r["greedy"]), "pairs": int(r["pairs"]),
                        "adv": float(r["adv"]), "adv_outcome": float(r.get("adv_outcome") or 0.0)})
    return out


# ------------------------------------------------------------------ the drafter

def load_drafter(path: Path, static_dim: int, dev, trainable: bool, speed=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DraftNet(static_dim=static_dim, d_model=ck["d_model"])
    net.load_state_dict(ck["model_state_dict"])
    net.to(dev)
    if not trainable:
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    if speed is not None:
        train_speed.prepare_net(net, speed, "drafter%s" % ("" if trainable else " (reference)"))
    return net, ck


def grouped(batcher, rows: np.ndarray, batch: int, rng=None) -> list[np.ndarray]:
    """Batches of `rows` that never MIX rows the actor treated differently (train_draft_rnad.row_batches, subset)."""
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return []
    key = batcher.absent_key(rows)
    out = []
    for k in np.unique(key):
        g = rows[key == k].copy()
        if rng is not None:
            rng.shuffle(g)
        out += [g[i:i + batch] for i in range(0, len(g), batch)]
    if rng is not None:
        rng.shuffle(out)
    return out


def draft_lp(net, batcher, rows, dev):
    state, legal, _ = batcher.batch(rows, dev)
    logits, _ = net(**state)
    lp = torch.log_softmax(logits.masked_fill(legal <= 0, float("-inf")), dim=-1)
    return lp, legal


def map_pick_rows(cols, devs, n_rows) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Deviation -> (corpus row, alt position, greedy position, adv). Refuses a greedy that is not the base pick."""
    pod, seat, pick = (np.asarray(cols[k]).ravel() for k in ("pod", "seat", "pick_index"))
    cand, n_cand, chosen = np.asarray(cols["cand_card"]), np.asarray(cols["n_cand"]), np.asarray(cols["chosen"])
    off = np.concatenate([[0], np.cumsum(n_cand)])
    where = {(int(pod[r]), int(seat[r]), int(pick[r])): r for r in range(n_rows)}
    rows, alt, grd, dev_i, bad = [], [], [], [], {"missing": 0, "greedy_mismatch": 0, "alt_absent": 0}
    for i, d in enumerate(devs):
        r = where.get((d["pod"], d["seat"], d["pick"]))
        if r is None:
            bad["missing"] += 1
            continue
        c = cand[off[r]:off[r + 1]]
        if int(c[int(chosen[r])]) != d["greedy"]:
            bad["greedy_mismatch"] += 1          # the base draft must be the greedy one the deviation left
            continue
        a = np.flatnonzero(c == d["alt"])
        if len(a) == 0:
            bad["alt_absent"] += 1
            continue
        rows.append(r)
        alt.append(int(a[0]))
        grd.append(int(chosen[r]))
        dev_i.append(i)
    return (np.asarray(rows, np.int64), np.asarray(alt, np.int64), np.asarray(grd, np.int64),
            np.asarray(dev_i, np.int64), bad)


# ------------------------------------------------------------------ the builder

class BuildStates:
    """Seat states of the base build corpus, by (pod, seat), cached."""

    def __init__(self, bb: FactoredBuildBatcher, cols, dev):
        self.bb, self.dev, self.cache = bb, dev, {}
        pod, seat = np.asarray(cols["pod"]).ravel(), np.asarray(cols["seat"]).ravel()
        self.index = {(int(pod[lo]), int(seat[lo])): t for t, (lo, _) in enumerate(bb.traj)}
        bb.temperature = 1.0          # the POLICY's distribution; a greedy base corpus records T=0

    def __len__(self):
        return len(self.index)

    def seat(self, key):
        t = self.index[key]
        if t not in self.cache:
            self.cache[t] = self.bb.seat(t, self.dev)
        return self.cache[t]


def build_lp(role, bs: BuildStates, seat: dict, drop: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(log pi, mask) of one role at one seat, over what that role chooses among, at T=1.

    *** UNDER spell_query "each" A SPELL SWAP IS ASKED WHERE IT IS DECIDED. *** The spell net is queried at every
    partial deck, so "play B instead of A" is the choice of the card that completes the deck: the state is the seat's
    final spells less one copy of A (`drop`, the played card the swap took out), where A and B are both still legal.
    Without `drop` it is the empty prefix, which every build visits."""
    if role.role == "land":
        # a land net with the categorical head scores the counts with it (factored_build._forward asks for its logits)
        logits, _, land_logits = FB._forward(role, seat["state"])
        sc, _ = bs.bb.land_scores(logits, seat, role.log_sigma, role.land_offset, land_logits)
        lp = torch.log_softmax(sc, dim=-1)
        return lp, torch.ones_like(lp)
    st = seat["state"]
    group = seat["spell_group"].unsqueeze(0)
    if role.role == "spell" and drop is not None and bs.bb.spell_query == "each":
        final = seat["cnt_s"][-1].clone()
        final[seat["ch_s"][-1]] += 1.0
        final[drop] -= 1.0
        if float(final[drop]) < 0:
            raise ValueError(f"spell swap drops slot {drop}, which the seat's deck does not play")
        st = bs.bb.spell_state(seat["state"], seat["lim"], final.unsqueeze(0))
        group = group & st["cand_legal"]
    if role.role == "spell" and bs.bb.spell_reads_land:
        # a spell net that reads the land count (land_proj) is asked about the count this seat built for, as Java asked it
        n = st["deck_counts"].shape[0]
        st = dict(st, land_count=torch.full((n,), float(seat["L"]), device=st["deck_counts"].device))
    logits, _ = role.net(**FB.with_fit(role, seat, st))
    lp = torch.log_softmax(logits.masked_fill(~group, float("-inf")), dim=-1)
    return lp, group.float()


# ------------------------------------------------------------------ deck-wise credit (--build-credit deck)

# The spell-net deviation kinds that change the deck as a whole unit: one swap (spell), every off-colour spell cut for the
# on-colour bench (splash), the deck rebuilt in two colours (twocolour).
DECK_KINDS = ("spell", "splash", "twocolour")


def deck_deviations(devs: list) -> list[dict]:
    """The spell-net deviations as whole decks: consecutive rows of one deviation (same kind, pod, seat, pairs and
    advantages -- DraftRollout writes a multi-card deviation as one row per (in, out) pair) -> one alternative deck,
    {kind, pod, seat, A, ins, outs}. Grouped on the RAW advantages, so --shuffle-adv cannot split a deck."""
    out = []
    for d in devs:
        if d["kind"] not in DECK_KINDS:
            continue
        key = (d["kind"], d["pod"], d["seat"], d["pairs"], d["adv"], d["adv_outcome"])
        if not out or out[-1]["key"] != key:
            out.append({"key": key, "kind": d["kind"], "pod": d["pod"], "seat": d["seat"], "A": d["A"],
                        "ins": [], "outs": []})
        out[-1]["ins"].append(d["alt"])
        out[-1]["outs"].append(d["greedy"])
    return out


def played_spells(seat: dict) -> torch.Tensor:
    """(slots,) the spells of the deck the seat played: the last spell row's counts plus that row's pick."""
    final = seat["cnt_s"][-1].clone()
    final[seat["ch_s"][-1]] += 1.0
    return final


def spell_step_lp(role, bs, rows: list):
    """The spell step's log pi at each queried partial deck: rows = [(seat, counts (R, slots))] -> (sum R, slots) log pi
    over the spells still legal there, and that mask. The re-query decode's step rule (NetBuilder.apportionRequery with
    the rank decode, every legal spell a candidate): the spell group's share over the legal spells, sharpened by 1/T and
    renormalised. One stacked forward (factored_build.forward_states)."""
    states, groups = [], []
    for seat, c in rows:
        st = bs.bb.spell_state(seat["state"], seat["lim"], c)
        if bs.bb.spell_reads_land:
            st = dict(st, land_count=torch.full((c.shape[0],), float(seat["L"]), device=c.device))
        states.append(FB.with_fit(role, seat, st))
        groups.append(seat["spell_group"].unsqueeze(0) & st["cand_legal"])
    logits, _, _ = FB.forward_states(role, states)
    g = torch.cat(groups)
    share = torch.log_softmax(logits.masked_fill(~g, float("-inf")), dim=-1)
    return torch.log_softmax(share / float(bs.bb.temperature), dim=-1), g


def forced_paths(role, bs, items: list) -> list:
    """Java's FORCED re-query decode of each (seat, final spells): NetBuilder.apportionRequery with `forced`. From the
    seat's first spell prefix, each step places, among the forced cards still to place, the one the policy gives the
    highest probability at that partial deck (ties to the lowest slot, as Java's strict > over slot-ordered candidates).
    -> per item ((n, slots) the counts each step was queried at, (n,) the card placed). Steps are batched across items."""
    with torch.no_grad():
        cur = [seat["cnt_s"][0].clone() for seat, _ in items]
        n = [int(round(float(f.sum() - c.sum()))) for (_, f), c in zip(items, cur)]
        seqs, picks = [[] for _ in items], [[] for _ in items]
        for t in range(max(n, default=0)):
            live = [i for i in range(len(items)) if t < n[i]]
            lp, _ = spell_step_lp(role, bs, [(items[i][0], cur[i].unsqueeze(0)) for i in live])
            for r, i in enumerate(live):
                sc = lp[r].masked_fill(~((items[i][1] - cur[i]) > 0.5), float("-inf"))
                j = int(torch.argmax(sc))
                if not bool(torch.isfinite(sc[j])):
                    raise ValueError(f"forced deck at step {t}: no card still to place is a legal spell")
                seqs[i].append(cur[i].clone())
                picks[i].append(j)
                cur[i][j] += 1.0
    dev = items[0][1].device if items else None
    return [(torch.stack(q), torch.tensor(k, device=dev)) for q, k in zip(seqs, picks)]


def deck_lp(role, bs, paths: list, anchor=None):
    """log pi(deck) = the sum over the deck's steps of log pi(card placed | partial deck), per path [(seat, counts,
    picks)]; with `anchor`, also the mean KL(pi || anchor) over every step's legal spells."""
    lp, g = spell_step_lp(role, bs, [(s, c) for s, c, _ in paths])
    take = lp.gather(1, torch.cat([k for _, _, k in paths]).view(-1, 1)).squeeze(1)
    sizes = [int(c.shape[0]) for _, c, _ in paths]
    sums = torch.stack([t.sum() for t in torch.split(take, sizes)])
    if anchor is None:
        return sums, None
    with torch.no_grad():
        ref = finite_ref(spell_step_lp(anchor, bs, [(s, c) for s, c, _ in paths])[0], g.float())
    return sums, masked_kl(lp, ref, g.float())


def adam_path(net_path: Path) -> Path:
    """Where the rollout step keeps a net's Adam state: beside the net, apart from the outcome step's (which lives in
    the checkpoint) -- the two steps' gradients differ in scale, and shared moments would let one rescale the other."""
    return Path(net_path).with_name(Path(net_path).stem + ".rollout_adam.pt")


def named(params: list, net, extra: dict | None = None) -> list[str]:
    """The names of an optimiser's parameters, in its order: the identity a carried state must match."""
    by_id = {id(p): n for n, p in net.named_parameters()}
    by_id.update({id(p): n for n, p in (extra or {}).items() if p is not None})
    return [by_id.get(id(p), "?") for p in params]


def load_adam(opt, src: Path | None, names: list[str], on: bool) -> str:
    """Restore the rollout step's carried state into `opt` when it was saved for exactly these parameters."""
    if not on or src is None or not adam_path(src).exists():
        return "fresh"
    st = torch.load(adam_path(src), map_location="cpu", weights_only=False)
    if st.get("names") != names:
        return "fresh (the parameters changed)"
    opt.load_state_dict(st["state"])
    return "carried"


def save_adam(opt, dst: Path | None, names: list[str], on: bool) -> None:
    if on and dst is not None:
        torch.save({"names": names, "state": opt.state_dict()}, adam_path(dst))


def build_index(kind: str, seat: dict, value: int) -> int | None:
    """A deviation's alt/greedy -> the position in that role's distribution."""
    if kind == "land":
        cl = seat["cand_l"].long().tolist()
        return cl.index(value) if value in cl else None
    group = seat["spell_group"]
    return value if 0 <= value < group.numel() and bool(group[value]) else None


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deviations", type=Path, required=True)
    ap.add_argument("--draft-corpus", type=Path, default=None)
    ap.add_argument("--build-corpus", type=Path, default=None)
    ap.add_argument("--drafter", type=Path, default=None, help="the drafter that PLAYED the base drafts")
    ap.add_argument("--builder-work", type=Path, default=None, help="dir with builder_{land,spell,mana}.pt")
    ap.add_argument("--out-drafter", type=Path, default=None)
    ap.add_argument("--out-builder-work", type=Path, default=None)
    ap.add_argument("--drafter-anchor", type=Path, default=None, help="pi_anchor; default --drafter")
    ap.add_argument("--builder-anchor-work", type=Path, default=None, help="default --builder-work")
    ap.add_argument("--universe", type=Path, default=ROOT / "data/az/draft_universe.bin")
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/az/card_matrix.bin")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--build-batch", type=int, default=32, help="builder deviations per optimiser step, per role")
    ap.add_argument("--land-lr", type=float, default=3e-4,
                    help="the LAND net's lr (3x the default). At the shared 1e-4 a 1-land shift takes many generations; "
                         "at 1e-3 it RANDOM-WALKS near the optimum: Adam normalises the step, so a noise-dominated "
                         "gradient (L+-1 outcome advantages both near 0) still moves the mean by whole lands per "
                         "generation, sometimes against its signal. 3e-4 cuts the walk")
    ap.add_argument("--min-pairs", type=int, default=1, help="deviations with fewer informative pairs are dropped")
    ap.add_argument("--train-drafter", action=argparse.BooleanOptionalAction, default=True,
                    help="--no-train-drafter: the drafter is loaded (its tables and states) but takes no step and is "
                         "not rewritten -- for an offline check of the builder on FIXED pools, where no drafter change "
                         "can reach a deck")
    ap.add_argument("--build-credit", choices=("pair", "deck"), default="pair",
                    help="spell-net deviations (spell, splash, twocolour): 'pair' = one term per (in, out) card pair at "
                         "the state the swap is decided; 'deck' = the two decks as whole units, -A/2 (log pi(alt deck) - "
                         "log pi(played deck)), each deck's log pi summed over its steps in Java's forced re-query order")
    ap.add_argument("--deck-batch", type=int, default=16, help="--build-credit deck: deck deviations per optimiser step")
    ap.add_argument("--deck-clip", choices=("deck", "step"), default="deck",
                    help="--build-credit deck: PPO's ratio clip on each whole deck, or on each step of its decode")
    ap.add_argument("--deck-gap-dump", type=Path, default=None,
                    help="--build-credit deck: one row per deck deviation (kind, pod, seat, cards changed, A, held, "
                         "log pi of the alternative and played decks, and their gap before and after the step)")
    ap.add_argument("--ppo-eps", type=float, default=0.2,
                    help="--build-credit deck: PPO's clip on each deck's ratio to the spell net at the start of the step")
    ap.add_argument("--deck-lr", type=float, default=None,
                    help="--build-credit deck: the spell net's lr for the deck term (default --lr). The deck term's "
                         "gradient runs through every step of two whole decks, so at the per-pair lr Adam's normalised "
                         "steps carry the net far from its anchor on a handful of decks")
    ap.add_argument("--outcome-adv", action=argparse.BooleanOptionalAction, default=True,
                    help="train on adv_outcome (DEFAULT) rather than the graded adv (the pilot's value head DraftRollout.GRADED_H "
                         "turns after divergence, -Daz.rolloutgradedh). The graded advantage was validated for GAMEPLAY deviations, whose effect "
                         "is local; a DECK change acts on the whole game. Graded and outcome "
                         "correlate only weakly per kind, and for the land count they DISAGREE IN SIGN -- an extra land "
                         "looks good two turns later (more mana) and loses later (flood), so the graded label drives "
                         "the land count up. --no-outcome-adv restores the graded advantage")
    ap.add_argument("--shuffle-adv", action="store_true", help="DIAGNOSTIC null: permute advantages within a kind")
    ap.add_argument("--holdout-frac", type=float, default=0.0,
                    help="DIAGNOSTIC: hold out this share of PODS; report whether their pairs move as their rollouts said")
    ap.add_argument("--journal", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--carry-adam", type=int, default=1,
                    help="1: each net's Adam state is carried from call to call (saved beside it as "
                         "<net>.rollout_adam.pt), so the few steps a set's deviations give are not the magnitude-blind "
                         "sign steps of a fresh optimiser. 0: a fresh Adam every call")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_speed.add_args(ap)
    a = ap.parse_args()
    dev = torch.device(a.device)
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    uni = load_universe(a.universe, a.matrix)

    devs = [d for d in load_deviations(a.deviations) if d["pairs"] >= a.min_pairs]
    for d in devs:
        d["A"] = d["adv_outcome"] if a.outcome_adv else d["adv"]
    if a.shuffle_adv:
        for k in KINDS:
            idx = [i for i, d in enumerate(devs) if d["kind"] == k]
            perm = rng.permutation([devs[i]["A"] for i in idx])
            for i, v in zip(idx, perm):
                devs[i]["A"] = float(v)
    pods = sorted({d["pod"] for d in devs})
    held_pods = set(rng.choice(pods, int(round(a.holdout_frac * len(pods))), replace=False).tolist()) \
        if a.holdout_frac > 0 and pods else set()
    log = {"deviations": len(devs), "by_kind": {k: sum(d["kind"] == k for d in devs) for k in KINDS},
           "held_pods": len(held_pods), "shuffle_adv": a.shuffle_adv, "outcome_adv": a.outcome_adv, "eta": a.eta}

    # ---------------- drafter ----------------
    if (a.train_drafter and a.draft_corpus is not None and a.drafter is not None
            and any(log["by_kind"][k] for k in PICK_KINDS)):
        cols = load_columns(a.draft_corpus)
        fmt = json.loads((a.draft_corpus / "format.json").read_text())
        u = uni[fmt["set"]]
        bat = DraftBatcher(cols, fmt, u, dev)
        n_rows = len(np.asarray(cols["pod"]).ravel())
        pdevs = [d for d in devs if d["kind"] in PICK_KINDS]
        rows, alt, grd, di, bad = map_pick_rows(cols, pdevs, n_rows)
        A = np.array([pdevs[i]["A"] for i in di], np.float32)
        held = np.array([pdevs[i]["pod"] in held_pods for i in di], bool)
        net, ck = load_drafter(a.drafter, u.static_dim, dev, trainable=True, speed=a)
        anchor, _ = load_drafter(a.drafter_anchor or a.drafter, u.static_dim, dev, trainable=False, speed=a)
        pos = {int(r): i for i, r in enumerate(rows)}

        @torch.no_grad()
        def gaps(which):
            out = np.zeros(len(rows))
            for b in grouped(bat, np.unique(rows[which]), 512):
                lp, _ = draft_lp(net, bat, b, dev)
                for j, r in enumerate(b):
                    for i in np.flatnonzero(rows == r):
                        if which[i]:
                            out[i] = float(lp[j, alt[i]] - lp[j, grd[i]])
            return out

        train_m = ~held
        net.eval()
        g0 = gaps(np.ones(len(rows), bool))
        dparams = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.Adam(dparams, lr=a.lr)
        dnames = named(dparams, net)
        adam_note = {"drafter": load_adam(opt, a.drafter, dnames, bool(a.carry_adam))}
        net.train()
        steps = 0
        pg_s = kl_s = 0.0
        # rows can repeat (several deviations at one pick state): batch over DEVIATION indices, grouped by row key
        tr_idx = np.flatnonzero(train_m)
        for _ in range(a.epochs):
            for b in grouped(bat, np.unique(rows[tr_idx]), a.batch, rng):
                sel = tr_idx[np.isin(rows[tr_idx], b)]              # every deviation at these states, once
                ub, inv = np.unique(rows[sel], return_inverse=True)
                lp_u, legal_u = draft_lp(net, bat, ub, dev)
                with torch.no_grad():
                    ref_u = finite_ref(draft_lp(anchor, bat, ub, dev)[0], legal_u)
                inv_t = torch.as_tensor(inv, device=dev)
                lp, legal, ref = lp_u[inv_t], legal_u[inv_t], ref_u[inv_t]
                pg = pairwise_pg(lp, torch.as_tensor(alt[sel], device=dev), torch.as_tensor(grd[sel], device=dev),
                                 torch.as_tensor(A[sel], device=dev))
                kl = masked_kl(lp, ref, legal)
                loss = pg + a.eta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.grad_clip)
                opt.step()
                steps += 1
                pg_s += float(pg)
                kl_s += float(kl)
        net.eval()
        g1 = gaps(np.ones(len(rows), bool))
        log["draft"] = {"rows": int(len(rows)), "unmapped": bad, "steps": steps,
                        "pg": round(pg_s / max(1, steps), 5), "kl": round(kl_s / max(1, steps), 6),
                        "train": gap_readout(g0[train_m], g1[train_m], A[train_m]),
                        "held": gap_readout(g0[held], g1[held], A[held]) if held.any() else None}
        log["draft"]["adam"] = adam_note["drafter"]
        if a.out_drafter:
            from tools.train_draft_rnad import save
            save(a.out_drafter, net, ck, u.static_dim)
            save_adam(opt, a.out_drafter, dnames, bool(a.carry_adam))

    # ---------------- builder ----------------
    bdevs = [d for d in devs if d["kind"] in ROLE_OF]
    if a.build_corpus is not None and a.builder_work is not None and bdevs:
        bcols = load_columns(a.build_corpus)
        bfmt = json.loads((a.build_corpus / "format.json").read_text())
        u = uni[bfmt["set"]]
        bs = BuildStates(FactoredBuildBatcher({k: np.array(v) for k, v in bcols.items()}, bfmt, u, dev), bcols, dev)
        roles = {r: FB.Role(r, FB.role_path(a.builder_work, r), u.static_dim, dev, trainable=True, speed=a) for r in FB.ROLES}
        anchors = {r: FB.Role(r, FB.role_path(a.builder_anchor_work or a.builder_work, r), u.static_dim, dev,
                              trainable=False, speed=a) for r in FB.ROLES}
        rows = []
        unmapped = 0
        for d in bdevs:
            key = (d["pod"], d["seat"])
            if key not in bs.index:
                unmapped += 1
                continue
            if a.build_credit == "deck" and d["kind"] in DECK_KINDS:
                continue                                   # trained as whole decks below
            s = bs.seat(key)
            role = ROLE_OF[d["kind"]]
            ia, ig = build_index(role, s, d["alt"]), build_index(role, s, d["greedy"])
            if ia is None or ig is None or ia == ig:
                unmapped += 1
                continue
            rows.append((role, key, ia, ig, d["A"], d["pod"] in held_pods, d["kind"]))
        bparams = {r: (roles[r].params() if r != "land" else [p for p in roles[r].params() if p.requires_grad])
                   for r in FB.ROLES}
        spell_lr = a.deck_lr if (a.build_credit == "deck" and a.deck_lr is not None) else a.lr
        opts = {r: torch.optim.Adam(bparams[r], lr=a.land_lr if r == "land" else spell_lr if r == "spell" else a.lr)
                for r in FB.ROLES}
        bnames = {r: named(bparams[r], roles[r].net, {"log_sigma": roles[r].log_sigma, "land_offset": roles[r].land_offset})
                  for r in FB.ROLES}
        bnote = {r: load_adam(opts[r], FB.role_path(a.builder_work, r), bnames[r], bool(a.carry_adam)) for r in FB.ROLES}

        @torch.no_grad()
        def bgaps():
            out = []
            for kind, key, ia, ig, _, _, _ in rows:
                lp, _ = build_lp(roles[kind], bs, bs.seat(key), drop=ig)
                out.append(float(lp[0, ia] - lp[0, ig]))
            return np.asarray(out)

        for r in roles.values():
            r.net.eval()
        g0 = bgaps()
        stats = {k: {"steps": 0, "pg": 0.0, "kl": 0.0} for k in FB.ROLES}
        # *** ONE OPTIMISER STEP PER MINIBATCH OF DEVIATIONS, AS FOR THE DRAFTER AND THE PILOT. *** A seat's
        # state is one forward, so rows are accumulated per role and stepped together: Adam normalises every
        # step to ~lr, and stepping once per ROW (768 steps on the smoke's 192 swaps x 3 epochs, vs the
        # drafter's 30) blew the spell/mana logits up by thousands, shuffled advantages included.
        for _ in range(a.epochs):
            for kind in ("spell", "land"):
                idx = [i for i in rng.permutation(len(rows)) if rows[i][0] == kind and not rows[i][5]]
                role = roles[kind]
                role.net.train()
                for c0 in range(0, len(idx), a.build_batch):
                    chunk = idx[c0:c0 + a.build_batch]
                    pg_t = kl_t = 0.0
                    for i in chunk:
                        _, key, ia, ig, Av, _, _ = rows[i]
                        s = bs.seat(key)
                        lp, mask = build_lp(role, bs, s, drop=ig)
                        with torch.no_grad():
                            ref = finite_ref(build_lp(anchors[kind], bs, s, drop=ig)[0], mask)
                        pg_t = pg_t + pairwise_pg(lp, torch.tensor([ia], device=dev), torch.tensor([ig], device=dev),
                                                  torch.tensor([Av], device=dev, dtype=lp.dtype))
                        kl_t = kl_t + masked_kl(lp, ref, mask)
                    n = len(chunk)
                    loss = (pg_t + a.eta * kl_t) / n
                    opts[kind].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(role.net.parameters()), a.grad_clip)
                    opts[kind].step()
                    if role.log_sigma is not None:
                        with torch.no_grad():
                            role.log_sigma.clamp_(min=float(np.log(0.5)))
                    st = stats[kind]
                    st["steps"] += 1
                    st["pg"] += float(pg_t) / n
                    st["kl"] += float(kl_t) / n

        # *** DECK-WISE CREDIT (--build-credit deck). *** "We built these two decks from this pool, this one won more: be
        # more like that." The played deck and the deviation's deck are each scored as a whole -- log pi(deck), the sum
        # of every spell step's log pi in the order Java's forced re-query decode would place it -- and the step is the
        # pilot's pairwise term on those two numbers. A per-card pair moves one card at one state; the deck term moves
        # every step of both decks, so what the net learns is about the deck it builds, not one card's identity.
        decks, unmapped_d = [], 0
        if a.build_credit == "deck":
            for dd in deck_deviations(bdevs):
                key = (dd["pod"], dd["seat"])
                if key not in bs.index:
                    unmapped_d += 1
                    continue
                s = bs.seat(key)
                base = played_spells(s)
                alt = base.clone()
                for i_, o_ in zip(dd["ins"], dd["outs"]):
                    alt[o_] -= 1.0
                    alt[i_] += 1.0
                if (bool((alt < -0.5).any()) or bool((alt - s["lim"] > 0.5).any())
                        or not all(bool(s["spell_group"][i_]) for i_ in dd["ins"]) or torch.equal(alt, base)):
                    unmapped_d += 1
                    continue
                decks.append(dict(dd, key=key, base=base, alt=alt, held=dd["pod"] in held_pods))
        sp = roles["spell"]
        eps = float(a.ppo_eps)

        def deck_lps(ch):
            """log pi of each deviation's two decks (alt, played) in their FIXED pick order, by the current spell net."""
            items, paths = [], []
            for d in ch:
                for x, pth in ((d["alt"], d["paths"][0]), (d["base"], d["paths"][1])):
                    items.append(bs.seat(d["key"]))
                    paths.append(pth)
            L, _ = deck_lp(sp, bs, [(it, c, k) for it, (c, k) in zip(items, paths)])
            return L.view(-1, 2)

        def step_lps(ch):
            """log pi(card placed | partial deck) at every step of each deviation's two decks, in the order (d0 alt, d0
            played, d1 alt, ...), and each path's step count."""
            items, paths = [], []
            for d in ch:
                for pth in d["paths"]:
                    items.append(bs.seat(d["key"]))
                    paths.append(pth)
            lp, _ = spell_step_lp(sp, bs, [(it, c) for it, (c, _) in zip(items, paths)])
            take = lp.gather(1, torch.cat([k for _, k in paths]).view(-1, 1)).squeeze(1)
            return take, [int(c.shape[0]) for c, _ in paths]

        def dgaps():
            out = []
            with torch.no_grad():
                for c0 in range(0, len(decks), a.deck_batch):
                    L = deck_lps(decks[c0:c0 + a.deck_batch])
                    out.append((L[:, 0] - L[:, 1]).double().cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0)

        dstats = {"steps": 0, "pg": 0.0, "clipped": 0.0}
        if decks:
            # *** PPO ON THE TWO DECKS. *** Each deviation is two actions -- the deviation's deck with advantage +A/2 and the
            # played deck with -A/2 -- whose ratios are to the spell net at the START of this step, each deck in the pick
            # order Java's forced re-query decode gives at that start (fixed, so a ratio compares the same sequence). At
            # r = 1 the gradient is the pairwise term's; once a deck has moved eps the way its advantage points, its push
            # stops. No anchor KL: the clip bounds the step.
            sp.net.eval()
            with torch.no_grad():
                for c0 in range(0, len(decks), a.deck_batch):
                    ch = decks[c0:c0 + a.deck_batch]
                    items = [(bs.seat(d["key"]), x) for d in ch for x in (d["alt"], d["base"])]
                    paths = forced_paths(sp, bs, items)
                    for j, d in enumerate(ch):
                        d["paths"] = (paths[2 * j], paths[2 * j + 1])
                    L0 = deck_lps(ch)
                    for j, d in enumerate(ch):
                        d["L_old"] = (float(L0[j, 0]), float(L0[j, 1]))
                    if a.deck_clip == "step":
                        t0_, sz = step_lps(ch)
                        parts = torch.split(t0_, sz)
                        for j, d in enumerate(ch):
                            d["T_old"] = (parts[2 * j], parts[2 * j + 1])
            dg0 = dgaps()
            for _ in range(a.epochs):
                idx = [i for i in rng.permutation(len(decks)) if not decks[i]["held"]]
                for c0 in range(0, len(idx), a.deck_batch):
                    ch = [decks[i] for i in idx[c0:c0 + a.deck_batch]]
                    sp.net.train()
                    if a.deck_clip == "step":
                        # *** THE CLIP PER STEP, NOT PER DECK. *** A card the net wants is read at every later step of
                        # the decode, so the deck's log pi moves ~(steps it touches) x its logit's move. A ratio bound on
                        # the whole deck therefore shrinks a card's allowed move by that count; per step, each query
                        # moves at most eps and the push on a card compounds over the steps that read it.
                        take, sz = step_lps(ch)
                        old = torch.cat([t for d in ch for t in d["T_old"]])
                        adv = torch.cat([torch.full((n,), (1 if w % 2 == 0 else -1) * ch[w // 2]["A"] / 2,
                                                    device=dev, dtype=take.dtype) for w, n in enumerate(sz)])
                        surr = FB.ppo_surrogate(take, old, adv, eps)
                        loss = -surr.sum() / len(ch)
                        L, adv = take, adv
                    else:
                        L = deck_lps(ch)
                        old = torch.tensor([d["L_old"] for d in ch], device=dev, dtype=L.dtype)
                        Ad = torch.tensor([d["A"] for d in ch], device=dev, dtype=L.dtype)
                        adv = torch.stack([Ad / 2, -Ad / 2], dim=1)
                        surr = FB.ppo_surrogate(L, old, adv, eps)
                        loss = -surr.sum(dim=1).mean()
                    opts["spell"].zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(sp.net.parameters()), a.grad_clip)
                    opts["spell"].step()
                    dstats["steps"] += 1
                    dstats["pg"] += float(loss)
                    dstats["clipped"] += float(FB.ppo_clipped(L.detach(), old, adv, eps).float().mean())
            sp.net.eval()
            dg1 = dgaps()
        for r in roles.values():
            r.net.eval()
        g1 = bgaps()
        kinds = np.array([r[6] for r in rows])
        Ab = np.array([r[4] for r in rows], np.float32)
        hb = np.array([r[5] for r in rows], bool)
        log["build"] = {"rows": len(rows), "unmapped": unmapped, "adam": bnote}
        for k in ("spell", "land", "splash", "twocolour"):
            m = kinds == k
            st = stats[ROLE_OF[k]]            # splash shares the spell net's steps
            log["build"][k] = {"n": int(m.sum()), "steps": st["steps"],
                               "pg": round(st["pg"] / max(1, st["steps"]), 5),
                               "kl": round(st["kl"] / max(1, st["steps"]), 6),
                               "train": gap_readout(g0[m & ~hb], g1[m & ~hb], Ab[m & ~hb]),
                               "held": gap_readout(g0[m & hb], g1[m & hb], Ab[m & hb]) if (m & hb).any() else None}
        if a.build_credit == "deck":
            kd = np.array([d["kind"] for d in decks])
            Ad = np.array([d["A"] for d in decks], np.float32)
            hd = np.array([d["held"] for d in decks], bool)
            log["build"]["deck"] = {"decks": len(decks), "unmapped": unmapped_d, "steps": dstats["steps"],
                                    "pg": round(dstats["pg"] / max(1, dstats["steps"]), 5),
                                    "ppo_clipped": round(dstats["clipped"] / max(1, dstats["steps"]), 4),
                                    "ppo_eps": eps}
            for k in DECK_KINDS:
                m = kd == k
                if m.any():
                    log["build"]["deck"][k] = {
                        "n": int(m.sum()), "cards_changed": round(float(np.mean([len(d["ins"]) for d in decks
                                                                                 if d["kind"] == k])), 2),
                        "train": gap_readout(dg0[m & ~hd], dg1[m & ~hd], Ad[m & ~hd]),
                        "held": gap_readout(dg0[m & hd], dg1[m & hd], Ad[m & hd]) if (m & hd).any() else None}
        if a.build_credit == "deck" and a.deck_gap_dump:
            with a.deck_gap_dump.open("w", encoding="utf-8") as f:
                f.write("\t".join(("kind", "pod", "seat", "cards_changed", "A", "held", "lp_alt", "lp_played",
                                   "gap_before", "gap_after")) + "\n")
                for j, d in enumerate(decks):
                    f.write("\t".join(map(str, (d["kind"], d["pod"], d["seat"], len(d["ins"]), f"{d['A']:.6f}",
                                                int(d["held"]), f"{d['L_old'][0]:.4f}", f"{d['L_old'][1]:.4f}",
                                                f"{dg0[j]:.4f}", f"{dg1[j]:.4f}"))) + "\n")
                    f.flush()
            # every step of both forced paths, by the spell net as it stands after the step (--epochs 0: the starting
            # net, whose paths these are)
            with Path(str(a.deck_gap_dump) + ".steps.tsv").open("w", encoding="utf-8") as f, torch.no_grad():
                f.write("\t".join(("kind", "pod", "seat", "deck", "step", "card", "lp", "rank", "n_legal", "top_card",
                                   "top_lp")) + "\n")
                for d in decks:
                    for which, (c, k) in (("alt", d["paths"][0]), ("played", d["paths"][1])):
                        lp, g = spell_step_lp(sp, bs, [(bs.seat(d["key"]), c)])
                        lp = lp.masked_fill(~g, float("-inf"))
                        for t in range(int(c.shape[0])):
                            row, j = lp[t], int(k[t])
                            top = int(torch.argmax(row))
                            f.write("\t".join(map(str, (d["kind"], d["pod"], d["seat"], which, t, u.names[j],
                                                        f"{float(row[j]):.3f}", int((row > row[j]).sum()) + 1,
                                                        int(g[t].sum()), u.names[top],
                                                        f"{float(row[top]):.3f}"))) + "\n")
                        f.flush()
        if a.out_builder_work:
            a.out_builder_work.mkdir(parents=True, exist_ok=True)
            for r, role in roles.items():
                role.save(FB.role_path(a.out_builder_work, r), u.static_dim)
                save_adam(opts[r], FB.role_path(a.out_builder_work, r), bnames[r], bool(a.carry_adam))

    log["seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(log, indent=1))
    if a.journal:
        with a.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"draft_rollout": log}) + "\n")


if __name__ == "__main__":
    main()
