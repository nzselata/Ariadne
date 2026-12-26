"""What happened in one corpus game, decision by decision, as the deciding net saw it?

Renders a rollout corpus's game as a readable timeline from the columns Java wrote: per decision the turn, whose
turn and the phase, both life totals, what was played (card and target) and the policy's top alternatives with
their probabilities (the pilot net re-scored on CPU), plus the board at the start of each turn. Base games only by
default; `--list` names the base games of a deck pairing and who won.

    python -m tools.corpus_game_timeline c_frf2w1_g000 --list d1078 d1139
    python -m tools.corpus_game_timeline c_frf2w1_g000 --game 812 --net checkpoints/frf2plan2/gen030.pt --pov d1078

Reads a KEPT corpus; it changes nothing. CPU by default, so it can run beside a live loop.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Java's scaling of the scalars and card features this renders (StateEncoder / ZoneEncode): life /20, turn /50,
# phase index /13, power and toughness /10, damage /10, counters /5.
LIFE, TURN, PHASE, PT, DMG, CTR = 20.0, 50.0, 13.0, 10.0, 10.0, 5.0
ZONES = {0: "hand", 1: "battlefield", 2: "opp battlefield", 3: "stack", 4: "graveyard", 5: "opp graveyard",
         6: "exile", 7: "opp exile"}


def deck_names():
    d = ROOT / "data" / "constructed" / "std_frf_2015"
    try:
        arch = {r["archetype"]: r["name"] for r in csv.DictReader(open(d / "archetypes.tsv"), delimiter="\t")}
        return {r["id"]: arch[r["archetype"]] for r in csv.DictReader(open(d / "deck_archetypes.tsv"), delimiter="\t")}
    except OSError:
        return {}


def base_games(cdir: Path):
    """corpus game id -> (deal, [deck0, deck1], winner seat), for the base games."""
    if not (cdir / "rollouts.tsv").exists():
        # a corpus without replays (an eval kept with --keep-corpus): every game is its own base, linked by games.tsv
        return {int(r["corpus_game"]): (r["label"], [Path(x).stem for x in r["decks"].split(";")], int(r["winner"]))
                for r in csv.DictReader((cdir / "games.tsv").open(newline=""), delimiter="\t") if r["corpus_game"]}
    decks = {}
    for r in csv.DictReader((cdir / "games.tsv").open(newline=""), delimiter="\t"):
        lab = r["label"].split("-")
        if r["phase"] == "base" and len(lab) == 3:
            decks[lab[1]] = [Path(x).stem for x in r["decks"].split(";")]
    out = {}
    for r in csv.DictReader((cdir / "rollouts.tsv").open(newline=""), delimiter="\t"):
        if r["role"] == "0" and r["deal"] in decks:
            out[int(r["game"])] = (r["deal"], decks[r["deal"]], int(r["winner"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("--list", nargs=2, metavar=("DECK_A", "DECK_B"), help="list the base games between two decks")
    ap.add_argument("--game", type=int, help="corpus game id to render")
    ap.add_argument("--pov", default="", help="deck id whose side is 'us' (default: seat 0)")
    ap.add_argument("--net", type=Path, help="pilot checkpoint (.pt) to re-score the alternatives; omit for none")
    ap.add_argument("--matrix", default="data/az/card_matrix.bin")
    ap.add_argument("--top", type=int, default=3, help="alternatives shown per decision")
    ap.add_argument("--min-options", type=int, default=2, help="skip decisions with fewer options")
    ap.add_argument("--summary", action="store_true", help="one line per turn instead of every decision")
    a = ap.parse_args()

    cdir = ROOT / "data" / "az" / a.corpus
    names_deck = deck_names()
    bases = base_games(cdir)
    if a.list:
        for g, (deal, dk, w) in sorted(bases.items()):
            if set(dk) == set(a.list):
                print("game %5d  deal %5s  %s (play) vs %s (draw)  winner: %s" % (
                    g, deal, names_deck.get(dk[0], dk[0]), names_deck.get(dk[1], dk[1]),
                    names_deck.get(dk[w], dk[w]) if w in (0, 1) else "none"), flush=True)
        return

    import torch
    from mtg_az.rnad_corpus import RnadCorpus
    corpus = RnadCorpus(cdir)
    fmt = json.loads((cdir / "format.json").read_text())
    sc = fmt["scalars"]
    i_ml, i_ol, i_t, i_mine, i_ph = (sc.index(k) for k in ("my_life", "opp_life", "turn", "is_my_turn", "phase_id"))
    phases, dtypes = fmt["phases"], fmt["decision_types"]
    cf = fmt["card_feat"]
    f_tap, f_pow, f_tou, f_dmg, f_ctr = (cf.index(k) for k in ("tapped", "power", "toughness", "damage", "counters"))
    maxc = int(fmt["max_cards"])
    i_land = fmt["cand_feat"].index("is_land_drop")
    names = {}
    for line in (cdir / "card_table.txt").open(encoding="utf8"):
        if not line.startswith("#"):
            p = line.rstrip("\n").split("\t")
            names[int(p[0])] = p[-1] if len(p) > 2 and p[-1] else ""
    deal, dk, winner = bases.get(a.game, ("?", ["?", "?"], -1))
    pov = dk.index(a.pov) if a.pov in dk else 0
    rows = np.nonzero(np.asarray(corpus.game) == a.game)[0]
    if len(rows) == 0:
        sys.exit("no rows for game %d" % a.game)
    seat = np.asarray(corpus.seat)[rows]
    net = feed = None
    if a.net:
        from mtg_az.rnad_feed import NetFeed
        from tools import train_rnad as T
        feed = NetFeed(torch, torch.device("cpu"), corpus, a.matrix)
        ck = torch.load(a.net, map_location="cpu", weights_only=False)
        net = T.build_net(corpus, feed, torch.device("cpu"), ck["trunk_depth"], ck["hidden_dim"])
        net.load_state_dict(ck["model_state_dict"])
        T.round_big_bf16_(net)
        net.eval()
    side = lambda s: "US  " if s == pov else "THEM"
    # who took turn 1 is read from the rows, not from the deck order (games.tsv lists decks, not play order)
    first = None
    for b in corpus.iter_batches(rows[:8], 8, shuffle=False):
        s0 = b.to_torch(torch, "cpu")["scalars"].numpy()
        st0 = int(b.seat[0])
        first = st0 if s0[0, i_mine] > 0.5 else 1 - st0
        break
    print("game %d (deal %s): US = %s (%s, %s) | THEM = %s (%s) | winner: %s" % (
        a.game, deal, names_deck.get(dk[pov], dk[pov]), dk[pov], "on the play" if first == pov else "on the draw",
        names_deck.get(dk[1 - pov], dk[1 - pov]), dk[1 - pov],
        "US" if winner == pov else "THEM" if winner in (0, 1) else "none"), flush=True)

    def card(idx):
        return names.get(int(idx), "?") or "?"

    def board(zs, zf, zone):
        out = []
        for k in range(zone * maxc, (zone + 1) * maxc):
            if zs[k] <= 0:
                continue
            nm, f = card(zs[k]), zf[k]
            s = nm
            if f[f_pow] or f[f_tou]:
                s += " %d/%d" % (round(f[f_pow] * PT), round(f[f_tou] * PT))
            if f[f_dmg] > 0:
                s += " dmg%d" % round(f[f_dmg] * DMG)
            if f[f_ctr] > 0:
                s += " c%d" % round(f[f_ctr] * CTR)
            if f[f_tap] > 0.5:
                s += " (T)"
            out.append(s)
        return ", ".join(out) if out else "-"

    last_turn = None
    pos = 0
    turns = {}                      # turn -> summary dict (summary mode)

    def lands_and_creatures(zs, zf, zone):
        lands = untapped = 0
        creatures = []
        for k in range(zone * maxc, (zone + 1) * maxc):
            if zs[k] <= 0:
                continue
            f = zf[k]
            if f[f_pow] or f[f_tou]:
                creatures.append("%s %d/%d" % (card(zs[k]), round(f[f_pow] * PT), round(f[f_tou] * PT)))
            elif card(zs[k]) and not f[f_ctr]:
                lands += 1          # a non-creature, counterless permanent: counted as a land (approximate)
                untapped += f[f_tap] < 0.5
        return lands, untapped, creatures
    with torch.no_grad():
        for b in corpus.iter_batches(rows, 256, shuffle=False):
            d = b.to_torch(torch, "cpu")
            s = d["scalars"].numpy()
            zf = d["zone_feat"].numpy()
            cfe = d["cand_feat"].numpy()
            probs = None
            if net is not None:
                logits, value = T.heads(net, feed, d)
                logits = logits.masked_fill(~d["cand_mask"].bool(), float("-inf"))
                probs = torch.softmax(logits.float(), -1).numpy()
                value = value.numpy()
            for i in range(len(b.row)):
                r = int(b.row[i])
                st = int(b.seat[i])
                me_pov = st == pov
                turn = round(s[i, i_t] * TURN)
                life_us = s[i, i_ml if me_pov else i_ol] * LIFE
                life_them = s[i, i_ol if me_pov else i_ml] * LIFE
                if a.summary:
                    t = turns.setdefault(turn, {"ours": None, "life": None, "cast": [], "their_cast": [],
                                                 "left": None, "board": None})
                    if t["ours"] is None:
                        t["ours"] = (s[i, i_mine] > 0.5) == me_pov
                        t["life"] = (round(life_us), round(life_them))
                    if me_pov and t["board"] is None:
                        zs = b.zone_slot[i]
                        t["board"] = (lands_and_creatures(zs, zf[i], 1), lands_and_creatures(zs, zf[i], 2),
                                      board(zs, zf[i], 0))
                if turn != last_turn and me_pov and not a.summary:
                    last_turn = turn
                    zs = b.zone_slot[i]
                    print("\n=== turn %d (%s) | life US %d  THEM %d" % (
                        turn, "ours" if s[i, i_mine] > 0.5 else "theirs", round(life_us), round(life_them)))
                    print("   our hand:        " + board(zs, zf[i], 0))
                    print("   our board:       " + board(zs, zf[i], 1))
                    print("   their board:     " + board(zs, zf[i], 2))
                    print("   their graveyard: " + board(zs, zf[i], 5))
                k = int(b.cand_mask[i].sum())
                if k < a.min_options:
                    continue
                ph = phases[min(len(phases) - 1, round(s[i, i_ph] * PHASE))]
                dt = dtypes[int(corpus.decision_type[r])] if int(corpus.decision_type[r]) < len(dtypes) else "?"

                def opt(j):
                    nm = card(b.cand_primary[i, j]) if b.cand_primary[i, j] > 0 else ""
                    tgt = card(b.cand_secondary[i, j]) if b.cand_secondary[i, j] > 0 else ""
                    if b.cand_is_player[i, j]:
                        tgt = "our face" if b.cand_owned[i, j] == me_pov else "their face"
                    elif tgt and b.cand_owned[i, j]:
                        tgt = ("our " if me_pov else "their ") + tgt
                    elif tgt:
                        tgt = ("their " if me_pov else "our ") + tgt
                    s_ = nm or "(pass/none)"
                    return s_ + (" -> " + tgt if tgt else "")
                ch = int(b.chosen[i])
                if a.summary:
                    ph_ = phases[min(len(phases) - 1, round(s[i, i_ph] * PHASE))]
                    if dt == "spell" and int(b.cand_primary[i, ch]) > 0:
                        (t["cast"] if me_pov else t["their_cast"]).append("%s@%s" % (opt(ch), ph_.replace("COMBAT_", "C:")[:10]))
                    # what was castable when we PASSED (the pick is the pass): mana we chose not to use. Taken at
                    # our passes in our second main phase / end step and, separately, at our passes on their turn.
                    if dt == "spell" and me_pov and int(b.cand_primary[i, ch]) <= 0:
                        castable = sorted({card(b.cand_primary[i, j]) for j in range(k)
                                           if int(b.cand_primary[i, j]) > 0 and cfe[i, j, i_land] < 0.5})
                        if castable and ph_ in ("MAIN2", "END_OF_TURN"):
                            t["left"] = castable
                        elif castable and not t["ours"]:
                            t.setdefault("their_turn_held", set()).update(castable)
                    continue
                line = "  [%s T%d %-13s %-14s] %-44s" % (side(st), turn, ph[:13], dt[:14], "PLAYED " + opt(ch))
                if probs is not None:
                    top = np.argsort(-probs[i, :k])[:a.top]
                    line += " p=%.2f | alts: %s | V=%+.2f" % (
                        probs[i, ch], "; ".join("%s %.2f" % (opt(j), probs[i, j]) for j in top if j != ch),
                        value[i] if me_pov else -value[i])
                print(line, flush=True)
            pos += len(b.row)
    if a.summary:
        for turn in sorted(turns):
            t = turns[turn]
            who = "US  " if t["ours"] else "THEM"
            (ul, uu, uc), (tl, tu, tc), hand = t["board"] if t["board"] else ((0, 0, []), (0, 0, []), "")
            print("T%-2d %s life %2s/%-2s | our perms %d (%d untapped) creatures [%s] | their creatures [%s]" % (
                turn, who, t["life"][0], t["life"][1], ul, uu, ", ".join(uc), ", ".join(tc)))
            if t["cast"]:
                print("      we played:   " + "; ".join(t["cast"]))
            if t["their_cast"]:
                print("      they played: " + "; ".join(t["their_cast"]))
            if t["ours"] and t["left"]:
                print("      passed with castable (our main2/end): " + ", ".join(t["left"]))
            if not t["ours"] and t.get("their_turn_held"):
                print("      we passed on their turn with castable: " + ", ".join(sorted(t["their_turn_held"])))


if __name__ == "__main__":
    main()
