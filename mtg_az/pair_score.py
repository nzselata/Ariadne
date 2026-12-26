"""How is an eval's output read, and how does one mirrored deal score, when either leg may be a draw?

ONE owner for reading eval output: the "game N: winner=S" lines of a leg's log (`winners`), the deal list of an eval
that replayed a subset (`deal_map`), the per-deal paired scores of an eval (`deal_scores`), the decks per game of a leg's
games.tsv (`game_decks`), and DraftPlay's share lines (`draft_shares`). A scorer that re-parses these itself is the next
one to pair two legs differently.

A paired eval plays each deal twice: leg A with the scored side on seat 0, leg B with it on seat 1. Each leg is +1
(the scored side won), 0 (a draw) or -1 (it lost); the deal scores the mean of its two legs. Without draws that is
exactly the old trinomial (+1 both, 0 split, -1 both), so scores from before draws were recorded are unchanged.

*** "winner=-1" IN A GAME LOG IS A DRAW. *** An unfinished game prints no winner field at all (SelfPlay's
`UNFINISHED`), so it never reaches this module; -1 is only ever Forge's own draw or a stalemate at the cap
(GameSession.isDrawn). Scoring -1 as a loss, as the scorers once did by testing `!= 0` / `!= 1`, charged a draw
to whichever side sat in the leg.

*** LEGS ARE PAIRED BY GAME INDEX, NEVER BY POSITION. *** The game index selects both the deck pairing and the shuffle
seed, so it is the only thing that identifies a DEAL; pairing positionally would misalign every game after the first
one that failed to finish in either leg, which mixes the deal luck back into a paired score.
"""
from __future__ import annotations

import re
from pathlib import Path

DRAW = -1       # the winner field of a drawn game in a SelfPlay log line

_WINNER = re.compile(r"game (\d+): winner=(-?\d+)")


def leg_score(winner: int, seat: int) -> int:
    """+1 the side on `seat` won, 0 a draw, -1 it lost."""
    return 0 if winner == DRAW else (1 if winner == seat else -1)


def pair_score(winner_a: int, winner_b: int) -> float:
    """One deal: leg A with the scored side on seat 0, leg B with it on seat 1."""
    return (leg_score(winner_a, 0) + leg_score(winner_b, 1)) / 2.0


def winners_in(text: str) -> dict[int, int]:
    """game INDEX -> winner seat, from a leg's log text (a later line for the same index wins)."""
    out = {}
    for line in text.splitlines():
        m = _WINNER.search(line)
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


def winners(log: Path) -> dict[int, int]:
    """game INDEX -> winner seat, from a leg's log file, filled from the leg's games.tsv beside it (logs/<leg>.games.tsv).

    *** A RESUMED LEG'S LOG HOLDS ONLY THE GAMES PLAYED AFTER THE RESUME. *** The loop writes a batch's log slice when the
    batch ends (rnad_loop.selfplay), so a batch killed and resumed logs only its second part, while its games.tsv (one
    line per game, streamed as each ends and continued on resume) holds them all. Scoring the log alone left every
    pre-kill game of that leg unpaired. A game the log lacks takes its games.tsv winner when that is a seat (0 or 1);
    games.tsv writes -1 for a draw AND for a game that never finished, which only the log tells apart (an unfinished
    game prints no winner), so such a game stays out and is counted. A game in both must agree, or the read stops.
    """
    log = Path(log)
    out = winners_in(log.read_text(errors="replace"))
    gt = log.with_suffix(".games.tsv")
    if not gt.exists():
        return out
    import csv
    filled = unknown = 0
    with gt.open(newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                i, w = int(r["label"].rsplit("-", 1)[1]), int(r["winner"])
            except (KeyError, ValueError, IndexError):
                continue
            if i in out:
                if out[i] != w:
                    raise ValueError("%s: game %d winner %d in the log, %d in %s" % (log, i, out[i], w, gt.name))
            elif w >= 0:
                out[i] = w
                filled += 1
            else:
                unknown += 1
    if filled or unknown:
        print("%s: %d winners filled from %s (games the log lacks: a resumed leg), %d left out (-1 there: a draw "
              "or unfinished, which only the log tells apart)" % (log.name, filled, gt.name, unknown), flush=True)
    return out


def deal_map(logs: Path, tag: str):
    """(deals, base) of an eval that replayed a list of deals (eval_vs_forge writes <tag>.deals): game i of its logs is
    deal deals[i]; base is the eval it took its window deals from, if any. (None, None) for a full eval."""
    p = Path(logs) / (tag + ".deals")
    if not p.exists():
        return None, None
    lines = p.read_text().splitlines()
    deals = [int(x) for x in lines[0].split(",") if x.strip()]
    base = lines[1].split("=", 1)[1].strip() if len(lines) > 1 and lines[1].startswith("base=") else None
    return deals, base


def deal_scores(logs: Path, tag: str) -> dict[int, float]:
    """deal -> +1 (the net won both legs), 0 (split), -1 (Forge won both); a drawn leg counts 0 (pair_score). Reads
    <logs>/<tag>_a.log and _b.log; only deals both legs decided."""
    a, b = winners(Path(logs) / (tag + "_a.log")), winners(Path(logs) / (tag + "_b.log"))
    deals, _ = deal_map(logs, tag)
    if deals is not None:
        a = {deals[g]: w for g, w in a.items()}
        b = {deals[g]: w for g, w in b.items()}
    return {g: pair_score(a[g], b[g]) for g in set(a) & set(b)}


def game_decks(games_tsv: Path) -> dict[int, str]:
    """game INDEX -> its `decks` column (seat 0's and seat 1's .dck, ';'-joined), from a leg's games.tsv (label
    `selfplay-N`). Empty when the file does not exist; rows too short to hold the column are skipped."""
    out = {}
    f = Path(games_tsv)
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf8", errors="replace").splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 10:
            continue
        m = re.search(r"-(\d+)$", cols[1])
        if m:
            out[int(m.group(1))] = cols[9]
    return out


_SHARE = (
    (re.compile(r"AGENT seats  mean share ([\d.]+)\s+\(n=(\d+), SE ([\d.na]+)\)"), ("agent", "n", "se")),
    (re.compile(r"FORGE seats  mean share ([\d.]+)"), ("forge",)),
    # best-of-3 (-Daz.bo3): the same shares over MATCHES
    (re.compile(r"AGENT seats  mean MATCH share ([\d.]+)\s+\(n=(\d+), SE ([\d.na]+)\)"), ("agent_match", None, "se_match")),
    (re.compile(r"FORGE seats  mean MATCH share ([\d.]+)"), ("forge_match",)),
)


def draft_shares(line: str) -> dict:
    """The fields one line of a DraftPlay eval's output sets: agent/n/se (the agent seats' mean game share), forge,
    agent_match/se_match and forge_match (best-of-3), unfinished. {} for any other line. An SE printed 'nan' is nan."""
    out = {}
    for rx, keys in _SHARE:
        m = rx.match(line)
        if m:
            for k, v in zip(keys, m.groups()):
                if k in ("n",):
                    out[k] = int(v)
                elif k in ("se", "se_match"):
                    out[k] = float(v) if v != "nan" else float("nan")
                elif k:
                    out[k] = float(v)
    if line.startswith("UNFINISHED:"):
        out["unfinished"] = line.split(":", 1)[1].strip()
    return out
