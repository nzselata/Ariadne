"""Does a tester's event play again exactly when its logged inputs are fed back to the playtest server? Offline replay of a logged event, game by game, reporting where it diverges.

The playtest server makes a game a function of its seed (logged per game: `game_seed`), its decks and both players'
choices; our bot's choices follow from the same code and nets. So a copy of the event fed the tester's logged inputs
plays the same games, and every analysis can then run on them offline (the server's own log of the replay, or any
-Daz flag on the replaying server). Nothing here decides a move: it only re-sends what the tester sent.

  prepare  the event's log cut before its first match (header, build, draft, deck), an invite file and a consent
           record for the code: started on that folder (tools/play_vs_agent.ps1 -Web -PlayDir), the server's own
           resume rebuilds the draft from the picks, exactly, and waits at round 1.
  run      logs in to that server and feeds the original's inputs in order -- each click once the same prompt is live,
           each dialog answer once a dialog of that kind is open, stops, concessions -- and after each game compares
           the replay's game with the original's: seed, deal, winner, turns, and the whole public game log, line by
           line. A row per game is appended to --report and flushed; the first divergence stops the run (later games
           of a diverged event are a different event). --dump ROUND,GAME,TURN (repeatable; round as logged, from 0)
           writes the live game in Forge's game-state format at every tester prompt of that turn, before the tester's
           input (the server's "dumpstate", so it runs with -WebDev): exact positions for tools/state_probe.

Only games played on a server that logs `game_seed` can replay; earlier games drew from one generator per event.

    .venv\\Scripts\\python.exe -m tools.playtest_replay prepare --event <playdir>/<folder> --out <dir>
    (start the server on <dir>, then)
    .venv\\Scripts\\python.exe -m tools.playtest_replay run --event <playdir>/<folder> --replay-dir <dir> \\
        --base http://127.0.0.1:8799 --report replay.tsv
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

INPUTS = ("act", "answer", "stops", "concede_match", "end_event", "game_end")
CUT = "match_begin"            # the first line of the first match: the prepared copy stops before it
YIELDING = "Yielding until end of turn."   # the prompt the server shows while the tester's yield runs
YIELD_WAIT = 5.0               # seconds a click on a yield prompt waits for that prompt before it is skipped


def lines(log: Path):
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass                                       # a torn last line
    return out


def prepare(a) -> None:
    src = Path(a.event)
    rows = lines(src / "log.jsonl")
    code = rows[0]["code"]
    keep = []
    for r in rows:
        if r.get("type") == CUT:
            break
        keep.append(r)
    out = Path(a.out)
    (out / src.name).mkdir(parents=True, exist_ok=True)
    (out / src.name / "log.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep),
                                              encoding="utf-8")
    # several events may share one replay folder: each prepare adds its code, never replaces another's
    inv = out / "invites.txt"
    have = inv.read_text(encoding="utf-8").split() if inv.exists() else []
    if code not in have:
        with open(inv, "a", encoding="utf-8") as fh:
            fh.write(code + "\n")
        with open(out / "consent.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": 0, "type": "consent", "code": code, "agree": True, "statement_sha256": "replay",
                                 "prior_events": 0, "leave_out_prior": False}) + "\n")
    print(f"{out / src.name}: {len(keep)} of {len(rows)} lines (cut before the first {CUT}); code {code}", flush=True)


class Server:
    def __init__(self, base: str):
        self.base, self.token, self.v = base, "", -1
        self.seen = None                               # what the last state showed, version and notices aside

    def req(self, path, body=None, timeout=60):
        """One API call. A state poll that fails on the server (500) is asked again, as the browser does; an action is
        never re-sent, since a repeated click is a different game."""
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(5 if body is None else 1):
            r = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(r, timeout=timeout) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code != 500 or body is not None or attempt == 4:
                    raise
                time.sleep(0.5)

    def login(self, code):
        j = self.req("/api/login", {"code": code})
        self.token = j["token"]
        if j.get("consent", {}).get("needed"):
            self.req("/api/consent", {"token": self.token, "agree": True})

    def state(self, wait=True):
        s = self.req(f"/api/state?token={self.token}&v={self.v if wait else -1}", timeout=60)
        self.v = s["v"]
        self.seen = shown(s)
        return s

    def act(self, **a):
        a["token"] = self.token
        before = self.seen
        j = self.req("/api/act", a)
        if j.get("ok") is False:
            raise RuntimeError(f"server refused {a}: {j.get('error')}")
        settle(self, before)


def shown(s) -> str:
    """What a state shows the player: everything but its version number and its one-time notices."""
    return json.dumps({k: v for k, v in s.items() if k not in ("v", "notices")}, sort_keys=True)


def settle(srv: Server, before, quiet: float = 3.0) -> None:
    """*** AN INPUT IS TAKEN WHEN WHAT THE SERVER SHOWS HAS CHANGED. *** The server queues a click for Forge's GUI
    thread and bumps its version before the click is processed, and two inputs at the same prompt text (play a land,
    then pass) look alike until then: sent at once, the second reaches an input not yet re-armed and is lost, and the
    replay waits at a prompt the original moved past. So the next input waits until the shown state differs from the
    one before this input; a click that changes nothing (one the original player made to no effect) is let go after
    {@code quiet} seconds."""
    t0 = time.time()
    while time.time() - t0 < quiet:
        if shown(srv.state(wait=False)) != before:
            return
        time.sleep(0.05)


def wait_for(srv: Server, pred, what: str, timeout: float):
    """The first state for which pred holds, or a RuntimeError naming what was awaited and what the server showed."""
    t0 = time.time()
    s = srv.state(wait=False)
    while not pred(s):
        if time.time() - t0 > timeout:
            p = (s.get("prompt") or {}).get("message", "")
            d = (s.get("dialog") or {}).get("kind")
            raise RuntimeError(f"waited {timeout:.0f}s for {what}; server shows phase {s.get('phase')}, "
                               f"dialog {d}, prompt {p!r}")
        s = srv.state()
    return s


def run(a) -> None:
    orig = lines(Path(a.event) / "log.jsonl")
    code = orig[0]["code"]
    folder = Path(a.event).name
    replay_log = Path(a.replay_dir) / folder / "log.jsonl"
    srv = Server(a.base)
    srv.login(code)
    rep = open(a.report, "a", encoding="utf-8")
    if rep.tell() == 0:
        rep.write("round\tgame\tseed\tdeal\twinner_orig\twinner_replay\tturns_orig\tturns_replay\tlog_lines\t"
                  "first_log_diff\tinputs_fed\n")
        rep.flush()

    def per_game(rows, kind):
        out = {}
        for r in rows:
            if r.get("type") == kind:
                out.setdefault((r.get("round"), r.get("game")), []).append(r)
        return out

    seeds_o, deals_o = per_game(orig, "game_seed"), per_game(orig, "deal")
    dumps = {tuple(int(x) for x in d.split(",")) for d in a.dump}
    fed = 0
    for r in orig:
        t = r.get("type")
        if t not in INPUTS:
            continue
        if t == "act":
            prompt = r.get("prompt") or ""
            if prompt.startswith(YIELDING):
                # *** A CLICK ON A YIELD PROMPT IS ONE THE REPLAY MAY NOT GET TO MAKE. *** The yield prompt is live
                # only while the opponent's bot thinks, and the replay sends without the tester's delay, so a yield
                # can run to its end before the click; the original's click then met a prompt the replay passed.
                # Skipping it is safe because the game log is compared line by line: a click that changed the game
                # shows there as a divergence.
                try:
                    wait_for(srv, lambda s: ((s.get("prompt") or {}).get("live")
                                             and (s.get("prompt") or {}).get("message") == prompt),
                             "a yield prompt", YIELD_WAIT)
                except RuntimeError:
                    print(f"  r{r.get('round')} g{r.get('game')} t{r.get('turn')}: yield prompt passed before its "
                          f"click; click skipped", flush=True)
                    fed += 1
                    continue
                srv.act(action=r["kind"], id=r.get("id", -1), color=r.get("color", ""))
                fed += 1
                continue
            wait_for(srv, lambda s: ((s.get("prompt") or {}).get("live")
                                     and (s.get("prompt") or {}).get("message") == prompt),
                     f"prompt {prompt!r} (r{r.get('round')} g{r.get('game')} t{r.get('turn')})", a.timeout)
            if (r.get("round"), r.get("game"), r.get("turn")) in dumps:
                # sent raw: a dump changes nothing the player is shown, so the settle wait would only time out
                j = srv.req("/api/act", {"token": srv.token, "action": "dumpstate"})
                if j.get("ok") is False:
                    raise RuntimeError(f"dumpstate refused (is the server running with -WebDev?): {j.get('error')}")
                dumped = [x for x in lines(replay_log) if x.get("type") == "dumpstate"]
                print(f"  dump r{r.get('round')} g{r.get('game')} t{r.get('turn')} {r.get('phase')}: "
                      f"{dumped[-1]['file'] if dumped else '?'} | {prompt.splitlines()[0][:80]!r}", flush=True)
            srv.act(action=r["kind"], id=r.get("id", -1), color=r.get("color", ""))
        elif t == "answer":
            s = wait_for(srv, lambda s: (s.get("dialog") or {}).get("kind") == r.get("kind"),
                         f"a {r.get('kind')} dialog", a.timeout)
            ans = {k: v for k, v in (r.get("a") or {}).items() if k not in ("token", "id", "action")}
            srv.act(action="answer", id=s["dialog"]["id"], **ans)
        elif t == "stops":
            srv.act(action="stops", **{k: r[k] for k in ("own", "opp") if k in r})
        elif t == "concede_match":
            srv.act(action="concedematch")
        elif t == "end_event":
            srv.act(action="endevent", reason=r.get("reason", ""), note=r.get("note", ""))
        elif t == "game_end":
            key = (r["round"], r["game"])
            wait_for(srv, lambda s: (s.get("game") or {}).get("gameOver"), f"game over r{key[0]} g{key[1]}",
                     a.timeout)
            rep_rows = lines(replay_log)
            ends = [x for x in rep_rows if x.get("type") == "game_end" and (x["round"], x["game"]) == key]
            if not ends:
                raise RuntimeError(f"the replay's log has no game_end for r{key[0]} g{key[1]}")
            e = ends[-1]
            lo, lr = r.get("log") or [], e.get("log") or []
            diff = next((i for i, (x, y) in enumerate(zip(lo, lr)) if x != y),
                        None if len(lo) == len(lr) else min(len(lo), len(lr)))
            seed_ok = [x.get("seed") for x in seeds_o.get(key, [])] == \
                [x.get("seed") for x in per_game(rep_rows, "game_seed").get(key, [])]
            strip = lambda ds: [{k: v for k, v in d.items() if k != "t"} for d in ds]
            deal_ok = strip(deals_o.get(key, [])) == strip(per_game(rep_rows, "deal").get(key, []))
            rep.write(f"{key[0]}\t{key[1]}\t{'same' if seed_ok else 'DIFF'}\t{'same' if deal_ok else 'DIFF'}\t"
                      f"{r.get('winner')}\t{e.get('winner')}\t{r.get('turns')}\t{e.get('turns')}\t{len(lo)}\t"
                      f"{'' if diff is None else diff}\t{fed}\n")
            rep.flush()
            same = seed_ok and deal_ok and diff is None and r.get("winner") == e.get("winner")
            print(f"r{key[0]} g{key[1]}: {'EXACT' if same else 'DIVERGED'} (seed {seed_ok}, deal {deal_ok}, "
                  f"winner {r.get('winner')}/{e.get('winner')}, first differing log line {diff})", flush=True)
            if not same:
                if diff is not None and diff < len(lo):
                    print(f"  original: {lo[diff][:160]!r}\n  replay:   {(lr[diff] if diff < len(lr) else '')[:160]!r}",
                          flush=True)
                return
            srv.act(action="next")
        fed += 1
    print(f"all {fed} inputs fed; every game replayed exactly", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--event", required=True, help="the original event's folder (holding log.jsonl)")
    p.add_argument("--out", required=True, help="the replay server's play folder")
    r = sub.add_parser("run")
    r.add_argument("--event", required=True)
    r.add_argument("--replay-dir", required=True, help="the folder prepare wrote, which the replay server runs on")
    r.add_argument("--base", default="http://127.0.0.1:8799")
    r.add_argument("--report", required=True, help="a row per replayed game, appended and flushed")
    r.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for the server to reach a logged input")
    r.add_argument("--dump", action="append", default=[], metavar="ROUND,GAME,TURN",
                   help="dump the game state at every tester prompt of this turn (round as logged, from 0)")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else run(a)


if __name__ == "__main__":
    main()
