"""How many testers can the playtest server carry at once before the bot keeps them waiting?

Plays N scripted testers through the play server's own web API (forge.azbridge.web.PlayServer), all at once: each logs
in with an invite code, drafts, builds a deck and plays its matches, answering every prompt at once. After every action
it records how long it waited until the server next asked it something: the latency a person would feel, which is the
bot's thinking plus the engine's work in between. --testers play at once; a tester whose event is over takes the next
code from the pool, so the load holds for the whole run. With --think 0 testers answer instantly, so the load is harsher
than people's; --think gives each in-game action a human-like pause.

    python3 tools/playtest_load.py --base http://127.0.0.1:8765 --codes load-01,load-02,... --testers 10 --think 3         --minutes 8 --out waits.jsonl

Standard library only, so it runs on the server itself. Every wait is appended to --out as one JSON line, flushed, as
it happens (a killed test keeps what it measured), and a summary of the last interval is printed every --every seconds.
The invite codes must exist on the server (and are best removed after the test, with their session folders).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

LOCK = threading.Lock()
WAITS: list[float] = []          # this interval's waits (ms), reset by the reporter
COUNTS = {"actions": 0, "games": 0, "errors": 0}


def request(base, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def actionable(s):
    """Whether the server is waiting on this tester: a dialog, an enabled button, something to click, or a game over."""
    if s.get("phase") in ("DRAFT", "BUILD", "LOBBY", "DONE"):
        return True
    if s.get("dialog"):
        return True
    g = s.get("game") or {}
    if g.get("gameOver"):
        return True
    # only a live prompt asks: a finished one stays on screen for a moment after the tester answered it
    return bool((s.get("prompt") or {}).get("live"))


class Tester(threading.Thread):
    def __init__(self, base, pool, out, stop_at, rng, think, draft_think=0.0, keep_board=False):
        super().__init__(daemon=True)
        self.base, self.pool, self.out, self.stop_at, self.rng, self.think = base, pool, out, stop_at, rng, think
        self.draft_think = draft_think
        self.keep_board = keep_board
        self.code = ""
        self.token = ""
        self.v = -1
        self.tried = {}
        self.nexted = set()           # (round, game) whose game-over screen this tester already moved past
        self.clicked = {}             # prompt -> card ids already clicked at it (a second click unselects)
        self.blocked = {}             # combat step -> (attacker, our blocker) declared there, in order
        self.block_oks = {}           # combat step -> times the block prompt was answered past our blocks

    def state(self, wait=True):
        s = request(self.base, f"/api/state?token={self.token}&v={self.v if wait else -1}", timeout=60)
        self.v = s["v"]
        return s

    def act(self, **a):
        a["token"] = self.token
        return request(self.base, "/api/act", a)

    def wait_turn(self, t0, what, s_before):
        """Polls until the server asks this tester something again; records the wait."""
        s = s_before
        while time.time() < self.stop_at + 120:
            s = self.state()
            if self.actionable(s) and (s.get("v") != s_before.get("v")):
                break
        ms = (time.time() - t0) * 1000.0
        g = s.get("game") or {}
        me_id = next((x.get("id") for x in g.get("players", []) if x.get("me")), None)
        before = s_before.get("game") or {}
        # the bot had the turn at some point of the wait: the wait includes its thinking, not only the engine's work
        bot = (before.get("activePlayer") not in (None, me_id)) or (g.get("activePlayer") not in (None, me_id))             or before.get("turn") != g.get("turn")
        rec = {"t": round(time.time(), 3), "tester": self.code, "what": what, "wait_ms": round(ms, 1),
               "bot_turn": bool(bot), "phase": g.get("phase", s.get("phase")), "turn": g.get("turn", 0),
               "answered": ((s_before.get("prompt") or {}).get("message") or "").split(chr(10))[0][:60]}
        with LOCK:
            WAITS.append(ms)
            COUNTS["actions"] += 1
            self.out.write(json.dumps(rec) + "\n")
            self.out.flush()
        return s

    def actionable(self, s):
        """actionable(), except a game-over screen this tester already pressed Next on."""
        g = s.get("game") or {}
        m = s.get("match") or {}
        if g.get("gameOver") and (m.get("round"), m.get("game")) in self.nexted and not s.get("dialog"):
            return False
        return actionable(s)

    def run(self):
        while time.time() < self.stop_at:
            with LOCK:
                if not self.pool:
                    return
                self.code = self.pool.pop(0)
            self.v, self.tried, self.clicked, self.nexted = -1, {}, {}, set()
            try:
                login = request(self.base, "/api/login", {"code": self.code})
                self.token = login["token"]
                if login.get("consent", {}).get("needed"):
                    # a load code is a script, not a person; it agrees so the gate does not stop it
                    request(self.base, "/api/consent", {"token": self.token, "agree": True})
                s = self.state(wait=False)
                while time.time() < self.stop_at and s.get("phase") != "DONE":
                    s = self.step(s)
                with LOCK:
                    COUNTS["events"] = COUNTS.get("events", 0) + (s.get("phase") == "DONE")
            except Exception as e:  # noqa: BLE001 - a tester that dies is counted and reported, the test goes on
                with LOCK:
                    COUNTS["errors"] += 1
                print(f"[{self.code}] stopped: {e!r}", flush=True)

    def step(self, s):
        ph = s.get("phase")
        if ph == "LOBBY":
            self.act(action="start", set=self.rng.choice(s["sets"]))
            return self.state()
        if ph == "DRAFT":
            d = s.get("draft") or {}
            pack = d.get("pack") or []
            if not pack:
                return self.state()
            if self.draft_think > 0:
                time.sleep(self.draft_think * self.rng.uniform(0.5, 1.5))
            idx = next((i for i, c in enumerate(pack) if c.get("creature")), 0)
            n0 = d.get("pick")
            t0 = time.time()
            self.act(action="pick", index=idx)
            # the pick's wait: until the next pack is on screen, or the draft is over
            s2 = self.state()
            while time.time() < self.stop_at + 120 and s2.get("phase") == "DRAFT" and (
                    (s2.get("draft") or {}).get("pick") == n0 or not (s2.get("draft") or {}).get("pack")):
                s2 = self.state()
            ms = (time.time() - t0) * 1000.0
            rec = {"t": round(time.time(), 3), "tester": self.code, "what": "pick", "wait_ms": round(ms, 1),
                   "bot_turn": True, "phase": "DRAFT", "turn": 0, "answered": f"pick {n0}"}
            with LOCK:
                WAITS.append(ms)
                COUNTS["actions"] += 1
                self.out.write(json.dumps(rec) + "\n")
                self.out.flush()
            return s2
        if ph == "BUILD":
            pool = s["build"]["pool"]
            cols = {}
            for c in pool:
                if not c.get("land"):
                    for ch in c.get("colors", ""):
                        if ch in "WUBRG":
                            cols[ch] = cols.get(ch, 0) + 1
            top = [k for k, _ in sorted(cols.items(), key=lambda x: -x[1])[:2]] or ["G"]
            main = [i for i, c in enumerate(pool) if not c.get("land")
                    and set(ch for ch in c.get("colors", "") if ch in "WUBRG") <= set(top)][:23]
            names = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
            need = 40 - len(main)
            basics = {names[top[0]]: need - need // 2}
            basics[names[top[-1]]] = basics.get(names[top[-1]], 0) + need // 2
            self.act(action="deck", main=main, basics=basics)
            return self.state()
        if ph == "DONE":
            return s
        if not self.actionable(s):
            return self.state()
        if self.think > 0:
            time.sleep(self.think * self.rng.uniform(0.5, 1.5))
            s = self.state(wait=False)
            if not self.actionable(s):
                return s
        t0 = time.time()
        what = self.answer(s)
        return self.wait_turn(t0, what, s)

    def answer(self, s):
        """One action, the way a quick, simple player would: a land and a few spells per main phase, attack with
        everything, block one attacker with each creature that can."""
        g = s.get("game") or {}
        d = s.get("dialog")
        if d:
            q, kind = d["q"], d["kind"]
            a = {"action": "answer", "id": d["id"]}
            if kind == "confirm":
                a["index"] = 0
            elif kind == "choose":
                a["picks"] = list(range(q.get("min", 0))) or ([0] if q.get("max", 0) and q.get("min", 0) else [])
            elif kind == "order":
                a["order"] = list(range(len(q.get("options", []))))
            elif kind in ("damage", "divide"):
                a["amounts"] = [q.get("damage", q.get("amount", 0))]
            elif kind == "sideboard":
                n_main = len(q.get("main", []))
                a["main"] = list(range(n_main))
                if self.keep_board:
                    # the first screen swaps the last main card for the first sideboard card and ticks the keep box; a
                    # later screen keeps what it is shown, so the event's kept deck can be read off every later screen
                    if not q.get("kept") and q.get("side"):
                        a["main"] = a["main"][:-1] + [n_main]
                    a["keep"] = True
            self.act(**a)
            return "dialog:" + kind
        if g.get("gameOver"):
            with LOCK:
                COUNTS["games"] += 1          # games and matches the tester moved past
            m = s.get("match") or {}
            self.nexted.add((m.get("round"), m.get("game")))
            self.act(action="next")
            return "next"
        p = s.get("prompt") or {}
        me = next((x for x in g.get("players", []) if x.get("me")), {})
        msg = p.get("message", "")
        my_main = g.get("activePlayer") == me.get("id") and g.get("phase") in ("MAIN1", "MAIN2")             and not g.get("stack") and msg.startswith("Priority")
        if my_main:
            key = (g.get("turn"), g.get("phase"))
            n = self.tried[key] = self.tried.get(key, 0) + 1
            hand = me.get("hand", [])
            cands = [c for c in hand if c.get("land")][:1] + [c for c in hand if not c.get("land")]
            if n <= min(len(cands), 3):
                self.act(action="card", id=cands[n - 1]["id"])
                return "cast"
        low = msg.lower()
        combat = "select creatures to attack" in low or "select creatures to block" in low
        # the combat prompts restate the declared creatures as they change, so their clicks are keyed on the step alone.
        # Any other prompt is keyed on its text AND the hand's size: a second identical prompt in one phase (two "Discard
        # 2 card(s)" from two Mind Rots) would otherwise find every card already clicked and stall, while the hand stays
        # the same size for as long as one prompt's cards are being chosen.
        key = (g.get("turn"), g.get("phase"), "combat" if combat else (msg, len(me.get("hand", []))))
        done = self.clicked.setdefault(key, set())
        opp = next((x for x in g.get("players", []) if not x.get("me")), {})
        # Forge's combat inputs do not mark the creatures they accept as selectable (a player may click any card), so
        # the candidates are read off the card: an untapped creature, and for an attack one without summoning sickness
        ready = [c for c in me.get("battlefield", []) if c.get("creature") and not c.get("tapped") and c["id"] not in done]
        if "select creatures to attack" in low:
            # attack with every creature that can
            mine = [c for c in ready if not c.get("sick")]
            if mine:
                done.add(mine[0]["id"])
                self.act(action="card", id=mine[0]["id"])
                return "attack"
        if "select creatures to block" in low:
            # one blocker per attacker: an attacker, then one of ours
            attackers = {a["attacker"] for a in g.get("combat", [])}
            theirs = [c for c in opp.get("battlefield", []) if c.get("id") in attackers and c["id"] not in done]
            mine = ready
            if theirs and mine:
                done.add(theirs[0]["id"])
                done.add(mine[0]["id"])
                self.blocked.setdefault(key, []).append((theirs[0]["id"], mine[0]["id"]))
                self.act(action="card", id=theirs[0]["id"])
                self.act(action="card", id=mine[0]["id"])
                return "block"
            # Forge refuses an illegal block (one blocker on a menace attacker) by asking again; a second OK on the
            # same step takes our blockers back, as a person would, so the declaration ends with fewer blocks
            oks = self.block_oks[key] = self.block_oks.get(key, 0) + 1
            if oks > 2 and self.blocked.get(key):
                # the attacker first: clicking a blocker while another attacker is selected moves it there instead
                att, mine_id = self.blocked[key].pop()
                self.act(action="card", id=att)
                self.act(action="card", id=mine_id)
                return "unblock"
        # an enabled OK next (pass, pay automatically, confirm a selection), then a card not yet clicked at this
        # prompt (a discard, a target), then cancel
        if p.get("e1"):
            self.act(action="ok")
            return "ok"
        sel = [c for z in ("hand", "battlefield") for c in me.get(z, []) if c.get("selectable") and c["id"] not in done]
        if sel:
            done.add(sel[0]["id"])
            self.act(action="card", id=sel[0]["id"])
            return "select"
        if p.get("e2"):
            self.act(action="cancel")
            return "cancel"
        return "none"


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--codes", required=True, help="invite codes, comma separated: the pool the testers draw from (a "
                                               "tester whose event is done takes the next)")
    ap.add_argument("--testers", type=int, required=True, help="testers playing at once")
    ap.add_argument("--think", type=float, default=0.0, help="mean seconds a tester thinks before each in-game action")
    ap.add_argument("--draft-think", type=float, default=0.0,
                    help="mean seconds a tester looks at a pack before picking (0: picks the moment it shows)")
    ap.add_argument("--stagger", type=float, default=0.5, help="seconds between one tester starting and the next")
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--out", required=True, help="every wait as a JSON line, appended and flushed")
    ap.add_argument("--every", type=float, default=30, help="seconds between progress summaries")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-board", action="store_true",
                    help="at the first sideboard screen swap one card and tick 'keep this deck for the rest of the "
                         "event'; every later screen keeps what it shows")
    a = ap.parse_args()
    codes = [c.strip() for c in a.codes.split(",") if c.strip()]
    stop_at = time.time() + a.minutes * 60
    with open(a.out, "a", encoding="utf-8") as out:
        out.write(json.dumps({"header": True, "testers": a.testers, "think": a.think, "draft_think": a.draft_think,
                              "stagger": a.stagger, "minutes": a.minutes, "base": a.base, "keep_board": a.keep_board,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        out.flush()
        pool = list(codes)
        testers = [Tester(a.base, pool, out, stop_at, random.Random(a.seed + i), a.think, a.draft_think,
                          a.keep_board)
                   for i in range(a.testers)]
        for t in testers:
            t.start()
            time.sleep(a.stagger)
        print(f"{len(testers)} testers started, {a.minutes} min", flush=True)
        all_waits: list[float] = []
        while any(t.is_alive() for t in testers) and time.time() < stop_at + 150:
            time.sleep(a.every)
            with LOCK:
                w, WAITS[:] = list(WAITS), []
                c = dict(COUNTS)
            all_waits += w
            print(f"{time.strftime('%H:%M:%S')} last {a.every:.0f}s: {len(w)} waits, p50 {pct(w, .5):.0f} ms, "
                  f"p95 {pct(w, .95):.0f} ms, max {max(w) if w else float('nan'):.0f} ms | total actions "
                  f"{c['actions']}, games {c['games']}, events {c.get('events', 0)}, errors {c['errors']}", flush=True)
        print(f"DONE {len(testers)} testers: {len(all_waits)} waits, p50 {pct(all_waits, .5):.0f} ms, p95 "
              f"{pct(all_waits, .95):.0f} ms, p99 {pct(all_waits, .99):.0f} ms, max "
              f"{max(all_waits) if all_waits else float('nan'):.0f} ms, mean {statistics.fmean(all_waits) if all_waits else float('nan'):.0f} ms",
              flush=True)


if __name__ == "__main__":
    main()
