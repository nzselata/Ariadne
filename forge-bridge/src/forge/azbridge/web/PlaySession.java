package forge.azbridge.web;

import forge.LobbyPlayer;
import forge.ai.LobbyPlayerAi;
import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.DeckSection;
import forge.game.GameRules;
import forge.game.GameType;
import forge.game.GameView;
import forge.game.card.CardView;
import forge.game.player.PlayerView;
import forge.game.player.RegisteredPlayer;
import forge.gamemodes.limited.BoosterDraft;
import forge.gamemodes.limited.LimitedPoolType;
import forge.gamemodes.match.HostedMatch;
import forge.gamemodes.match.NextGameDecision;
import forge.gui.GuiBase;
import forge.interfaces.IGameController;
import forge.item.PaperCard;
import forge.model.FModel;
import forge.player.LobbyPlayerHuman;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;

/**
 * One tester's event: a booster draft in a pod with seven of our drafters, a 40-card deck built in the browser, then
 * best-of-three matches against bots of that pod, played by our pilot, with sideboarding between games: one match
 * against each of the seven, for as long as the tester wants. "End event" stops it at any point -- in the draft, the
 * build, or mid-game (that game is conceded and the match ends) -- and everything played so far stays in the log.
 *
 * <p>Everything runs on Forge's own code paths, as Forge's desktop app runs a draft (ForgeHostSmoke's draft mode
 * does the same headless): {@link BoosterDraft} with the human at seat 0 and our drafter and builders on the bot seats
 * (the patched LimitedPlayerAI asks AppDraft), and {@link HostedMatch} with the human's seat run by Forge's human
 * controller through {@link WebGuiGame} and the bot's seat given to our agent by ForgeHost. The session thread
 * (one per tester) walks the event and blocks on the browser between steps.
 *
 * <p>*** A KILLED SERVER RESUMES EVERY SESSION FROM ITS LOG. *** The draft is replayed from its seed and the
 * recorded picks: the packs come from the seeded generator and our drafter picks greedily, so the same picks give
 * the same pod. The deck and every finished match are read back. A match cut off mid-way resumes at its next game:
 * its finished games are put back into Forge's match (the score, and the last game's loser choosing to play or draw)
 * and the tester's deck is their last board. A game cut off mid-way is played again from its start.
 */
final class PlaySession {

    enum Phase { LOBBY, DRAFT, BUILD, MATCH, DONE }

    /**
     * The sets this server drafts, each keyed to its Forge block: the blocks Forge's app offers with our agent on
     * ({@link forge.azbridge.ForgeHost#playableBlock}: every set of the block one the bundle's agent knows). Derived
     * from the bundle, never listed here: each draft format is its own server with its own bundle, and a list written
     * here offers one format's sets on another's server, drafted and piloted by nets that never saw those cards. Read on
     * first use, because Forge's block table is loaded after this class can be.
     */
    private static final class Blocks {
        static final Map<String, String> OF = load();

        private static Map<String, String> load() {
            if (!forge.azbridge.ForgeHost.restrictDrafts()) {
                throw new IllegalStateException("the play server drafts only the sets its agent knows, and this bundle "
                        + "names none (-Daz.cardsets) or the agent is off");
            }
            final Map<String, String> of = new java.util.TreeMap<>();
            for (forge.model.CardBlock b : FModel.getBlocks()) {
                if (b.getSets().size() == 1 && forge.azbridge.ForgeHost.playableBlock(b)
                        && of.put(b.getSets().get(0).getCode(), b.getName()) != null) {
                    throw new IllegalStateException("two Forge blocks draft set " + b.getSets().get(0).getCode());
                }
            }
            if (of.isEmpty()) {
                throw new IllegalStateException("no Forge block drafts the agent's sets");
            }
            return java.util.Collections.unmodifiableMap(of);
        }
    }
    static final String[] BASICS = {"Plains", "Island", "Swamp", "Mountain", "Forest"};
    /** A match against every other seat of the pod at most; the tester may end the event after any of them. */
    static final int ROUNDS = 7;
    /** The bot seat's name in the game: what testers see in prompts and the game log. */
    static final String OPPONENT_NAME = "Ariadne";
    /**
     * The tester's name in the game, the same for every tester: the server never holds who a tester is (an invite
     * code is random, and only whoever sent it knows whose it is), so nothing that names a person reaches a log.
     * A resumed match tells the tester's finished games from the bot's by OPPONENT_NAME, so any other name reads as
     * the tester's.
     */
    static final String TESTER_NAME = "You";

    /** The event's folder name (PlayServer.eventFolder): a code's events are told apart by it. */
    final String id;
    /** The invite code this event was played under. */
    final String code;
    final String tester = TESTER_NAME;
    final PlayLog log;
    final long seed;
    /** This event's number among its code's events (PlayServer.eventFolder), and all of that code's events, this one
     *  included: the browser lists them so the tester can switch between events running at once. */
    volatile int eventNo = 1;
    volatile List<PlaySession> siblings = List.of();
    volatile Phase phase = Phase.LOBBY;
    volatile String set = "";

    /** Bumped on every change the browser should see; a long poll waits for it to move. */
    private long version;

    // draft
    private BoosterDraft draft;
    private volatile List<PaperCard> pack = List.of();
    private volatile int pickNo;
    // read by the browser's state requests while the session thread adds to them: copy-on-write lists
    private final List<PaperCard> pool = new java.util.concurrent.CopyOnWriteArrayList<>();
    private Deck[] botDecks;

    // build and matches
    private Deck deck;
    /**
     * The board the tester chose to keep for the rest of the event (main deck card names; null: none kept). Every later
     * match starts from it instead of the deck as built, because Forge boards only between games and a plan made in
     * one match would otherwise be lost at the next match's game 1. Logged as deck_kept, so a resumed event keeps it.
     */
    private volatile List<String> keptBoard;
    private int[] opponents;
    volatile int round;
    final List<String> results = new java.util.concurrent.CopyOnWriteArrayList<>();
    private volatile HostedMatch match;
    /**
     * Not running: read back from its log for the tester's list only (a restarted server), or unloaded after its tester
     * went quiet (unload). PlayServer resumes it from its log, as a restart does, when its tester comes back. Nothing
     * of a dormant event is in memory but its list entry, and nothing is written to its log while it sleeps.
     */
    volatile boolean dormant;
    /** When the tester last asked for this event (any request: a poll, an action): PlayServer's idle sweep reads it. */
    volatile long lastSeen = System.currentTimeMillis();
    private volatile WebGuiGame gui;
    private volatile int gameNo;
    /** Our seat's recorded decisions in this event, numbering their state files. */
    private final java.util.concurrent.atomic.AtomicInteger decisions = new java.util.concurrent.atomic.AtomicInteger();
    private volatile String lastError = "";
    /** The session thread died on an error. The event stays listed; the tester may resume it (PlayServer.reopen) or
     *  start another, and it holds no place under the server's cap meanwhile. */
    volatile boolean failed;
    /** The tester asked to end the event: the session thread stops at its next step, conceding a game in progress. */
    private volatile boolean ending;
    /** The round whose match the tester conceded (-1: none): it ends as an ended event's match does, and the event
     *  goes on to the next round. Keyed on the round so a concession can never carry over into the next match. */
    private volatile int concededRound = -1;

    /** Thrown on the session thread when the tester ends the event before the matches would have ended it. */
    private static final class EventEnded extends Exception {
        EventEnded() {
            super(null, null, false, false);
        }
    }

    /** What the browser asked the session thread for, in order: a pick, a deck, the next step. */
    private final BlockingQueue<Map<String, Object>> inbox = new LinkedBlockingQueue<>();
    private Thread thread;

    /** Recorded state read back from the log on a restart, consumed as the session thread replays it. */
    private final List<Integer> replayPicks = new ArrayList<>();
    /** The logged pick records, in order: a replayed pick is checked against the pack and card it was made from. */
    private final List<Map<String, Object>> replayPickRecs = new ArrayList<>();
    /** The draft_end the deck was built from (the last before the deck line), when the draft had finished: the pod
     *  is read back from it, not drafted again. */
    private Map<String, Object> replayDraftEnd;
    private Map<String, Object> replayDeck;
    /** The unfinished match the log ends in, resumed at its next game; null when the log ends between matches. */
    private ResumeMatch replayMatch;

    /**
     * A match cut off after some of its games: its round, each finished game's winner as the log names it (the tester,
     * {@link #OPPONENT_NAME}, or "draw"), and the tester's last board (main deck card names; null: the deck as built).
     * A resumed match logs both in its match_begin, so a match cut off twice still resumes where it was.
     */
    private record ResumeMatch(int round, List<String> winners, List<String> board) {
    }

    /** The tester's optional words on why they left an event, trimmed and capped: free text goes into the log as typed,
     *  so the cap keeps a pasted wall of text from swamping it. */
    static String leaveNote(Map<String, Object> body) {
        final String n = Json.str(body, "note", "").strip();
        return n.length() > 300 ? n.substring(0, 300) : n;
    }

    PlaySession(String id, String code, Path dir, long seed) throws java.io.IOException {
        this.id = id;
        this.code = code;
        this.seed = seed;
        this.log = new PlayLog(dir.resolve("log.jsonl"));
    }

    // ------------------------------------------------------------------ version / long poll

    synchronized void changed() {
        version++;
        notifyAll();
    }

    synchronized long awaitChange(long since, long timeoutMs) throws InterruptedException {
        final long until = System.currentTimeMillis() + timeoutMs;
        while (version <= since) {
            final long left = until - System.currentTimeMillis();
            if (left <= 0) {
                break;
            }
            wait(left);
        }
        return version;
    }

    synchronized long version() {
        return version;
    }

    /** Numbers this event's versions past {@code v}: the browser's token moved here from an event at version v, and
     *  its next long poll must see a change at once, not wait out the timeout. */
    synchronized void continueVersionsAfter(long v) {
        version = Math.max(version, v + 1);
        notifyAll();
    }

    // ------------------------------------------------------------------ resume

    /** Reads a session's log back: the set, the picks, the deck and the finished matches. */
    void restore(List<Map<String, Object>> events) {
        int openRound = -1;
        List<String> games = null;
        List<String> board = null;
        for (Map<String, Object> e : events) {
            switch (Json.str(e, "type", "")) {
                case "match_begin" -> {
                    openRound = Json.integer(e, "round", -1);
                    games = names(Json.list(e, "prior_games"));
                    board = e.containsKey("board") ? names(Json.list(e, "board")) : null;
                }
                case "game_end" -> {
                    if (games != null) {
                        games.add(Json.str(e, "winner", "draw"));
                    }
                }
                case "sideboarded" -> {
                    if (games != null) {
                        board = names(Json.list(e, "main"));
                    }
                }
                case "start" -> set = Json.str(e, "set", "");
                case "pick" -> {
                    replayPicks.add(Json.integer(e, "index", 0));
                    replayPickRecs.add(e);
                }
                case "draft_end" -> {
                    // the pool the tester last saw before building: the deck is indices into it. A draft_end written
                    // after the deck (a later replay's) is not that pool.
                    if (replayDeck == null) {
                        replayDraftEnd = e;
                    }
                }
                case "deck" -> replayDeck = e;
                case "deck_kept" -> keptBoard = e.containsKey("main") ? names(Json.list(e, "main")) : null;
                case "match_end" -> {
                    results.add(Json.str(e, "result", ""));
                    games = null;
                    board = null;
                }
                default -> {
                }
            }
        }
        round = results.size();
        if (games != null && !games.isEmpty() && openRound == round) {
            replayMatch = new ResumeMatch(openRound, games, board);
        }
        final int gamesKept = replayMatch == null ? 0 : replayMatch.winners().size();
        log.event("resumed", w -> w.kv("picks", replayPicks.size()).kv("deck", replayDeck != null)
                .kv("matchesDone", results.size()).kv("gamesKept", gamesKept));
        if (!set.isEmpty()) {
            begin();
        }
    }

    /**
     * Reads an UNFINISHED event's log back for the tester's list only (set, results, how far it got), dormant: nothing
     * runs and nothing is written until PlayServer resumes it with {@link #restore}.
     */
    void restoreDormant(List<Map<String, Object>> events) {
        Phase at = Phase.LOBBY;
        for (Map<String, Object> e : events) {
            switch (Json.str(e, "type", "")) {
                case "start" -> {
                    set = Json.str(e, "set", "");
                    at = Phase.DRAFT;
                }
                case "draft_end" -> at = at == Phase.DRAFT ? Phase.BUILD : at;
                case "deck" -> at = Phase.MATCH;
                case "match_end" -> results.add(Json.str(e, "result", ""));
                default -> {
                }
            }
        }
        round = results.size();
        phase = at;
        dormant = true;
    }

    /**
     * Stops this event without a word in its log, for a server freeing an idle event: the log is closed first, so
     * whatever the stopping sets off (a game ended here, its end hook) writes nothing, and the event resumes from its
     * log exactly as after a restart (a game in progress is played again from its start, on its recorded seed). A
     * live game is ended the way Forge ends one (game over, then every pending input released), so its thread leaves
     * rather than waiting on a tester who is gone; a draft or build wait is interrupted.
     */
    void unload() {
        log.close();
        final WebGuiGame g = gui;
        if (g != null) {
            g.abandon();
        }
        final HostedMatch hm = match;
        final forge.game.Game game = hm == null ? null : hm.getGame();
        if (game != null) {
            try {
                if (!game.isGameOver()) {
                    game.setGameOver(forge.game.GameEndReason.Draw);
                }
                for (forge.game.player.Player p : game.getPlayers()) {
                    if (p.getController() instanceof forge.player.PlayerControllerHuman h) {
                        h.getInputQueue().onGameOver(true);
                    }
                }
            } catch (RuntimeException e) {
                System.out.println("[playtest " + id + "] unload: ending the game: " + e);
            }
        }
        final Thread t = thread;
        if (t != null) {
            t.interrupt();
        }
        dormant = true;
        changed();
    }

    /** Reads a FINISHED event's log back, for the tester's list of events: its set and results. Nothing runs. */
    void restoreFinished(List<Map<String, Object>> events) {
        for (Map<String, Object> e : events) {
            switch (Json.str(e, "type", "")) {
                case "start" -> set = Json.str(e, "set", "");
                case "match_end" -> results.add(Json.str(e, "result", ""));
                default -> {
                }
            }
        }
        round = results.size();
        phase = Phase.DONE;
    }

    // ------------------------------------------------------------------ browser actions

    /** Applies one browser action; returns an error message, or null. */
    String act(Map<String, Object> a) {
        final String kind = Json.str(a, "action", "");
        try {
            switch (kind) {
                case "start" -> {
                    if (phase != Phase.LOBBY) {
                        return "the draft has already started";
                    }
                    final String s = Json.str(a, "set", "");
                    if (!Blocks.OF.containsKey(s)) {
                        return "unknown set " + s;
                    }
                    set = s;
                    log.event("start", w -> w.kv("set", s));
                    begin();
                }
                case "pick", "deck", "next" -> inbox.put(a);
                case "endevent" -> {
                    if (phase == Phase.LOBBY || phase == Phase.DONE || ending) {
                        return null;
                    }
                    ending = true;
                    final String why = Json.str(a, "reason", "");
                    final String note = leaveNote(a);
                    log.event("end_event", w -> w.kv("phase", phase.name()).kv("round", round).kv("game", gameNo)
                            .kv("reason", PlayServer.LEAVE_REASONS.contains(why) && !"kept".equals(why) ? why
                                    : "unanswered").kv("note", note));
                    inbox.put(a);
                }
                case "concedematch" -> {
                    final WebGuiGame g0 = gui;
                    final GameView gv0 = g0 == null ? null : g0.getGameView();
                    // a match that is already decided is not conceded: its result stands
                    if (phase != Phase.MATCH || ending || concededRound == round || gv0 == null || gv0.isMatchOver()) {
                        return null;
                    }
                    concededRound = round;
                    log.event("concede_match", w -> w.kv("round", round).kv("game", gameNo));
                }
                case "answer" -> {
                    final WebGuiGame g = gui;
                    if (g == null || !g.answer(Json.integer(a, "id", -1), a)) {
                        return "that question is no longer open";
                    }
                }
                case "card", "player", "ok", "cancel", "mana", "concede" -> {
                    return gameAction(kind, a);
                }
                case "stops" -> setStops(a);
                case "dumpstate" -> {
                    return dumpState();
                }
                case "flag" -> log.event("flag", w -> w.kv("round", round).kv("game", gameNo)
                        .kv("note", Json.str(a, "note", "")).kv("logLine", Json.str(a, "logLine", ""))
                        .kv("turn", Json.integer(a, "turn", -1)));
                default -> {
                    return "unknown action " + kind;
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return "interrupted";
        }
        changed();
        return null;
    }

    /** -Daz.webdev=1 only: the live game written in Forge's game-state format, so Forge's own desktop screen can be
     *  rendered on the same position (ForgeScreenshot) and compared with the browser's. */
    static final boolean WEBDEV = forge.azbridge.AzFlags.on("webdev");
    private int dumps;

    private String dumpState() {
        if (!WEBDEV) {
            return "not available";
        }
        final HostedMatch hm = match;
        final forge.game.Game game = hm == null ? null : hm.getGame();
        if (game == null) {
            return "no game is running";
        }
        final forge.game.GameState gs = new forge.game.GameState();
        gs.initFromGame(game);
        final Path f = log.file().getParent().resolve("states").resolve("state_" + (++dumps) + ".txt");
        try {
            java.nio.file.Files.createDirectories(f.getParent());
            java.nio.file.Files.writeString(f, gs.toString());
        } catch (java.io.IOException e) {
            return "could not write " + f + ": " + e;
        }
        log.event("dumpstate", w -> w.kv("file", f.toString()));
        return null;
    }

    private void setStops(Map<String, Object> a) {
        final WebGuiGame g = gui;
        if (g == null) {
            return;
        }
        // where the tester stops decides where they get priority, so a replay of the game must set them at the same point
        log.event("stops", w -> {
            w.kv("round", round).kv("game", gameNo);
            for (String side : new String[]{"own", "opp"}) {
                if (a.containsKey(side)) {
                    w.key(side).arr();
                    for (Object o : Json.list(a, side)) {
                        w.str(String.valueOf(o));
                    }
                    w.endArr();
                }
            }
        });
        for (String side : new String[]{"own", "opp"}) {
            final java.util.Set<forge.game.phase.PhaseType> s = side.equals("own") ? g.stopsOwn : g.stopsOpp;
            if (a.containsKey(side)) {
                s.clear();
                for (Object o : Json.list(a, side)) {
                    try {
                        s.add(forge.game.phase.PhaseType.valueOf(o.toString()));
                    } catch (IllegalArgumentException ignored) {
                        // an unknown phase name is ignored rather than failing the whole setting
                    }
                }
            }
        }
    }

    /** A click on the board: handed to the human's controller on Forge's GUI thread, as a desktop click is. */
    private String gameAction(String kind, Map<String, Object> a) {
        final WebGuiGame g = gui;
        final IGameController c = g == null ? null : g.getGameController();
        if (c == null) {
            return "no game is running";
        }
        final GameView gv = g.getGameView();
        final long t = System.currentTimeMillis();
        final Runnable r = switch (kind) {
            case "card" -> {
                final CardView cv = findCard(gv, Json.integer(a, "id", -1), g);
                yield cv == null ? null : () -> c.selectCard(cv, null, null);
            }
            case "player" -> {
                final PlayerView pv = findPlayer(gv, Json.integer(a, "id", -1));
                yield pv == null ? null : () -> c.selectPlayer(pv, null);
            }
            case "ok" -> c::selectButtonOk;
            case "cancel" -> c::selectButtonCancel;
            case "mana" -> {
                final byte color = forge.card.MagicColor.fromName(Json.str(a, "color", "C"));
                yield () -> c.useMana(color);
            }
            case "concede" -> c::concede;
            default -> null;
        };
        if (r == null) {
            return "that card or player is not on the board";
        }
        log.event("act", w -> w.kv("kind", kind).kv("id", Json.integer(a, "id", -1)).kv("color", Json.str(a, "color", ""))
                .kv("round", round).kv("game", gameNo).kv("prompt", g.promptMessage)
                .kv("turn", gv == null ? -1 : gv.getTurn()).kv("phase", gv == null || gv.getPhase() == null ? ""
                        : gv.getPhase().name()));
        GuiBase.getInterface().invokeInEdtLater(r);
        changed();
        return null;
    }

    static CardView findCard(GameView gv, int id, WebGuiGame g) {
        if (gv == null) {
            return null;
        }
        for (PlayerView pv : gv.getPlayers()) {
            for (forge.game.zone.ZoneType z : forge.game.zone.ZoneType.values()) {
                final Iterable<CardView> cs = pv.getCards(z);
                if (cs == null) {
                    continue;
                }
                for (CardView cv : cs) {
                    if (cv.getId() == id) {
                        // only a card the human could have clicked: one they may see, or one in a public place
                        return ViewJson.visible(cv, g) || z == forge.game.zone.ZoneType.Battlefield ? cv : null;
                    }
                }
            }
        }
        for (forge.game.spellability.StackItemView si : gv.getStack()) {
            if (si.getSourceCard() != null && si.getSourceCard().getId() == id) {
                return si.getSourceCard();
            }
        }
        return null;
    }

    static PlayerView findPlayer(GameView gv, int id) {
        if (gv == null) {
            return null;
        }
        for (PlayerView pv : gv.getPlayers()) {
            if (pv.getId() == id) {
                return pv;
            }
        }
        return null;
    }

    // ------------------------------------------------------------------ the event, on the session thread

    private synchronized void begin() {
        if (thread != null) {
            return;
        }
        thread = new Thread(this::run, "playtest-" + id);
        thread.setDaemon(true);
        thread.start();
    }

    void stop() {
        final Thread t = thread;
        final WebGuiGame g = gui;
        if (g != null) {
            g.abandon();
        }
        if (t != null) {
            t.interrupt();
        }
        log.close();
    }

    private void run() {
        try {
            draft();
            build();
            for (; round < ROUNDS && !ending; round++) {
                playMatch(round);
            }
        } catch (EventEnded e) {
            // the tester ended the event before the matches: what was drafted and built is already in the log
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return;
        } catch (Throwable t) {
            // what the tester reads; the exception itself goes to the log and the server's output
            lastError = "This event stopped on a server error (" + t.getClass().getSimpleName() + "). Everything so far "
                    + "is saved: resume it, or start a new draft and come back to it later.";
            failed = true;
            log.event("error", w -> w.kv("error", String.valueOf(t)));
            System.out.println("[playtest " + id + "] FAILED: " + t);
            t.printStackTrace(System.out);
            changed();
            return;
        }
        phase = Phase.DONE;
        log.event("done", w -> {
            w.kv("ended_by_tester", ending);
            w.key("results").arr();
            for (String r : results) {
                w.str(r);
            }
            w.endArr();
        });
        changed();
    }

    private void draft() throws InterruptedException, EventEnded {
        phase = Phase.DRAFT;
        if (replayDraftEnd != null) {
            restoreDraft(replayDraftEnd);
            replayDraftEnd = null;
            seatOrder();
            return;
        }
        // The pod is a function of the seed and the human's picks: the packs come from this thread's generator and our
        // drafter is greedy. That is what lets a restarted server replay a half-finished draft.
        forge.util.MyRandom.setRandom(new java.util.Random(seed));
        final forge.model.CardBlock block = FModel.getBlocks().get(Blocks.OF.get(set));
        final String[] codes = new String[block.getCntBoostersDraft()];
        java.util.Arrays.fill(codes, block.getSets().get(0).getCode());
        draft = BoosterDraft.createDraft(LimitedPoolType.Block, block, codes);
        log.event("draft_begin", w -> w.kv("set", set).kv("block", block.getName()).kv("seed", seed));
        // the bots pick on this draft's own worker while the tester looks at their pack (BoosterDraft.azBotWorker): one
        // thread for the whole draft, because our drafter keeps each draft's state on the thread that picks
        final java.util.concurrent.ExecutorService bots = java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
            final Thread t = new Thread(r, "draft-bots-" + id);
            t.setDaemon(true);
            return t;
        });
        draft.azBotWorker(bots);
        try {
            draftPicks();
        } finally {
            bots.shutdownNow();
        }
    }

    /** The draft's picks to its end (the tester's here, the bots' through BoosterDraft), then the decks and the log. */
    private void draftPicks() throws InterruptedException, EventEnded {
        int replayed = 0;
        while (draft.hasNextChoice()) {
            final CardPool p = draft.nextChoice();
            if (p == null || p.isEmpty()) {
                break;
            }
            final List<PaperCard> flat = new ArrayList<>(p.toFlatList());
            pack = flat;
            pickNo++;
            changed();
            final int index;
            final boolean replay = replayed < replayPicks.size();
            if (replay) {
                index = replayPicks.get(replayed++);
            } else {
                index = awaitIndex("pick", flat.size());
            }
            final PaperCard chosen = flat.get(index);
            if (replay) {
                checkReplay(replayed - 1, flat, chosen);
            }
            if (!replay) {
                final int pn = pickNo;
                log.event("pick", w -> {
                    w.kv("pick", pn).kv("index", index).kv("card", chosen.getName()).key("pack").arr();
                    for (PaperCard c : flat) {
                        w.str(c.getName());
                    }
                    w.endArr();
                });
            }
            draft.setChoice(chosen, DeckSection.Sideboard);
            pool.add(chosen);
        }
        pack = List.of();
        botDecks = draft.getComputerDecks();
        log.event("draft_end", w -> {
            w.key("pool").arr();
            for (PaperCard c : pool) {
                w.str(c.getName());
            }
            w.endArr().key("bots").arr();
            for (Deck d : botDecks) {
                w.obj().kv("name", d.getName()).key("main").arr();
                for (Map.Entry<PaperCard, Integer> e : d.getMain()) {
                    w.str(e.getValue() + " " + e.getKey().getName());
                }
                w.endArr().key("side").arr();
                if (d.has(DeckSection.Sideboard)) {
                    for (Map.Entry<PaperCard, Integer> e : d.get(DeckSection.Sideboard)) {
                        w.str(e.getValue() + " " + e.getKey().getName());
                    }
                }
                w.endArr().endObj();
            }
            w.endArr();
        });
        seatOrder();
    }

    /** The pod's other seats in an order fixed by the seed, so a resumed event meets the same opponents in turn. */
    private void seatOrder() {
        final List<Integer> seats = new ArrayList<>(List.of(1, 2, 3, 4, 5, 6, 7));
        java.util.Collections.shuffle(seats, new java.util.Random(seed ^ 0x5eed));
        opponents = seats.stream().mapToInt(Integer::intValue).toArray();
    }

    /**
     * A finished draft read back from its draft_end line: the tester's pool in pick order (the deck is replayed as
     * indices into it) and the bots' decks. Drafting it again would reproduce it only if every bot decided exactly as
     * it did then, which a changed drafter net, or any state the bots shared with another draft, breaks -- and a
     * replay that drifts hands the tester a pool and a deck they never had, without an error. A log from before the
     * bots' sideboards were recorded restores their main decks only, so those bots have nothing to board from.
     */
    private void restoreDraft(Map<String, Object> end) {
        final forge.model.CardBlock block = FModel.getBlocks().get(Blocks.OF.get(set));
        final String code = block.getSets().get(0).getCode();
        for (Object o : Json.list(end, "pool")) {
            pool.add(card(String.valueOf(o), code));
        }
        final List<Object> bots = Json.list(end, "bots");
        botDecks = new Deck[bots.size()];
        for (int i = 0; i < bots.size(); i++) {
            @SuppressWarnings("unchecked")
            final Map<String, Object> b = (Map<String, Object>) bots.get(i);
            final Deck d = new Deck(Json.str(b, "name", ""));
            addCounted(d.getMain(), Json.list(b, "main"), code);
            if (b.containsKey("side")) {
                addCounted(d.getOrCreate(DeckSection.Sideboard), Json.list(b, "side"), code);
            }
            botDecks[i] = d;
        }
        pickNo = replayPicks.size();
        log.event("draft_restored", w -> w.kv("pool", pool.size()).kv("bots", botDecks.length)
                .kv("bot_sideboards", !bots.isEmpty() && ((Map<?, ?>) bots.get(0)).containsKey("side")));
    }

    /** Entries written as "count name". */
    private static void addCounted(CardPool into, List<Object> entries, String code) {
        for (Object o : entries) {
            final String s = String.valueOf(o);
            final int sp = s.indexOf(' ');
            into.add(card(s.substring(sp + 1), code), Integer.parseInt(s.substring(0, sp)));
        }
    }

    /** A card by name, in the draft's set when it has one (basics included), else its default printing. */
    private static PaperCard card(String name, String code) {
        PaperCard c = FModel.getMagicDb().getCommonCards().getCard(name, code);
        if (c == null) {
            c = FModel.getMagicDb().getCommonCards().getCard(name);
        }
        if (c == null) {
            throw new IllegalStateException("the log names a card Forge does not have: " + name);
        }
        return c;
    }

    /**
     * Is a replayed pick the pick that was logged? Checked on the pack's cards and the card taken. A mismatch means the
     * bots did not decide as they did then, so the tester's picks from here on land on other cards: it is logged and
     * printed, and the event goes on with the pool as replayed.
     */
    private void checkReplay(int i, List<PaperCard> flat, PaperCard chosen) {
        if (i < 0 || i >= replayPickRecs.size()) {
            return;
        }
        final Map<String, Object> rec = replayPickRecs.get(i);
        final List<String> now = flat.stream().map(PaperCard::getName).toList();
        final List<String> then = Json.list(rec, "pack").stream().map(String::valueOf).toList();
        final String card = Json.str(rec, "card", "");
        if (now.equals(then) && card.equals(chosen.getName())) {
            return;
        }
        System.out.println("[playtest " + id + "] REPLAY MISMATCH at pick " + (i + 1) + ": logged " + card + ", replayed "
                + chosen.getName());
        log.event("replay_mismatch", w -> w.kv("pick", i + 1).kv("logged_card", card).kv("replayed_card",
                chosen.getName()).kv("same_pack", now.equals(then)));
    }

    /** Waits for the browser's next {@code kind} action and returns its index, refusing out-of-range answers. */
    private int awaitIndex(String kind, int size) throws InterruptedException, EventEnded {
        while (true) {
            final Map<String, Object> a = inbox.take();
            if (ending) {
                throw new EventEnded();
            }
            if (kind.equals(Json.str(a, "action", ""))) {
                final int i = Json.integer(a, "index", -1);
                if (i >= 0 && i < size) {
                    return i;
                }
            }
        }
    }

    private void build() throws InterruptedException, EventEnded {
        phase = Phase.BUILD;
        changed();
        while (deck == null) {
            final Map<String, Object> a = replayDeck != null ? replayDeck : inbox.take();
            final boolean replay = a == replayDeck;
            replayDeck = null;
            if (ending) {
                throw new EventEnded();
            }
            if (!replay && !"deck".equals(Json.str(a, "action", ""))) {
                continue;
            }
            final Deck d = deckFrom(a);
            if (d == null) {
                lastError = "a deck needs at least 40 cards, all from your pool";
                changed();
                continue;
            }
            lastError = "";
            deck = d;
            if (replay && a.containsKey("cards")) {
                final List<String> now = new ArrayList<>();
                for (Map.Entry<PaperCard, Integer> e : d.getMain()) {
                    now.add(e.getValue() + " " + e.getKey().getName());
                }
                final List<String> then = Json.list(a, "cards").stream().map(String::valueOf).toList();
                if (!new java.util.HashSet<>(now).equals(new java.util.HashSet<>(then))) {
                    System.out.println("[playtest " + id + "] REPLAY MISMATCH: the deck replayed as other cards");
                    log.event("replay_mismatch", w -> w.kv("deck", true));
                }
            }
            if (!replay) {
                log.event("deck", w -> {
                    w.key("main").arr();
                    for (Object o : Json.list(a, "main")) {
                        w.num(((Number) o).intValue());
                    }
                    w.endArr().key("basics").obj();
                    final Object b = a.get("basics");
                    if (b instanceof Map<?, ?> m) {
                        for (Map.Entry<?, ?> e : m.entrySet()) {
                            w.kv(String.valueOf(e.getKey()), ((Number) e.getValue()).longValue());
                        }
                    }
                    w.endObj().key("cards").arr();
                    for (Map.Entry<PaperCard, Integer> e : d.getMain()) {
                        w.str(e.getValue() + " " + e.getKey().getName());
                    }
                    w.endArr();
                });
            }
        }
    }

    /** The human's deck from pool indices plus basic land counts; null if it is not a legal limited deck. */
    private Deck deckFrom(Map<String, Object> a) {
        final Deck d = new Deck("Your draft deck");
        final java.util.Set<Integer> used = new java.util.HashSet<>();
        for (Object o : Json.list(a, "main")) {
            if (!(o instanceof Number n)) {
                return null;
            }
            final int i = n.intValue();
            if (i < 0 || i >= pool.size() || !used.add(i)) {
                return null;
            }
            d.getMain().add(pool.get(i));
        }
        final CardPool side = d.getOrCreate(DeckSection.Sideboard);
        for (int i = 0; i < pool.size(); i++) {
            if (!used.contains(i)) {
                side.add(pool.get(i));
            }
        }
        final Object b = a.get("basics");
        for (String basic : BASICS) {
            final PaperCard land = basicLand(basic);
            final int n = b instanceof Map<?, ?> m && m.get(basic) instanceof Number x ? Math.max(0, x.intValue()) : 0;
            if (n > 0) {
                d.getMain().add(land, n);
            }
            side.add(land, 10);                                    // basics to board in between games
        }
        return d.getMain().countAll() >= 40 ? d : null;
    }

    private PaperCard basicLand(String name) {
        final PaperCard inSet = FModel.getMagicDb().getCommonCards().getCard(name, set);
        return inSet != null ? inSet : FModel.getMagicDb().getCommonCards().getCard(name);
    }

    private void playMatch(int r) throws InterruptedException {
        phase = Phase.MATCH;
        final ResumeMatch rm = replayMatch != null && replayMatch.round() == r ? replayMatch : null;
        replayMatch = null;
        gameNo = rm == null ? 0 : rm.winners().size();
        final int seat = opponents[r];
        final Deck bot = botDecks[seat - 1];
        log.event("match_begin", w -> {
            w.kv("round", r).kv("opponent_seat", seat).kv("opponent_deck", bot.getName());
            if (rm != null) {
                w.key("prior_games").arr();
                for (String g : rm.winners()) {
                    w.str(g);
                }
                w.endArr();
                if (rm.board() != null) {
                    w.key("board").arr();
                    for (String n : rm.board()) {
                        w.str(n);
                    }
                    w.endArr();
                }
            }
        });
        // a resumed match's own last board, else the board kept for the event, else the deck as built
        final List<String> kept = keptBoard;
        final RegisteredPlayer human = new RegisteredPlayer(rm != null && rm.board() != null ? boarded(rm.board())
                : kept != null ? boarded(kept) : new Deck(deck));
        human.setPlayer(new LobbyPlayerHuman(tester));
        final RegisteredPlayer ai = new RegisteredPlayer(new Deck(bot));
        ai.setPlayer(new LobbyPlayerAi(OPPONENT_NAME, null));
        final List<LobbyPlayer> prior = new ArrayList<>();
        if (rm != null) {
            int ours = 0, theirs = 0;
            for (String g : rm.winners()) {
                final boolean draw = "draw".equals(g);
                final boolean bots = OPPONENT_NAME.equals(g);
                prior.add(draw ? null : bots ? ai.getPlayer() : human.getPlayer());
                ours += draw || bots ? 0 : 1;
                theirs += bots ? 1 : 0;
            }
            // cut off after its deciding game, before the tester closed it: the match ends as its games decided it
            if (ours >= 2 || theirs >= 2) {
                final boolean won = ours >= 2;
                final int gw = ours, gp = rm.winners().size();
                final String res = (won ? "W" : "L") + " vs " + OPPONENT_NAME + " (seat " + seat + ")";
                results.add(res);
                log.event("match_end", w -> w.kv("round", r).kv("result", res).kv("won", won)
                        .kv("ended_by_tester", false).kv("conceded_by_tester", false).kv("games_won", gw)
                        .kv("games_played", gp));
                changed();
                return;
            }
        }
        final GameRules rules = new GameRules(GameType.Draft);
        rules.setGamesPerMatch(3);
        final WebGuiGame g = new WebGuiGame(this);
        final HostedMatch hm = new HostedMatch();
        if (rm != null) {
            hm.azSetPriorGames(prior);
        }
        // Every game's deal goes into the log as it is dealt (forge.azbridge.Deal), so the same deal can be replayed
        // with our pilot in the tester's seat. A deal is recorded before the game's start hook counts it, so it
        // belongs to game gameNo + 1.
        hm.azRecordDeals(new forge.azbridge.Deal.Recorder() {
            @Override
            public void first(String role) {
                final int gn = gameNo + 1;
                log.event("deal", w -> w.kv("round", r).kv("game", gn).kv("what", "first").kv("role", role));
            }

            @Override
            public void library(String role, int mulligan, List<String> topToBottom) {
                final int gn = gameNo + 1;
                log.event("deal", w -> {
                    w.kv("round", r).kv("game", gn).kv("what", "library").kv("role", role).kv("mulligan", mulligan);
                    w.key("cards").arr();
                    for (String c : topToBottom) {
                        w.str(c);
                    }
                    w.endArr();
                });
            }

            @Override
            public void sideboard(String role, List<String> sorted) {
                final int gn = gameNo + 1;
                log.event("deal", w -> {
                    w.kv("round", r).kv("game", gn).kv("what", "sideboard").kv("role", role);
                    w.key("cards").arr();
                    for (String c : sorted) {
                        w.str(c);
                    }
                    w.endArr();
                });
            }

            /**
             * Our seat's decisions in this match ({@link forge.azbridge.DecisionRecord}): each into the event's log as a
             * "bot_decision" line -- turn, phase, kind, options, pick and the searches' notes -- with the whole game
             * before it as a state file beside the log (states/), the file tools/state_probe applies. A question about
             * a tester's game is then answered from its own folder, never by rebuilding or replaying it.
             */
            @Override
            public forge.azbridge.DecisionRecord decisions() {
                return (game, kind, prompt, options, pick, notes, stateBefore) -> {
                    final int gn = gameNo;
                    final int turn = game.getPhaseHandler().getTurn();
                    final String phase = String.valueOf(game.getPhaseHandler().getPhase());
                    String file = "";
                    if (stateBefore != null) {
                        file = String.format("states/r%dg%d_t%03d_%05d.txt", r, gn, turn, decisions.incrementAndGet());
                        try {
                            final Path f = log.file().getParent().resolve(file);
                            java.nio.file.Files.createDirectories(f.getParent());
                            java.nio.file.Files.write(f, stateBefore.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                        } catch (java.io.IOException e) {
                            file = "could not write: " + e;
                        }
                    }
                    final String st = file;
                    log.event("bot_decision", w -> {
                        w.kv("round", r).kv("game", gn).kv("turn", turn).kv("phase", phase).kv("kind", kind)
                                .kv("prompt", prompt == null ? "" : prompt);
                        w.key("options").arr();
                        for (String o : options) {
                            w.str(o);
                        }
                        w.endArr();
                        w.kv("pick", pick);
                        w.key("notes").arr();
                        for (String n : notes) {
                            w.str(n);
                        }
                        w.endArr();
                        w.kv("state", st);
                    });
                };
            }

            /** A function of the event's seed, the round and the game, so a replay of the event derives the same one. */
            @Override
            public Long gameSeed() {
                final int gn = gameNo + 1;
                final long s = seed ^ (0x9E3779B97F4A7C15L * (r * 16L + gn));
                log.event("game_seed", w -> w.kv("round", r).kv("game", gn).kv("seed", s));
                return s;
            }
        }, p -> OPPONENT_NAME.equals(p.getName()) ? "bot" : "tester");
        final java.util.concurrent.CountDownLatch over = new java.util.concurrent.CountDownLatch(1);
        hm.setOnMatchOver(over::countDown);
        hm.setStartGameHook(() -> {
            gameNo++;
            final int gn = gameNo;
            log.event("game_begin", w -> w.kv("round", r).kv("game", gn));
            changed();
        });
        hm.setEndGameHook(() -> logGameEnd(hm, r));
        gui = g;
        match = hm;
        changed();
        GuiBase.getInterface().invokeInEdtAndWait(() -> hm.startMatch(rules, null, List.of(human, ai),
                Map.of(human, g), null));
        // the browser ends the match by pressing "next" once it is over (Forge's own "quit" after a match). Ending the
        // event concedes a game in progress, then quits at its game-over screen: Forge's quit ends a match that is not
        // decided, as its desktop "quit match" does.
        boolean conceded = false, quit = false;
        while (over.getCount() > 0) {
            final Map<String, Object> a = inbox.poll(500, java.util.concurrent.TimeUnit.MILLISECONDS);
            final IGameController c = g.getGameController();
            final GameView gv = g.getGameView();
            if (ending || concededRound == r) {
                // an open dialog (a choice mid-game, sideboarding before the next game) holds Forge's thread: it gets
                // Forge's "no choice", so the game can reach the concession and the match its quit
                g.abandon();
                if (c == null || gv == null || quit) {
                    continue;
                }
                if (!gv.isGameOver()) {
                    if (!conceded) {
                        conceded = true;
                        GuiBase.getInterface().invokeInEdtLater(c::concede);
                    }
                    continue;
                }
                quit = true;
                GuiBase.getInterface().invokeInEdtLater(() -> c.nextGameDecision(NextGameDecision.QUIT));
                continue;
            }
            if (a == null || !"next".equals(Json.str(a, "action", ""))) {
                continue;
            }
            if (c == null || gv == null || !gv.isGameOver()) {
                continue;
            }
            final NextGameDecision d = gv.isMatchOver() ? NextGameDecision.QUIT : NextGameDecision.CONTINUE;
            GuiBase.getInterface().invokeInEdtLater(() -> c.nextGameDecision(d));
        }
        final forge.game.Match m = hm.getMatch();
        final boolean won = m != null && m.isWonBy(human.getPlayer());
        final boolean cut = ending;
        final boolean gaveUp = !cut && concededRound == r;
        final String res = (won ? "W" : "L") + " vs " + OPPONENT_NAME + " (seat " + seat + ")"
                + (cut ? ", event ended" : gaveUp ? ", conceded" : "");
        results.add(res);
        log.event("match_end", w -> w.kv("round", r).kv("result", res).kv("won", won).kv("ended_by_tester", cut)
                .kv("conceded_by_tester", gaveUp)
                .kv("games_won", m == null ? -1 : m.getGamesWonBy(human.getPlayer()))
                .kv("games_played", m == null ? -1 : m.getOutcomes().size()));
        gui = null;
        match = null;
        changed();
    }

    private static List<String> names(List<Object> xs) {
        final List<String> out = new ArrayList<>();
        for (Object o : xs) {
            out.add(String.valueOf(o));
        }
        return out;
    }

    /** Whether the tester has kept a board for the rest of the event (the sideboard screen opens with its box ticked). */
    boolean keepsBoard() {
        return keptBoard != null;
    }

    /** Keeps {@code main} (card names) as the deck every later match starts from; null goes back to the deck as built. */
    void keepBoard(List<String> main) {
        final List<String> next = main == null ? null : List.copyOf(main);
        if (java.util.Objects.equals(next, keptBoard)) {
            return;                                                 // unchanged: the log holds it already
        }
        keptBoard = next;
        log.event("deck_kept", w -> {
            if (main != null) {
                w.key("main").arr();
                for (String n : main) {
                    w.str(n);
                }
                w.endArr();
            }
        });
    }

    /**
     * The built deck with its main deck made the tester's last board, as Forge boards in place between games: each
     * named card taken from the main deck and sideboard, the rest the sideboard. The deck as built when a name is not
     * there to take (logged as a replay mismatch).
     */
    private Deck boarded(List<String> main) {
        final Deck d = new Deck(deck);
        final CardPool side = d.getOrCreate(DeckSection.Sideboard);
        final List<PaperCard> all = new ArrayList<>(d.getMain().toFlatList());
        all.addAll(side.toFlatList());
        final List<PaperCard> picked = new ArrayList<>();
        for (String n : main) {
            PaperCard hit = null;
            for (PaperCard p : all) {
                if (p.getName().equals(n)) {
                    hit = p;
                    break;
                }
            }
            if (hit == null) {
                System.out.println("[playtest " + id + "] REPLAY MISMATCH: the board names " + n + ", not in the pool");
                log.event("replay_mismatch", w -> w.kv("board", n));
                return new Deck(deck);
            }
            all.remove(hit);
            picked.add(hit);
        }
        d.getMain().clear();
        for (PaperCard p : picked) {
            d.getMain().add(p);
        }
        side.clear();
        for (PaperCard p : all) {
            side.add(p);
        }
        return d;
    }

    /** One finished game: who won, on which turn, and the whole public game log (what a flagged move refers to). */
    private void logGameEnd(HostedMatch hm, int r) {
        final forge.game.Game game = hm.getGame();
        if (game == null) {
            return;
        }
        final forge.game.GameOutcome o = game.getOutcome();
        final int gn = gameNo;
        log.event("game_end", w -> {
            w.kv("round", r).kv("game", gn).kv("turns", game.getPhaseHandler().getTurn())
                    .kv("winner", o == null || o.isDraw() || o.getWinningLobbyPlayer() == null ? "draw"
                            : o.getWinningLobbyPlayer().getName())
                    .kv("reason", o == null || o.getWinCondition() == null ? "" : o.getWinCondition().name())
                    // draws another thread made on a recorded game's generator, this JVM so far (kept off the game)
                    .kv("foreign_rng_draws", forge.util.MyRandom.CountingRandom.FOREIGN.get());
            w.key("log").arr();
            for (forge.game.GameLogEntry e : game.getGameLog().getAllEntries()) {
                w.str(e.message());
            }
            w.endArr();
        });
        changed();
    }

    // ------------------------------------------------------------------ the browser's view

    String state() {
        final Json.W w = new Json.W().obj().kv("v", version()).kv("phase", phase.name()).kv("set", set)
                .kv("tester", tester).kv("error", lastError).kv("event", id).kv("failed", failed);
        w.key("events").arr();
        for (PlaySession e : siblings) {
            final long wins = e.results.stream().filter(x -> x.startsWith("W")).count();
            w.obj().kv("id", e.id).kv("n", e.eventNo).kv("set", e.set).kv("phase", e.phase.name())
                    .kv("round", e.round).kv("rounds", ROUNDS).kv("wins", wins).kv("played", e.results.size())
                    .kv("failed", e.failed).endObj();
        }
        w.endArr();
        w.key("sets").arr();
        for (String s : Blocks.OF.keySet()) {
            w.str(s);
        }
        w.endArr();
        if (phase == Phase.DRAFT) {
            w.key("draft").obj().kv("pick", pickNo).key("pack").arr();
            for (PaperCard c : pack) {
                ViewJson.paper(w, c);
            }
            w.endArr().key("pool").arr();
            for (PaperCard c : pool) {
                ViewJson.paper(w, c);
            }
            w.endArr().endObj();
        }
        if (phase == Phase.BUILD) {
            w.key("build").obj().key("pool").arr();
            for (PaperCard c : pool) {
                ViewJson.paper(w, c);
            }
            w.endArr().key("basics").arr();
            for (String b : BASICS) {
                w.str(b);
            }
            w.endArr().endObj();
        }
        w.key("match").obj().kv("round", round).kv("rounds", ROUNDS).kv("game", gameNo).key("results").arr();
        for (String r : results) {
            w.str(r);
        }
        w.endArr().endObj();
        final WebGuiGame g = gui;
        if (g != null) {
            final GameView gv = g.getGameView();
            if (gv != null) {
                w.key("game");
                ViewJson.game(w, gv, g);
                w.kv("matchOver", gv.isMatchOver());
            }
            w.key("prompt").obj().kv("message", g.promptMessage).kv("b1", g.button1).kv("b2", g.button2)
                    .kv("e1", g.enable1).kv("e2", g.enable2).kv("live", g.awaitingInput()).endObj();
            final WebGuiGame.Dialog d = g.dialog();
            if (d != null) {
                w.key("dialog").obj().kv("id", d.id).kv("kind", d.kind).key("q").raw(d.payload).endObj();
            }
            w.key("notices").arr();
            synchronized (g.notices) {
                for (String n : g.notices) {
                    w.str(n);
                }
                g.notices.clear();
            }
            w.endArr();
            w.key("stops").obj().key("own").arr();
            for (forge.game.phase.PhaseType p : g.stopsOwn) {
                w.str(p.name());
            }
            w.endArr().key("opp").arr();
            for (forge.game.phase.PhaseType p : g.stopsOpp) {
                w.str(p.name());
            }
            w.endArr().endObj();
        }
        return w.endObj().toString();
    }
}
