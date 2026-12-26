package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.ai.simulation.GameSimulator;
import forge.ai.simulation.GameStateEvaluator;
import forge.ai.simulation.GameStateEvaluator.Score;
import forge.ai.simulation.SimulationController;
import forge.ai.simulation.SpellAbilityPicker;
import forge.deck.CardPool;
import forge.deck.Deck;
import forge.deck.io.DeckSerializer;
import forge.game.Game;
import forge.game.GameRules;
import forge.game.GameType;
import forge.game.Match;
import forge.game.card.Card;
import forge.game.phase.PhaseType;
import forge.ai.PlayerControllerAi;
import forge.game.player.Player;
import forge.game.player.RegisteredPlayer;
import forge.game.spellability.AbilityManaPart;
import forge.game.event.GameEventCardChangeZone;
import forge.game.event.GameEventShuffle;
import forge.game.event.GameEventTurnBegan;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;

import java.io.File;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.Set;

/**
 * Owns one live Forge {@link Game}: its match, its game thread and the per-game trackers (draws,
 * library knowledge). Forge's own turn loop has no notion of "pause and wait for an external
 * answer", so the game thread blocks inside {@code ExternalController.waitForChoice} and the
 * harness answers through this session.
 */
public final class GameSession {
    /** The games a session created (not copies of them), held weakly: diagnostics tell live play from lookahead. */
    private static final java.util.Set<Game> LIVE_GAMES = java.util.Collections.synchronizedSet(
            java.util.Collections.newSetFromMap(new java.util.WeakHashMap<>()));

    public static boolean isLiveGame(Game g) {
        return g != null && LIVE_GAMES.contains(g);
    }

    /** The games whose session has closed (held weakly): a thread still playing one writes lines nobody's label reads. */
    private static final java.util.Set<Game> CLOSED_GAMES = java.util.Collections.synchronizedSet(
            java.util.Collections.newSetFromMap(new java.util.WeakHashMap<>()));

    public static boolean isClosedGame(Game g) {
        return g != null && CLOSED_GAMES.contains(g);
    }


    private final String id;
    private final ExternalLobbyPlayer lobby0;
    private final ExternalLobbyPlayer lobby1;
    private final Object sessionLock = new Object();







    private Deck deck0;
    private Deck deck1;
    /** -Daz.oppnet with a field per format: this game's, resolved from its deck paths and bound by its game thread. */
    private OppNetEstimate.Field oppField;
    private Game game;
    private Match match;
    private final DrawTracker drawTracker = new DrawTracker();
    /** The clear trick spots each player of this game passed (TrickSpots), or null when trick reading is off. */
    private TrickSpots trickSpots;

    TrickSpots trickSpots() {
        return trickSpots;
    }
    private final LibraryKnowledge libKnowledge = new LibraryKnowledge();

    /**
     * Who is on the play, captured from the game-started event.
     *
     * <p>*** Game.getStartingPlayer() IS NULL DURING THE MULLIGAN. *** GameAction.startGame calls
     * setStartingPlayer AFTER MulliganService.perform (GameAction.java:2351 then :2372), so every
     * mulligan decision asking who is on the play got null -- and the previous derivation, off
     * getPhaseHandler().getPlayerTurn(), got nothing either because turns have not begun:
     * mull_on_play was 0 on every mulligan row, an input the net trains on that never carried a
     * bit, while which seat is on the draw matters in this format.
     *
     * <p>GameEventGameStarted fires BEFORE the mulligan and carries the first player, so the event
     * bus is the one place the answer exists at the time the question is asked.
     */
    private volatile forge.game.player.PlayerView startingPlayerView;

    /** True once the game-started event has named this player as going first. */
    boolean isOnPlay(forge.game.player.Player p) {
        final forge.game.player.PlayerView v = startingPlayerView;
        return v != null && p != null && v.equals(p.getView());
    }

    private final Object startedSubscriber = new Object() {
        @com.google.common.eventbus.Subscribe
        public void onGameStarted(forge.game.event.GameEventGameStarted e) {
            // The event carries a VIEW, not a Player -- as GameEventCardChangeZone does, and for
            // the same reason LibraryKnowledge keys its map by view.
            startingPlayerView = e.firstTurn();
            applySlotLibraries();
            if (game != null) {
                for (int s = 0; s < Math.min(2, game.getPlayers().size()); s++) {
                    recordShuffle(s);                  // the opening library, as the deal will take it
                }
                shufflesStarted = true;
            }
            if (fpEvents != null && game != null) {
                // -Daz.fplog: every card's trait counts at setup, so a replay that differs can say whether a trait
                // was never CREATED (setup differs) or was created and did not FIRE (setup equal).
                final StringBuilder sb = new StringBuilder("setup");
                for (forge.game.player.Player p : game.getPlayers()) {
                    int tr = 0, st = 0, re = 0, sa = 0;
                    for (forge.game.card.Card c : p.getAllCards()) {
                        tr += c.getTriggers().size();
                        st += c.getStaticAbilities().size();
                        re += c.getReplacementEffects().size();
                        sa += c.getSpellAbilities().size();
                    }
                    sb.append(" | T").append(tr).append(" S").append(st).append(" R").append(re).append(" A").append(sa);
                }
                synchronized (turnHash) {
                    fpEvents.add(0, sb.toString());
                }
            }
        }

        /** A shuffle before turn 1 is a mulligan's: the library the next hand is drawn from. */
        @com.google.common.eventbus.Subscribe
        public void onShuffle(GameEventShuffle e) {
            if (shufflesStarted && turnNumber() < 1) {
                final int s = seatOf(e.player());
                if (s == 0 || s == 1) {
                    recordShuffle(s);
                }
            }
        }
    };

    // ------------------------------------------------------------------ slot-held libraries

    /**
     * SLOT-HELD LIBRARIES: every library order is a function of (game seed, seat, the deck's SLOT list), so
     * a deck with ONE card substituted in place replays with the new card exactly where the old one was and every
     * other card where it was -- the paired game is identical until a changed card is seen. That is what makes a
     * build or draft rollout's one-card effect (a small win-share difference) measurable at all (gameplay plan, Phase 4).
     *
     * <p>*** WHY FORGE'S ORDER CANNOT DO IT. *** Forge fills the library from the deck's CardPool -- a hash map, so
     * one swapped card moves where every card STARTS -- and then shuffles positions. The shuffle itself depends only
     * on (library size, RNG state), so the fix is to reorder AFTER it: here, on GameEventGameStarted, which Forge
     * fires after Match's opening shuffle and before the deal (synchronous, on the game thread). Our own Random keys
     * the permutation, so Forge's stream is untouched. A mismatch (a library card no slot names) leaves Forge's order
     * and counts in SLOT_MISMATCH -- never a silent partial reorder.
     *
     * <p>Slots: the caller's list (DraftPlay's rollout mode: the base deck's slots with a substitution in place), else
     * the .dck file's line order (path-based create), else the deck's names SORTED (in-memory decks).
     */
    static final java.util.concurrent.atomic.AtomicLong SLOT_APPLIED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SLOT_MISMATCH = new java.util.concurrent.atomic.AtomicLong();
    private List<String>[] slotLists;
    private volatile boolean slotsApplied;

    /** The deck's card names in a canonical slot order (sorted; copies consecutive). */
    static List<String> canonicalSlots(Deck d) {
        final List<String> out = new ArrayList<>();
        for (PaperCard pc : d.getMain().toFlatList()) {
            out.add(pc.getName());
        }
        Collections.sort(out);
        return out;
    }

    /**
     * Another deck's slot list ALIGNED to {@code base}: every card the two share keeps its slot, and each card {@code alt}
     * has in place of one of base's is written into the slot that card held -- Sideboarder.board's rule for a board,
     * applied to a whole other 60. A slot-held library then deals {@code alt} in base's order wherever they agree, so a
     * paired game differs only once a changed slot is reached.
     *
     * <p>*** A LAND TAKES A LAND'S SLOT, A SPELL A SPELL'S. *** A variant's mana is re-solved for its spells, so it
     * changes lands as well as spells; filled in name order, an incoming spell would sit where base drew a land and the
     * pair would read as "this spell instead of that land". Only when the land counts differ does a spell meet a land,
     * and then exactly as many slots as the counts differ by.
     */
    static List<String> alignedSlots(List<String> base, Deck alt) {
        final java.util.Map<String, Integer> want = new java.util.TreeMap<>();
        int n = 0;
        for (PaperCard pc : alt.getMain().toFlatList()) {
            want.merge(pc.getName(), 1, Integer::sum);
            n++;
        }
        if (n != base.size()) {
            throw new IllegalArgumentException("cannot align a " + n + "-card deck to " + base.size() + " slots");
        }
        final List<String> out = new ArrayList<>(base);
        final List<Integer> free = new ArrayList<>();
        for (int i = 0; i < out.size(); i++) {
            final Integer c = want.get(out.get(i));
            if (c != null && c > 0) {
                want.put(out.get(i), c - 1);
            } else {
                free.add(i);
            }
        }
        final List<String> insLand = new ArrayList<>(), insSpell = new ArrayList<>();
        want.forEach((name, c) -> {
            for (int q = 0; q < c; q++) {
                (isLandName(name) ? insLand : insSpell).add(name);
            }
        });
        final List<Integer> rest = new ArrayList<>();
        for (int j : free) {
            final List<String> same = isLandName(base.get(j)) ? insLand : insSpell;
            if (same.isEmpty()) {
                rest.add(j);
            } else {
                out.set(j, same.remove(0));
            }
        }
        final List<String> left = new ArrayList<>(insLand);
        left.addAll(insSpell);
        for (int q = 0; q < rest.size(); q++) {
            out.set(rest.get(q), left.get(q));
        }
        return out;
    }

    private static boolean isLandName(String name) {
        final PaperCard pc = forge.StaticData.instance().getCommonCards().getCard(name);
        return pc != null && pc.getRules().getType().isLand();
    }

    /** A .dck file's [Main] section in line order, copies expanded ("3 Forest|M10" = three slots). */
    static List<String> fileSlots(String path) throws java.io.IOException {
        final List<String> out = new ArrayList<>();
        boolean main = false;
        for (String raw : java.nio.file.Files.readAllLines(java.nio.file.Paths.get(path))) {
            final String ln = raw.trim();
            if (ln.startsWith("[")) {
                main = ln.equalsIgnoreCase("[Main]");
                continue;
            }
            if (!main || ln.isEmpty() || ln.startsWith("#")) {
                continue;
            }
            final int sp = ln.indexOf(' ');
            final int n = sp > 0 ? Integer.parseInt(ln.substring(0, sp)) : 1;
            String name = sp > 0 ? ln.substring(sp + 1) : ln;
            final int bar = name.indexOf('|');
            if (bar >= 0) {
                name = name.substring(0, bar);
            }
            for (int i = 0; i < n; i++) {
                out.add(name.trim());
            }
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    void setSlotLists(List<String> s0, List<String> s1) {
        slotLists = new List[]{s0, s1};
    }

    /**
     * The FORGE MATCH this session's game belongs to, when it continues one (continueMatch); null for a first game,
     * which builds its own Match.
     */
    private Match continued;
    /** This session's Match once its game has finished and the session closed (close() drops {@code match}). */
    private volatile Match finishedMatch;
    /** Per seat: the main deck this seat presents when Forge asks it to sideboard (ExternalController.sideboard), or
     *  null to keep the deck it has. */
    private List<forge.item.PaperCard>[] plannedMain;

    /** The Forge Match this session's game belongs to (kept past close() once the game finished). */
    Match forgeMatch() {
        return finishedMatch != null ? finishedMatch : match;
    }

    List<forge.item.PaperCard> plannedMain(int seat) {
        return plannedMain == null || seat < 0 || seat >= plannedMain.length ? null : plannedMain[seat];
    }

    /** The seat that took the first turn (Forge's choice: a coin flip in game 1, the previous loser after), or -1. */
    int firstSeat() {
        final Game g = game;
        if (g == null || startingPlayerView == null) {
            return -1;
        }
        // registered players, by seat: getPlayers() drops a player who has lost, which shifts every later seat
        for (int s = 0; s < Math.min(2, g.getRegisteredPlayers().size()); s++) {
            if (startingPlayerView.equals(g.getRegisteredPlayers().get(s).getView())) {
                return s;
            }
        }
        return -1;
    }

    /**
     * *** THE NEXT GAME OF A MATCH IS FORGE'S NEXT GAME, NOT A NEW MATCH. *** Forge runs a best-of-N itself: the same
     * {@link Match} creates each game, records the finished one (Game.setGameOver -> Match.addGamePlayed), lets the
     * previous game's loser choose who goes first (GameAction.determineFirstTurnPlayer), and before every game after
     * the first asks each controller to sideboard (Match.prepareAllZones -> PlayerController.sideboard), rebuilding the
     * library from the deck it returns. A fresh Match per game is always "game 1": a coin flip for the first turn and
     * no sideboarding. Seats stay fixed for the whole match.
     *
     * @param prev        the finished previous game's session (closed is fine: its Match and lobby players live on)
     * @param seed        this game's library seed
     * @param plannedMain per seat, the main deck to present when Forge asks (null keeps the current one)
     */
    static GameSession continueMatch(String id, GameSession prev, long seed, List<forge.item.PaperCard>[] plannedMain,
                                     List<String> slots0, List<String> slots1) {
        final Match m = prev.finishedMatch != null ? prev.finishedMatch
                : prev.game != null && prev.game.isGameOver() ? prev.match : null;
        if (m == null) {
            throw new IllegalStateException(id + ": continueMatch needs a finished previous game of a match");
        }
        final GameSession session = new GameSession(id, prev.lobby0, prev.lobby1);
        prev.lobby0.setSession(session);                 // the controllers Forge builds next reach this session
        prev.lobby1.setSession(session);
        session.continued = m;
        session.plannedMain = plannedMain;
        // Forge sideboards the registered decks IN PLACE before the game starts, so these are the presented decks
        session.deck0 = m.getPlayers().get(0).getDeck();
        session.deck1 = m.getPlayers().get(1).getDeck();
        session.librarySeed = seed;
        session.hasExplicitSeed = true;
        session.forgeAiPlayers[0] = prev.forgeAiPlayers[0];
        session.forgeAiPlayers[1] = prev.forgeAiPlayers[1];
        session.stockPlayers[0] = prev.stockPlayers[0];
        session.stockPlayers[1] = prev.stockPlayers[1];
        session.forgeAi = prev.forgeAi;
        if (slots0 != null || slots1 != null) {
            session.setSlotLists(slots0, slots1);
        }
        session.oppField = prev.oppField;              // the match's next game is the same format
        session.startMatch();
        return session;
    }

    // ------------------------------------------------------------------ game fingerprint (paired replays)

    /**
     * *** A PER-TURN FINGERPRINT OF EVERY ZONE CHANGE, FOR PAIRED REPLAYS. *** Registered only on sessions with slot
     * lists (DraftRollout's base games and replays). Each GameEventCardChangeZone -- a draw, a cast, a death, a
     * tuck -- folds (card name, from zone, to zone, seat) into a running hash, kept per turn. A replay whose
     * fingerprint equals its base game's IS that game (its advantage is exactly 0: not an informative pair); where
     * they differ, the first differing turn is the divergence turn -- the turn a changed card was first seen, since
     * drawing it is itself a zone change with a different name. No slot tracking needed, and it is exact.
     */
    private final java.util.List<Long> turnHash = new java.util.ArrayList<>();
    private long fpHash = 1469598103934665603L;
    private int fpTurn;
    /** -Daz.fplog=1 (diagnostic): every fingerprinted zone change as text, to show WHERE two games part ways. */
    static final boolean FP_LOG = AzFlags.on("fplog");
    final java.util.List<String> fpEvents = FP_LOG ? new java.util.ArrayList<>() : null;

    // ---- SLOT EXPOSURE (draft-rollout replay skipping) ----
    // Per game seat: the physical card id in each library SLOT (set by applySlotLibraries), every card id that ever
    // left the library (drawn, milled, revealed-and-moved, reordered), and whether the library was SEARCHED (a
    // shuffle after turn 0 -- every search in these sets ends "then shuffle"; turn 0 is the mulligan). A replay whose
    // changed slots were never exposed in its base game, with no search, is the base game (the pilot's open-decklist
    // view aside, which the user judged negligible), so DraftRollout skips playing it.
    private final int[][] slotCardIds = new int[2][];
    /** Per game seat, slot -> its library POSITION at the start (0 = top), and whether that seat MULLIGANED (a
     *  Hand -> Library move before turn 1). The draft-rollout replay rule (the user's): a changed card
     *  matters if it is in the top 7 (the opening hand, whatever happened next), or the top 15 with no mulligan --
     *  after a mulligan the library is reshuffled and positions 8-15 no longer say what gets seen. */
    private final int[][] slotPos = new int[2][];
    private final boolean[] mulliganed = new boolean[2];
    static final int TOP_ALWAYS = 7;
    static final int TOP_NO_MULL = 15;
    private final java.util.Set<Integer>[] leftLibrary = newIdSets();
    private final boolean[] searched = new boolean[2];

    @SuppressWarnings("unchecked")
    private static java.util.Set<Integer>[] newIdSets() {
        return new java.util.Set[]{new java.util.HashSet<Integer>(), new java.util.HashSet<Integer>()};
    }

    /** After the game: per game seat, per slot, whether that slot's card was ever exposed (or the library searched). */
    boolean[][] slotExposure() {
        synchronized (turnHash) {
            final boolean[][] out = new boolean[2][];
            for (int s = 0; s < 2; s++) {
                if (slotCardIds[s] == null) {
                    continue;                              // no slot mapping: the caller must treat it as exposed
                }
                out[s] = new boolean[slotCardIds[s].length];
                for (int i = 0; i < out[s].length; i++) {
                    final int pos = slotPos[s][i];
                    out[s][i] = pos < TOP_ALWAYS || (!mulliganed[s] && pos < TOP_NO_MULL);
                }
            }
            return out;
        }
    }

    private final Object fingerprintSubscriber = new Object() {
        @com.google.common.eventbus.Subscribe
        public void onShuffle(forge.game.event.GameEventShuffle e) {
            if (turnNumber() >= 1) {
                final int s = seatOf(e.player());
                if (s == 0 || s == 1) {
                    synchronized (turnHash) {
                        searched[s] = true;
                    }
                }
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onZone(GameEventCardChangeZone e) {
            final int t = turnNumber();
            synchronized (turnHash) {
                while (fpTurn < t) {
                    turnHash.add(fpHash);                  // turnHash[i] = the hash at the END of turn i
                    fpTurn++;
                }
                long h = fpHash;
                h = (h ^ (e.card() == null ? 0 : e.card().getName().hashCode())) * 1099511628211L;
                h = (h ^ (e.from() == null ? -1 : e.from().zoneType().ordinal())) * 1099511628211L;
                h = (h ^ (e.to() == null ? -1 : e.to().zoneType().ordinal())) * 1099511628211L;
                h = (h ^ seatOf(e.to() != null ? e.to().player() : e.from() == null ? null : e.from().player()))
                        * 1099511628211L;
                fpHash = h;
                if (t < 1 && e.from() != null && e.from().zoneType() == ZoneType.Hand && e.to() != null
                        && e.to().zoneType() == ZoneType.Library) {
                    final int ms = seatOf(e.from().player());
                    if (ms == 0 || ms == 1) {
                        mulliganed[ms] = true;             // a hand went back: London mulligan (or its tuck)
                    }
                }
                if (e.from() != null && e.from().zoneType() == ZoneType.Library && e.card() != null) {
                    final int ls = seatOf(e.from().player());
                    if (ls == 0 || ls == 1) {
                        leftLibrary[ls].add(e.card().getId());
                    }
                }
                if (fpEvents != null) {
                    fpEvents.add("t" + t + " " + (e.card() == null ? "-" : e.card().getName()) + " "
                            + (e.from() == null ? "-" : e.from().zoneType()) + ">"
                            + (e.to() == null ? "-" : e.to().zoneType()) + " s"
                            + seatOf(e.to() != null ? e.to().player() : e.from() == null ? null : e.from().player()));
                }
            }
        }
    };

    /** -Daz.fplog: stack casts and resolutions go to fpEvents ONLY (never into fpHash, so the fingerprint is unchanged). */
    private final Object fpStackSubscriber = new Object() {
        @com.google.common.eventbus.Subscribe
        public void onCast(forge.game.event.GameEventSpellAbilityCast e) {
            if (fpEvents != null) {
                synchronized (turnHash) {
                    fpEvents.add("  CAST t" + turnNumber() + " " + e.sa());
                }
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onResolved(forge.game.event.GameEventSpellResolved e) {
            if (fpEvents != null) {
                synchronized (turnHash) {
                    fpEvents.add("  RESOLVED t" + turnNumber() + (e.hasFizzled() ? " FIZZLED " : " ") + e.spell());
                }
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onRemoved(forge.game.event.GameEventSpellRemovedFromStack e) {
            if (fpEvents != null) {
                synchronized (turnHash) {
                    fpEvents.add("  REMOVED t" + turnNumber() + " " + e.sa());
                }
            }
        }
    };

    private int seatOf(forge.game.player.PlayerView v) {
        if (v == null || game == null) {
            return -1;
        }
        final List<forge.game.player.Player> ps = game.getPlayers();
        for (int i = 0; i < ps.size(); i++) {
            if (v.equals(ps.get(i).getView())) {
                return i;
            }
        }
        return -1;
    }

    /** Cumulative fingerprint at the end of each turn (index = turn), plus the final value. After the game. */
    long[] turnFingerprints() {
        synchronized (turnHash) {
            final long[] out = new long[turnHash.size() + 1];
            for (int i = 0; i < turnHash.size(); i++) {
                out[i] = turnHash.get(i);
            }
            out[turnHash.size()] = fpHash;
            return out;
        }
    }

    /** First turn at which two fingerprints differ; -1 if identical games. */
    static int divergenceTurn(long[] a, long[] b) {
        final int n = Math.min(a.length, b.length);
        for (int i = 0; i < n; i++) {
            if (a[i] != b[i]) {
                return i;
            }
        }
        return a.length == b.length ? -1 : n;
    }

    /**
     * Per game seat, every library order the seat drew a hand from: the opening one, then one per mulligan. Each is the
     * library size and a land mask (bit p set: the card at position p, 0 = top, is a land; positions past 63 are not
     * kept). It is the shuffle's own randomness, before any game decision has drawn from it, so the lands in its top N
     * are defined for every game, however early it ended -- what a land-count estimate needs (the lands a game actually
     * drew depend on how long it lasted, which depends on those lands).
     */
    @SuppressWarnings("unchecked")
    private final List<String>[] shuffleMasks = new List[]{new ArrayList<String>(), new ArrayList<String>()};
    private volatile boolean shufflesStarted;

    private void recordShuffle(int seat) {
        final List<Card> lib = new ArrayList<>(game.getPlayers().get(seat).getZone(ZoneType.Library).getCards());
        long mask = 0;
        for (int p = 0; p < Math.min(64, lib.size()); p++) {
            if (lib.get(p).isLand()) {
                mask |= 1L << p;
            }
        }
        synchronized (turnHash) {
            shuffleMasks[seat].add(lib.size() + ":" + Long.toHexString(mask));
        }
    }

    /** DrawLog's last two columns for seat {@code s}: its mulligans, and its libraries (size:hex mask), comma-joined. */
    String[] shuffleColumns(int s) {
        synchronized (turnHash) {
            final List<String> m = shuffleMasks[s];
            return new String[]{Integer.toString(Math.max(0, m.size() - 1)), String.join(",", m)};
        }
    }

    private void applySlotLibraries() {
        if (slotLists == null || slotsApplied || game == null) {
            return;
        }
        slotsApplied = true;                       // once per game: a restart (Karn) re-fires the event
        final List<forge.game.player.Player> ps = game.getPlayers();
        for (int seat = 0; seat < Math.min(2, ps.size()); seat++) {
            final List<String> slots = slotLists[seat];
            if (slots == null) {
                continue;
            }
            final forge.game.zone.PlayerZone lib = ps.get(seat).getZone(ZoneType.Library);
            final Map<String, java.util.ArrayDeque<Card>> byName = new java.util.TreeMap<>();
            final List<Card> cards = new ArrayList<>(lib.getCards());
            cards.sort(java.util.Comparator.comparingInt(Card::getId));   // copies in a fixed order
            for (Card c : cards) {
                final String nm = c.getPaperCard() != null ? c.getPaperCard().getName() : c.getName();
                byName.computeIfAbsent(nm, k -> new java.util.ArrayDeque<>()).add(c);
            }
            final List<Card> bySlot = new ArrayList<>(slots.size());
            boolean ok = slots.size() == cards.size();
            for (int i = 0; ok && i < slots.size(); i++) {
                final java.util.ArrayDeque<Card> q = byName.get(slots.get(i));
                if (q == null || q.isEmpty()) {
                    ok = false;
                } else {
                    bySlot.add(q.poll());
                }
            }
            if (!ok) {
                SLOT_MISMATCH.incrementAndGet();
                System.err.printf("[slotlibrary] %s seat %d: library (%d cards) does not match its %d slots; "
                        + "Forge's order kept%n", id, seat, cards.size(), slots.size());
                continue;
            }
            final int n = bySlot.size();
            final int[] perm = SlotDeals.slotOrder(librarySeed, seat, n);   // position p (0 = top) holds slot perm[p]
            final List<Card> ordered = new ArrayList<>(n);
            for (int p = 0; p < n; p++) {
                ordered.add(bySlot.get(perm[p]));              // library position p (0 = top) holds slot perm[p]
            }
            lib.setCards(ordered);
            final int[] ids = new int[n];
            final int[] pos = new int[n];
            for (int i = 0; i < n; i++) {
                ids[i] = bySlot.get(i).getId();                // slot i -> its physical card
            }
            for (int p = 0; p < n; p++) {
                pos[perm[p]] = p;                              // slot perm[p] sits at library position p
            }
            synchronized (turnHash) {
                slotCardIds[seat] = ids;
                slotPos[seat] = pos;
            }
            SLOT_APPLIED.incrementAndGet();
        }
    }

    /** Record a scry/surveil the agent just made: it looked at {@code revealed} cards, kept
     * {@code kept} of them on top in a chosen order, and sent the rest to the bottom (scry) or the
     * graveyard (surveil). Called from ExternalController, live decisions only. */
    void noteLibraryLook(int seat, int revealed, int kept, boolean rejectedToBottom) {
        libKnowledge.onLook(seat, revealed, kept, rejectedToBottom);
    }

    int knownLibraryTop(int seat) { return libKnowledge.knownTop(seat); }

    int knownLibraryBottom(int seat) { return libKnowledge.knownBottom(seat); }

    /** A library reordered outside the event bus (LabelRedeal): its owner's positional knowledge no longer holds. */
    void forgetLibraryKnowledge(int seat) { libKnowledge.clear(seat); }

    /**
     * How many cards at the top / bottom of each seat's library that seat legitimately knows the
     * identity and order of. A library is NOT uniformly unknown once you have scried, and
     * determinization has to respect that or search evaluates worlds where the card you chose to
     * keep on top is not the one you draw.
     *
     * <p>Stored as COUNTS, not card ids, on purpose: determinization runs on a GameCopier clone
     * whose Card objects are not the live ones, but the copy preserves zone ORDER, so "the first K
     * cards are known" transfers to the clone while ids would not.
     *
     * <p>Created by scry/surveil (via {@link #noteLibraryLook}), consumed one card at a time by
     * drawing, and wiped by any shuffle or any other library movement. The invalidation is the part
     * that has to be right: stale knowledge would have search confidently drawing a card that is no
     * longer there, which is worse than having no knowledge at all.
     */
    static final class LibraryKnowledge {
        private final Map<Integer, Integer> top = new ConcurrentHashMap<>();
        private final Map<Integer, Integer> bottom = new ConcurrentHashMap<>();
        private final Map<forge.game.player.PlayerView, Integer> seatOfView = new ConcurrentHashMap<>();

        void bind(Game g) {
            top.clear();
            bottom.clear();
            seatOfView.clear();
            List<Player> ps = g.getPlayers();
            for (int i = 0; i < ps.size(); i++) {
                seatOfView.put(ps.get(i).getView(), i);
                top.put(i, 0);
                bottom.put(i, 0);
            }
        }

        int knownTop(int seat) { return top.getOrDefault(seat, 0); }

        int knownBottom(int seat) { return bottom.getOrDefault(seat, 0); }

        void clear(int seat) {
            top.put(seat, 0);
            bottom.put(seat, 0);
        }

        /** See {@link GameSession#noteLibraryLook}. Knowledge DEEPER than the revealed window
         * survives the look, shifted up by however many cards were sent away. */
        void onLook(int seat, int revealed, int kept, boolean rejectedToBottom) {
            int carried = Math.max(0, knownTop(seat) - revealed);
            top.put(seat, Math.max(0, kept) + carried);
            if (rejectedToBottom && revealed > kept) {
                bottom.merge(seat, revealed - kept, Integer::sum);
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onShuffle(GameEventShuffle e) {
            Integer seat = e.player() == null ? null : seatOfView.get(e.player());
            if (seat != null) {
                clear(seat);   // a shuffle destroys every positional fact we had
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onZone(GameEventCardChangeZone e) {
            if (e.from() == null || e.to() == null) {
                return;
            }
            boolean fromLib = e.from().zoneType() == ZoneType.Library;
            boolean toLib = e.to().zoneType() == ZoneType.Library;
            if (fromLib && toLib) {
                // The scry/surveil re-ordering itself (moveToLibrary / moveToBottomOfLibrary).
                // noteLibraryLook has already recorded the outcome; clearing here would wipe it.
                return;
            }
            if (!fromLib && !toLib) {
                return;
            }
            Integer seat = seatOfView.get(fromLib ? e.from().player() : e.to().player());
            if (seat == null) {
                return;
            }
            if (fromLib && e.to().zoneType() == ZoneType.Hand) {
                top.put(seat, Math.max(0, knownTop(seat) - 1));   // a draw consumes the known top card
            } else if (!fromLib && e.from().zoneType() == ZoneType.Hand) {
                // *** A LONDON MULLIGAN TUCK IS KNOWLEDGE GAINED, NOT LOST. ***
                // Hand -> Library is the mulligan putting cards on the BOTTOM, and the player knows
                // exactly which. This fell into the clear() branch below, so the tuck destroyed the
                // record instead of creating it: my_known_top and my_known_bottom were 0 on every
                // row of a whole corpus, i.e. two inputs the net trains on that never once carried a bit.
                bottom.merge(seat, 1, Integer::sum);
            } else {
                // Milling, tutoring to any other zone, or anything entering the library (put-on-top
                // effects): positions we thought we knew have moved. Drop the knowledge.
                clear(seat);
            }
        }
    }

    /** Records the EXACT ever-drawn multiset per seat directly off the game event bus, so no
     * deck-minus-library inference (and its milling/tutoring miscounts) is needed. On the first
     * turn it snapshots each player's post-mulligan opening hand; thereafter every Library->Hand
     * zone change is a draw (milling is Library->Graveyard, so it never matches). Keyed by SEAT so
     * the data survives even after the loser is removed from the game's player list at terminal. */
    static final class DrawTracker {
        final Map<Integer, List<String>> opening = new ConcurrentHashMap<>();
        final Map<Integer, List<String>> drawn = new ConcurrentHashMap<>();
        /** The game turn of each entry of {@link #drawn}, in the same order (the opener is turn 0). */
        final Map<Integer, List<Integer>> drawnTurn = new ConcurrentHashMap<>();
        /** Every SPELL each seat cast and every ACTIVATED ability it put on the stack, as "name@turn": what a card
         *  did, not only that it was drawn, so a pairing can be read on the games where both cards were played.
         *  Mana abilities never use the stack and are not here; neither are triggers. */
        final Map<Integer, List<String>> cast = new ConcurrentHashMap<>();
        final Map<Integer, List<String>> activated = new ConcurrentHashMap<>();
        private volatile int turn = 0;
        private Map<Player, Integer> seatOf = new IdentityHashMap<>();
        /** Same seats keyed by PlayerView: GameEventCardChangeZone is a record of VIEWS as of
         *  Forge 2.0.14, so the zone-change handler no longer sees Player objects at all. */
        private final Map<forge.game.player.PlayerView, Integer> seatOfView = new ConcurrentHashMap<>();
        private volatile boolean started = false;

        /** The game, for a cast's paid mana (onCast): the cast event carries views, not the spell. */
        private volatile Game game;

        void bind(Game g) {
            game = g;
            List<Player> ps = g.getPlayers();
            for (int i = 0; i < ps.size(); i++) {
                seatOf.put(ps.get(i), i);
                seatOfView.put(ps.get(i).getView(), i);
                drawn.put(i, Collections.synchronizedList(new ArrayList<>()));
                drawnTurn.put(i, Collections.synchronizedList(new ArrayList<>()));
                cast.put(i, Collections.synchronizedList(new ArrayList<>()));
                activated.put(i, Collections.synchronizedList(new ArrayList<>()));
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onTurn(GameEventTurnBegan e) {
            turn = e.turnNumber();
            if (started) return;
            started = true;   // freeze the post-mulligan opening hands (pre first draw step)
            for (Map.Entry<Player, Integer> en : seatOf.entrySet()) {
                List<String> h = new ArrayList<>();
                for (forge.game.card.Card c : en.getKey().getCardsIn(ZoneType.Hand)) h.add(c.getName());
                opening.put(en.getValue(), h);
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onZone(GameEventCardChangeZone e) {
            // Record accessors + ZoneView/CardView as of Forge 2.0.14 (was public Zone/Card fields).
            if (!started || e.from() == null || e.to() == null || e.card() == null) return;
            if (e.from().zoneType() == ZoneType.Library && e.to().zoneType() == ZoneType.Hand) {
                Integer seat = seatOfView.get(e.to().player());
                if (seat != null) {
                    drawn.get(seat).add(e.card().getName());
                    drawnTurn.get(seat).add(turn);
                }
            }
        }

        @com.google.common.eventbus.Subscribe
        public void onCast(forge.game.event.GameEventSpellAbilityCast e) {
            final forge.game.spellability.StackItemView si = e.si();
            if (!started || si == null || si.isTrigger() || si.getSourceCard() == null) return;
            final Integer seat = si.getActivatingPlayer() == null ? null : seatOfView.get(si.getActivatingPlayer());
            if (seat == null) return;
            final String item = si.getSourceCard().getName() + "@" + turn;
            if (e.sa() != null && e.sa().isSpell()) {
                // a spell also carries the mana paid for it (":paid"), so a cost reducer's average cost is measured
                // (tools/cast_value); readers take the name before the last '@'. The spell is the stack item the event
                // names (the event is fired as the item is added); an item no longer there is logged without it.
                int paid = -1;
                final Game g = game;
                if (g != null) {
                    for (forge.game.spellability.SpellAbilityStackInstance x : g.getStack()) {
                        if (x.getId() == si.getId()) {
                            paid = x.getSpellAbility().getTotalManaSpent();
                            break;
                        }
                    }
                }
                cast.get(seat).add(paid >= 0 ? item + ":" + paid : item);
            } else if (si.isAbility()) {
                activated.get(seat).add(item);
            }
        }

        private static void appendNames(StringBuilder sb, List<String> names) {
            sb.append('[');
            if (names != null) {
                for (int i = 0; i < names.size(); i++) {
                    if (i > 0) sb.append(',');
                    sb.append(JsonUtil.quote(names.get(i)));
                }
            }
            sb.append(']');
        }
    }

    /** {@link #everDrawn}'s cards as "name@turn" (the opener at turn 0), joined by '|'; then the spells cast
     *  ("name@turn:mana paid") and the activated abilities ("name@turn"). For the draw log's pairing columns. */
    String[] drawCastColumns(int s) {
        final StringBuilder d = new StringBuilder();
        final java.util.List<String> op = drawTracker.opening.get(s);
        if (op != null) {
            for (String n : op) {
                d.append(d.length() == 0 ? "" : "|").append(n).append("@0");
            }
        }
        final java.util.List<String> dr = drawTracker.drawn.get(s);
        final java.util.List<Integer> dt = drawTracker.drawnTurn.get(s);
        if (dr != null && dt != null) {
            synchronized (dr) {
                for (int i = 0; i < dr.size(); i++) {
                    d.append(d.length() == 0 ? "" : "|").append(dr.get(i)).append('@').append(i < dt.size() ? dt.get(i) : -1);
                }
            }
        }
        final java.util.List<String> c = drawTracker.cast.get(s);
        final java.util.List<String> a = drawTracker.activated.get(s);
        return new String[]{d.toString(), c == null ? "" : String.join("|", c), a == null ? "" : String.join("|", a)};
    }

    /**
     * Every card seat {@code s} ever had in hand this game: the post-mulligan opener plus every draw.
     *
     * <p>For the per-card WIN-WHEN-DRAWN statistic. A card that sat in the library all game
     * contributes nothing but noise to a win rate, which is why 17lands ranks on games-in-hand and
     * why our earlier in-deck attempt could not even detect Doom Blade.
     */
    java.util.List<String> everDrawn(int s) {
        final java.util.List<String> out = new java.util.ArrayList<>();
        final java.util.List<String> op = drawTracker.opening.get(s);
        final java.util.List<String> dr = drawTracker.drawn.get(s);
        if (op != null) {
            out.addAll(op);
        }
        if (dr != null) {
            out.addAll(dr);
        }
        return out;
    }

    private Thread gameThread;
    private volatile int generation = 0;
    private volatile boolean forgeAi = false;
    private final boolean[] forgeAiPlayers = new boolean[2];
    /** the stock player kind on each seat (the run's "stockseats"), null for none; read when the seat's player is created */
    private final String[] stockPlayers = new String[2];
    /** random: RandomController. Forge's heuristic AI is the forgeai seat, Forge's own controller (ExternalLobbyPlayer). */
    static final java.util.Set<String> STOCK_KINDS = java.util.Set.of("random");
    /**
     * *** THE BATCH'S STOCK SEATS, SET ONCE PER BATCH BY SelfPlay. *** A batch's games all share its config, so the seats are
     * set here rather than threaded through every create overload; each session copies them before its match starts
     * (the lobby builds the seat's controller then). Hazard: two batches with different stock seats must not run in one
     * JVM at once; SelfPlay runs one batch at a time.
     */
    static volatile String[] batchStockSeats = new String[2];
    private long librarySeed;
    private boolean hasExplicitSeed = false;

    int getGeneration() {
        return generation;
    }

    private GameSession(String id, ExternalLobbyPlayer lobby0, ExternalLobbyPlayer lobby1) {
        this.id = id;
        this.lobby0 = lobby0;
        this.lobby1 = lobby1;
        this.librarySeed = System.nanoTime();
    }

    boolean isForgeAi() {
        return forgeAi;
    }

    /** True when EVERY seat is a Forge-AI seat, i.e. no client decision is ever required.
     *
     * *** THE AUTOPILOT PRECONDITION. *** With both seats on Forge's AI the client is a pure
     * spectator: it polls, sees a decision, and calls apply_forge_ai_move to tell the bridge to
     * use the move Forge's AI already computed. That handshake is most of total game wall-clock,
     * against a
     * Forge AI decision that costs microseconds. Two sleep loops compound -- waitForGameThreadSafePoint
     * polls every 5 ms and ExternalController.waitForChoice blocks in wait(100).
     * When this is true the controller decides INLINE on the game thread and never parks; see
     * ExternalController.waitForChoice.
     */
    boolean allSeatsForgeAi() {
        return forgeAiPlayers.length > 0 && forgeAiPlayers[0] && forgeAiPlayers[1];
    }

    boolean usesForgeAi(int playerIndex) {
        if (playerIndex < 0 || playerIndex >= forgeAiPlayers.length) {
            return false;
        }
        return forgeAiPlayers[playerIndex];
    }

    /** the stock player kind on this seat ({@link #STOCK_KINDS}), or null when the seat is the bridge's */
    String stockKind(int playerIndex) {
        return playerIndex >= 0 && playerIndex < stockPlayers.length ? stockPlayers[playerIndex] : null;
    }

    /**
     * Block until the game finishes or the timeout elapses. For an in-process harness only.
     *
     * <p>Joins the GAME THREAD rather than polling isGameOver: the thread outlives the final state
     * change by a little (outcome bookkeeping, listeners), and returning the instant isGameOver
     * flips would race the very code that records who won.
     */
    /**
     * *** RETIRED: THIS SESSION'S GAME MAY STILL BE RUNNING, BUT NOTHING MAY RECORD FROM IT. ***
     * A timed-out game's thread is not always stoppable (halt/abandon interrupt it, join briefly, and go
     * on). It kept the worker's in-process decider -- the NetAgent, which by then is playing the worker's
     * NEXT game -- and went on deciding: its rows were written under the next game's id, interleaved with
     * that game's own (a pilot corpus with late-turn rows among early-turn rows, one
     * shared decision counter; RnadCorpus refused the corpus). The zombie also shared the agent's net
     * scratch with the live game. NetAgent refuses any decision whose controller's session is retired.
     */
    private volatile boolean retired;

    void retire() {
        retired = true;
    }

    boolean isRetired() {
        return retired;
    }

    public boolean awaitGameOver(long millis) throws InterruptedException {
        Thread t = gameThread;
        if (t != null) {
            t.join(millis);
        }
        return game != null && game.isGameOver();
    }

    /**
     * Stop a game that ran past its deadline, and RELEASE ITS THREAD.
     *
     * <p>*** A TIMED-OUT GAME DOES NOT STOP BY ITSELF, AND THE COST COMPOUNDS. ***
     * {@link #awaitGameOver} joins with a timeout and returns; the game thread keeps running for
     * the life of the JVM. One abandoned game therefore burns one core permanently, which makes
     * every later game slower, which makes more of them time out -- positive feedback: one draft-loop
     * generation ran many times its normal length with most cores busy and per-game CPU several times
     * higher than before.
     *
     * <p>Clearing the controllers first is what actually unwinds it: the game thread is almost
     * always parked waiting for a decision, and with no controller to answer it stops rather than
     * spinning. The interrupt is the backstop. Same sequence {@code restore} already used.
     */
    public void abandon() {
        retired = true;
        // *** ABANDON IS A TEARDOWN PATH TOO, AND THE DRAFT STEP ONLY EVER USES THIS ONE. ***
        // DraftRollout calls abandon() and never close() (0 occurrences), so releasing the shared
        // solver memo only in close() leaked one Memo per game across thousands of games a
        // generation -- and a Memo's XBand values hold Map<Player,Integer>, so each one pins the
        // whole game graph. That is an OutOfMemoryError in the draft JVM, which is exactly what
        try {
            lobby0.clearController();
            lobby1.clearController();
        } catch (RuntimeException ignored) {
            // expected: tearing down a game that is already broken; the thread interrupt that follows is what retires it
            Failures.expected("GameSession.abandon.clearController", ignored);
            // Tearing down a game that is already broken must not mask the timeout that got us
            // here; the thread interrupt below is what matters.
        }
        final Thread t = gameThread;
        if (t != null && t.isAlive()) {
            t.interrupt();
            final long deadline = System.currentTimeMillis() + 2000;
            while (t.isAlive() && System.currentTimeMillis() < deadline) {
                sleepQuiet(25);
            }
            // *** A FORGE-vs-FORGE GAME IS NOT PARKED, SO THE ABOVE DOES NOT STOP IT. ***
            // Clearing controllers unwinds a thread waiting for a decision; with Forge's AI in both
            // seats nothing waits, and the game plays on: capped games kept running after their
            // generation -- slow ones and stalemates that never end -- each burning a core for the
            // life of the serve JVM. Declaring the game OVER makes PhaseHandler's
            // `while (!game.isGameOver())` exit at its next step. Its result (unfinished, or a stalemate
            // draw) was read before teardown, and `abandoned` keeps this forced Draw from reading as a real one.
            if (t.isAlive() && game != null) {
                abandoned = true;
                try {
                    game.setGameOver(forge.game.GameEndReason.Draw);
                } catch (RuntimeException ignored) {
                    // expected: a game ending under the teardown may throw; the thread check that follows is what counts
                    Failures.expected("GameSession.abandon.setGameOver", ignored);
                    // a game ending under our feet may throw; the thread check below is what counts
                }
                final long d2 = System.currentTimeMillis() + 5000;
                while (t.isAlive() && System.currentTimeMillis() < d2) {
                    sleepQuiet(25);
                }
                ABANDON_ENDED.incrementAndGet();
                if (t.isAlive()) {
                    ABANDON_STILL_ALIVE.incrementAndGet();
                    System.out.println("  [abandon] game thread " + t.getName()
                            + " still alive 5 s after setGameOver");
                }
            }
        }
        gameThread = null;
    }

    /** abandon() had to end a still-running game via setGameOver / and it STILL did not stop. */
    public static final java.util.concurrent.atomic.AtomicLong ABANDON_ENDED = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong ABANDON_STILL_ALIVE = new java.util.concurrent.atomic.AtomicLong();

    /** The winning seat, or -1 for a draw or an unfinished game. */
    public int winnerSeat() {
        return game != null && game.isGameOver() ? winnerIndex() : -1;
    }

    /** Set by {@link #declareStalemate} only: the game hit its cap with nobody able to win or lose. */
    private volatile boolean stalemate;
    /**
     * *** A RUN OF FORCED DECISIONS WITHIN ONE TURN IS A LOOP, AND A LOOP IS A DRAW. *** Set from the game thread by the
     * agent ({@link #declareLoop}) when NetAgent.LOOP_FORCED windows in a row offered a single option without the turn
     * moving: nobody is choosing anything, the game repeats (three Oblivion Rings with nothing else to exile; rule
     * 104.4b) and would otherwise hold its thread to the game cap and be dropped unrecorded. The harness's poll then
     * proves the lock and the game ends as a draw like a stalemate, recorded with result 0.
     */
    private volatile boolean loopDraw;

    /** The agent saw a loop (see {@link #loopDraw}); the harness ends the game as a draw at its next poll. */
    public void declareLoop() {
        loopDraw = true;
    }

    /** This game was ended as a loop draw. */
    public boolean loopDrawn() {
        return stalemate && loopDraw;
    }

    /** Set by {@link #declareTimeDraw}: the game ran past -Daz.drawsec and was scored a draw. */
    private volatile boolean timeDraw;

    /**
     * *** A GAME STILL RUNNING AT -Daz.drawsec WALL-CLOCK SECONDS IS A DRAW. *** Chosen by the user to keep board
     * stalls between weak decks from holding the batch: such a game is charged to both decks as a draw rather than
     * played out. It is a wall clock, so whether a game reaches it depends on the machine's load, and a fixed-seed run
     * stops being exactly reproducible for the games near the line. The caller tears the game down (close).
     */
    public boolean declareTimeDraw() {
        if (game == null || game.isGameOver()) {
            return false;
        }
        timeDraw = true;
        stalemate = true;
        return true;
    }

    /** This game was ended as a time draw. */
    public boolean timeDrawn() {
        return stalemate && timeDraw;
    }
    /** Set by abandon() before it forces the game over, so that forced end is never read as a real draw. */
    private volatile boolean abandoned;

    /**
     * Every player's library is empty. Read from the harness thread while the game thread may still be running, so it
     * reads each zone's size only (no iteration) and a racing mutation reads as "not empty".
     */
    public boolean librariesEmpty() {
        if (game == null) {
            return false;
        }
        try {
            for (Player p : game.getPlayers()) {
                if (p.getZone(forge.game.zone.ZoneType.Library).size() > 0) {
                    return false;
                }
            }
            return true;
        } catch (RuntimeException e) {
            Failures.fail("GameSession.librariesEmpty", e);
            return false;
        }
    }

    /**
     * *** A GAME AT ITS CAP WITH BOTH LIBRARIES EMPTY AND NO WINNER IS A DRAW. ***
     * Without a winner by then, nobody could deck out: something keeps every player alive (a Platinum Angel on each
     * side), so the game can only repeat until the cap. Calling it unfinished dropped the deal from every eval and
     * its rows from training, and a deck that reliably reaches the lock was never charged for it. Only the caller
     * that saw the cap elapse decides this; the game itself is still torn down by abandon() as before.
     */
    public boolean declareStalemate() {
        if (stalemate) {
            return true;
        }
        if (game == null || game.isGameOver() || !(librariesEmpty() || pastTurnLimit() || loopDraw)) {
            return false;
        }
        stalemate = true;
        return true;
    }

    /**
     * *** A GAME STILL WITHOUT A WINNER AT THIS TURN IS A DRAW. *** (Forge's turn
     * number, both players' turns counted.) A board where nobody can get through (a Moat facing ground creatures, a life
     * total that only climbs) runs until a deck empties, and slowly; scoring it a draw keeps the deal and charges both
     * decks for it, where the wall-clock cap dropped it.
     */
    static final int TURN_LIMIT = 130;

    /** The game has reached {@link #TURN_LIMIT} without a winner. */
    public boolean pastTurnLimit() {
        return TURN_LIMIT > 0 && game != null && !game.isGameOver() && turnNumber() >= TURN_LIMIT;
    }

    /** Turn at which every library was first seen empty, or -1; polled by {@link #awaitOverOrStalemate}. */
    private int emptySinceTurn = -1;

    /**
     * *** A LOCK IS PROVEN ONCE EVERY PLAYER HAS DRAWN FROM AN EMPTY LIBRARY AND LIVED. ***
     * Empty libraries alone are not a stalemate: the next player to draw from one normally loses. Three turns after
     * they were first seen empty, every player has passed a draw step on an empty library; a game still without a
     * winner then has something keeping every player alive, and can only repeat until the cap. Ending it here
     * rather than at the cap frees the thread; the outcome is the same draw.
     */
    private boolean lockProven() {
        if (pastTurnLimit() || loopDraw && game != null && !game.isGameOver()) {
            return true;
        }
        if (game == null || game.isGameOver() || !librariesEmpty()) {
            emptySinceTurn = -1;
            return false;
        }
        final int turn = turnNumber();
        if (emptySinceTurn < 0) {
            emptySinceTurn = turn;
            return false;
        }
        return turn >= emptySinceTurn + 3;
    }

    /**
     * *** A GAME WHOSE THREAD HAS ENDED WITHOUT A GAME OVER WILL NEVER END. *** An uncaught throwable (an engine
     * recursion's StackOverflowError) kills the game thread mid-turn; joining a finished thread returns at once, so a
     * wait that only watched for game over spun until the game cap, holding the harness and, at a batch's end, every
     * other thread. The waits return as soon as this is true.
     */
    public boolean threadDied() {
        final Thread t = gameThread;
        return t != null && !t.isAlive() && game != null && !game.isGameOver();
    }

    /** Waits up to millis for the game to end; returns early, with {@link #isDrawn} true, when a lock is proven. */
    public boolean awaitOverOrStalemate(long millis) throws InterruptedException {
        final long end = System.currentTimeMillis() + millis;
        while (true) {
            final long left = end - System.currentTimeMillis();
            if (awaitGameOver(Math.max(1, Math.min(left, 250)))) {
                return true;
            }
            if (threadDied()) {
                return false;
            }
            if (gameThread == null && left > 0) {
                sleepQuiet(Math.min(left, 250));         // no thread to join: pace the poll instead of spinning
            }
            if (lockProven()) {
                stalemate = true;
                return false;
            }
            if (left <= 250) {
                return false;
            }
        }
    }

    /** A draw: Forge ended the game with no winner, or {@link #declareStalemate} called it at the cap. */
    public boolean isDrawn() {
        if (stalemate) {
            return true;
        }
        return !abandoned && game != null && game.isGameOver() && game.getOutcome() != null
                && game.getOutcome().isDraw();
    }

    /** The current turn number, or 0 before the game has one. */
    public int turnNumber() {
        return game == null || game.getPhaseHandler() == null ? 0 : game.getPhaseHandler().getTurn();
    }

    /** Winner seat and turn count, for a harness log line. */
    public String resultSummary() {
        if (game == null) {
            return "no game";
        }
        // "winner=-1" is a draw to every log reader; an unfinished game never prints a winner field.
        if (stalemate) {
            return "winner=-1 turns=" + (game.getPhaseHandler() == null ? -1 : game.getPhaseHandler().getTurn())
                    + (timeDraw ? " draw=time" : loopDraw ? " draw=loop" : " draw=stalemate");
        }
        if (!game.isGameOver()) {
            return "UNFINISHED turn=" + (game.getPhaseHandler() == null
                    ? -1 : game.getPhaseHandler().getTurn());
        }
        return "winner=" + winnerIndex() + " turns="
                + (game.getPhaseHandler() == null ? -1 : game.getPhaseHandler().getTurn());
    }

    /**
     * Turn, phase and the decision the game was parked on -- the line a TIMEOUT must print.
     *
     * <p>*** A TIMEOUT COUNT IS NOT A DIAGNOSIS. *** "N of M unfinished" is equally consistent
     * with grindy-but-healthy games and with a livelock re-asking one decision forever, and those
     * want opposite fixes. Turn number separates them on sight: a game genuinely still being played
     * is at a high turn and advancing, a livelocked one is pinned at a low turn with a decision type
     * that never changes.
     */
    public String stuckSummary() {
        if (game == null) {
            return "no game";
        }
        final forge.game.phase.PhaseHandler ph = game.getPhaseHandler();
        final ExternalController deciding = decidingController();
        return "turn=" + (ph == null ? -1 : ph.getTurn())
                + " phase=" + (ph == null || ph.getPhase() == null ? "?" : ph.getPhase().toString())
                + " parked_on=" + (deciding == null ? "<nobody>" : deciding.getDecisionType());
    }

    /**
     * The stuck game thread's own top frames, captured BEFORE abandon() interrupts it.
     *
     * <p>*** THE HANG REPORTS ITSELF, RATHER THAN BEING RACED WITH jstack. *** A stuck game is
     * a minority of games and lasts only until the cap, so attaching a dumper in time is luck. The
     * harness already holds the thread at exactly the moment it has given up on it, which is the
     * one instant the stack is both stuck and still alive.
     */
    /**
     * Sample the stuck thread {@code n} times, so a LOOP is distinguishable from one long call.
     *
     * <p>*** A SINGLE STACK CANNOT TELL THOSE APART, AND THEY HAVE OPPOSITE FIXES. *** One deep
     * call that happens to be expensive says "make this operation cheaper". The same shallow frames
     * reappearing across samples says the engine is being asked the same question forever, which no
     * amount of per-call speedup fixes. Every timeout so far was in MAIN2, which is what makes the
     * loop reading worth testing directly.
     */
    public String sampledStacks(int n, int frames, long gapMs) {
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < n; i++) {
            sb.append("      --- sample ").append(i).append(" ---\n").append(stuckStack(frames));
            if (i + 1 < n) {
                // the watchdog's own thread, between samples of a slow game: not a sleep on the game path, so not
                // counted with them (SLEPT_MS must read 0 for a clean in-process run)
                try {
                    Thread.sleep(gapMs);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        }
        return sb.toString();
    }

    /** What is actually on the battlefield, to name the card an AI loop is fixating on. */
    public String battlefieldSummary() {
        if (game == null) {
            return "    <no game>";
        }
        final StringBuilder sb = new StringBuilder();
        for (final forge.game.player.Player pl : game.getPlayers()) {
            sb.append("      seat ").append(pl.getName()).append(" life=").append(pl.getLife())
              .append(" hand=").append(pl.getCardsIn(forge.game.zone.ZoneType.Hand).size())
              .append(" bf=[");
            int k = 0;
            for (final forge.game.card.Card c : pl.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                if (k++ > 0) {
                    sb.append(", ");
                }
                sb.append(c.getName());
                if (c.isTapped()) {
                    sb.append("(T)");
                }
            }
            sb.append("]\n");
        }
        return sb.toString();
    }

    public String stuckStack(int frames) {
        final Thread t = gameThread;
        if (t == null) {
            return "    <no game thread>";
        }
        final StackTraceElement[] st = t.getStackTrace();
        if (st.length == 0) {
            return "    <no frames: thread already finished>";
        }
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(frames, st.length); i++) {
            sb.append("      at ").append(st[i]).append('\n');
        }
        return sb.toString();
    }

    /** Bytes allocated by every finished game thread. See the thread body for why. */
    /** *** MOST OF WALL WAS OUTSIDE mainLoopStep. *** Split it: creating the Game (which builds
     *  every Card in both decks, dozens of collection fields each) vs everything startGame does around
     *  the priority loop -- shuffle, deal, mulligans (which invoke the NET), teardown. */
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_CREATEGAME =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_T_STARTGAME =
            new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.AtomicLong ALLOCATED_BYTES =
            new java.util.concurrent.atomic.AtomicLong();

    /** Stop the Forge game thread and release resources. */
    public void close() {
        retired = true;
        // a finished game's Forge Match outlives the session: the match's next game continues it (continueMatch)
        final Game g = game;
        if (g != null && g.isGameOver() && match != null) {
            finishedMatch = match;
        }
        // The solver's cross-turn memo is GAME-scoped and shared by both seats, so nothing else drops it.
        // It cannot be weakly held (its XBand values reach Player and thence the Game), so this is the
        synchronized (sessionLock) {
            haltGameThread();
        }
    }

    /**
     * Run once per game by Forge's start-game hook: after the mulligans, before the first turn's main loop -- where
     * Forge's own puzzle mode applies a hand-written state. Set only by {@link StateProbe}; null in every other run.
     */
    static volatile java.util.function.Consumer<Game> START_HOOK;

    public static GameSession create(String id, List<String> deckPaths) throws Exception {
        return create(id, deckPaths, false);
    }

    public static GameSession create(String id, List<String> deckPaths, boolean forgeAi) throws Exception {
        boolean[] seats = new boolean[] {forgeAi, forgeAi};
        return create(id, deckPaths, seats);
    }

    public static GameSession create(String id, List<String> deckPaths, boolean[] forgeAiPlayers) throws Exception {
        return create(id, deckPaths, forgeAiPlayers, null);
    }

    /**
     * @param seed Optional explicit library-shuffle seed (falls back to System.nanoTime() when
     *             null). Each deck's shuffle is keyed by (seed, deck name), not by seat slot, so
     *             the same deck gets the same shuffled draw order regardless of which slot/seat it
     *             occupies -- letting a caller replay "the same deal" across a group of games that
     *             swap which deck is on the play / which agent controls which deck.
     */
    public static GameSession create(String id, List<String> deckPaths, boolean[] forgeAiPlayers, Long seed) throws Exception {
        Deck d0 = DeckSerializer.fromFile(new File(deckPaths.get(0)));
        Deck d1 = DeckSerializer.fromFile(new File(deckPaths.get(1)));
        if (d0 == null || d1 == null) {
            throw new IllegalArgumentException("Could not load deck(s)");
        }
        final OppNetEstimate.Field oppField = OppNetEstimate.ON ? OppNetEstimate.fieldFor(deckPaths) : null;
        return create(id, d0, d1, forgeAiPlayers, seed, fileSlots(deckPaths.get(0)), fileSlots(deckPaths.get(1)), true,
                oppField);
    }

    /** From decks in memory, with EXPLICIT slot lists (a null list = Forge's order for that seat). */
    public static GameSession create(String id, Deck d0, Deck d1, boolean[] forgeAiPlayers, Long seed,
                                     List<String> slots0, List<String> slots1) throws Exception {
        return create(id, d0, d1, forgeAiPlayers, seed, slots0, slots1, true);
    }

    /** The same, with the estimator field resolved from {@code fieldPaths} (the pairing's deck files): a deck in memory
     *  names no format, and a variant deck's own file need not lie in its format's directory. */
    public static GameSession create(String id, Deck d0, Deck d1, boolean[] forgeAiPlayers, Long seed,
                                     List<String> slots0, List<String> slots1, List<String> fieldPaths) throws Exception {
        final OppNetEstimate.Field oppField = OppNetEstimate.ON ? OppNetEstimate.fieldFor(fieldPaths) : null;
        return create(id, d0, d1, forgeAiPlayers, seed, slots0, slots1, true, oppField);
    }

    /** Same, from decks already in memory. A drafted pod produces eight Decks and there is no
     *  reason to serialise them to .dck files and read them back to play the round robin. */
    public static GameSession create(String id, Deck d0, Deck d1, boolean[] forgeAiPlayers,
                                     Long seed) throws Exception {
        return create(id, d0, d1, forgeAiPlayers, seed, canonicalSlots(d0), canonicalSlots(d1), true);
    }

    private static GameSession create(String id, Deck d0, Deck d1, boolean[] forgeAiPlayers, Long seed,
                                      List<String> slots0, List<String> slots1, boolean withSlots) throws Exception {
        return create(id, d0, d1, forgeAiPlayers, seed, slots0, slots1, withSlots, null);
    }

    /** {@code oppField}: the game's estimator field (null for decks in memory, which name no format). Set before the
     *  match starts, because the game thread binds it as it starts. */
    private static GameSession create(String id, Deck d0, Deck d1, boolean[] forgeAiPlayers, Long seed,
                                      List<String> slots0, List<String> slots1, boolean withSlots,
                                      OppNetEstimate.Field oppField) throws Exception {
        if (d0 == null || d1 == null) {
            throw new IllegalArgumentException("Could not load deck(s)");
        }
        ExternalLobbyPlayer lp0 = new ExternalLobbyPlayer("Agent-0", 0);
        ExternalLobbyPlayer lp1 = new ExternalLobbyPlayer("Agent-1", 1);
        GameSession session = new GameSession(id, lp0, lp1);
        lp0.setSession(session);
        lp1.setSession(session);
        session.deck0 = d0;
        session.deck1 = d1;
        if (seed != null) {
            session.librarySeed = seed;
            session.hasExplicitSeed = true;
        }
        session.forgeAiPlayers[0] = forgeAiPlayers.length > 0 && forgeAiPlayers[0];
        session.forgeAiPlayers[1] = forgeAiPlayers.length > 1 && forgeAiPlayers[1];
        session.forgeAi = session.forgeAiPlayers[0] || session.forgeAiPlayers[1];
        final String[] ss = batchStockSeats;
        session.stockPlayers[0] = ss.length > 0 ? ss[0] : null;
        session.stockPlayers[1] = ss.length > 1 ? ss[1] : null;
        applyForgeProfile(lp0, lp1, session.forgeAiPlayers);
        if (withSlots && (slots0 != null || slots1 != null)) {
            if (seed == null) {
                throw new IllegalArgumentException("slot-held libraries need an explicit game seed");
            }
            session.setSlotLists(slots0, slots1);
        }
        session.oppField = oppField;
        session.startMatch();
        return session;
    }

    /**
     * A session around a game FORGE created and runs (HostedMatch: Forge's own desktop and mobile apps), for the
     * seats our agent plays. It binds the live game exactly as {@link #startMatch} does but owns no game thread:
     * Forge starts, runs and ends the game, so {@link #close} is never called on it. A seat that is not ours gets an
     * unattached lobby placeholder, because the session's teardown paths assume both lobbies exist.
     */
    static GameSession attach(String id, Match match, Game game, ExternalLobbyPlayer[] ours, Deck[] decks) {
        final ExternalLobbyPlayer l0 = ours[0] != null ? ours[0] : new ExternalLobbyPlayer("not-ours-0", 0);
        final ExternalLobbyPlayer l1 = ours[1] != null ? ours[1] : new ExternalLobbyPlayer("not-ours-1", 1);
        final GameSession s = new GameSession(id, l0, l1);
        l0.setSession(s);
        l1.setSession(s);
        s.deck0 = decks[0];
        s.deck1 = decks[1];
        s.match = match;
        s.game = game;
        s.bindLiveGame();
        return s;
    }

    /** The game this session plays (null before it starts): for a best-of-3 harness to stash its evidence. */
    Game gameForMatch() {
        return game;
    }

    private void startMatch() {
        if (hasExplicitSeed) {
            // Forge reshuffles libraries again internally via its own global RNG after our
            // pre-shuffle below, discarding whatever order we hand it. Reseeding that shared RNG
            // is what actually makes the deal reproducible. This only fires when a caller passed
            // an explicit seed (e.g. paired eval), so default self-play/eval games are unaffected.
            // Caveat: it's one shared sequential stream across both players, so "same seed + same
            // slot arrangement" reproduces the identical deal, but a given deck's shuffle is NOT
            // independent of which slot (0 or 1) it occupies -- swapping slots still reshuffles.
            // CountingRandom: the same sequence as new Random(seed), plus a draw count that lets a
            // memo replay the dice rolls it skips (see forge.util.MyRandom.CountingRandom).
            forge.util.MyRandom.setRandom(new forge.util.MyRandom.CountingRandom(librarySeed));
        }
        if (continued != null) {
            match = continued;                             // Forge's next game of the same match: see continueMatch
        } else {
            GameRules rules = new GameRules(GameType.Constructed);
            rules.setAppliedVariants(EnumSet.of(GameType.Constructed));
            if (SelfPlay.BO3) {
                rules.setGamesPerMatch(3);
            }
            RegisteredPlayer p0 = new RegisteredPlayer(shuffledDeck(deck0, seedForDeck(librarySeed, deck0)));
            p0.setPlayer(lobby0);
            RegisteredPlayer p1 = new RegisteredPlayer(shuffledDeck(deck1, seedForDeck(librarySeed, deck1)));
            p1.setPlayer(lobby1);
            match = new Match(rules, List.of(p0, p1), "AZ-Bridge");
            // a recorded deal planned for this game (SelfPlay -Daz.dealplans), before its first game deals
            Deal.attachPlanned(id, match);
        }
        final long azCg0 = System.nanoTime();
        game = match.createGame();
        AZ_T_CREATEGAME.addAndGet(System.nanoTime() - azCg0);
        bindLiveGame();
        // *** THE GAME THREAD RECORDS ITS OWN ALLOCATION, because nobody else can. ***
        // getThreadAllocatedBytes only answers for LIVE threads, and this one dies when the game
        // ends -- so summing over all threads afterwards misses every game. A first attempt did
        // exactly that and reported an allocation orders of magnitude below the sibling project's,
        // together with a nonsensical games/s ceiling. Allocation is the quantity that predicts
        // parallel throughput (TM: throughput ~= memory bandwidth / bytes-per-game), so it is worth
        // measuring correctly or not at all.
        gameThread = new Thread(() -> {
            final long azSg0 = System.nanoTime();   // hoisted: the finally reads it too
            // This game's own AiCache; see forge.ai.AiCache.
            forge.ai.AiCache.azBindFreshForThisGame();
            // every estimate made on this thread -- the game's and its lookahead copies' -- reads this game's format
            OppNetEstimate.bind(oppField);
            try {
                final java.util.function.Consumer<Game> hook = START_HOOK;
                match.startGame(game, hook == null ? null : () -> hook.accept(game));
                AZ_T_STARTGAME.addAndGet(System.nanoTime() - azSg0);
            } finally {
                try {
                    final com.sun.management.ThreadMXBean tb =
                            (com.sun.management.ThreadMXBean)
                                    java.lang.management.ManagementFactory.getThreadMXBean();
                    ALLOCATED_BYTES.addAndGet(
                            tb.getThreadAllocatedBytes(Thread.currentThread().getId()));
                    // *** IS THE GAME THREAD ACTUALLY RUNNING? ***
                    // The general form of the Thread.sleep(100) finding: a CPU profiler samples
                    // RUNNING threads, so any dead time -- a sleep, blocking I/O, a lock wait --
                    // is invisible to it and shows up only as wall clock nobody can account for.
                    // CPU time vs wall time catches all of them in one number, including the ones
                    // nobody thought to grep for. Recorded per game thread, in its own finally,
                    // because getThreadCpuTime only answers for a LIVE thread and this one is
                    // about to die.
                    CPU_NANOS.addAndGet(tb.getThreadCpuTime(Thread.currentThread().getId()));
                    WALL_NANOS.addAndGet(System.nanoTime() - azSg0);
                } catch (RuntimeException ignored) {
                    Failures.fail("GameSession.cpuAccounting", ignored);
                    // Accounting must never take a game down with it.
                }
            }
        }, "forge-game-" + id);
        gameThread.setDaemon(true);
        gameThread.start();
    }

    /**
     * Everything a live game needs between Forge creating it and starting it: the live-game registry that tells it
     * from its lookahead copies, the opponent estimate's binding, the deck capability scan, the epoch and registry
     * subscribers, the draw and library-knowledge trackers, and the snapshot flags GameCopier's copy path depends on.
     * One method for a session that creates its game and one that attaches to a game Forge created, so the two cannot
     * drift: a copy made from a game missing any of these is silently different from the ones the pilot trained on.
     */
    private void bindLiveGame() {
        LIVE_GAMES.add(game);
        OppEstimate.bindSession(id, game, new Deck[]{deck0, deck1});
        LeakProbe.track(game);
        // Scan the DECKS' reachable static/replacement capabilities once, here, while this is the
        // real game. Snapshot copies (~129 per game) share these decks, so they read the result
        // instead of rescanning -- see EnumScope.registerDeckCapabilities.
        forge.azbridge.EnumScope.registerDeckCapabilities(game);
        game.subscribeToEvents(forge.azbridge.MutationEpoch.subscriber(game));
        drawTracker.bind(game);
        game.subscribeToEvents(drawTracker);   // record the exact ever-drawn multiset per seat
        libKnowledge.bind(game);
        game.subscribeToEvents(libKnowledge);  // track what each seat knows about its own library
        game.subscribeToEvents(startedSubscriber);   // who is on the play, before the mulligan
        trickSpots = TrickSpots.create(id, new forge.deck.CardPool[]{
                deck0 == null ? null : deck0.getMain(), deck1 == null ? null : deck1.getMain()});
        if (trickSpots != null) {
            game.subscribeToEvents(trickSpots.subscriber(game));   // clear trick spots each player passed (reading)
        }
        if (slotLists != null) {
            game.subscribeToEvents(fingerprintSubscriber);   // paired replays compare these (DraftRollout)
            if (fpEvents != null) {
                game.subscribeToEvents(fpStackSubscriber);
                game.getTriggerHandler().azFpSink = s -> {
                    synchronized (turnHash) {
                        fpEvents.add("  " + s + " t" + turnNumber());
                    }
                };
            }
        }
        game.EXPERIMENTAL_RESTORE_SNAPSHOT = true;
        // The flag stays TRUE regardless: it is what makes GameCopier take the snapshot path,
        // and clearing it breaks copying. The live game is never restored, so only its periodic
        // STASH is suppressed. See CloneMarks.markNoRestore.
        CloneMarks.markNoRestore(game);
    }

    /** The session's LIVE game, so a controller can tell itself apart from one attached to a
     *  GameCopier clone. See ExternalController.isLiveGameController. */
    Game liveGame() {
        return game;
    }

    /**
     * -Daz.forgeprofile=NAME (default empty = off): *** THE FORGE SEATS READ A NAMED AI PROFILE. *** Forge reads its
     * AI settings from a profile file only for its own lobby player class, so a Forge seat hosted here otherwise runs
     * every setting at its hard-coded enum default, which is not the profile Forge's interface loads ("Default").
     * Only Forge-piloted seats get the profile; an agent seat's own fallback decisions are left as they were.
     */
    static final String FORGE_PROFILE = Job.str("forgeprofile", "");
    private static final java.util.concurrent.atomic.AtomicBoolean FORGE_PROFILE_PRINTED =
            new java.util.concurrent.atomic.AtomicBoolean();

    private static void applyForgeProfile(ExternalLobbyPlayer lp0, ExternalLobbyPlayer lp1, boolean[] forgeSeats) {
        if (FORGE_PROFILE.isEmpty()) {
            if (FORGE_PROFILE_PRINTED.compareAndSet(false, true)) {
                System.out.println("FORGE AI PROFILE: none (hard-coded AiProps defaults)");
            }
            return;
        }
        if (!forge.ai.AiProfileUtil.isProfileLoaded(FORGE_PROFILE)) {
            throw new IllegalStateException("-Daz.forgeprofile=" + FORGE_PROFILE + " is not a loaded AI profile");
        }
        for (int i = 0; i < 2; i++) {
            if (i < forgeSeats.length && forgeSeats[i]) {
                forge.ai.AiProfileUtil.setHostedProfile(i == 0 ? lp0 : lp1, FORGE_PROFILE);
            }
        }
        if (FORGE_PROFILE_PRINTED.compareAndSet(false, true)) {
            // The resolved values, read through the same lookup Forge's AI uses, not the flag's intent.
            final ExternalLobbyPlayer probe = forgeSeats.length > 0 && forgeSeats[0] ? lp0 : lp1;
            final StringBuilder sb = new StringBuilder("FORGE AI PROFILE: " + FORGE_PROFILE + " on Forge seats;");
            for (forge.ai.AiProps pr : new forge.ai.AiProps[] {forge.ai.AiProps.CHANCE_TO_ATTACK_INTO_TRADE,
                    forge.ai.AiProps.TRY_TO_HOLD_COMBAT_TRICKS_UNTIL_BLOCK, forge.ai.AiProps.MULLIGAN_THRESHOLD,
                    forge.ai.AiProps.RESERVE_MANA_FOR_MAIN2_CHANCE}) {
                sb.append(' ').append(pr).append('=').append(forge.ai.AiProfileUtil.getAIProp(probe, pr));
            }
            System.out.println(sb);
        }
    }


    /** Deterministic per-deck seed: a function of (base seed, deck name), not seat slot, so the
     * same deck shuffles identically regardless of which slot/seat it's placed in. */
    private static long seedForDeck(long base, Deck deck) {
        String name = deck.getName() == null ? "" : deck.getName();
        long h = 1125899906842597L;
        for (int i = 0; i < name.length(); i++) {
            h = 31 * h + name.charAt(i);
        }
        return base ^ (h * 0x9E3779B97F4A7C15L);
    }

    private static Deck shuffledDeck(Deck source, long seed) {
        Deck copy = (Deck) source.copyTo(source.getName());
        CardPool main = copy.getMain();
        List<PaperCard> cards = new ArrayList<>(main.toFlatList());
        Collections.shuffle(cards, new Random(seed));
        main.clear();
        main.addAllFlat(cards);
        return copy;
    }

    private void haltGameThread() {
        generation++;
        abortActiveControllers();
        lobby0.clearController();
        lobby1.clearController();

        Thread old = gameThread;
        final Game oldGame = game;
        if (oldGame != null) {
            CLOSED_GAMES.add(oldGame);
        }
        gameThread = null;
        game = null;
        match = null;

        if (old != null && old != Thread.currentThread() && old.isAlive()) {
            old.interrupt();
            try {
                old.join(500);
                // *** A THREAD THAT IS NOT PARKED ON US DOES NOT STOP ON AN INTERRUPT. *** A truncated replay is
                // closed at its label horizon, often while Forge is mid-action rather than waiting for one of our
                // decisions; it then played on to the game's natural end, its controller answering every decision
                // with option 0, a thread competing with the live games for the rest of the batch. Declaring the
                // game over (as abandon() does) makes PhaseHandler's loop exit at its next step. Nothing is recorded
                // from a retired session, and its result was read before close.
                if (old.isAlive() && oldGame != null && !oldGame.isGameOver()) {
                    try {
                        oldGame.setGameOver(forge.game.GameEndReason.Draw);
                    } catch (RuntimeException ignored) {
                        // expected: a game ending under the halt may throw; the liveness check that follows is what counts
                        Failures.expected("GameSession.haltGameThread.setGameOver", ignored);
                        // a game ending under our feet may throw; the liveness check below is what counts
                    }
                    HALT_FORCED_OVER.incrementAndGet();
                }
                old.join(5000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            if (old.isAlive()) {
                HALT_STILL_ALIVE.incrementAndGet();
                System.err.println("Warning: forge game thread " + old.getName() + " did not exit after halt");
            }
        }
    }

    /**
     * *** A RETIRED GAME'S THREAD STOPS AT ITS NEXT CHOKE POINT. *** Java cannot stop a thread; a retired game ends only
     * when its thread reaches code that checks. Every earlier fix added one such point on one path (a parked decision,
     * Forge's swallowed interrupt, the phase loop's game-over test), and each lasted until the next path: a thread deep
     * in one long search (the combat solver on a huge board) never reaches the phase loop, keeps allocating, and a few
     * of them filled a collection JVM's heap and stalled every live game in GC. So the check sits at the choke points
     * every way of advancing a game passes, not in each search: the net (Net's GPU forward, CPU value batch and
     * candidate score -- every search scores through it), a copy's stack resolution (RolloutController.resolveAll --
     * a trigger loop on a copy never calls the net), Forge's own step (PhaseHandler.azMainLoopStep -- a game whose
     * game-over flag failed to land plays turn after turn), and the combat solver's block-plan search (CombatSolver.dfs --
     * capped by plans kept, not nodes visited, so one call on a huge board makes no net call and no step for minutes). A game thread is interrupted only to retire it (halt at the
     * game cap or label horizon, abandon), so this never fires in a game that finishes; nothing of a retired game is
     * recorded.
     */
    public static final class Halted extends RuntimeException {
        Halted() {
            super("retired game: net call refused", null, false, false);
        }
    }

    public static void haltCheck() {
        if (Thread.currentThread().isInterrupted()) {
            HALTED_NET_CALLS.incrementAndGet();
            throw new Halted();
        }
    }

    public static final java.util.concurrent.atomic.AtomicLong HALTED_NET_CALLS = new java.util.concurrent.atomic.AtomicLong();

    /** haltGameThread had to declare a still-running game over; and the thread survived even that. */
    public static final java.util.concurrent.atomic.AtomicLong HALT_FORCED_OVER = new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong HALT_STILL_ALIVE = new java.util.concurrent.atomic.AtomicLong();

    private void abortActiveControllers() {
        ExternalController c0 = lobby0.getController();
        if (c0 != null) {
            c0.abort();
        }
        ExternalController c1 = lobby1.getController();
        if (c1 != null) {
            c1.abort();
        }
    }

    /**
     * *** EVERY MILLISECOND SLEPT IS COUNTED, because a sleep is invisible to a CPU profiler. ***
     * A Thread.sleep(100) in Forge's mulligan path was a large share of wall clock and left no trace in any
     * JFR recording -- a sampler only sees RUNNING threads. These call sites are believed to
     * be bridge-path only, but "believed" is what that
     * sleep had going for it too. If this reports non-zero in an in-process self-play run, a
     * blocking path is live that should not be.
     */
    public static final java.util.concurrent.atomic.AtomicLong CPU_NANOS =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong WALL_NANOS =
            new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.AtomicLong SLEPT_MS =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong SLEPT_N =
            new java.util.concurrent.atomic.AtomicLong();

    private static void sleepQuiet(long ms) {
        SLEPT_MS.addAndGet(ms);
        SLEPT_N.incrementAndGet();
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }

    private ExternalController decidingController() {
        if (game != null) {
            var players = game.getPlayers();
            for (int i = 0; i < players.size() && i < 2; i++) {
                var controller = players.get(i).getController();
                if (controller instanceof ExternalController external) {
                    if (external.matchesGeneration(generation) && external.isAwaitingMove()) {
                        ExternalLobbyPlayer lobby = i == 0 ? lobby0 : lobby1;
                        lobby.setController(external);
                        return external;
                    }
                }
            }
        }
        ExternalController c0 = lobby0.getController();
        if (c0 != null && c0.matchesGeneration(generation) && c0.isAwaitingMove()) {
            return c0;
        }
        ExternalController c1 = lobby1.getController();
        if (c1 != null && c1.matchesGeneration(generation) && c1.isAwaitingMove()) {
            return c1;
        }
        return null;
    }

    private int winnerIndex() {
        if (!game.isGameOver() || game.getOutcome().isDraw()) return -1;
        var winningLobby = game.getOutcome().getWinningLobbyPlayer();
        if (winningLobby == null) return -1;
        // *** THE WINNER'S SEAT IS ITS REGISTERED LOBBY'S SLOT, OR THE GAME FAILS LOUDLY. *** Never its position in
        // game.getPlayers(): that is not the seat the decks were dealt to, and it once scored every game of a batch
        // with no bridge seat as a seat-0 win. The registered lobby, not the controller's, so a control change in
        // progress cannot move the win.
        for (Player p : game.getPlayers()) {
            final forge.LobbyPlayer lp = p.getRegisteredPlayer() == null ? null : p.getRegisteredPlayer().getPlayer();
            if (lp == winningLobby) {
                if (lp instanceof ExternalLobbyPlayer elp) {
                    return elp.getSlot();
                }
                throw new IllegalStateException("winner " + p.getName() + " is registered to "
                        + (lp == null ? "no lobby" : lp.getClass().getName()) + ", which has no seat");
            }
        }
        throw new IllegalStateException("no player of the game is the winning lobby " + winningLobby.getName());
    }

}
