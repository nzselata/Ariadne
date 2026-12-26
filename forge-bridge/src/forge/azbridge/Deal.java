package forge.azbridge;

import forge.game.Game;
import forge.game.Match;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A game's DEAL, recorded where it is played and imposed where it is replayed: who goes first, each player's library
 * at the opening draw (top first), and each mulligan's reshuffled library. These are the only random inputs before
 * the first turn, so a replay that imposes them plays the same deal with other players in the seats -- the playtest
 * server records a tester's games, and a self-play batch replays them with our pilot in the tester's seat, so a human
 * game and the pilot's game on the identical deal can be compared one deal at a time.
 *
 * <p>The patched Forge code calls three hooks ({@link #firstPlayer}, {@link #beforeOpeningDraw},
 * {@link #afterMulliganShuffle}); each does nothing for a match with no deal attached, so every other game (self-play,
 * evals, the app) is untouched: no extra draw from the random generator, no reordering.
 *
 * <p>A REPLAY IMPOSES BY NAME. A library is reordered to the recorded names, top first; when the names are not the
 * library's cards exactly (a deck that differs from the recorded one), nothing is imposed and the miss is counted, since a
 * partly imposed deal would be a different deal reported as the same one. A mulligan the replay takes that the recorded
 * game did not has no recorded reshuffle: it keeps Forge's own shuffle, a fresh draw the human never saw.
 */
public final class Deal {
    private Deal() {
    }

    /** The recording side (the playtest server): told each random input of the deal as it happens. */
    public interface Recorder {
        /** The player who goes first, by role. */
        void first(String role);

        /** A role's whole library, top first: {@code mulligan} 0 at the opening draw, k after the k-th reshuffle. */
        void library(String role, int mulligan, List<String> topToBottom);

        /** A role's sideboard at the opening draw, sorted: a replay's deck must match it card for card, or every card
         *  created after it gets another id. */
        default void sideboard(String role, List<String> sorted) {
        }

        /**
         * The seed every random draw of the next game comes from, or null to leave the generator as it is. With a seed,
         * the game is a function of its seed, its decks and the players' choices, so feeding the same choices to the
         * same code plays it again exactly (tools/playtest_replay.py).
         */
        default Long gameSeed() {
            return null;
        }

        /** Where our seat's decisions in this match's games are recorded ({@link DecisionRecord}), or null. */
        default DecisionRecord decisions() {
            return null;
        }
    }

    /** The replaying side: the recorded deal of one game, by role, with each seat's role. */
    public static final class Plan {
        final String firstRole;
        final Map<String, List<String>> opening;
        final Map<String, List<List<String>>> mulligans;
        final String[] roleOfSeat;

        public Plan(String firstRole, Map<String, List<String>> opening, Map<String, List<List<String>>> mulligans,
                    String[] roleOfSeat) {
            this.firstRole = firstRole;
            this.opening = opening;
            this.mulligans = mulligans;
            this.roleOfSeat = roleOfSeat;
        }
    }

    /** A recording match's roles: the role of a player, e.g. "tester" for the human seat. */
    public interface Roles {
        String roleOf(Player p);
    }

    private record Recording(Recorder rec, Roles roles) {
    }

    /** A replay's plans by its game label, registered before the game is created and taken by its match. */
    private static final Map<String, Plan> PLANNED = new ConcurrentHashMap<>();

    /** -Daz.dealrngtrace: print every draw on a recorded game's generator before its opening hands, with its caller:
     *  how a replay whose deal differs finds the draw that differs. Diagnostics, default off. */
    static final boolean RNG_TRACE = AzFlags.on("dealrngtrace");
    static final AtomicLong IMPOSED = new AtomicLong();
    static final AtomicLong MISMATCHED = new AtomicLong();
    static final AtomicLong FRESH_MULLIGANS = new AtomicLong();
    static final AtomicLong FIRST_FORCED = new AtomicLong();

    /** The playtest server: record this match's deals. */
    public static void record(Match m, Recorder rec, Roles roles) {
        m.azSetDeal(new Recording(rec, roles));
    }

    /** A replay: the plan for the game labelled {@code label}, taken by {@link #attachPlanned}. */
    public static void plan(String label, Plan plan) {
        PLANNED.put(label, plan);
    }

    /** A replay's game session, once its match exists: attaches the plan registered under its label, if any. */
    public static void attachPlanned(String label, Match m) {
        final Plan p = PLANNED.remove(label);
        if (p != null) {
            m.azSetDeal(p);
        }
    }

    static String readout() {
        return String.format("DEAL PLANS: %,d libraries imposed, %,d NOT imposed (names differ from the library), "
                + "%,d mulligans the replay took on a fresh shuffle, first player forced %,d times; %,d draws on a "
                + "recorded game's generator from another thread, kept off it",
                IMPOSED.get(), MISMATCHED.get(), FRESH_MULLIGANS.get(), FIRST_FORCED.get(),
                forge.util.MyRandom.CountingRandom.FOREIGN.get());
    }

    /** The decision record of a recording match's recorder, or null: our seats in its games are bound to it. */
    public static DecisionRecord decisionsOf(Match m) {
        return m != null && m.azDeal() instanceof Recording r ? r.rec().decisions() : null;
    }

    private static Object of(Game g) {
        return g == null || g.getMatch() == null ? null : g.getMatch().azDeal();
    }

    private static String role(Object d, Player p) {
        if (d instanceof Recording r) {
            return r.roles().roleOf(p);
        }
        final Plan plan = (Plan) d;
        final int seat = p.getGame().getMatch().getPlayers().indexOf(p.getRegisteredPlayer());
        return seat >= 0 && seat < plan.roleOfSeat.length ? plan.roleOfSeat[seat] : "?";
    }

    /**
     * Hook (Match.startGame, first thing, on the game thread): a recording match whose recorder names a seed reseeds
     * this thread's generator, before any card is created or shuffled. Game threads are pooled and keep their
     * generator between games, so it is set at every game, never once per match.
     */
    public static void beforeGame(Match m) {
        if (m != null && m.azDeal() instanceof Recording r) {
            final Long seed = r.rec().gameSeed();
            if (seed != null) {
                final forge.util.MyRandom.CountingRandom g = new forge.util.MyRandom.CountingRandom(seed);
                g.owner = Thread.currentThread();
                if (RNG_TRACE) {
                    g.trace = java.util.Collections.synchronizedList(new ArrayList<>());
                }
                forge.util.MyRandom.setRandom(g);
            }
        }
    }

    /** Hook (GameAction.determineFirstTurnPlayer): records who goes first, or forces the recorded player. */
    public static Player firstPlayer(Game g, Player chosen) {
        final Object d = of(g);
        if (d == null || chosen == null) {
            return chosen;
        }
        if (d instanceof Recording r) {
            r.rec().first(r.roles().roleOf(chosen));
            return chosen;
        }
        final Plan plan = (Plan) d;
        for (Player p : g.getPlayers()) {
            if (role(d, p).equals(plan.firstRole)) {
                if (p != chosen) {
                    FIRST_FORCED.incrementAndGet();
                }
                return p;
            }
        }
        return chosen;
    }

    /** Hook (GameAction.startGame, before the opening hands are drawn): every player's library, recorded or imposed. */
    public static void beforeOpeningDraw(Game g) {
        final Object d = of(g);
        if (d == null) {
            return;
        }
        if (RNG_TRACE && forge.util.MyRandom.getRandom() instanceof forge.util.MyRandom.CountingRandom cr
                && cr.trace != null) {
            final List<String> t = new ArrayList<>(cr.trace);
            cr.trace = null;
            System.out.println("DEAL RNG TRACE: " + t.size() + " draws before the opening hands, "
                    + Thread.currentThread().getName());
            for (String line : t) {
                System.out.println("DEAL RNG   " + line);
            }
        }
        for (Player p : g.getPlayers()) {
            if (d instanceof Recording r) {
                r.rec().library(r.roles().roleOf(p), 0, names(p));
                final List<String> sb = new ArrayList<>();
                for (Card c : p.getCardsIn(ZoneType.Sideboard)) {
                    sb.add(c.getName());
                }
                java.util.Collections.sort(sb);
                r.rec().sideboard(r.roles().roleOf(p), sb);
            } else {
                impose(p, ((Plan) d).opening.get(role(d, p)));
            }
        }
    }

    /** Hook (AbstractMulligan.mulligan, after the reshuffle and before the new hand is drawn): the player's k-th
     *  mulligan of this game, counted by the mulligan itself. */
    public static void afterMulliganShuffle(Player p, int k) {
        final Object d = of(p.getGame());
        if (d == null) {
            return;
        }
        if (d instanceof Recording r) {
            r.rec().library(r.roles().roleOf(p), k, names(p));
            return;
        }
        final List<List<String>> rec = ((Plan) d).mulligans.get(role(d, p));
        if (rec == null || rec.size() < k) {
            FRESH_MULLIGANS.incrementAndGet();
            return;
        }
        impose(p, rec.get(k - 1));
    }

    private static List<String> names(Player p) {
        final List<String> out = new ArrayList<>();
        for (Card c : LibraryOrder.topToBottom(p)) {
            out.add(c.getName());
        }
        return out;
    }

    /** Reorders {@code p}'s library to {@code want} (names, top first); nothing when the names are not its cards. */
    private static void impose(Player p, List<String> want) {
        if (want == null) {
            MISMATCHED.incrementAndGet();
            return;
        }
        final List<Card> lib = LibraryOrder.topToBottom(p);
        if (lib.size() != want.size() || p.getCardsIn(ZoneType.Hand).size() != 0) {
            MISMATCHED.incrementAndGet();
            return;
        }
        final Map<String, List<Card>> byName = new HashMap<>();
        for (Card c : lib) {
            byName.computeIfAbsent(c.getName(), x -> new ArrayList<>()).add(c);
        }
        final List<Card> out = new ArrayList<>(want.size());
        for (String n : want) {
            final List<Card> cs = byName.get(n);
            if (cs == null || cs.isEmpty()) {
                MISMATCHED.incrementAndGet();
                return;
            }
            out.add(cs.remove(cs.size() - 1));
        }
        LibraryOrder.setFromTop(p, out);
        IMPOSED.incrementAndGet();
    }
}
