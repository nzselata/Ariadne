package forge.azbridge;

import forge.deck.CardPool;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.keyword.Keyword;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeSet;

/**
 * *** THE SPOTS WHERE A TRICK COULD HAVE BEEN CAST AND WAS NOT, AND WHAT CASTING WOULD HAVE GAINED (a trace). *** Reading
 * weighs each hidden trick by the deal alone (CombatTricks.readChance); nothing here changes that. What a pass says
 * depends on what hiding a trick is worth in later fights, and that is known only from games where both sides read and
 * bluff, so passes are traced, not read: -Daz.trace=trickspots.
 *
 * <p>*** THE SPOT. *** Blockers are declared; one of their creatures is in a single block (an attacker with one blocker,
 * or a blocker on one attacker); a pump of their estimate (OppEstimate.unseenExpected, CombatTricks.hiddenCandidates:
 * payable from their untapped sources at that moment) would turn the fight from "does not both survive and kill" into
 * "survives and kills" -- the user's rule for a trick that nets them more than the card it costs. If the first damage
 * step then begins with no spell of theirs cast in between and both creatures still in that combat, they passed the
 * spot for each such trick.
 *
 * <p>*** NO PASS RATE IS FITTED ON ANY PILOT. *** How often a holder passes is their strategy; our own pilot never
 * sandbags by construction (its value head prices boards, not our belief), so a rate measured on it reads a player who
 * never hides a trick, and a holder who passes one good spot would then blow out the block we make believing it gone.
 * Each spot's trace line carries g per trick: their best answer with the trick against their best answer that never
 * casts it, valued from THEIR seat at the spot by the observing seat's solver (CombatSolver.passValues: their hand the
 * trick plus mean cards of our estimate, as reading's cells), on the cells' value scale. At equilibrium a holder passes
 * only as often as keeping the trick hidden pays them g; that worth comes from games where both sides read and bluff.
 *
 * <p>Tracked only when the trace is on, on live games (GameSession.bindLiveGame), so every other run computes nothing
 * here. Pumps only, single blocks only.
 */
final class TrickSpots {

    /** Passed spots whose gain could not be valued (no trick game built there): not counted as evidence. */
    static final java.util.concurrent.atomic.AtomicLong NO_GAIN = new java.util.concurrent.atomic.AtomicLong();
    /** Tricks whose gain was valued at a spot. */
    static final java.util.concurrent.atomic.AtomicLong GAINS = new java.util.concurrent.atomic.AtomicLong();

    static final String TRACE = AzFlags.tracePath("trickspots");

    /** Whether anything here runs: the trace. */
    static boolean active() {
        return !TRACE.isEmpty();
    }

    private final String sessionId;
    private final CardPool[] pools;
    /** player id -> the spot open since blockers were declared, until the first damage step. */
    private final Map<Integer, Open> open = new HashMap<>();

    /** {@code gains}: per trick name, their {cast, pass} values at the spot (CombatSolver.passValues), when valued. */
    private record Open(int castAtBlocks, List<Card[]> pairs, TreeSet<String> estClear, TreeSet<String> realClear,
                        int hand, int turn, Map<String, float[]> gains) {}

    /**
     * Their {cast, pass} values for each of {@code names} at this spot, valued by the OTHER seat's solver from {@code p}'s
     * side; empty when the other seat is not our net (only our net reads, and the fit is on our pilot's hands).
     */
    private static Map<String, float[]> gains(Game g, Player p, TreeSet<String> names, Map<String, Double> unseen) {
        final Map<String, float[]> out = new HashMap<>();
        final Player o = g.getPlayers().stream().filter(x -> !x.equals(p)).findFirst().orElse(null);
        if (o == null || !(o.getController() instanceof ExternalController ec) || ec.isForgeAiSession()) {
            return out;
        }
        final NetAgent agent = ec.solverAgent();
        final Combat c = g.getCombat();
        if (agent == null || c == null) {
            return out;
        }
        final Map<String, Double> one = new HashMap<>();
        for (String n : names) {
            one.put(n, 1.0);
        }
        final Map<String, List<CombatTricks.Entry>> byName = new java.util.TreeMap<>();
        for (CombatTricks.Hidden h : CombatTricks.hiddenCandidates(p, one)) {
            byName.computeIfAbsent(h.name(), k -> new ArrayList<>()).add(h.entry());
        }
        if (byName.isEmpty()) {
            return out;
        }
        final List<String> ns = new ArrayList<>(byName.keySet());
        final List<List<CombatTricks.Entry>> es = new ArrayList<>();
        for (String n : ns) {
            es.add(byName.get(n));
        }
        try {
            final float[][] v = new CombatSolver(ec, agent, o).passValues(c, p, es, unseen);
            for (int k = 0; k < ns.size(); k++) {
                out.put(ns.get(k), v[k]);
                GAINS.incrementAndGet();
            }
        } catch (RuntimeException e) {
            Failures.fail("TrickSpots.gains", e);
        }
        return out;
    }

    /** Their gain from casting, on their seat's value scale, NaN when not valued. */
    private static double gainOf(float[] cp) {
        if (cp == null || Float.isNaN(cp[0]) || Float.isNaN(cp[1])) {
            return Double.NaN;
        }
        return cp[0] - cp[1];
    }

    private TrickSpots(String sessionId, CardPool[] pools) {
        this.sessionId = sessionId;
        this.pools = pools;
    }

    /**
     * A live game's tracker, or null when nothing here is active. *** OWNED BY ITS GameSession ***, never by a map keyed
     * on the game: the open spot holds the game's cards, so a map value would keep the game alive.
     */
    static TrickSpots create(String sessionId, CardPool[] pools) {
        return active() ? new TrickSpots(sessionId, pools) : null;
    }

    /** The event subscriber that feeds this tracker from {@code g}. */
    Object subscriber(Game g) {
        final TrickSpots t = this;
        return new Object() {
            @com.google.common.eventbus.Subscribe
            public void onBlockers(forge.game.event.GameEventBlockersDeclared e) {
                t.blockers(g);
            }

            @com.google.common.eventbus.Subscribe
            public void onPhase(forge.game.event.GameEventTurnPhase e) {
                final PhaseType p = e.phase();
                if (p == PhaseType.COMBAT_FIRST_STRIKE_DAMAGE || p == PhaseType.COMBAT_DAMAGE || p == PhaseType.COMBAT_END
                        || p == PhaseType.MAIN2 || p == PhaseType.END_OF_TURN || p == PhaseType.CLEANUP) {
                    t.damage(g);
                }
            }
        };
    }

    private synchronized void blockers(Game g) {
        try {
            open.clear();
            final Combat c = g.getCombat();
            if (c == null) {
                return;
            }
            for (Player p : g.getPlayers()) {
                final List<Card[]> pairs = singleBlocks(c, p);
                if (pairs.isEmpty()) {
                    continue;
                }
                final int seat = g.getPlayers().indexOf(p);
                final CardPool observer = pools == null || seat < 0 || 1 - seat >= pools.length ? null : pools[1 - seat];
                final TreeSet<String> est = new TreeSet<>();
                final Map<String, Double> unseen = OppEstimate.unseenExpected(g, p, observer);
                for (CombatTricks.Hidden h : CombatTricks.hiddenCandidates(p, unseen)) {
                    if (clears(p, h.entry(), pairs)) {
                        est.add(h.name());
                    }
                }
                final TreeSet<String> real = new TreeSet<>();
                if (!TRACE.isEmpty()) {
                    final List<CombatTricks.Entry> re = new ArrayList<>();
                    for (Card card : p.getCardsIn(ZoneType.Hand)) {
                        re.clear();
                        CombatTricks.handEntriesInto(p, card, re, true);
                        for (CombatTricks.Entry en : re) {
                            if (Boolean.TRUE.equals(ManaPlans.hasPlan(en.sa(), p)) && clears(p, en, pairs)) {
                                real.add(card.getName().toLowerCase(Locale.ROOT));
                            }
                        }
                    }
                }
                if (!est.isEmpty() || !real.isEmpty()) {
                    final TreeSet<String> names = new TreeSet<>(est);
                    names.addAll(real);
                    open.put(p.getId(), new Open(p.getSpellsCastThisTurn(), pairs, est, real,
                            p.getCardsIn(ZoneType.Hand).size(), g.getPhaseHandler().getTurn(),
                            gains(g, p, names, unseen)));
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("TrickSpots.blockers", e);
        }
    }

    private synchronized void damage(Game g) {
        if (open.isEmpty()) {
            return;
        }
        try {
            final Combat c = g.getCombat();
            for (Player p : g.getPlayers()) {
                final Open o = open.get(p.getId());
                if (o == null) {
                    continue;
                }
                boolean intact = c != null;
                for (Card[] pr : o.pairs) {
                    intact &= c != null && pr[0].isInPlay() && pr[1].isInPlay() && c.isAttacking(pr[0])
                            && c.isBlocking(pr[1]);
                }
                final boolean cast = p.getSpellsCastThisTurn() != o.castAtBlocks;
                final boolean passedHere = intact && !cast;
                if (passedHere) {
                    // no gains at all: the other seat is not our net
                    for (String n : o.gains.isEmpty() ? java.util.Set.<String>of() : o.estClear) {
                        if (Double.isNaN(gainOf(o.gains.get(n)))) {
                            NO_GAIN.incrementAndGet();
                        }
                    }
                }
                if (!TRACE.isEmpty() && intact) {
                    final StringBuilder gs = new StringBuilder();
                    for (Map.Entry<String, float[]> e : new java.util.TreeMap<>(o.gains).entrySet()) {
                        gs.append(gs.length() == 0 ? "" : "|").append(e.getKey()).append('=').append(
                                String.format(Locale.ROOT, "%.5f/%.5f", e.getValue()[0], e.getValue()[1]));
                    }
                    trace().line(String.join("\t", sessionId, String.valueOf(o.turn), String.valueOf(g.getPlayers()
                                    .indexOf(p)), String.valueOf(o.hand), cast ? "1" : "0", String.join("|", o.realClear),
                            String.join("|", o.estClear), gs.toString()));
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("TrickSpots.damage", e);
        } finally {
            open.clear();
        }
    }

    /** {@code p}'s creatures in a single block, as (attacker, blocker) pairs. */
    private static List<Card[]> singleBlocks(Combat c, Player p) {
        final List<Card[]> out = new ArrayList<>();
        for (Card a : c.getAttackers()) {
            final List<Card> bs = new ArrayList<>(c.getBlockers(a));
            if (bs.size() != 1) {
                continue;
            }
            final Card b = bs.get(0);
            if (c.getAttackersBlockedBy(b).size() != 1) {
                continue;
            }
            if (p.equals(a.getController()) || p.equals(b.getController())) {
                out.add(new Card[]{a, b});
            }
        }
        return out;
    }

    /** Does this pump, cast by {@code who} on their creature of some pair, turn the fight into "survives and kills"? */
    private static boolean clears(Player who, CombatTricks.Entry e, List<Card[]> pairs) {
        if (e.kind() != CombatTricks.PUMP || (e.p() <= 0 && e.t() <= 0 && !firstStrike(e.kws()))) {
            return false;
        }
        for (Card[] pr : pairs) {
            final Card mine = pr[0].getController().equals(who) ? pr[0] : pr[1].getController().equals(who) ? pr[1] : null;
            if (mine == null) {
                continue;
            }
            final Card theirs = mine == pr[0] ? pr[1] : pr[0];
            if (!wins(mine, theirs, 0, 0, false) && wins(mine, theirs, e.p(), e.t(), firstStrike(e.kws()))) {
                return true;
            }
        }
        return false;
    }

    private static boolean firstStrike(List<String> kws) {
        return kws != null && (kws.contains("First Strike") || kws.contains("Double Strike"));
    }

    /** With +p/+t (and first strike if granted), does {@code c} both kill {@code o} and survive the fight? */
    private static boolean wins(Card c, Card o, int p, int t, boolean grantFs) {
        final int cPow = Math.max(0, CardStats.damage(c) + p);
        final int cLeft = CardStats.toughness(c) + t - c.getDamage();
        final int oPow = Math.max(0, CardStats.damage(o));
        final int oLeft = CardStats.toughness(o) - o.getDamage();
        final boolean kills = cPow > 0 && (c.hasKeyword(Keyword.DEATHTOUCH) || cPow >= oLeft)
                && !CrackBack.survivesDeath(o);
        if (!kills) {
            return false;
        }
        final boolean cFirst = grantFs || c.hasKeyword(Keyword.FIRST_STRIKE) || c.hasKeyword(Keyword.DOUBLE_STRIKE);
        final boolean oFirst = o.hasKeyword(Keyword.FIRST_STRIKE) || o.hasKeyword(Keyword.DOUBLE_STRIKE);
        if (cFirst && !oFirst) {
            return true;                                  // it kills before the other strikes back
        }
        final boolean dies = oPow > 0 && (o.hasKeyword(Keyword.DEATHTOUCH) || oPow >= cLeft);
        return !dies || CrackBack.survivesDeath(c);
    }

    private static volatile AppendLog trace;

    private static AppendLog trace() {
        AppendLog l = trace;
        if (l == null) {
            synchronized (TrickSpots.class) {
                if (trace == null) {
                    try {
                        trace = AppendLog.at(java.nio.file.Paths.get(TRACE))
                                .header("game\tturn\tseat\thand\tcast\treal_clear\test_clear\tgains\n")
                                .headerIntoEmpty(false).createParent()
                                .onFail(e -> Failures.fail("TrickSpots.trace", e)).open();
                    } catch (java.io.IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }
                l = trace;
            }
        }
        return l;
    }
}
