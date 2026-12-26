package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A LOOP OUR OWN CHOICES KEEP GOING ENDS BY OUR CHOOSING OTHERWISE. ***
 *
 * <p>The forced-window rule (NetAgent.LOOP_FORCED) ends a loop nobody can stop, and LoopGuard ends one on a game copy;
 * neither sees a loop made of real choices. Their Oblivion Ring, our Fiend Hunter and our Leonin Relic-Warder exiled and
 * returned each other forever because our seat said yes to both "may" triggers every time, the policy giving the same
 * answer to the same question on the same board -- until the game cap. Such a loop is ours to end (rule 104.4b's
 * optional part): a decision of ours that recurs, identically, on an identical board within one turn is a loop's, and
 * from its REPEAT-th occurrence we play the most probable option not yet taken there. When every option has been taken
 * and it still recurs, no choice of ours ends it, and the game is a loop draw.
 *
 * <p>"Identical" is the decision (seat, kind, prompt, every option's description), the step (a loop never leaves its
 * step, while quiet priority windows recur at every step of a turn) and the board (life, hand and library sizes, poison,
 * our own hand card by card, every card on the battlefield, in a graveyard, in exile or on the stack with its tapped
 * state, counters, power,
 * toughness and damage -- an opponent pumping one creature again and again is not a recurrence -- and the stack's
 * items). A card that leaves and returns keeps its id, so a loop's board recurs exactly; a board that changes -- a third
 * Squadron Hawk fetching the last one -- is a new decision, never a recurrence.
 *
 * <p>*** A RECURRENCE NEEDS SOMETHING TO HAVE HAPPENED SINCE. *** A loop moves cards: between two passes of it something
 * resolved or changed zones. The same question asked again with nothing in between is one action's sub-decision asked
 * twice (an optional cost re-asked as a cast is retried), not a loop, and answering it differently would change an
 * ordinary play. So an occurrence counts only when the game log holds more resolutions and zone changes than at the
 * decision's previous occurrence.
 *
 * <p>The state is the agent's, per game and turn (NetAgent.beginGame resets it), never a static map keyed by games.
 */
final class LoopBreak {
    /** The recurrence at which our choice is changed: the first. At temperature 0 the policy answers an identical
     *  decision identically, so once the decision recurs on an identical board the cycle is proven; waiting longer only
     *  plays it again. */
    static final int REPEAT = 2;
    static final AtomicLong BROKEN = new AtomicLong();
    static final AtomicLong EXHAUSTED = new AtomicLong();

    private int turn = Integer.MIN_VALUE;
    private final Map<Long, Integer> seen = new HashMap<>();
    private final Map<Long, BitSet> taken = new HashMap<>();
    /** Per decision key, the game's resolutions and zone changes at its previous occurrence. */
    private final Map<Long, Integer> lastProgress = new HashMap<>();

    void reset() {
        turn = Integer.MIN_VALUE;
        seen.clear();
        taken.clear();
        lastProgress.clear();
    }

    /**
     * The option to play at this decision: {@code pick} unless the decision has recurred REPEAT times this turn on this
     * board, then the most probable option ({@code probs}) not yet taken here; -1 when every option has been taken here.
     */
    int pick(Game g, int seat, String type, String prompt, List<ExternalDecisionOption> options, float[] probs, int pick) {
        final int t = g.getPhaseHandler() == null ? -1 : g.getPhaseHandler().getTurn();
        if (t != turn) {
            turn = t;
            seen.clear();
            taken.clear();
            lastProgress.clear();
        }
        long k = mix(board(g, seat), seat);
        k = mix(k, g.getPhaseHandler() == null || g.getPhaseHandler().getPhase() == null ? -1
                : g.getPhaseHandler().getPhase().ordinal());
        k = mix(k, String.valueOf(type).hashCode());
        k = mix(k, String.valueOf(prompt).hashCode());
        for (ExternalDecisionOption o : options) {
            k = mix(k, String.valueOf(o.description).hashCode());
        }
        final int prog = progress(g);
        final Integer before = lastProgress.put(k, prog);
        final int n = before != null && before == prog ? seen.get(k) : seen.merge(k, 1, Integer::sum);
        final BitSet done = taken.computeIfAbsent(k, x -> new BitSet());
        int out = pick;
        if (n >= REPEAT) {
            out = -1;
            for (int i = 0; i < options.size(); i++) {
                if (!done.get(i) && (out < 0 || probs[i] > probs[out])) {
                    out = i;
                }
            }
            if (out < 0) {
                EXHAUSTED.incrementAndGet();
                return -1;
            }
            if (out != pick && BROKEN.incrementAndGet() <= 20) {
                System.out.println("[loop] seat " + seat + " turn " + t + ": '" + prompt + "' recurred " + n
                        + " times on one board; playing " + options.get(out).description + " instead of "
                        + options.get(pick).description);
                System.out.flush();
            }
        }
        done.set(out);
        return out;
    }

    /** The game's resolutions and zone changes so far, from its log. */
    private static int progress(Game g) {
        int n = 0;
        for (forge.game.GameLogEntry e : g.getGameLog().getAllEntries()) {
            if (e.type() == forge.game.GameLogEntryType.STACK_RESOLVE || e.type() == forge.game.GameLogEntryType.ZONE_CHANGE) {
                n++;
            }
        }
        return n;
    }

    /**
     * The board's per-card part MAINTAINED, not walked. Each card on a battlefield (phased in), in a graveyard,
     * in exile or on the stack contributes {@link #contrib}; the sum is kept per game, and a typed delta of a kind the
     * contribution reads (zone, controller, tapped, phasing, counters, P/T, damage) re-reads that card's contribution
     * alone. Our hand by card is the same sum over the hand. A copy builds its own at its first question (counted).
     * -Daz.dboardaudit compares every answer with the walk.
     */
    static final boolean D_BOARD_AUDIT = AzFlags.on("dboardaudit");
    static final java.util.concurrent.atomic.AtomicLong DB_ASKED = new java.util.concurrent.atomic.AtomicLong(),
            DB_BUILDS = new java.util.concurrent.atomic.AtomicLong(), DB_CARDS = new java.util.concurrent.atomic.AtomicLong(),
            DB_WRONG = new java.util.concurrent.atomic.AtomicLong();
    private static final ZoneType[] BOARD_ZONES = {ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Stack};

    private static final class Kept {
        final java.util.HashMap<Integer, Long> contrib = new java.util.HashMap<>(), hand = new java.util.HashMap<>();
        long sum;
        /** Per seat: the sum over that seat's hand of mix(id, -7). */
        final java.util.HashMap<Integer, Long> handSum = new java.util.HashMap<>();
    }

    /** What a card adds to the board's per-card part, or null when it is in none of the board's zones. */
    private static Long contrib(Card c) {
        final forge.game.zone.Zone z = c.getZone();
        if (z == null) {
            return null;
        }
        final ZoneType zt = z.getZoneType();
        if (!(zt == ZoneType.Battlefield || zt == ZoneType.Graveyard || zt == ZoneType.Exile || zt == ZoneType.Stack)
                || !z.contains(c) || (zt == ZoneType.Battlefield && c.isPhasedOut())) {
            return null;
        }
        long ch = mix(c.getId(), zt.ordinal());
        ch = mix(ch, c.isTapped() ? 1 : 0);
        ch = mix(ch, c.getController() == null ? -1 : c.getController().getId());
        ch = mix(ch, c.getCounters().hashCode());
        ch = mix(ch, c.getNetPower());
        ch = mix(ch, c.getNetToughness());
        ch = mix(ch, c.getDamage());
        return ch;
    }

    private static Kept kept(Game g) {
        final Deltas.Sink sink = Deltas.sink(g, Deltas.BOARD);
        Kept k = g.azBoardHash instanceof Kept kk ? kk : null;
        if (k == null) {
            // the game's (or copy's) first question: the zones read once, the sink's pending changes already in it
            k = new Kept();
            DB_BUILDS.incrementAndGet();
            sink.drainCards((id, kind) -> { });
            for (final ZoneType z : BOARD_ZONES) {
                for (final Card c : g.getCardsIn(z)) {
                    final Long v = contrib(c);
                    if (v != null && k.contrib.put(c.getId(), v) == null) {
                        k.sum += v;
                    }
                }
            }
            for (final Player p : g.getRegisteredPlayers()) {
                long hs = 0;
                for (final Card c : p.getCardsIn(ZoneType.Hand)) {
                    hs += mix(c.getId(), -7);
                    k.hand.put(c.getId(), (long) p.getId());
                }
                k.handSum.put(p.getId(), hs);
            }
            g.azBoardHash = k;
            return k;
        }
        final Kept kk = k;
        sink.drainCards((id, kind) -> {
            DB_CARDS.incrementAndGet();
            final Long old = kk.contrib.remove(id);
            if (old != null) {
                kk.sum -= old;
            }
            final Long wasHand = kk.hand.remove(id);
            if (wasHand != null) {
                kk.handSum.merge(wasHand.intValue(), -mix(id, -7), Long::sum);
            }
            final Card c = g.azFindBuilt(id);
            if (c == null) {
                return;
            }
            final Long v = contrib(c);
            if (v != null) {
                kk.contrib.put(id, v);
                kk.sum += v;
            }
            if (c.getZone() != null && c.getZone().is(ZoneType.Hand) && c.getZone().contains(c) && c.getOwner() != null) {
                kk.hand.put(id, (long) c.getOwner().getId());
                kk.handSum.merge(c.getOwner().getId(), mix(id, -7), Long::sum);
            }
        });
        return kk;
    }

    /** The board, order-free: a sum of per-object hashes, so the zones' internal order does not matter. */
    private static long board(Game g, int seat) {
        DB_ASKED.incrementAndGet();
        final Kept k = kept(g);
        long h = 0;
        for (Player p : g.getRegisteredPlayers()) {
            long ph = mix(p.getId(), p.getLife());
            ph = mix(ph, p.getZone(ZoneType.Hand).size());
            ph = mix(ph, p.getZone(ZoneType.Library).size());
            ph = mix(ph, p.getPoisonCounters());
            h += ph;
        }
        final List<Player> regs = g.getRegisteredPlayers();
        if (seat >= 0 && seat < regs.size()) {
            h += k.handSum.getOrDefault(regs.get(seat).getId(), 0L);
        }
        h += k.sum;
        long s = g.getStack().size();
        for (forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
            s = mix(s, String.valueOf(si.getStackDescription()).hashCode());
        }
        final long out = mix(h, s);
        if (D_BOARD_AUDIT && out != boardWalk(g, seat) && DB_WRONG.incrementAndGet() <= 10) {
            System.out.println("[dboardaudit] maintained board hash differs from the walk, turn "
                    + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase());
        }
        return out;
    }

    static String dboardReport() {
        return String.format("BOARD HASH: %,d asked, %,d builds (a game's or copy's first), "
                + "%,d cards re-read from deltas%s", DB_ASKED.get(), DB_BUILDS.get(), DB_CARDS.get(),
                D_BOARD_AUDIT ? String.format("; audit: %,d answers differed from the walk (MUST be 0)", DB_WRONG.get()) : "");
    }

    /** The walk: the board read whole (the stock path, and the audit). */
    private static long boardWalk(Game g, int seat) {
        long h = 0;
        for (Player p : g.getRegisteredPlayers()) {
            long ph = mix(p.getId(), p.getLife());
            // the zones' sizes, not their cards handed out (a copy's library built) to take a size
            ph = mix(ph, p.getZone(ZoneType.Hand).size());
            ph = mix(ph, p.getZone(ZoneType.Library).size());
            ph = mix(ph, p.getPoisonCounters());
            h += ph;
        }
        // our own hand by card: two hands of one size are different boards (the opponent's hand is hidden, so only its
        // size enters)
        final List<Player> regs = g.getRegisteredPlayers();
        if (seat >= 0 && seat < regs.size()) {
            for (Card c : regs.get(seat).getCardsIn(ZoneType.Hand)) {
                h += mix(c.getId(), -7);
            }
        }
        for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Stack}) {
            for (Card c : g.getCardsIn(z)) {
                long ch = mix(c.getId(), z.ordinal());
                ch = mix(ch, c.isTapped() ? 1 : 0);
                ch = mix(ch, c.getController() == null ? -1 : c.getController().getId());
                ch = mix(ch, c.getCounters().hashCode());
                ch = mix(ch, c.getNetPower());
                ch = mix(ch, c.getNetToughness());
                ch = mix(ch, c.getDamage());
                h += ch;
            }
        }
        long s = g.getStack().size();
        for (forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
            s = mix(s, String.valueOf(si.getStackDescription()).hashCode());
        }
        return mix(h, s);
    }

    private static long mix(long h, long v) {
        h ^= v + 0x9E3779B97F4A7C15L + (h << 6) + (h >>> 2);
        return h * 0xBF58476D1CE4E5B9L;
    }

    static String report() {
        return String.format("LOOP BREAK: %,d recurring decisions answered otherwise, %,d with every "
                + "option tried (a loop draw)", BROKEN.get(), EXHAUSTED.get());
    }
}
