package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * The SBA check over what changed, and the event stream's card-level readers.
 *
 * <p>The SBA changed-card set (Game.azSbaCards) subscribes to the card change channel (Deltas.note: the SBA and
 * characteristic notes reach {@link #sbaMark}); every game event reaches {@link #onEvent} with its EventKinds kind, which
 * marks the next check full for a change no card was told about and counts or taints the maintained statics
 * (MStatics.unnamed, Deltas.noteUnnamedCard). Changes made while the LKI copier builds a throwaway copy (LKI_COPYING)
 * are not the game's and are dropped. Card.isLKI() is NOT a test for a throwaway copy: Forge also sets it on real cards
 * (a cast's alternate host), and a permanent carrying it would have every change dropped.
 */
public final class IncStatics {
    private IncStatics() {
    }

    /**
     * A state-based-action check looks only at what changed since the last one. Every card whose
     * characteristics, damage, counters, attachment, control, phasing or zone changed is recorded on its game
     * (Game.azSbaCards); the first pass of a check runs the per-card actions on the battlefield cards among them (and
     * on cards attached to them or that they are attached to), the token check on the others, and the legend,
     * planeswalker and world rules only when one of them is legendary, a planeswalker or a world. A pass after an action,
     * the first check of a game, a game without an event feed, and any change that cannot be attributed to a card
     * (an unclassified event) run Forge's full check. The game-over check always runs. -Daz.incsbaaudit follows every
     * incremental pass that found nothing with Forge's full pass: it must find nothing.
     */
    public static final boolean SBA_AUDIT = AzFlags.on("incsbaaudit");
    public static final AtomicLong SBA_INC = new AtomicLong();
    public static final AtomicLong SBA_FULL = new AtomicLong();
    public static final AtomicLong SBA_CARDS = new AtomicLong();
    public static final AtomicLong SBA_RULES = new AtomicLong();
    public static final AtomicLong SBA_AUDITED = new AtomicLong();
    public static final AtomicLong SBA_VIOLATIONS = new AtomicLong();
    public static final AtomicLong SBA_SKIPPED = new AtomicLong();
    public static final AtomicLong SBA_SKIP_AUDITED = new AtomicLong();
    /** Why a check ran Forge's full pass, and why a check was not skipped: the readout names the cause to fix. */
    public static final Map<String, AtomicLong> SBA_FULL_WHY = new ConcurrentHashMap<>();
    public static final Map<String, AtomicLong> SBA_NOSKIP_WHY = new ConcurrentHashMap<>();

    public static void tally(Map<String, AtomicLong> m, String why) {
        m.computeIfAbsent(why, k -> new AtomicLong()).incrementAndGet();
    }



    /**
     * The SBA changed set's subscription to the card change channel (Deltas.note): {@code c} had an SBA-relevant or a
     * characteristic change; {@code sbaNote} for the former, which the audit traces.
     */
    static void sbaMark(Card c, boolean sbaNote) {
        final Game g = c.getGame();
        if (g != null) {
            g.azSbaCards.add(c);
            if (sbaNote && SBA_AUDIT) {
                // frames: this, Deltas.note, Deltas.noteSba, then the setter that sent it
                LAST_TOUCH.put(c, StackWalker.getInstance().walk(s -> s.skip(3).limit(4)
                        .map(f -> f.getClassName().replace("forge.game.", "") + "." + f.getMethodName() + ":" + f.getLineNumber())
                        .reduce((a, b) -> a + " < " + b).orElse("?")));
            }
        } else if (sbaNote && SBA_AUDIT) {
            NO_GAME.incrementAndGet();
        }
    }

    /** -Daz.incsbaaudit: an SBA note from a card under the LKI copier, dropped. */
    static void sbaDroppedInCopy() {
        if (SBA_AUDIT) {
            SKIPPED_IN_COPY.incrementAndGet();
        }
    }

    /** -Daz.incsbaaudit: who last marked each card (weak), and what the last incremental pass of each game worked from. */
    public static final Map<Card, String> LAST_TOUCH = java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());
    static final AtomicLong NO_GAME = new AtomicLong();
    static final AtomicLong SKIPPED_IN_COPY = new AtomicLong();

    public static String explain(Game g, Iterable<Card> missed) {
        if (missed == null) {
            return "";
        }
        final StringBuilder sb = new StringBuilder();
        for (final Card c : missed) {
            sb.append(System.lineSeparator()).append("      ").append(c).append(": zone ").append(c.getZone())
                    .append(", last marked by ").append(LAST_TOUCH.get(c));
        }
        return sb.toString();
    }

    /** -Daz.incsbaaudit: Forge's full check acted on a card the incremental pass would not have looked at. */
    public static void sbaMissed(Game g, String what, Card c) {
        SBA_VIOLATIONS.incrementAndGet();
        if (SBA_VIOLATIONS.get() <= 20) {
            System.out.println("[incsba] MISSED (" + (GameSession.isLiveGame(g) ? "live" : "copy") + ", turn "
                    + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase() + "): " + what + " " + c
                    + " acted, not in the changed set; last marked by " + LAST_TOUCH.get(c));
        }
    }

    @SuppressWarnings("unchecked")
    public static void sbaViolation(Game g, Object noReg, Object des, Object sac, Object unattach) {
        SBA_VIOLATIONS.incrementAndGet();
        if (SBA_VIOLATIONS.get() <= 20) {
            if (des instanceof Iterable) {
                System.out.println("[incsba] missed cards:" + explain(g, (Iterable<Card>) des)
                        + " | marks dropped (no game / inside an LKI copy): " + NO_GAME.get() + " / " + SKIPPED_IN_COPY.get());
            }
            System.out.println("[incsba] VIOLATION (" + (GameSession.isLiveGame(g) ? "live" : "copy") + ", turn "
                    + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase() + "): the full check acted after the "
                    + "incremental one found nothing | destroyed/sacrificed for toughness, aura etc: " + noReg + " | lethal damage: "
                    + des + " | sacrificed: " + sac + " | unattached: " + unattach);
        }
    }

    public static String sbaReport() {
        return String.format("INCREMENTAL SBA: %,d checks skipped (nothing changed), %,d passes looked only at what changed "
                        + "(%,d of them after an action; %,d battlefield cards checked in all, %,d ran a legend/planeswalker/world/speed "
                        + "rule, %,d rule reads from the battlefield's carriers), %,d ran Forge's full check%s%n",
                SBA_SKIPPED.get(), SBA_INC.get(), forge.game.GameAction.AZ_SBA_LATER_PASSES.get(), SBA_CARDS.get(), SBA_RULES.get(),
                forge.game.GameAction.AZ_SBA_CARRIER_READS.get(), SBA_FULL.get(),
                SBA_AUDIT ? String.format(" | AUDIT: %,d skips re-run as full checks, %,d passes run in full and compared, "
                        + "%,d actions on cards the incremental check would not have looked at, %,d carrier lists differing from "
                        + "the walk (both MUST be 0)", SBA_SKIP_AUDITED.get(),
                        SBA_AUDITED.get(), SBA_VIOLATIONS.get(), forge.game.GameAction.AZ_SBA_CARRIER_WRONG.get()) : "")
                + causes("  full check, cause: ", SBA_FULL_WHY) + causes("  not skipped, first reason: ", SBA_NOSKIP_WHY);
    }

    private static String causes(String head, Map<String, AtomicLong> m) {
        final StringBuilder sb = new StringBuilder();
        m.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get())).limit(12)
                .forEach(e -> sb.append(String.format("%s%,9d  %s%n", head, e.getValue().get(), e.getKey())));
        return sb.toString();
    }

    private static void logTaint(Game g, forge.game.event.GameEvent ev) {
        if (!(ev instanceof forge.game.event.GameEventZone)) {   // Zone.setCards names its own cards
            Deltas.noteUnnamedCard(g, ev.getClass().getSimpleName());
        }
    }

    /**
     * An event's card bits: one that moves no card bit is counted (MStatics.unnamed); one that moves a card bit without
     * naming its card is a taint. An event that names its card needs nothing here: the card's own setters emitted its
     * typed deltas.
     */
    private static void logEvent(Game g, forge.game.event.GameEvent ev, EventKinds.Kind kind, long b) {
        if ((b & EventKinds.CARD_BITS) == 0) {
            if (b != 0) {
                MStatics.unnamed(g, ev.getClass().getSimpleName(), kind);   // a change no card carries
            }
            return;
        }
        if (!EventKinds.namesItsCard(ev, kind)) {
            logTaint(g, ev);
        }
    }

    /** Depth of Zone.getLKICopy on this thread: the zone objects it builds fire events about zones that are not the game's. */
    public static final ThreadLocal<int[]> LKI_COPYING = ThreadLocal.withInitial(() -> new int[1]);

    /** Every event of a tracked game passes here (MutationEpoch's subscriber), with its kind (EventKinds). */
    public static void onEvent(Game g, forge.game.event.GameEvent ev, EventKinds.Kind kind) {
        if (g != null) {
            Deltas.onEvent(g, ev, kind);
        }
        if (g != null && LKI_COPYING.get()[0] == 0) {
            final long b = EventKinds.cardBits(ev, kind);
            if ((b & EventKinds.ALL) != 0 && !kind.namedElsewhere) {
                g.azSbaAll = true;   // a change no card was told about: the next SBA check runs in full
                g.azSbaAllWhy = ev.getClass().getSimpleName();
            }
            logEvent(g, ev, kind, b);
        }
    }
}
