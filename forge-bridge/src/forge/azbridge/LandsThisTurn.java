package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.Zone;
import forge.game.zone.ZoneType;

/**
 * per player, the lands on their battlefield that entered it this turn (StateEncoder.turnHistory's land
 * count), MAINTAINED: a card delta of a kind that can change the answer (zone, controller, types, phasing) re-tests that
 * card alone, and a turn change empties every set -- a land's turn-in-zone is set only when it changes zone, so no
 * land from an earlier turn can count. A game's first question reads its battlefields once. -Daz.landsinaudit counts
 * the walk beside every answer.
 */
public final class LandsThisTurn {
    static final boolean AUDIT = AzFlags.on("landsinaudit");
    static final java.util.concurrent.atomic.LongAdder ASKED = new java.util.concurrent.atomic.LongAdder(),
            BUILT = new java.util.concurrent.atomic.LongAdder(), RETESTS = new java.util.concurrent.atomic.LongAdder(),
            AUDITED = new java.util.concurrent.atomic.LongAdder(), WRONG = new java.util.concurrent.atomic.LongAdder();

    private LandsThisTurn() {
    }

    private static final class State {
        final java.util.HashMap<Integer, java.util.Set<Integer>> byPlayer = new java.util.HashMap<>();
        int turn = Integer.MIN_VALUE;
    }

    private static boolean counts(Card c, int turn) {
        final Zone z = c.getZone();
        return z != null && z.getZoneType() == ZoneType.Battlefield && z.getPlayer() != null && !c.isPhasedOut()
                && c.isLand() && c.getTurnInZone() == turn && z.contains(c);
    }

    /** How many lands on {@code p}'s battlefield entered it this turn. */
    public static int count(Player p) {
        ASKED.increment();
        final Game g = p.getGame();
        final int turn = g.getPhaseHandler().getTurn();
        final Deltas.Sink sink = Deltas.sink(g, Deltas.LANDS_IN);
        State s = g.azLandsIn instanceof State ss ? ss : null;
        if (s == null || s.turn != turn) {
            // a game's first question, or a new turn: read once (a new turn's sets start from the board as it is)
            sink.drainCards((id, k) -> { });
            sink.drainGame();
            s = new State();
            s.turn = turn;
            BUILT.increment();
            for (final Player pl : g.getPlayers()) {
                final java.util.Set<Integer> set = new java.util.HashSet<>();
                for (final Card c : pl.getCardsIn(ZoneType.Battlefield)) {
                    if (c.isLand() && c.getTurnInZone() == turn) {
                        set.add(c.getId());
                    }
                }
                s.byPlayer.put(pl.getId(), set);
            }
            g.azLandsIn = s;
        } else {
            final State fs = s;
            sink.drainGame();
            sink.drainCards((id, k) -> {
                RETESTS.increment();
                for (final java.util.Set<Integer> set : fs.byPlayer.values()) {
                    set.remove(id);
                }
                final Card c = g.azFindBuilt(id);
                if (c != null && counts(c, turn)) {
                    fs.byPlayer.computeIfAbsent(c.getZone().getPlayer().getId(), x -> new java.util.HashSet<>()).add(id);
                }
            });
        }
        final java.util.Set<Integer> mine = s.byPlayer.get(p.getId());
        final int n = mine == null ? 0 : mine.size();
        if (AUDIT) {
            AUDITED.increment();
            int walk = 0;
            for (final Card c : p.getCardsIn(ZoneType.Battlefield)) {
                if (c.isLand() && c.getTurnInZone() == turn) {
                    walk++;
                }
            }
            if (walk != n) {
                WRONG.increment();
                if (WRONG.sum() <= 20) {
                    System.out.println("[landsinaudit] maintained " + n + ", walk " + walk + " for " + p + " turn " + turn);
                }
            }
        }
        return n;
    }

    static String report() {
        return String.format("LANDS THIS TURN: %,d questions, %,d boards read (a game's first "
                        + "question or a new turn), %,d cards re-tested from deltas%s", ASKED.sum(), BUILT.sum(), RETESTS.sum(),
                AUDIT ? String.format("; audit: %,d compared, %,d WRONG (MUST be 0)", AUDITED.sum(), WRONG.sum()) : "");
    }
}
