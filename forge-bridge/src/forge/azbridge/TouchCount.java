package forge.azbridge;

import forge.game.Game;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

/**
 * -Daz.touchcount (diagnostic): per combat roll-forward copy, how many cards the copy holds against how many cards its
 * roll-forward changed (the distinct card ids its typed deltas named after the copy was assembled -- assembly is quiet),
 * with the copy's and the roll's time. It says whether copying only what a rollout touches, or undoing what it changed,
 * could beat copying the whole game.
 */
public final class TouchCount {
    static final boolean ON = Deltas.TOUCH;
    private static final java.util.concurrent.atomic.LongAdder COPIES = new java.util.concurrent.atomic.LongAdder(),
            CARDS = new java.util.concurrent.atomic.LongAdder(), LIBRARY = new java.util.concurrent.atomic.LongAdder(),
            TOUCHED = new java.util.concurrent.atomic.LongAdder(), COPY_NS = new java.util.concurrent.atomic.LongAdder(),
            ROLL_NS = new java.util.concurrent.atomic.LongAdder();
    /** Copies by the share of their non-library cards touched: [0,5%), [5,10%), [10,20%), [20,40%), [40,100%]. */
    private static final java.util.concurrent.atomic.LongAdder[] SHARE = new java.util.concurrent.atomic.LongAdder[5];
    /** Copies by cards touched: 0, 1-2, 3-5, 6-10, 11-20, 21+. */
    private static final java.util.concurrent.atomic.LongAdder[] COUNT = new java.util.concurrent.atomic.LongAdder[6];

    static {
        for (int i = 0; i < SHARE.length; i++) {
            SHARE[i] = new java.util.concurrent.atomic.LongAdder();
        }
        for (int i = 0; i < COUNT.length; i++) {
            COUNT[i] = new java.util.concurrent.atomic.LongAdder();
        }
    }

    private TouchCount() {
    }

    static void record(Game copy, long copyNs, long rollNs) {
        int cards = 0;
        int lib = 0;
        for (final Player p : copy.getPlayers()) {
            for (final ZoneType zt : new ZoneType[]{ZoneType.Battlefield, ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile}) {
                cards += p.getZone(zt).size();
            }
            lib += p.getZone(ZoneType.Library).size();
        }
        cards += copy.getStackZone().size();
        final int touched = Deltas.touched(copy);
        COPIES.increment();
        CARDS.add(cards);
        LIBRARY.add(lib);
        TOUCHED.add(touched);
        COPY_NS.add(copyNs);
        ROLL_NS.add(rollNs);
        final double share = cards == 0 ? 0 : (double) touched / cards;
        SHARE[share < 0.05 ? 0 : share < 0.10 ? 1 : share < 0.20 ? 2 : share < 0.40 ? 3 : 4].increment();
        COUNT[touched == 0 ? 0 : touched <= 2 ? 1 : touched <= 5 ? 2 : touched <= 10 ? 3 : touched <= 20 ? 4 : 5].increment();
    }

    static String report() {
        if (!ON) {
            return "";
        }
        final long n = Math.max(1, COPIES.sum());
        final StringBuilder b = new StringBuilder(String.format("TOUCH COUNT (-Daz.touchcount): %,d roll-forward copies; per copy "
                        + "%.1f cards outside libraries (+%.1f in libraries), %.2f touched by the roll; copy %.3f ms, roll %.3f ms",
                COPIES.sum(), CARDS.sum() / (double) n, LIBRARY.sum() / (double) n, TOUCHED.sum() / (double) n,
                COPY_NS.sum() / 1e6 / n, ROLL_NS.sum() / 1e6 / n));
        b.append(" | share touched <5% / 5-10 / 10-20 / 20-40 / 40+: ");
        for (final java.util.concurrent.atomic.LongAdder a : SHARE) {
            b.append(a.sum()).append(' ');
        }
        b.append("| touched 0 / 1-2 / 3-5 / 6-10 / 11-20 / 21+: ");
        for (final java.util.concurrent.atomic.LongAdder a : COUNT) {
            b.append(a.sum()).append(' ');
        }
        return b.toString();
    }
}
