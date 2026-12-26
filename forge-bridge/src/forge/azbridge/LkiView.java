package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.keyword.KeywordInterface;
import forge.game.zone.ZoneType;

import java.util.concurrent.atomic.AtomicLong;

/** Last-state view counters, and -Daz.lkiviewaudit: the view compared with Forge's snapshot at every read. */
public final class LkiView {
    private LkiView() {
    }

    public static final AtomicLong ANCHORS = new AtomicLong();
    public static final AtomicLong DEPARTURES = new AtomicLong();
    public static final AtomicLong LOST = new AtomicLong();
    public static final AtomicLong WHOLESALE = new AtomicLong();
    public static final AtomicLong READS = new AtomicLong();
    public static final AtomicLong ORDER_DIFF = new AtomicLong();
    public static final AtomicLong STATE_DIFF = new AtomicLong();
    public static final AtomicLong MOVED_DIFF = new AtomicLong();
    public static final AtomicLong REUSED = new AtomicLong();
    public static final AtomicLong LKI_READS = new AtomicLong();
    public static final AtomicLong LKI_DIFF = new AtomicLong();
    public static final AtomicLong LKI_NO_SNAP = new AtomicLong();

    /** -Daz.lkiviewaudit: at a read of a departed card's LKI, Forge's snapshot entry against the copy its move made. */
    public static final AtomicLong LKI_PRESENT = new AtomicLong();

    public static void compareLki(Game g, Card c, Card lki, Card snap) {
        if (lki == c) {
            LKI_PRESENT.incrementAndGet();   // never left: read live, as the rules intend
            return;
        }
        LKI_READS.incrementAndGet();
        if (snap == null) {
            LKI_NO_SNAP.incrementAndGet();
            return;
        }
        final String a = print(lki);
        final String b = print(snap);
        if (!a.equals(b)) {
            LKI_DIFF.incrementAndGet();
            log(g, ZoneType.Battlefield, "a departed card's LKI differs: per-card copy " + a + " | snapshot " + b);
        }
    }
    private static final AtomicLong LOGGED = new AtomicLong();

    static String print(Card c) {
        final StringBuilder k = new StringBuilder();
        for (final KeywordInterface kw : c.getKeywords()) {
            k.append(kw.getOriginal()).append(',');
        }
        return c.getName() + "#" + c.getId() + " " + c.getNetPower() + "/" + c.getNetToughness() + " [" + c.getType() + "] kw="
                + k + " ctr=" + c.getCounters() + " dmg=" + c.getDamage() + " ctl=" + (c.getController() == null ? "-"
                : c.getController().getId()) + (c.isTapped() ? " T" : "");
    }

    public static void compare(Game g, ZoneType zt, CardCollection view, CardCollection real) {
        READS.incrementAndGet();
        boolean order = view.size() != real.size();
        for (int i = 0; !order && i < view.size(); i++) {
            order = view.get(i).getId() != real.get(i).getId();
        }
        if (order) {
            ORDER_DIFF.incrementAndGet();
            log(g, zt, "cards or order differ: view " + ids(view) + " | snapshot " + ids(real));
            return;
        }
        boolean present = false;
        for (int i = 0; i < view.size(); i++) {
            final String a = print(view.get(i));
            final String b = print(real.get(i));
            if (!a.equals(b)) {
                if (g.azViewHasDeparted(view.get(i).getId())) {
                    MOVED_DIFF.incrementAndGet();
                    log(g, zt, "a card that LEFT differs: view " + a + " | snapshot " + b);
                    return;
                }
                present = true;
            }
        }
        if (present) {
            STATE_DIFF.incrementAndGet();   // a card still there, read live: expected
        }
    }

    private static String ids(CardCollection cc) {
        final StringBuilder sb = new StringBuilder();
        for (final Card c : cc) {
            sb.append(c.getName()).append('#').append(c.getId()).append(' ');
        }
        return sb.toString();
    }

    private static void log(Game g, ZoneType zt, String what) {
        if (LOGGED.incrementAndGet() <= 25) {
            final String caller = StackWalker.getInstance().walk(s -> s.map(f -> f.getClassName().replace("forge.game.", "")
                    + "." + f.getMethodName()).filter(f -> !f.startsWith("forge.azbridge.LkiView") && !f.startsWith("Game.azView")
                    && !f.startsWith("Game.getLastState")).limit(3).reduce((a, b) -> a + " < " + b).orElse("?"));
            System.out.println("[lkiview] " + zt + " (" + (GameSession.isLiveGame(g) ? "live" : "copy") + ", turn "
                    + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase() + ", read by " + caller + "): " + what);
        }
    }

    public static String report() {
        return String.format("LKI VIEW: no last-state snapshot; LKI reads of cards that LEFT %,d (AUDIT: %,d differ "
                        + "from Forge's snapshot entry, %,d had no snapshot entry); reads of cards still there (live) %,d%n",
                LKI_READS.get(), LKI_DIFF.get(), LKI_NO_SNAP.get(), LKI_PRESENT.get())
                + String.format("  [old view counters: %,d anchors, %,d reused, %,d copied, %,d lost, %,d wholesale]%s%n",
                ANCHORS.get(), REUSED.get(), DEPARTURES.get(), LOST.get(), WHOLESALE.get(),
                Game.AZ_LKI_VIEW_AUDIT ? String.format(" | AUDIT: %,d reads compared, %,d with different cards or order (MUST be 0), "
                        + "%,d where a card that LEFT differs (MUST be 0), %,d where a card still there is read live (expected)",
                        READS.get(), ORDER_DIFF.get(), MOVED_DIFF.get(), STATE_DIFF.get()) : "");
    }
}
