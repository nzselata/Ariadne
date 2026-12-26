package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;
import forge.item.PaperCard;

import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;

/**
 * What our agent thinks of the HUMAN's choices, shown to them in Forge's app when they turn it on: their draft picks
 * (the drafter's logits over the pack), their mulligans (the mulligan head's win estimates for keeping and for
 * mulliganing) and their spells and land drops (the pilot's policy over the options at their priority). Three
 * toggles, off by default, kept in the app's user folder.
 *
 * <p>*** THE HUMAN'S VIEW ONLY. *** Every estimate is made from the human's seat: the play hints encode the game for
 * that seat exactly as our own seat is encoded for itself, the opponent's hand and library an estimate, never their
 * cards. A hint changes nothing about how our agent plays: it is scored by its own agent and a controller that is not
 * the human's (the human's choices are still theirs), and our seat's agent and its memory of the game are untouched.
 *
 * <p>Scores are the net's logits over the options shown, rescaled so the best is 100 and the worst 0: they rank the
 * options against each other and say nothing about how good the best one is.
 */
public final class Hints {

    public static final String DRAFT = "draft", MULLIGAN = "mulligan", PLAY = "play";
    private static final Map<String, Boolean> ON = new HashMap<>();
    private static volatile boolean loaded;

    private Hints() {
    }

    private static Path file() {
        final String u = Job.str("forgeuserdir", "");
        return u.isEmpty() ? null : Path.of(u, "azhints.properties");
    }

    private static synchronized void load() {
        if (loaded) {
            return;
        }
        loaded = true;
        final Path f = file();
        if (f == null || !Files.isRegularFile(f)) {
            return;
        }
        final Properties p = new Properties();
        try (InputStream in = Files.newInputStream(f)) {
            p.load(in);
            for (String k : new String[]{DRAFT, MULLIGAN, PLAY}) {
                ON.put(k, "true".equals(p.getProperty(k)));
            }
        } catch (Exception e) {
            System.out.println("HINTS: could not read " + f + ": " + e);
        }
    }

    /** Whether hints of this kind are shown (only in an app where our agent plays). */
    public static boolean on(String kind) {
        if (!ForgeHost.ON) {
            return false;
        }
        load();
        return ON.getOrDefault(kind, false);
    }

    public static synchronized void set(String kind, boolean on) {
        load();
        ON.put(kind, on);
        final Path f = file();
        if (f == null) {
            return;
        }
        final Properties p = new Properties();
        ON.forEach((k, v) -> p.setProperty(k, Boolean.toString(v)));
        try {
            Files.createDirectories(f.getParent());
            try (OutputStream out = Files.newOutputStream(f)) {
                p.store(out, "Forge AZ: which agent hints are shown");
            }
        } catch (Exception e) {
            System.out.println("HINTS: could not write " + f + ": " + e);
        }
    }

    /** 100 x (x - min) / (max - min) over the finite values; NaN stays NaN; all equal reads 100. */
    static double[] rescale(float[] x) {
        double lo = Double.POSITIVE_INFINITY;
        double hi = Double.NEGATIVE_INFINITY;
        for (float v : x) {
            if (!Float.isNaN(v)) {
                lo = Math.min(lo, v);
                hi = Math.max(hi, v);
            }
        }
        final double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = Float.isNaN(x[i]) ? Double.NaN : hi > lo ? 100.0 * (x[i] - lo) / (hi - lo) : 100.0;
        }
        return out;
    }

    // ------------------------------------------------------------------ draft

    /** The human's current pack, card name -> score (NaN: a card the drafter does not rank, a basic). */
    private static volatile Map<String, Double> draftScores = Map.of();

    /** The scores of the pack the human is looking at (ForgeHost.humanDraftPack); the logits are always computed, so
     *  turning the hint on mid-pack shows them. */
    static void setDraftScores(List<PaperCard> pack, float[] logits) {
        final double[] s = rescale(logits);
        final Map<String, Double> m = new HashMap<>();
        for (int i = 0; i < pack.size(); i++) {
            m.put(pack.get(i).getName(), s[i]);
        }
        draftScores = m;
    }

    /** The draft Ranking column's sort key for a card of the human's pack (best first), null for any other card. */
    public static Comparable<?> draftSortKey(PaperCard c) {
        final Double s = draftScores.get(c.getName());
        if (s == null) {
            return null;
        }
        return !on(DRAFT) ? 0.0 : s.isNaN() ? 1000.0 : -s;
    }

    /** The draft Ranking column's text for a card of the human's pack, null for any other card. Blank with the hint
     *  off: Forge's own ranking is a hint too. */
    public static Object draftDisplay(PaperCard c) {
        final Double s = draftScores.get(c.getName());
        if (s == null) {
            return null;
        }
        return !on(DRAFT) || s.isNaN() ? "" : (Object) (double) Math.round(s);
    }

    /** The draft image view's rank badge for a card of the human's pack: its score 0-100, -1 for no badge (the hint off,
     *  or a card the drafter does not rank); null for any other card (Forge's own rank). */
    public static Integer draftBadge(PaperCard c) {
        final Double s = draftScores.get(c.getName());
        if (s == null) {
            return null;
        }
        return !on(DRAFT) || s.isNaN() ? -1 : (int) Math.round(s);
    }

    // ------------------------------------------------------------------ mulligan

    /** The mulligan hint for the human's opening hand: "" when off or when the head cannot judge it. */
    public static String mulliganText(Player human, Player startingPlayer) {
        if (!on(MULLIGAN) || human == null) {
            return "";
        }
        try {
            final MulliganHead mh = MulliganHead.ACTIVE;
            if (mh == null) {
                return "\n\n[Agent: no mulligan head loaded]";
            }
            final List<String> hand = new ArrayList<>();
            for (Card c : human.getCardsIn(ZoneType.Hand)) {
                hand.add(c.getName());
            }
            final List<String> deck = new ArrayList<>(hand);
            for (Card c : human.getCardsIn(ZoneType.Library)) {
                deck.add(c.getName());
            }
            final int k = human.getStats().getMulliganCount();
            final double[] h = mh.hint(hand, deck, k, human == startingPlayer);
            if (h == null) {
                return "\n\n[Agent: a card in this hand is unknown to the mulligan head]";
            }
            return String.format(Locale.ROOT, "\n\n[Agent: keep %.0f%% to win, mulligan %.0f%% -- it would %s]",
                    100 * h[0], 100 * h[1], MulliganHead.worseByMargin(logit(h[0]), logit(h[1])) ? "MULLIGAN" : "KEEP");
        } catch (RuntimeException e) {
            return "\n\n[Agent: " + e + "]";
        }
    }

    private static double logit(double p) {
        return Math.log(p / (1 - p));
    }

    // ------------------------------------------------------------------ play

    /** At most this many options are listed, best first. */
    private static final int SHOW = 5;

    /**
     * The play hint at the human's priority: the options they have, as our pilot would score them in their seat,
     * best first. "" when off, outside a game our agent plays, or when the human has a single option.
     */
    public static String playText(Player human) {
        if (!on(PLAY) || human == null) {
            return "";
        }
        try {
            final ForgeHost.HintSeat hs = ForgeHost.hintSeat(human);
            if (hs == null) {
                return "";
            }
            final List<ExternalDecisionOption> options = hs.ctl().hintSpellOptions();
            if (options.size() < 2) {
                return "";
            }
            hs.agent().lastLogits = null;
            final int moveId = hs.agent().decide(hs.ctl(), "spell", "Choose a spell or ability to play", options);
            final float[] lg = hs.agent().lastLogits;
            if (lg == null || lg.length != options.size()) {
                return "";
            }
            final double[] s = rescale(lg);
            final Integer[] order = new Integer[options.size()];
            for (int i = 0; i < order.length; i++) {
                order[i] = i;
            }
            java.util.Arrays.sort(order, (a, b) -> Double.compare(s[b], s[a]));
            // the same play offered by several copies (two Mountains in hand) is one line
            final Map<String, Integer> copies = new java.util.LinkedHashMap<>();
            final Map<String, Integer> first = new HashMap<>();
            for (Integer i : order) {
                final String d = describe(options.get(i));
                copies.merge(d, 1, Integer::sum);
                first.putIfAbsent(d, i);
            }
            final StringBuilder sb = new StringBuilder("\n\n[Agent's view of your options]");
            int r = 0;
            for (Map.Entry<String, Integer> e : copies.entrySet()) {
                if (r++ >= SHOW) {
                    sb.append("\n      ... ").append(copies.size() - SHOW).append(" more");
                    break;
                }
                final int i = first.get(e.getKey());
                final boolean pick = options.get(i).moveId == moveId;
                sb.append(String.format(Locale.ROOT, "\n %3.0f  %s%s%s", s[i], e.getKey(),
                        e.getValue() > 1 ? " (x" + e.getValue() + ")" : "",
                        pick && r > 1 ? "   <- it would play this" : ""));
            }
            return sb.toString();
        } catch (RetiredGameException e) {
            throw e;
        } catch (Exception e) {
            System.out.println("HINTS: play hint failed: " + e);
            return "";
        }
    }

    private static String describe(ExternalDecisionOption o) {
        if (o.isPass) {
            return "Pass priority";
        }
        final String d = o.description == null ? "" : o.description;
        return d.length() > 70 ? d.substring(0, 67) + "..." : d;
    }

    /** True while a game our agent plays is in progress with a human seat (for the menu's tooltip). */
    static boolean anyGame() {
        final Game g = ForgeHost.lastSession == null ? null : ForgeHost.lastSession.liveGame();
        return g != null && !g.isGameOver();
    }
}
