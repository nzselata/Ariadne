package forge.azbridge;

import forge.game.card.Card;
import forge.game.player.Player;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * -Daz.trace=jtcount=&lt;table.tsv&gt;: the judge's own per-creature and per-life-total values, read off one near-empty board per
 * format (the judge on that board with one creature added on either side, or one player's life changed), in atanh(judge)
 * units relative to the empty board. A combat outcome scores as the sum of its terms: each creature that leaves and
 * each player's life change. Read only by {@link CombatSolver}'s count, which plays nothing differently.
 *
 * <p>Rows: {@code format card <name> <mine> <theirs>}, {@code format token <size> <mine> <theirs>} (an n/n token, n 0..6,
 * 0 = a 0/1), {@code format life0 <L> <v>} and {@code format life1 <L> <v>} (our value with our / their life at L, the
 * other at 20; L 0 is the loss / the win). A creature the table does not name (a token, or a card absent from the
 * format's lists) is valued as the token nearest its size; the readout counts how often.
 */
final class JudgeTable {
    static final String PATH = AzFlags.tracePath("jtcount");
    static final boolean ON = !PATH.isEmpty();

    private static final Map<String, Map<String, double[]>> CARDS = new HashMap<>();
    private static final Map<String, double[][]> TOKENS = new HashMap<>();   // format -> [size][mine, theirs]
    private static final Map<String, double[][]> LIFE = new HashMap<>();     // format -> [side][L 0..20]
    static final AtomicLong BY_NAME = new AtomicLong();
    static final AtomicLong BY_SIZE = new AtomicLong();

    static {
        if (ON) {
            try {
                for (String ln : Files.readAllLines(Paths.get(PATH), StandardCharsets.UTF_8)) {
                    final String[] f = ln.split("\t");
                    if (f.length < 4 || f[0].startsWith("#")) {
                        continue;
                    }
                    switch (f[1]) {
                        case "card" -> CARDS.computeIfAbsent(f[0], x -> new HashMap<>())
                                .put(f[2], new double[]{Double.parseDouble(f[3]), Double.parseDouble(f[4])});
                        case "token" -> TOKENS.computeIfAbsent(f[0], x -> new double[7][])[Integer.parseInt(f[2])] =
                                new double[]{Double.parseDouble(f[3]), Double.parseDouble(f[4])};
                        case "life0", "life1" -> LIFE.computeIfAbsent(f[0], x -> new double[2][21])
                                [f[1].equals("life0") ? 0 : 1][Integer.parseInt(f[2])] = Double.parseDouble(f[3]);
                        default -> throw new IllegalStateException("-Daz.trace=jtcount: unknown row kind " + f[1]);
                    }
                }
            } catch (IOException e) {
                throw new IllegalStateException("-Daz.trace=jtcount: cannot read " + PATH, e);
            }
            for (String fmt : CARDS.keySet()) {
                final double[][] t = TOKENS.get(fmt);
                if (t == null || LIFE.get(fmt) == null) {
                    throw new IllegalStateException("-Daz.trace=jtcount: format " + fmt + " lacks its token or life rows");
                }
                for (int s = 0; s <= 6; s++) {
                    if (t[s] == null) {
                        throw new IllegalStateException("-Daz.trace=jtcount: format " + fmt + " lacks token size " + s);
                    }
                }
            }
            System.out.println("JUDGE TABLE COUNT: " + PATH + " formats " + CARDS.keySet());
        }
    }

    /** This game's format: the last path piece of its estimator field's directory, when the table holds it. */
    static String format() {
        final String dir = OppNetEstimate.boundDir();
        if (dir == null) {
            return null;
        }
        final String norm = dir.replace('\\', '/');
        final String fmt = norm.substring(norm.lastIndexOf('/') + 1);
        return CARDS.containsKey(fmt) ? fmt : null;
    }

    /** {@code me}'s value change, in atanh(judge) units, of the outcome against the board as it stands. */
    static double score(String fmt, CombatOverlay o, Player me) {
        double s = 0;
        for (Card c : o.goneCards()) {
            if (c.isCreature()) {
                final double[] v = creature(fmt, c);
                s += me.equals(c.getController()) ? -v[0] : v[1];
            }
        }
        final double[][] life = LIFE.get(fmt);
        for (Map.Entry<Player, Integer> e : o.life.entrySet()) {
            final int side = e.getKey().equals(me) ? 0 : 1;
            s += lifeAt(life[side], e.getValue()) - lifeAt(life[side], e.getKey().getLife());
        }
        return s;
    }

    private static double[] creature(String fmt, Card c) {
        final double[] v = c.isToken() ? null : CARDS.get(fmt).get(c.getName());
        if (v != null) {
            BY_NAME.incrementAndGet();
            return v;
        }
        BY_SIZE.incrementAndGet();
        final int size = (int) Math.round((Math.max(0, c.getNetPower()) + Math.max(0, c.getNetToughness())) / 2.0);
        return TOKENS.get(fmt)[Math.max(0, Math.min(6, size))];
    }

    /** Life at or below 0 is the table's L-0 row; above 20 continues the last step's slope. */
    private static double lifeAt(double[] v, int life) {
        if (life <= 0) {
            return v[0];
        }
        if (life <= 20) {
            return v[life];
        }
        return v[20] + (life - 20) * (v[20] - v[19]);
    }

    static String describe() {
        return String.format("%s; creatures valued by name %,d, by size %,d", PATH, BY_NAME.get(), BY_SIZE.get());
    }

    private JudgeTable() {
    }
}
