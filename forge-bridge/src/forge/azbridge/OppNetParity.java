package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.List;

/**
 * Parity fixture for the opponent estimators (OppNetEstimate, nets and counted) against their Python twins
 * (tools/opp_pool_estimator.py java-parity --replay-data): reads estimator inputs and computes each through
 * OppNetEstimate's own forward, so that the oppnetlog trace writes the log java-parity compares. Needs no game, only the
 * card index and the pilot's oppnet directory.
 *
 * <p>Input (UTF-8, tab-separated), one query per line: {@code pool|hand <TAB> count <TAB> j:floatbits,...} -- the
 * first three fields of an oppnetlog line. Prints the mean time per computed query (a memo hit is not computed).
 *
 * <pre>java -Daz.pilot=dir -Daz.trace=oppnetlog -Daz.tracedir=D -cp out;forge.jar forge.azbridge.OppNetParity card_index.txt q.tsv</pre>
 */
final class OppNetParity {
    private OppNetParity() {
    }

    public static void main(String[] args) throws Exception {
        if (!OppNetEstimate.ON || !OppNetEstimate.LOG_ON) {
            throw new IllegalStateException("OppNetParity needs a pilot with an oppnet (-Daz.pilot) and -Daz.trace=oppnetlog");
        }
        ZoneEncode.loadCardIndex(Paths.get(args[0]));
        final List<String> lines = Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8);
        final float[][] xs = new float[lines.size()][];
        final boolean[] hand = new boolean[lines.size()];
        final int[] count = new int[lines.size()];
        for (int q = 0; q < lines.size(); q++) {
            final String[] f = lines.get(q).split("\t", -1);
            hand[q] = "hand".equals(f[0]);
            count[q] = Integer.parseInt(f[1]);
            xs[q] = new float[OppNetEstimate.inputWidth(hand[q])];
            for (String e : f[2].split(",")) {
                if (!e.isEmpty()) {
                    final int c = e.indexOf(':');
                    xs[q][Integer.parseInt(e.substring(0, c))] = Float.intBitsToFloat(Integer.parseInt(e.substring(c + 1)));
                }
            }
        }
        final long t0 = System.nanoTime();
        for (int q = 0; q < lines.size(); q++) {
            OppNetEstimate.expectedFromInput(hand[q], xs[q], count[q]);
        }
        final long ns = System.nanoTime() - t0;
        final long computed = OppNetEstimate.CALLS.get() - OppNetEstimate.HITS.get();
        System.out.printf("OppNetParity: %d queries, %d computed (the rest memo hits), %.1f us per computed query "
                + "(logging included)%n", lines.size(), computed, ns / 1e3 / Math.max(1, computed));
        // the bare forward, timed after a warm-up pass so the JIT has compiled it
        for (int pass = 0; pass < 2; pass++) {
            final long[] ns2 = new long[2];
            final int[] n2 = new int[2];
            for (int q = 0; q < lines.size(); q++) {
                final long t = System.nanoTime();
                OppNetEstimate.forward(hand[q], xs[q]);
                ns2[hand[q] ? 1 : 0] += System.nanoTime() - t;
                n2[hand[q] ? 1 : 0]++;
            }
            if (pass == 1) {
                System.out.printf("OppNetParity: forward alone, pool %.1f us, hand %.1f us per call%n",
                        ns2[0] / 1e3 / Math.max(1, n2[0]), ns2[1] / 1e3 / Math.max(1, n2[1]));
            }
        }
    }
}
