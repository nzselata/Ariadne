package forge.azbridge;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Parity fixture for the Python twin of {@link ZoneEncode#fillWeighted} (tools/opp_pool_estimator.py): reads
 * expected-copy maps and prints the library zone this encoder builds from each, floats as their raw bits, so the twin
 * can be checked bit for bit. Needs no game and no Forge runtime, only the card index.
 *
 * <p>Input (UTF-8, tab-separated): {@code case <TAB> name <TAB> expected copies} per line, cases contiguous.
 * Output per case: {@code case <TAB> rows <TAB> weight bits <TAB> tail rows <TAB> tail p bits}, comma-joined lists.
 *
 * <pre>java -cp out;forge.jar forge.azbridge.FillWeightedParity card_index.txt in.tsv out.tsv</pre>
 */
final class FillWeightedParity {
    private FillWeightedParity() {
    }

    public static void main(String[] args) throws Exception {
        ZoneEncode.loadCardIndex(Paths.get(args[0]));
        final Map<String, Map<String, Double>> cases = new LinkedHashMap<>();
        for (String line : Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8)) {
            final String[] f = line.split("\t");
            if (f.length == 3) {
                cases.computeIfAbsent(f[0], k -> new LinkedHashMap<>()).put(f[1], Double.parseDouble(f[2]));
            }
        }
        final StringBuilder out = new StringBuilder();
        for (Map.Entry<String, Map<String, Double>> c : cases.entrySet()) {
            final int[] row = new int[ZoneEncode.MAX_LIB_CARDS];
            java.util.Arrays.fill(row, ZoneEncode.padIdx());
            final ZoneEncode.Tail[] tail = new ZoneEncode.Tail[1];
            final float[] w = ZoneEncode.fillWeighted(row, c.getValue(), tail);
            out.append(c.getKey()).append('\t').append(join(row)).append('\t');
            final int[] wb = new int[w.length];
            for (int i = 0; i < w.length; i++) {
                wb[i] = Float.floatToRawIntBits(w[i]);
            }
            out.append(join(wb)).append('\t');
            if (tail[0] == null) {
                out.append("\t");
            } else {
                final int[] pb = new int[tail[0].p().length];
                for (int i = 0; i < pb.length; i++) {
                    pb[i] = Float.floatToRawIntBits(tail[0].p()[i]);
                }
                out.append(join(tail[0].rows())).append('\t').append(join(pb));
            }
            out.append('\n');
        }
        Files.writeString(Paths.get(args[2]), out.toString(), StandardCharsets.UTF_8);
        System.out.println("FillWeightedParity: " + cases.size() + " cases -> " + args[2]);
    }

    private static String join(int[] v) {
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < v.length; i++) {
            sb.append(i == 0 ? "" : ",").append(v[i]);
        }
        return sb.toString();
    }
}
