package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * VARIANT PAIRS: the constructed builder's card measurement (tools/card_values.py reads this file).
 *
 * <p>A pairing line "pair A B variants S:V1,V2,..." plays its game 1 as usual -- the BASE game, on the deal as it falls,
 * every library slot-held (GameSession.canonicalSlots) -- and then replays that game once per variant on the same seed,
 * with seat S's deck replaced by the variant ALIGNED to it slot for slot (GameSession.alignedSlots: every card the two
 * share keeps its slot, each swapped card takes the replaced card's slot). The pilot's random stream is seeded by the
 * game, so a replay is the base game until a changed slot is reached.
 *
 * <p>*** A VARIANT IS PLAYED ONLY IF ONE OF ITS CHANGED SLOTS WAS SEEN IN THE BASE GAME. *** Seen is the rule the limited
 * swap tests use (GameSession.slotExposure): in the top 7 of the library, or the top 15 without a mulligan. A variant none
 * of whose changed slots was seen would replay the base game; it is written with played 0 and costs no game.
 *
 * <p>One line per (deal, variant), written and flushed when the deal's last variant finishes, before the match is marked
 * done (MatchResume cuts this file back to the kept matches on resume). Columns: the match, the deal, the seed, the
 * variant seat, the base, variant and opponent deck ids, the base and variant results for that seat (1 won, 0 lost, 0.5
 * drawn, -1 unfinished or not played), whether the variant was played, whether its game's zone fingerprint equalled the
 * base game's (a replay that never reached a changed slot after all), and the swaps: "out>in:seen" per changed slot
 * position, joined by '|' (seen 1 or 0), in slot order.
 */
final class VariantPairs {
    static final String HEADER = "match\tdeal\tseed\tseat\tbase_deck\tvariant_deck\topp_deck\tbase_result\tvariant_result"
            + "\tplayed\tsame_game\tswaps\n";
    private static AppendLog out;

    private VariantPairs() {
    }

    /** A resumed batch appends to the rows MatchResume kept; a fresh one starts the file empty (MatchResume.openLog). */
    static synchronized void open(Path p, boolean append) throws IOException {
        out = MatchResume.openLog(p, append, HEADER);
    }

    static synchronized void close() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }

    /** Every line of one deal at once, flushed: a reader never sees half a deal's variants. */
    static synchronized void write(List<String> lines) {
        if (out == null || lines.isEmpty()) {
            return;
        }
        out.rawAll(lines);
    }

    /** The result for {@code seat}: 1 won, 0 lost, 0.5 drawn, -1 unfinished. */
    static double result(int winnerSeat, boolean drawn, int seat) {
        if (winnerSeat == 0 || winnerSeat == 1) {
            return winnerSeat == seat ? 1.0 : 0.0;
        }
        return drawn ? 0.5 : -1.0;
    }

    /** "out>in:seen" per slot where the two lists differ, in slot order, joined by '|'. */
    static String swaps(List<String> base, List<String> alt, boolean[] seen) {
        final StringBuilder sb = new StringBuilder();
        for (int j = 0; j < base.size(); j++) {
            if (!base.get(j).equals(alt.get(j))) {
                if (sb.length() > 0) {
                    sb.append('|');
                }
                final boolean s = seen == null || (j < seen.length && seen[j]);
                sb.append(base.get(j)).append('>').append(alt.get(j)).append(':').append(s ? 1 : 0);
            }
        }
        return sb.toString();
    }

    static String line(int match, int deal, long seed, int seat, String base, String variant, String opp,
                       double baseRes, double varRes, boolean played, boolean sameGame, String swaps) {
        return match + "\t" + deal + "\t" + seed + "\t" + seat + "\t" + base + "\t" + variant + "\t" + opp + "\t"
                + baseRes + "\t" + varRes + "\t" + (played ? 1 : 0) + "\t" + (sameGame ? 1 : 0) + "\t" + swaps + "\n";
    }
}
