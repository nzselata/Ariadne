package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

/**
 * match.tsv beside a -Daz.bo3 corpus: one line per game of every best-of-3 match, written and flushed as the game ends
 * (a killed run keeps every finished game). Each line names the match (the game index of its first game), the game
 * number, the corpus game id its rows carry, the decks in seats 0 (on the play) and 1, the winning seat, the seed, the
 * match score after it by the pair's deck order, and what each seat carries into the next game: the cards the opponent
 * showed (name:copies) and the seat's last live estimate of the opponent's unseen cards (name:expected copies, the
 * heaviest first), the board each seat presented (its change from the main; empty in game 1 and for a Forge seat) and
 * which seats Forge's AI piloted, and which seat took the first turn (Forge's choice).
 */
final class MatchLog {
    private static AppendLog out;
    /** Estimate entries written per seat: past these the expected copies are small and the line long. */
    private static final int TOP = 24;

    private MatchLog() {
    }

    /** A resumed batch appends to the rows MatchResume kept; a fresh one starts the file empty (MatchResume.openLog). */
    static synchronized void open(Path p, boolean append) throws IOException {
        out = MatchResume.openLog(p, append,
                "match\tgame\tlabel\tcorpus_game\tdeck_seat0\tdeck_seat1\twinner_seat\tseed\twins_first\twins_second"
                        + "\tseen_by_seat0\tseen_by_seat1\test_by_seat0\test_by_seat1\tboard_seat0\tboard_seat1"
                        + "\tforge_seat0\tforge_seat1\tfirst_seat\n");
    }

    static synchronized void close() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }

    /** {@code seenBy0}: the cards seat 1 showed (what seat 0 knows of them); {@code est0}: seat 0's estimate of seat 1. */
    static synchronized void game(int match, int game, String label, int corpusGame, String deck0, String deck1,
                                  int winnerSeat, long seed, int[] wins, Map<String, Integer> seenBy0,
                                  Map<String, Integer> seenBy1, Map<String, Double> est0, Map<String, Double> est1,
                                  String board0, String board1, boolean[] forge, int firstSeat) {
        if (out == null) {
            return;
        }
        out.line(match + "\t" + game + "\t" + label + "\t" + corpusGame + "\t" + name(deck0) + "\t" + name(deck1)
                + "\t" + winnerSeat + "\t" + seed + "\t" + wins[0] + "\t" + wins[1] + "\t" + seen(seenBy0) + "\t"
                + seen(seenBy1) + "\t" + est(est0) + "\t" + est(est1) + "\t" + board0 + "\t" + board1 + "\t"
                + (forge[0] ? 1 : 0) + "\t" + (forge[1] ? 1 : 0) + "\t" + firstSeat);
    }

    private static String name(String path) {
        final String f = Path.of(path).getFileName().toString();
        return f.endsWith(".dck") ? f.substring(0, f.length() - 4) : f;
    }

    private static String seen(Map<String, Integer> m) {
        final StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Integer> e : m.entrySet()) {
            sb.append(sb.length() == 0 ? "" : "|").append(e.getKey()).append(':').append(e.getValue());
        }
        return sb.toString();
    }

    private static String est(Map<String, Double> m) {
        if (m == null) {
            return "";
        }
        final StringBuilder sb = new StringBuilder();
        m.entrySet().stream().sorted((a, b) -> Double.compare(b.getValue(), a.getValue())).limit(TOP).forEach(e ->
                sb.append(sb.length() == 0 ? "" : "|").append(e.getKey()).append(':')
                        .append(String.format("%.2f", e.getValue())));
        return sb.toString();
    }
}
