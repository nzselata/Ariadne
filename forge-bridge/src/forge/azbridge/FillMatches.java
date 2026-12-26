package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * fill_matches.tsv beside a -Daz.fillgroups corpus: one line per best-of-3 MATCH of a constructed fill against a league
 * deck, written and flushed when the match ends. A fill pair is two such matches -- the same group, the same key, the
 * same opponent and seat, the two fills -- on the same seeds, game 1 slot-aligned and searched (SelfPlay); a reader
 * pairs them by (group, key). Columns: the match, the fill's seat, the group, the fill's and its partner's index in the
 * group, the key, the fill's and the opponent's deck ids, game 1's seed, whether that deal was searched, the games the
 * fill won and lost, and the match result (1 won, 0 lost, -1 a game did not finish and ended the match). A resumed
 * batch cuts this file back to the kept matches (MatchResume), so a match played again is never counted twice.
 */
final class FillMatches {
    private static AppendLog out;

    private FillMatches() {
    }

    /** A resumed batch appends to the rows MatchResume kept; a fresh one starts the file empty (MatchResume.openLog). */
    static synchronized void open(Path p, boolean append) throws IOException {
        out = MatchResume.openLog(p, append,
                "match\tseat\tgroup\tk\tmate\tkey\tdeck\topp_deck\tseed\tsearched\twon\tlost\tresult\n");
    }

    static synchronized void close() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }

    static synchronized void write(String line) {
        if (out == null) {
            return;
        }
        out.raw(line);
    }

    static String line(int match, int seat, int group, int k, int mate, int key, String deck, String opp, long seed,
                       boolean searched, int won, int lost, double result) {
        return match + "\t" + seat + "\t" + group + "\t" + k + "\t" + mate + "\t" + key + "\t" + deck + "\t" + opp
                + "\t" + seed + "\t" + (searched ? 1 : 0) + "\t" + won + "\t" + lost + "\t" + result + "\n";
    }
}
