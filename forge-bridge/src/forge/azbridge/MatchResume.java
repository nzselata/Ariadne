package forge.azbridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;

/**
 * *** A STOPPED BATCH WITHOUT ROLLOUTS RESUMES; IT DOES NOT START OVER. *** Rollout batches resume from their queue
 * (SelfPlay.ResumeState). Every other batch is a list of independent matches (a match is one game, or a best-of-3),
 * each a function of its index and seed, so it resumes by match: each finished match appends
 * one line to matches_done.tsv (its index and the corpus game ids it wrote), flushed. On resume a match is KEPT when
 * its line is there and every one of its games lies inside the corpus checkpoint CorpusWriter resumed from; kept
 * matches are skipped, and the batch's per-match logs (fill_matches.tsv, variant_pairs.tsv, match.tsv,
 * games.tsv) are cut
 * back to the kept
 * matches before they reopen for appending, so a match played again is never counted twice. A game of an unkept match
 * that the checkpoint already holds stays in the corpus: a complete, correctly labelled game, played again alongside.
 */
final class MatchResume {
    static final String FILE = "matches_done.tsv";
    private static AppendLog out;
    private static int keptGames;
    private static int keptMatches;

    private MatchResume() {
    }

    /** The kept match indices of the stopped batch in {@code dir}, its logs cut back to them. Empty if none. */
    static synchronized Set<Integer> load(Path dir, Set<Integer> corpusGames) throws IOException {
        final Set<Integer> kept = new HashSet<>();
        final Set<Integer> keptIds = new HashSet<>();
        final Path f = dir.resolve(FILE);
        final List<String> keep = new ArrayList<>();
        int lines = 0;
        // no done-log (a batch stopped before writing one): nothing is kept, and the logs are still cut back below,
        // or a match played again would leave its earlier rows beside the new ones
        for (String ln : Files.exists(f) ? Files.readAllLines(f, StandardCharsets.UTF_8) : List.<String>of()) {
            if (ln.isEmpty() || ln.startsWith("match\t")) {
                continue;
            }
            final String[] p = ln.split("\t", -1);
            if (p.length < 2) {
                continue;                                  // a line cut by the stop: that match plays again
            }
            lines++;
            final List<Integer> ids = new ArrayList<>();
            boolean all = !p[1].isEmpty();
            for (String s : p[1].split(",")) {
                if (!s.isEmpty()) {
                    final int id = Integer.parseInt(s);
                    ids.add(id);
                    all &= corpusGames.contains(id);
                }
            }
            if (all && kept.add(Integer.parseInt(p[0]))) {
                keptIds.addAll(ids);
                keep.add(ln);
            }
        }
        rewrite(f, "match\tgames", ln -> keep.contains(ln));
        rewrite(dir.resolve("fill_matches.tsv"), null, ln -> kept.contains(firstInt(ln)));
        rewrite(dir.resolve("variant_pairs.tsv"), null, ln -> kept.contains(firstInt(ln)));
        rewrite(dir.resolve("match.tsv"), null, ln -> kept.contains(firstInt(ln)));
        rewrite(dir.resolve("games.tsv"), null, ln -> keptIds.contains(lastInt(ln)));
        keptGames = keptIds.size();
        keptMatches = kept.size();
        System.out.printf("MATCHES RESUMED: %,d of %,d finished matches kept (%,d games inside the corpus checkpoint); "
                + "the rest play again%n", kept.size(), lines, keptGames);
        return kept;
    }

    static synchronized int keptGames() {
        return keptGames;
    }

    static synchronized int keptMatches() {
        return keptMatches;
    }

    /** Keep the header line (the file's first) and the lines {@code ok} accepts; atomically. A missing file stays. */
    private static void rewrite(Path p, String header, Predicate<String> ok) throws IOException {
        if (!Files.exists(p)) {
            return;
        }
        final List<String> in = Files.readAllLines(p, StandardCharsets.UTF_8);
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < in.size(); i++) {
            final String ln = in.get(i);
            if (i == 0 && (header == null || ln.startsWith(header))) {
                sb.append(ln).append('\n');
            } else if (!ln.isEmpty() && ok.test(ln)) {
                sb.append(ln).append('\n');
            }
        }
        final Path tmp = p.resolveSibling(p.getFileName() + ".tmp");
        Files.writeString(tmp, sb.toString(), StandardCharsets.UTF_8);
        Files.move(tmp, p, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }

    private static int firstInt(String ln) {
        final int t = ln.indexOf('\t');
        try {
            return Integer.parseInt(t < 0 ? ln : ln.substring(0, t));
        } catch (NumberFormatException e) {
            // expected: a header line, or the torn last line a kill leaves
            Failures.expected("MatchResume.firstInt", e);
            return Integer.MIN_VALUE;
        }
    }

    private static int lastInt(String ln) {
        final int t = ln.lastIndexOf('\t');
        try {
            return Integer.parseInt(ln.substring(t + 1).trim());
        } catch (NumberFormatException e) {
            // expected: a header line, or the torn last line a kill leaves
            Failures.expected("MatchResume.lastInt", e);
            return Integer.MIN_VALUE;
        }
    }

    static synchronized void open(Path dir, boolean append) throws IOException {
        out = openLog(dir.resolve(FILE), append, "match\tgames\n");
    }

    /**
     * *** A FRESH BATCH STARTS ITS LOGS EMPTY; ONLY A RESUMED ONE APPENDS. *** A resumed batch continues what
     * {@link #load} kept. A fresh batch into a reused directory would otherwise append to the earlier batch's rows and
     * read them back as its own: a stale matches_done.tsv line names game ids the next resume finds inside its corpus
     * checkpoint and keeps a match this batch never played. The header goes into an empty file only. A failed write
     * throws, naming the file: these logs are what the next resume reads.
     */
    static AppendLog openLog(Path p, boolean append, String header) throws IOException {
        return AppendLog.at(p).header(header).resume(append).onFail(AppendLog.loud(p.getFileName().toString())).open();
    }

    /** A finished match: its index and the corpus game ids it wrote. Flushed, so a stop keeps it. */
    static synchronized void done(int match, List<Integer> gameIds) {
        if (out == null) {
            return;
        }
        final StringBuilder sb = new StringBuilder().append(match).append('\t');
        for (int i = 0; i < gameIds.size(); i++) {
            sb.append(i == 0 ? "" : ",").append(gameIds.get(i));
        }
        out.line(sb.toString());
    }

    static synchronized void close() throws IOException {
        if (out != null) {
            out.close();
            out = null;
        }
    }
}
