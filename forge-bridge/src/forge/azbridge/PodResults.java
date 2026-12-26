package forge.azbridge;

import forge.deck.Deck;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * *** EVERY FINISHED MATCH OF A ROUND ROBIN IS ON DISK AS IT ENDS, SO A KILLED EVAL RESUMES. ***
 *
 * <p>DraftPlay's round robin (the full-stack and draft-only evals, 1v7 and 7v1) used to keep its pod tallies in memory
 * and print them only after the last game, so a kill lost every pod and the relaunch started over. Its unit of work is
 * a MATCH, one (pod, seat a, seat b, g) of the schedule: one game, or under -Daz.bo3 up to three whose opponent
 * evidence carries from game to game (OppEstimate), which is why a half-played match cannot be continued and is played
 * again whole. A match's seeds are a pure function of (pod, game index, game number), so a match played in a relaunch
 * is the match the killed run would have played.
 *
 * <p>{@code pod_results.tsv} in the run's -Daz.dumpdir holds, after a header, one {@code g} line per game, written and
 * flushed the moment the game ends, and one {@code m} line once a match's last game is written. A relaunch keeps the
 * matches that have their {@code m} line and every game it counts, skips them, and plays the rest; the file is first cut
 * back to the kept matches, so a match played again is never counted twice. A torn final line (the kill can land
 * mid-write) is dropped and costs one replayed match, never a wrong one. Without -Daz.dumpdir there is no file: the
 * rows live in memory and a killed run starts over (and says so).
 *
 * <p>*** THE REPORT IS COMPUTED FROM THE FILE. *** Pod shares, match shares, the unfinished and time-draw counts and
 * games.tsv are all tallied from the rows read back at the end, kept and new alike, so a resumed run reports exactly
 * what an uninterrupted one would; the read-back must agree with the rows this run holds or the run fails.
 *
 * <p>*** A ROW COUNTS ONLY FOR THE RUN AND THE DECKS IT WAS PLAYED WITH. *** The header records the run's key: every
 * az.* property except the few that cannot change a game ({@link #EXEMPT}), an existing directory by its real path and
 * an existing file by its content digest, because the loops rewrite nets and card tables in place under one path. A
 * file whose key differs is moved aside (kept, never deleted, and named with the properties that differ) and the run
 * starts fresh. Each row also carries its pod's deck fingerprint ({@link #fingerprint}); a pod rebuilt into other decks
 * plays its matches again (ResumeLog's rule for the draft step). Hazard: a property naming a file the run itself
 * writes (a diagnostic log) changes the key on every relaunch, so such a run never resumes, and prints why. The build
 * is not in the key: a relaunch after a code change resumes the rows played before it.
 */
final class PodResults {
    static final String FILE = "pod_results.tsv";
    static final String COLUMNS = "kind\tpod\tseat_a\tseat_b\tg\tgame_index\tk\tdecks\tgame_seed\ton_play_seat"
            + "\twinner_seat\ttime_draw\tseconds\tresult";
    private static final int NCOL = 14;

    /** Properties that cannot change a game: threads (a game is seeded alone), where the dump goes, diagnostics. */
    private static final Set<String> EXEMPT = Set.of("threads", "dumpdir", "trace", "audit", "run");

    /** One game of a match. {@code winner} is a POD seat (-1: no winner); {@code onPlay} the pod seat on the play. */
    static final class Game {
        int k;
        long seed;
        int onPlay;
        int winner = -1;
        /** A draw of any kind (GameSession.isDrawn); the column once held time draws only, which are draws. */
        boolean drawn;
        double seconds;
        String result = "";
    }

    /** One finished match: its schedule slot, its pod's deck fingerprint and its games in order. */
    static final class Match {
        final int pod;
        final int a;
        final int b;
        final int g;
        final int gi;
        final long decks;
        final List<Game> games = new ArrayList<>();

        Match(int pod, int a, int b, int g, int gi, long decks) {
            this.pod = pod;
            this.a = a;
            this.b = b;
            this.g = g;
            this.gi = gi;
            this.decks = decks;
        }

        /** The seat that won more games, -1 when level. */
        int winner() {
            int wa = 0;
            int wb = 0;
            for (Game x : games) {
                if (x.winner == a) {
                    wa++;
                } else if (x.winner == b) {
                    wb++;
                }
            }
            return wa > wb ? a : wb > wa ? b : -1;
        }
    }

    static long key(int pod, int a, int b, int g) {
        return ((long) pod << 32) | ((long) (a & 0xff) << 24) | ((long) (b & 0xff) << 16) | (g & 0xffff);
    }

    private final Path file;
    private final List<String> runLines;
    private final String run;
    private final long[] decks;
    private final Map<Long, Match> done = new LinkedHashMap<>();
    private AppendLog out;
    private int kept;

    private PodResults(Path file, List<String> runLines, long[] decks) {
        this.file = file;
        this.runLines = runLines;
        this.run = digestHex(String.join("\n", runLines)).substring(0, 16);
        this.decks = decks;
    }

    /**
     * The results of the run whose dump dir is {@code dir} (null: no dump dir, in memory only), with the kept matches
     * of a stopped run already loaded and the file open for appending. {@code decks[pod]} is each pod's fingerprint.
     */
    static PodResults open(Path dir, long[] decks) throws IOException {
        final PodResults r = new PodResults(dir == null ? null : dir.resolve(FILE), runKey(), decks);
        if (r.file == null) {
            System.out.println("PODRESULTS: no -Daz.dumpdir, so the rows are held in memory only and a killed run "
                    + "starts over");
            return r;
        }
        r.load();
        final boolean fresh = !Files.exists(r.file) || Files.size(r.file) == 0;
        // continued as load() cut it back; the header only into a missing or empty file
        r.out = AppendLog.at(r.file).header(r.header()).onFail(AppendLog.loud(r.file)).open();
        if (fresh) {
            System.out.printf("PODRESULTS: every game and finished match goes to %s as it ends (run %s)%n", r.file,
                    r.run);
        }
        return r;
    }

    private String header() {
        final StringBuilder sb = new StringBuilder("# DraftPlay round robin: one g line per game as it ends, one m line "
                + "per finished match (k = its games, winner_seat = the match's); PodResults\n");
        sb.append("# run ").append(run).append('\n');
        for (String ln : runLines) {
            sb.append("# key ").append(ln).append('\n');
        }
        return sb.append(COLUMNS).append('\n').toString();
    }

    /** What a file holds for this run: its complete matches of these decks, their lines, and what was dropped. */
    private static final class Parsed {
        String oldRun;
        final List<String> oldKey = new ArrayList<>();
        final Map<Long, Match> matches = new LinkedHashMap<>();
        final List<String> keep = new ArrayList<>();
        int matchLines;
        int otherDecks;
        int incomplete;
        int gameLines;
        final Set<Integer> rebuilt = new TreeSet<>();
    }

    /**
     * Parse a file's lines. A match counts when its m line is whole, its pod's fingerprint is this run's, and its g
     * lines are exactly games 0..k-1; anything else (a torn line, a match the stop cut short) is dropped.
     */
    private Parsed parse(List<String> lines) {
        final Parsed r = new Parsed();
        final Map<Long, List<Game>> games = new LinkedHashMap<>();
        final Map<Long, List<String>> gameLines = new LinkedHashMap<>();
        for (String ln : lines) {
            if (ln.startsWith("# run ")) {
                r.oldRun = ln.substring("# run ".length()).trim();
                continue;
            }
            if (ln.startsWith("# key ")) {
                r.oldKey.add(ln.substring("# key ".length()));
                continue;
            }
            if (ln.isEmpty() || ln.startsWith("#") || ln.startsWith("kind\t")) {
                continue;
            }
            final String[] p = ln.split("\t", -1);
            if (p.length != NCOL || !("g".equals(p[0]) || "m".equals(p[0]))) {
                continue;                                   // a line torn by the kill: its match plays again
            }
            final int pod;
            final int a;
            final int b;
            final int g;
            final int gi;
            final int k;
            final long dk;
            try {
                pod = Integer.parseInt(p[1]);
                a = Integer.parseInt(p[2]);
                b = Integer.parseInt(p[3]);
                g = Integer.parseInt(p[4]);
                gi = Integer.parseInt(p[5]);
                k = Integer.parseInt(p[6]);
                dk = Long.parseUnsignedLong(p[7], 16);
            } catch (NumberFormatException e) {
                continue;
            }
            final long key = key(pod, a, b, g);
            if ("g".equals(p[0])) {
                final Game x = parseGame(p);
                if (x != null) {
                    r.gameLines++;
                    games.computeIfAbsent(key, q -> new ArrayList<>()).add(x);
                    gameLines.computeIfAbsent(key, q -> new ArrayList<>()).add(ln);
                }
                continue;
            }
            r.matchLines++;
            if (pod < 0 || pod >= decks.length || dk != decks[pod]) {
                r.otherDecks++;
                r.rebuilt.add(pod);
                continue;
            }
            final List<Game> gs = games.getOrDefault(key, List.of());
            boolean whole = gs.size() == k && k > 0;
            for (int i = 0; whole && i < k; i++) {
                whole = gs.get(i).k == i;
            }
            if (!whole || r.matches.containsKey(key)) {
                r.incomplete++;
                continue;
            }
            final Match m = new Match(pod, a, b, g, gi, dk);
            m.games.addAll(gs);
            r.matches.put(key, m);
            r.keep.addAll(gameLines.get(key));
            r.keep.add(ln);
        }
        return r;
    }

    /** Read a stopped run's file: keep its complete matches of this run and these decks, cut the file back to them. */
    private void load() throws IOException {
        if (!Files.exists(file) || Files.size(file) == 0) {
            return;
        }
        final Parsed r = parse(Files.readAllLines(file, StandardCharsets.UTF_8));
        if (!run.equals(r.oldRun)) {
            final Path to = aside();
            System.out.printf("PODRESULTS: %s was written by another run (run %s, this run %s; differs in %s): moved to "
                    + "%s, every match plays%n", file, r.oldRun, run, differing(r.oldKey, runLines), to);
            return;
        }
        done.putAll(r.matches);
        kept = done.size();
        int keptGames = 0;
        for (Match m : done.values()) {
            keptGames += m.games.size();
        }
        final StringBuilder sb = new StringBuilder(header());
        for (String ln : r.keep) {
            sb.append(ln).append('\n');
        }
        final Path tmp = file.resolveSibling(file.getFileName() + ".tmp");
        Files.writeString(tmp, sb.toString(), StandardCharsets.UTF_8);
        Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        System.out.printf("PODRESULTS: resumed %,d of %,d finished matches (%,d games) from %s; dropped %,d played with "
                        + "other decks%s and %,d incomplete; cut %,d game lines of matches not kept; the rest play%n",
                kept, r.matchLines, keptGames, file, r.otherDecks, r.rebuilt.isEmpty() ? "" : " (pods " + r.rebuilt + ")",
                r.incomplete, r.gameLines - keptGames);
    }

    private static Game parseGame(String[] p) {
        try {
            final Game x = new Game();
            x.k = Integer.parseInt(p[6]);
            x.seed = Long.parseLong(p[8]);
            x.onPlay = Integer.parseInt(p[9]);
            x.winner = Integer.parseInt(p[10]);
            x.drawn = "1".equals(p[11]);
            x.seconds = Double.parseDouble(p[12]);
            x.result = p[13];
            return x;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** The file renamed to {@code pod_results.tsv.otherrun} (then 2, 3, ...): kept, never appended to. */
    private Path aside() throws IOException {
        Path to = Paths.get(file + ".otherrun");
        for (int n = 2; Files.exists(to); n++) {
            to = Paths.get(file + ".otherrun" + n);
        }
        Files.move(file, to);
        return to;
    }

    private static String differing(List<String> a, List<String> b) {
        final Map<String, String> ma = asMap(a);
        final Map<String, String> mb = asMap(b);
        final Set<String> names = new TreeSet<>(ma.keySet());
        names.addAll(mb.keySet());
        final List<String> d = new ArrayList<>();
        for (String n : names) {
            final String va = ma.get(n);
            final String vb = mb.get(n);
            if (va == null ? vb != null : !va.equals(vb)) {
                d.add(n + " [" + (va == null ? "unset" : va) + " -> " + (vb == null ? "unset" : vb) + "]");
            }
        }
        return d.isEmpty() ? "no recorded property (an older or torn header)" : String.join(", ", d);
    }

    private static Map<String, String> asMap(List<String> lines) {
        final Map<String, String> m = new TreeMap<>();
        for (String ln : lines) {
            final int e = ln.indexOf('=');
            if (e > 0) {
                m.put(ln.substring(0, e), ln.substring(e + 1));
            }
        }
        return m;
    }

    /** Matches already finished (by {@link #key}); a scheduled match among them is not played. */
    synchronized boolean has(long key) {
        return done.containsKey(key);
    }

    synchronized int kept() {
        return kept;
    }

    /** A game just ended: its line, flushed, before anything else learns of it. */
    synchronized void game(Match m, Game x) {
        write(String.format(Locale.ROOT, "g\t%d\t%d\t%d\t%d\t%d\t%d\t%x\t%d\t%d\t%d\t%d\t%.3f\t%s", m.pod, m.a, m.b, m.g,
                m.gi, x.k, m.decks, x.seed, x.onPlay, x.winner, x.drawn ? 1 : 0, x.seconds,
                x.result.replace('\t', ' ').replace('\n', ' ')));
    }

    /** A match finished: every game line is already written; this line makes it count. */
    synchronized void match(Match m) {
        write(String.format(Locale.ROOT, "m\t%d\t%d\t%d\t%d\t%d\t%d\t%x\t\t\t%d\t\t\t", m.pod, m.a, m.b, m.g, m.gi,
                m.games.size(), m.decks, m.winner()));
        done.put(key(m.pod, m.a, m.b, m.g), m);
    }

    private void write(String ln) {
        if (out != null) {
            out.line(ln);
        }
    }

    /**
     * The run's matches, read back from the file (in memory without one). The read-back must hold exactly the matches
     * and games this run holds, or the run fails: a report that disagrees with its own file is not a report.
     */
    synchronized Collection<Match> finish() throws IOException {
        if (file == null) {
            return new ArrayList<>(done.values());
        }
        out.close();
        out = null;
        final Parsed back = parse(Files.readAllLines(file, StandardCharsets.UTF_8));
        int games = 0;
        int backGames = 0;
        for (Match m : done.values()) {
            games += m.games.size();
        }
        for (Match m : back.matches.values()) {
            backGames += m.games.size();
        }
        if (!run.equals(back.oldRun) || !back.matches.keySet().equals(done.keySet()) || games != backGames) {
            throw new IllegalStateException(String.format("%s: the file holds %,d matches (%,d games) of run %s, this "
                    + "run %s holds %,d (%,d games)", file, back.matches.size(), backGames, back.oldRun, run,
                    done.size(), games));
        }
        return back.matches.values();
    }

    /**
     * Tally {@code matches} into the pods' counters (decided games, wins -- a draw half a win to each seat --,
     * unfinished, seconds; match shares under bo3) and return how many games were drawn. The only place the round
     * robin's counters are filled.
     */
    static int tally(List<DraftPlay.Pod> pods, Collection<Match> matches, boolean bo3) {
        int draws = 0;
        for (Match m : matches) {
            final DraftPlay.Pod pod = pods.get(m.pod);
            for (Game x : m.games) {
                pod.gameNanos += Math.round(x.seconds * 1e9);
                if (x.drawn) {
                    draws++;
                    pod.played[m.a]++;
                    pod.played[m.b]++;
                    pod.wins[m.a] += 0.5;
                    pod.wins[m.b] += 0.5;
                } else if (x.winner < 0) {
                    pod.unfinished++;
                } else {
                    pod.played[m.a]++;
                    pod.played[m.b]++;
                    pod.wins[x.winner]++;
                }
            }
            if (bo3) {
                final int w = m.winner();
                if (w >= 0) {
                    pod.matchPlayed[m.a]++;
                    pod.matchPlayed[m.b]++;
                    pod.matchWins[w]++;
                } else {
                    pod.matchUndecided++;
                }
            }
        }
        return draws;
    }

    /**
     * A pod's fingerprint: the draft step's ({@link DraftRollout#podFingerprint}: every seat's main-deck slots and sorted
     * sideboard). Deck NAMES are left out on purpose: Forge's LimitedDeckBuilder names a bot's deck after an object's
     * identity hash, which differs from JVM to JVM, so a key on names would drop every Forge seat's pod on resume.
     */
    static long fingerprint(List<Deck> decks) {
        final List<List<String>> slots = new ArrayList<>();
        for (Deck d : decks) {
            slots.add(GameSession.canonicalSlots(d));
        }
        return DraftRollout.podFingerprint(slots, decks);
    }

    /**
     * The run's key lines, sorted: name=value for every az.* property and every job setting (under its az.<name>
     * spelling, Job.entries) not in {@link #EXEMPT}. The run file itself is not keyed: its exempt settings (threads,
     * where the dump goes) change its content without changing a game.
     */
    static List<String> runKey() throws IOException {
        final TreeMap<String, String> m = new TreeMap<>();
        for (String n : System.getProperties().stringPropertyNames()) {
            if (n.startsWith("az.") && !EXEMPT.contains(n.substring(3))) {
                m.put(n, keyValue(System.getProperty(n, "")));
            }
        }
        for (String e : Job.entries()) {
            final String n = e.substring(0, e.indexOf('='));
            if (!EXEMPT.contains(n.substring(3))) {
                m.put(n, keyValue(e.substring(e.indexOf('=') + 1)));
            }
        }
        final List<String> out = new ArrayList<>();
        for (Map.Entry<String, String> e : m.entrySet()) {
            out.add(e.getKey() + "=" + e.getValue().replace('\n', ' ').replace('\r', ' '));
        }
        return out;
    }

    /** A file by its content, a directory by its real path, anything else as written. */
    private static String keyValue(String v) throws IOException {
        if (v.isEmpty()) {
            return v;
        }
        final Path p;
        try {
            p = Paths.get(v);
        } catch (java.nio.file.InvalidPathException e) {
            return v;
        }
        if (Files.isRegularFile(p)) {
            return "sha256:" + fileDigest(p);
        }
        if (Files.isDirectory(p)) {
            return p.toRealPath().toString();
        }
        return v;
    }

    private static String fileDigest(Path p) throws IOException {
        try (java.io.InputStream in = Files.newInputStream(p)) {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            final byte[] buf = new byte[1 << 20];
            for (int n; (n = in.read(buf)) > 0; ) {
                md.update(buf, 0, n);
            }
            return hex(md.digest());
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String digestHex(String s) {
        try {
            return hex(java.security.MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8)));
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String hex(byte[] b) {
        final StringBuilder sb = new StringBuilder();
        for (byte x : b) {
            sb.append(String.format("%02x", x & 0xff));
        }
        return sb.toString();
    }
}
