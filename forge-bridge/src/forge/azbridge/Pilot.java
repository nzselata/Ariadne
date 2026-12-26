package forge.azbridge;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * *** ONE PILOT, ONE DIRECTORY. *** {@code -Daz.pilot=<dir>} names everything the gameplay agent plays with, each under a
 * fixed file name ({@link #NET} ...), and {@code pilot.json} beside them records each file's sha256 and the pilot's
 * settings. A launch names the directory, so a net cannot be run with another net's matrix, card index, solver or
 * mulligan head: those travel together. A loop generation, an eval arm and an app bundle are each a pilot directory
 * (files hard-linked, tools/agent_bundle.py make_pilot).
 *
 * <p>Each entry point asks for what it reads: {@link #need} for a file it cannot play without (refused when absent),
 * {@link #file} for an optional one ("" = that part is off). The names are mirrored in tools/agent_bundle.py
 * (PILOT_NAMES), and tests/test_stack_names.py fails when the two disagree.
 *
 * <p>*** SWITCHED ONLY BETWEEN GAMES. *** The app hosts two pilots (AppProfile) and makes one current before a game's
 * agent exists ({@link #select}); everything else selects once, at startup. A serve batch still names its own weights
 * (cmd.properties), which take the place of {@link #NET}.
 */
final class Pilot {
    private Pilot() {
    }

    static final String NET = "pilot.bin";
    static final String CARD_MATRIX = "card_matrix.bin";
    static final String CARD_INDEX = "card_index.txt";
    static final String LAYOUT = "encoder_layout.txt";
    static final String SOLVER_VALUE = "solver_value.bin";
    static final String SOLVER_MATRIX = "solver_matrix.bin";
    static final String SOLVER_CARD_INDEX = "solver_card_index.txt";
    static final String MULL_HEAD = "mull_head.txt";
    static final String OPP_PRIOR = "opp_prior.tsv";
    /** Optional: the judge's censored card rows (CensorRows), which extend SOLVER_MATRIX and are refused beside any other. */
    static final String SOLVER_CENSOR = "solver_censor.bin";
    /** A directory: the opponent estimator's nets (opp_pool_estimator export). */
    static final String OPP_NET = "oppnet";
    /** A directory: the sideboarder's net and its sidecars, board.sbnet*. */
    static final String SIDEBOARDER = "sideboarder";

    static final String[] FILES = {NET, CARD_MATRIX, CARD_INDEX, LAYOUT, SOLVER_VALUE, SOLVER_MATRIX, SOLVER_CARD_INDEX,
            MULL_HEAD, OPP_PRIOR, SOLVER_CENSOR};
    static final String[] DIRS = {OPP_NET, SIDEBOARDER};

    /** The manifest: {"files": {relative path: sha256}, "settings": {name: value}}. */
    static final String MANIFEST = "pilot.json";

    private static volatile String dir = "";
    private static volatile java.util.Map<String, String> settings = java.util.Map.of();
    /** The settings read once per JVM, as the first pilot selected resolved them; a later pilot must agree. */
    private static volatile java.util.Map<String, String> jvmWide;

    /**
     * <ul>
     * <li>handzone: a third library zone, the opponent's estimated hand (needs the pilot's oppnet). It changes the net's
     * shape: only nets trained with it load under it (Net refuses a mismatch), and every corpus written under it has
     * three library zones and a second tail (hand_tail_*). Off for the limited pilot, which has no hand-estimate net.
     * <li>topzones: the known top of each library, three more zones (ZoneEncode.TOP_ZONE0): my next draw when I know it,
     * my other known top cards, the opponent's top card when it is revealed to me. Changes the shape like handzone
     * (tools/add_lib_zones.py adds them zero-initialised, an exact warm start).
     * <li>oppview: "estimate" (what our seat could know) or "oracle".
     * <li>confirmsource: an input the net reads -- a confirm's, optional trigger's and replacement's yes names the asking
     * card (ExternalController.yesNoFrom); off under any net trained without it.
     * <li>xexpand: the X modes. mullmargin: the mulligan head's keep margin. landrule: an opening seven with 0-1 or
     * 6-7 lands is a mulligan (ExternalController.LAND_RULE); off, the head decides those hands too.
     * <li>sacincombat: what dies in a combat may be spent after blocks (CombatTricks.SAC_IN_COMBAT).
     * <li>trickread: the attacker's hidden tricks read by equilibrium (CombatSolver.TRICK_READ); "" off.
     * <li>bluff: our attack search values the attacks a reader would read by the reading equilibrium, ours to play
     * (CombatSolver.BLUFF); "" off, "on", or a seat index for a paired self-play arm.
     * </ul>
     * The pilot's settings and their defaults. Only the library-zone layout (handzone, topzones) is switched with the
     * pilot (ZoneEncode.setLayout); every other one is read once per JVM, so an app pilot that disagrees is refused.
     *
     * <p>*** A DEFAULT HERE IS THE PLAY WE HAVE CHOSEN. *** Every run that names no setting plays these, so a decision
     * about how the pilot should play is made here, never only in a deploy's flags or a server's settings file: the
     * mulligan margin and land rule chosen for the served head once lived only on the app server, and a whole collection
     * and its evals played the old values.
     */
    static final java.util.Map<String, String> SETTINGS = java.util.Map.ofEntries(
            java.util.Map.entry("handzone", "false"), java.util.Map.entry("topzones", "false"),
            java.util.Map.entry("oppview", "estimate"), java.util.Map.entry("confirmsource", "false"),
            java.util.Map.entry("xexpand", "1"), java.util.Map.entry("mullmargin", "0"),
            java.util.Map.entry("sacincombat", "false"), java.util.Map.entry("trickread", "on"),
            java.util.Map.entry("landrule", "false"), java.util.Map.entry("bluff", ""),
            java.util.Map.entry("attackread", "on"));
    private static final java.util.Set<String> SWITCHED = java.util.Set.of("handzone", "topzones");

    static {
        final String d = Job.str("pilot", "").trim();
        if (!d.isEmpty()) {
            select(d);
        }
    }

    /**
     * Makes {@code d} the current pilot, after checking it against its manifest: every known file and every file under
     * a known directory must be listed with its digest, and every listed file must be there unchanged. Its files are
     * hard links where they can be, so a writer that rewrote a source in place would change a pilot after it was made;
     * the run then plays exactly the pilot that was recorded.
     */
    static synchronized void select(String d) {
        final Path p = Paths.get(d);
        if (!p.isAbsolute()) {
            throw new IllegalArgumentException("-Daz.pilot=" + d + ": an absolute path (the JVM runs in the Forge home)");
        }
        final String json = read(p.resolve(MANIFEST));
        final java.util.Map<String, String> want = object(json, "files", "[0-9a-f]{64}", p);
        final java.util.Set<String> have = new java.util.TreeSet<>();
        for (final String f : FILES) {
            if (Files.isRegularFile(p.resolve(f))) {
                have.add(f);
            }
        }
        for (final String sub : DIRS) {
            final Path s = p.resolve(sub);
            if (Files.isDirectory(s)) {
                try (java.util.stream.Stream<Path> w = Files.walk(s)) {
                    w.filter(Files::isRegularFile).forEach(f -> have.add(p.relativize(f).toString().replace('\\', '/')));
                } catch (java.io.IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
            }
        }
        for (final String f : have) {
            if (!want.containsKey(f)) {
                throw new IllegalStateException("-Daz.pilot=" + d + ": " + f + " is not in " + MANIFEST);
            }
        }
        for (final java.util.Map.Entry<String, String> e : want.entrySet()) {
            final Path f = p.resolve(e.getKey());
            if (!Files.isRegularFile(f)) {
                throw new IllegalStateException("-Daz.pilot=" + d + ": " + e.getKey() + " is listed in " + MANIFEST
                        + " but absent");
            }
            if (!sha256(f).equals(e.getValue())) {
                throw new IllegalStateException("-Daz.pilot=" + d + ": " + e.getKey() + " changed after the pilot was made");
            }
        }
        final java.util.Map<String, String> s = object(json, "settings", "[^\"]*", p);
        for (final String k : s.keySet()) {
            if (!SETTINGS.containsKey(k)) {
                throw new IllegalStateException("-Daz.pilot=" + d + ": setting " + k + " is not a pilot setting "
                        + SETTINGS.keySet());
            }
        }
        final java.util.Map<String, String> wide = new java.util.TreeMap<>();
        for (final String k : SETTINGS.keySet()) {
            if (!SWITCHED.contains(k)) {
                wide.put(k, s.getOrDefault(k, SETTINGS.get(k)));
            }
        }
        if (jvmWide != null && !jvmWide.equals(wide)) {
            throw new IllegalStateException("-Daz.pilot=" + d + ": its settings " + wide + " differ from the JVM's "
                    + jvmWide + ", which were read once when the first pilot was selected");
        }
        jvmWide = wide;
        settings = java.util.Map.copyOf(s);
        dir = p.toString();
    }

    /** No current pilot: Forge pilots every seat (an app profile without one). */
    static synchronized void clear() {
        settings = java.util.Map.of();
        dir = "";
    }

    /** The current pilot's directory, "" when none is named. */
    static String dir() {
        return dir;
    }

    static boolean on() {
        return !dir.isEmpty();
    }

    /** {@code name}'s path in the current pilot (a file, or a directory of {@link #DIRS}); "" when absent or no pilot. */
    static String file(String name) {
        if (dir.isEmpty()) {
            return "";
        }
        final Path p = Paths.get(dir).resolve(name);
        return Files.isRegularFile(p) || Files.isDirectory(p) ? p.toString() : "";
    }

    /** {@code name}'s path in the current pilot, REQUIRED: a pilot lacking it is refused, never run on a default. */
    static String need(String name) {
        final String f = file(name);
        if (f.isEmpty()) {
            throw new IllegalArgumentException(dir.isEmpty()
                    ? "no pilot named: -Daz.pilot=<dir> (tools/agent_bundle.py make_pilot builds one)"
                    : "-Daz.pilot=" + dir + " has no " + name);
        }
        return f;
    }

    /**
     * The card index every net and the drafter read: the pilot's, else the repo's (-Daz.repo), else the relative
     * default. A run with no pilot (Forge pilots every seat) still drafts through it.
     */
    static String cardIndex() {
        return orRepo(CARD_INDEX, "data/card_index.txt");
    }

    /** The pilot net's card matrix: the pilot's, else the repo's default. */
    static String cardMatrix() {
        return orRepo(CARD_MATRIX, "data/az/card_matrix.bin");
    }

    /** The encoder layout spec the nets were trained against: the pilot's (an app bundle carries it), else the repo's. */
    static String layout() {
        return orRepo(LAYOUT, "data/encoder_layout.txt");
    }

    private static String orRepo(String name, String rel) {
        final String f = file(name);
        if (!f.isEmpty()) {
            return f;
        }
        final String repo = Job.str("repo", "");
        return repo.isEmpty() ? rel : Paths.get(repo, rel).toString();
    }

    /**
     * The opponent estimator, as OppNetEstimate reads it: {@link #OPP_NET} holding pool.bin is the one field every game
     * reads; holding one subdirectory per format, each is that format's field ("format=dir;..."); "" when the pilot has
     * none.
     */
    static String oppNetSpec() {
        final String d = file(OPP_NET);
        if (d.isEmpty()) {
            return "";
        }
        final Path p = Paths.get(d);
        if (Files.isRegularFile(p.resolve("pool.bin"))) {
            return d;
        }
        try (java.util.stream.Stream<Path> s = Files.list(p)) {
            return s.filter(Files::isDirectory).sorted()
                    .map(f -> f.getFileName() + "=" + f).collect(java.util.stream.Collectors.joining(";"));
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    /** A setting of the current pilot's manifest, else its default ({@link #SETTINGS}). */
    static String setting(String name) {
        final String def = SETTINGS.get(name);
        if (def == null) {
            throw new IllegalArgumentException("no pilot setting " + name);
        }
        return settings.getOrDefault(name, def);
    }

    /** A boolean pilot setting, parsed as AzFlags parses a switch: "0", "false", "off", "no" are off. */
    static boolean flag(String name) {
        final String v = setting(name);
        return !("0".equals(v) || "false".equalsIgnoreCase(v) || "off".equalsIgnoreCase(v) || "no".equalsIgnoreCase(v));
    }

    /** One line naming the pilot, each file it resolved and its settings. */
    static String describe() {
        if (dir.isEmpty()) {
            return "PILOT DIR: none";
        }
        final StringBuilder sb = new StringBuilder("PILOT DIR: " + dir + " |");
        for (final String f : FILES) {
            sb.append(' ').append(f).append(file(f).isEmpty() ? "=absent" : "=yes");
        }
        for (final String f : DIRS) {
            sb.append(' ').append(f).append(file(f).isEmpty() ? "=absent" : "=yes");
        }
        sb.append(" | settings ").append(new java.util.TreeMap<>(settings));
        return sb.toString();
    }

    private static String read(Path p) {
        try {
            return Files.readString(p);
        } catch (java.io.IOException e) {
            throw new IllegalStateException("-Daz.pilot: no readable " + p + " (tools/agent_bundle.py make_pilot writes it)",
                    e);
        }
    }

    /** A flat JSON object of strings under {@code key} (read without a JSON library); empty when the key is absent. */
    private static java.util.Map<String, String> object(String s, String key, String valueRe, Path p) {
        final int at = s.indexOf("\"" + key + "\"");
        final java.util.Map<String, String> m = new java.util.TreeMap<>();
        if (at < 0) {
            if ("files".equals(key)) {
                throw new IllegalStateException(p + ": no \"files\" object");
            }
            return m;
        }
        final String body = s.substring(s.indexOf('{', at) + 1, s.indexOf('}', at));
        final java.util.regex.Matcher mt = java.util.regex.Pattern.compile("\"([^\"]+)\"\\s*:\\s*\"(" + valueRe + ")\"")
                .matcher(body);
        while (mt.find()) {
            m.put(mt.group(1), mt.group(2));
        }
        return m;
    }

    private static String sha256(Path p) {
        try (java.io.InputStream in = Files.newInputStream(p)) {
            final java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            final byte[] buf = new byte[1 << 20];
            for (int n; (n = in.read(buf)) > 0; ) {
                md.update(buf, 0, n);
            }
            return java.util.HexFormat.of().formatHex(md.digest());
        } catch (java.io.IOException | java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("-Daz.pilot: cannot hash " + p, e);
        }
    }
}
