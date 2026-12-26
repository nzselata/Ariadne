package forge.azbridge;

import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The packaged desktop app's entry point: registers every agent bundle under {@code agents/} (tools/agent_bundle.py) as
 * a profile, then starts Forge's desktop UI with all their modes in its home menu. Each game is played by the pilot of
 * its format (AppProfile: limited by the drafting bundle's, constructed by the constructed one's), switched between
 * games, so nothing has to be chosen up front.
 *
 * <p>The native launcher (jpackage) passes {@code -Daz.appdir} (the folder holding {@code agents/}) and
 * {@code -Daz.forgehome} (the folder holding Forge's {@code res/}, which GuiDesktop resolves against instead of the
 * working directory). Forge's user and cache folders are our own ({@code ForgeAZ}), so a Forge already installed on the
 * machine keeps its preferences and decks apart; a bundle's decks (az.appdecks) are copied into the user's
 * constructed decks before Forge reads them. Everything the JVM prints goes to a log file per session, written as it
 * happens.
 */
public final class DesktopLauncher {

    private DesktopLauncher() {
    }

    public static void main(String[] args) throws Exception {
        final Path app = Path.of(required("az.appdir"));
        required("az.forgehome");
        final String appData = env("APPDATA", System.getProperty("user.home"));
        final String localData = env("LOCALAPPDATA", appData);
        final Path user = Path.of(appData, "ForgeAZ");
        final Path cache = Path.of(localData, "ForgeAZ", "Cache");
        final Path logs = Path.of(localData, "ForgeAZ", "logs");
        Files.createDirectories(logs);
        final Path log = logs.resolve("forgeaz-" + new java.text.SimpleDateFormat("yyyyMMdd-HHmmss")
                .format(new java.util.Date()) + ".log");
        tee(log);
        System.setProperty("az.forgeuserdir", user.toString());
        System.setProperty("az.forgecachedir", cache.toString());

        final Map<String, Map<String, String>> bundles = new LinkedHashMap<>();
        final Path agents = app.resolve("agents");
        try (var s = Files.list(agents)) {
            for (Path d : s.sorted().toList()) {
                final Path f = d.resolve("azagent.properties");
                if (!Files.isRegularFile(f)) {
                    continue;
                }
                final Map<String, String> p = AppProfile.read(f);
                final String mode = p.getOrDefault("az.appmode", "");
                if (!mode.equals("draft") && !mode.equals("constructed")) {
                    throw new IllegalStateException(f + " names no az.appmode (draft or constructed)");
                }
                if (bundles.containsKey(mode)) {
                    throw new IllegalStateException("two " + mode + " bundles under " + agents);
                }
                // The mulligan head appends every V table it builds to a cache beside its export (MulliganHead): in a
                // read-only install that append fails, so the cache lives in the user's folder, seeded from the bundle's.
                final Path vcache = Path.of(localData, "ForgeAZ", d.getFileName().toString(), "mull_head.vcache.tsv");
                final Path seed = d.resolve("mull_head.txt.vcache.tsv");
                Files.createDirectories(vcache.getParent());
                if (!Files.exists(vcache) && Files.exists(seed)) {
                    Files.copy(seed, vcache);
                }
                p.put("az.mullvcache", vcache.toString().replace('\\', '/'));
                System.out.println("APP BUNDLE " + mode + ": " + f);
                bundles.put(mode, p);
            }
        }
        if (bundles.isEmpty()) {
            throw new IllegalStateException("no agent bundles under " + agents);
        }
        final Map<String, String> shared = AppProfile.install(bundles);
        final String decks = shared.getOrDefault("az.appdecks", "");
        if (!decks.isEmpty()) {
            installDecks(Path.of(decks), user.resolve("decks").resolve("constructed"));
        }
        System.out.println("APP: modes " + bundles.keySet() + ", Forge home " + System.getProperty("az.forgehome")
                + ", user folder " + user + ", log " + log);
        forge.view.Main.main(args);
    }

    private static String required(String key) {
        final String v = System.getProperty(key);
        if (v == null || v.isEmpty()) {
            throw new IllegalStateException("-D" + key + " is not set: start the app from its launcher");
        }
        return v;
    }

    private static String env(String key, String fallback) {
        final String v = System.getenv(key);
        return v == null || v.isEmpty() ? fallback : v;
    }

    /** The bundle's decks into the user's constructed decks, replacing earlier copies of the same files. */
    private static void installDecks(Path from, Path to) throws IOException {
        Files.createDirectories(to);
        int n = 0;
        try (var s = Files.list(from)) {
            for (Path f : s.filter(x -> x.toString().endsWith(".dck")).toList()) {
                Files.copy(f, to.resolve(f.getFileName()), StandardCopyOption.REPLACE_EXISTING);
                n++;
            }
        }
        System.out.println("APP DECKS: " + n + " lists installed into " + to);
    }

    /** stdout and stderr both to {@code log} as well (a windowed launch has no console), flushed per write. */
    private static void tee(Path log) throws IOException {
        final OutputStream file = new FileOutputStream(log.toFile(), true);
        System.setOut(new PrintStream(new Tee(System.out, file), true, "UTF-8"));
        System.setErr(new PrintStream(new Tee(System.err, file), true, "UTF-8"));
    }

    private static final class Tee extends OutputStream {
        private final OutputStream a;
        private final OutputStream b;

        Tee(OutputStream a, OutputStream b) {
            this.a = a;
            this.b = b;
        }

        @Override
        public synchronized void write(int c) throws IOException {
            a.write(c);
            b.write(c);
        }

        @Override
        public synchronized void write(byte[] buf, int off, int len) throws IOException {
            a.write(buf, off, len);
            b.write(buf, off, len);
        }

        @Override
        public synchronized void flush() throws IOException {
            a.flush();
            b.flush();
        }
    }
}
