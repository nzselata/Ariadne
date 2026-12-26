package forge.azbridge;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Properties;
import java.util.Set;
import java.util.TreeMap;

/**
 * Two pilots in one app: Forge's desktop app offering limited (our limited pilot, its drafter and builders) and
 * constructed (a constructed pilot, its opponent estimator and sideboarder) side by side, each played exactly as its
 * own agent bundle (tools/agent_bundle.py) configures it.
 *
 * <p>*** ONE PILOT ACTIVE AT A TIME, SWITCHED ONLY BETWEEN GAMES. *** The two bundles differ in settings this package
 * reads per JVM -- the encoder's library zones (ZoneEncode.setLayout), the opponent-estimator nets
 * (OppNetEstimate.select), the active mulligan head -- and in the files the pilot loads. {@link #KEYS} are those
 * settings; ForgeHost {@link #activate}s the profile a new game needs before its agent exists, so every net, agent and
 * buffer of a game is built and run under its own pilot's layout. Each pilot is loaded once, under its own profile.
 *
 * <p>*** EVERY OTHER SETTING IS SHARED, AND MUST AGREE. *** A key outside KEYS is one JVM-wide value: two bundles
 * naming it with different values is refused at startup, never resolved by picking one. A key only one bundle names
 * (the drafter's nets, the sideboarder, the decks) is that bundle's alone and set once.
 */
public final class AppProfile {

    /** The settings that are the PILOT's, switched with it. */
    static final Set<String> KEYS = Set.of("pilot", "repo");
    /** A bundle's own description of itself, not a setting. */
    static final Set<String> META = Set.of("appmode", "apptitle", "appdesc");

    /** mode ("draft", "constructed") -> that bundle's KEYS, resolved. */
    private static final Map<String, Map<String, String>> PROFILES = new LinkedHashMap<>();
    private static volatile String active = "";

    private AppProfile() {
    }

    /** True when this JVM hosts registered profiles (the packaged desktop app). */
    public static boolean hosting() {
        return !PROFILES.isEmpty();
    }

    /** The active profile's mode, "" before the first game. */
    public static String active() {
        return active;
    }

    /** A bundle's settings, {@code ${bundle}} resolved to its folder (normalised, so two bundles naming one shared
     *  file agree). */
    static Map<String, String> read(Path propsFile) throws IOException {
        final Properties p = new Properties();
        try (InputStream in = Files.newInputStream(propsFile)) {
            p.load(in);
        }
        final Path base = propsFile.toAbsolutePath().getParent();
        final Map<String, String> out = new TreeMap<>();
        for (final String k : p.stringPropertyNames()) {
            String v = p.getProperty(k);
            if (v.contains("${bundle}")) {
                v = base.resolve(v.replace("${bundle}/", "").replace("${bundle}", "")).normalize().toString()
                        .replace('\\', '/');
            }
            out.put(k.startsWith("az.") ? k.substring(3) : k, v);     // a bundle's az.<name>: the run setting <name>
        }
        return out;
    }

    /**
     * Registers the bundles (mode -> its settings, from {@link #read}) and offers every shared setting to the run
     * (Job): before Forge starts, so a setting read once at class load reads it. Returns the shared settings set.
     * Refuses two bundles that disagree on a shared setting.
     */
    public static synchronized Map<String, String> install(Map<String, Map<String, String>> bundles) {
        final Map<String, String> shared = new TreeMap<>();
        final Map<String, String> from = new TreeMap<>();
        for (Map.Entry<String, Map<String, String>> b : bundles.entrySet()) {
            final Map<String, String> own = new TreeMap<>();
            for (Map.Entry<String, String> e : b.getValue().entrySet()) {
                final String k = e.getKey();
                if (META.contains(k)) {
                    continue;
                }
                if (KEYS.contains(k)) {
                    own.put(k, e.getValue());
                    continue;
                }
                if ("cardsets".equals(k)) {
                    // Both pilots' matrices hold every card (a kept subset is one per JVM, CardMatrix.KEEP, and only
                    // saves memory); the sets a bundle names still limit the drafts the app offers (ForgeHost).
                    if (!e.getValue().isEmpty()) {
                        shared.merge("draftsets", e.getValue(), (x, y) -> x + "," + y);
                    }
                    continue;
                }
                final String had = shared.putIfAbsent(k, e.getValue());
                if (had != null && !had.equals(e.getValue())) {
                    throw new IllegalStateException("the " + from.get(k) + " and " + b.getKey() + " bundles disagree on "
                            + k + " (" + had + " vs " + e.getValue() + "): a setting outside AppProfile.KEYS is one "
                            + "value for the whole app");
                }
                from.merge(k, b.getKey(), (x, y) -> x + "+" + y);
            }
            PROFILES.put(b.getKey(), own);
        }
        shared.put("cardsets", "");
        shared.put("appmode", "all");
        for (Map.Entry<String, String> e : shared.entrySet()) {
            final String k = e.getKey();
            Job.offer(k, e.getValue());
            // A setting only one bundle names applies to both pilots: printed with its source, so that is visible.
            System.out.printf("APP SETTING %s=%s (%s)%n", e.getKey(), Job.str(k, ""),
                    from.getOrDefault(e.getKey(), "app"));
        }
        for (Map.Entry<String, Map<String, String>> p : PROFILES.entrySet()) {
            System.out.println("APP PROFILE " + p.getKey() + ": " + p.getValue());
        }
        return shared;
    }

    /** A game's profile: limited formats are the drafting pilot's, everything else the constructed one's. */
    static String modeFor(forge.game.GameType t) {
        return t != null && t.getDeckFormat() == forge.deck.DeckFormat.Limited ? "draft" : "constructed";
    }

    /**
     * Makes {@code mode}'s pilot the active one. Called between games only (ForgeHost.onGameCreated, before the game's
     * agent is made); a no-op when it already is.
     */
    static synchronized void activate(String mode) throws Exception {
        if (mode.equals(active)) {
            return;
        }
        final Map<String, String> own = PROFILES.get(mode);
        if (own == null) {
            throw new IllegalStateException("this app has no " + mode + " pilot (bundles: " + PROFILES.keySet() + ")");
        }
        for (final String k : KEYS) {
            Job.put(k, own.get(k));     // null: the default, as that bundle alone would have run
        }
        final String pd = Job.str("pilot", "");
        if (pd.isEmpty()) {
            Pilot.clear();
        } else {
            Pilot.select(pd);
        }
        ZoneEncode.setLayout(Pilot.flag("handzone"), Pilot.flag("topzones"));
        OppNetEstimate.select(Pilot.oppNetSpec());
        DraftPilot.applyMulliganHead();
        active = mode;
        System.out.printf("APP PROFILE: %s pilot active (%s), library zones %d (handzone=%s topzones=%s), opponent "
                        + "estimator %s, mulligan head %s%n", mode, Pilot.dir(),
                ZoneEncode.NUM_LIB_ZONES, ZoneEncode.HAND_ZONE, ZoneEncode.TOP_ZONES,
                OppNetEstimate.ON ? OppNetEstimate.DIR : "the deck mixture",
                Pilot.file(Pilot.MULL_HEAD).isEmpty() ? "none" : Pilot.file(Pilot.MULL_HEAD));
    }
}
