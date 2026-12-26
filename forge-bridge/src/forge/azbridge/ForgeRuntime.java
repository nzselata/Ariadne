package forge.azbridge;

import forge.GuiDesktop;
import forge.game.spellability.Spell;
import forge.gui.GuiBase;
import forge.model.FModel;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicLong;

/**
 * One-time Forge bootstrap for the in-process harnesses (SelfPlay, DraftPlay).
 *
 * Class initialisation points user.dir at the Forge install before anything resolves a resource,
 * so the first touch of this class must precede any Forge call that reads res/.
 */
public final class ForgeRuntime {
    private static boolean initialized = false;

    /** Uncaught exceptions so far (halted mulligans excluded) -- DraftPlay's serve mode reports it per generation. */
    public static final AtomicLong UNCAUGHT = new AtomicLong();
    /** Retired games' threads stopped by RetiredGameException (timeouts, truncated replays): expected, not crashes. */
    public static final AtomicLong RETIRED_EXITS = new AtomicLong();

    static {
        Path forgeHome = detectForgeHome();
        System.setProperty("user.dir", forgeHome.toString());
    }

    private ForgeRuntime() {}

    private static Path detectForgeHome() {
        String env = System.getenv("FORGE_HOME");
        if (env != null && !env.isBlank()) {
            Path home = Path.of(env);
            if (Files.isDirectory(home.resolve("res"))) {
                return home;
            }
        }
        Path defaultHome = Path.of(System.getProperty("user.home"), "Documents", "Forge");
        if (Files.isDirectory(defaultHome.resolve("res"))) {
            return defaultHome;
        }
        throw new IllegalStateException(
            "Forge install not found. Set FORGE_HOME to the directory containing res/.");
    }

    /** {@link #ensureForge} for entry points outside this package (the play server), after {@link JvmCheck#require}. */
    public static void bootstrap() {
        JvmCheck.require();
        ensureForge();
    }

    static void ensureForge() {
        if (!initialized) {
            if (GuiBase.getInterface() == null) {
                GuiBase.setInterface(new GuiDesktop());
            }
            FModel.initialize(null, null);
            // AFTER FModel.initialize, which is what leaves Forge's ExceptionHandler installed as
            // the default. Ordering is load-bearing: installed before, it would simply be replaced.
            installQuietExceptionHandler();
            // *** BUILT HERE, ON ONE THREAD, BEFORE ANY GAME THREAD EXISTS. *** CardType.getSortedSubTypes fills a static
            // list lazily and publishes it before filling and sorting it, so game threads that first ask for card
            // subtypes at once (a cost's description, at game start) could sort or read it mid-build: "Comparison method
            // violates its general contract" killed a draft-step game thread building Grim Lavamancer's ability.
            forge.card.CardType.getSortedSubTypes();
            initialized = true;
        }
    }


    /**
     * Send uncaught exceptions to stderr instead of a modal dialog.
     *
     * GuiBase.setInterface(new GuiDesktop()) is needed -- FModel and the card/image machinery expect
     * an interface -- and its side effect is that Forge's default uncaught-exception handler answers
     * any escaped exception with a MODAL bug-report window that waits for a human. A headless run
     * has no human, and the commonest trigger is not a bug: killing a game during its mulligan makes
     * the patched AbstractMulligan throw GameHaltedException to unwind the game thread.
     *
     *   - GameHaltedException is expected control flow -- one line, no trace; so are a retired game's RetiredGameException
     *     and GameSession.Halted (counted in RETIRED_EXITS).
     *   - anything else is a real crash: counted in UNCAUGHT and traced in full on stderr. The
     *     "UNCAUGHT in thread" text is counted by the draft loop's log reader; keep it.
     *
     * Deliberately NOT -Djava.awt.headless=true: that makes the dialog throw HeadlessException from
     * inside the reporter, and disables the AWT image paths Forge uses elsewhere.
     */
    private static void installQuietExceptionHandler() {
        Thread.setDefaultUncaughtExceptionHandler((thread, error) -> {
            if (error instanceof GameHaltedException) {
                System.err.println("[forge] " + thread.getName() + " halted during mulligan "
                                   + "(expected: the game was killed while a mulligan was pending)");
                return;
            }
            if (error instanceof RetiredGameException || error instanceof GameSession.Halted) {
                // a retired game's thread stopping, as designed: refused its next decision, or its next net call
                RETIRED_EXITS.incrementAndGet();
                return;
            }
            UNCAUGHT.incrementAndGet();
            // in the failures book too: a game that crashed must never read as a clean run
            Failures.fail("ForgeRuntime.uncaught", error);
            System.err.println("[forge] UNCAUGHT in thread " + thread.getName() + ":");
            error.printStackTrace(System.err);
            System.err.flush();
        });
        System.out.println("[forge] uncaught exceptions -> stderr (Forge's bug-report dialog is "
                           + "suppressed; a headless host has nobody to show it to)");
    }
}
