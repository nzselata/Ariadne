package forge.azbridge;

import java.util.concurrent.atomic.AtomicLong;

/**
 * ANDROID STAND-IN for src/forge/azbridge/ForgeRuntime.java. The real one boots Forge headlessly for our desktop entry
 * points (SelfPlay, DraftPlay) through forge.GuiDesktop, a desktop-module class the Android build does not have. In
 * Forge's app the app itself initialises Forge, and nothing on the app's path calls ensureForge, so reaching it here
 * means a desktop entry point was run on a device: fail loudly.
 */
public final class ForgeRuntime {

    /** Uncaught exceptions counted by the desktop handler; always 0 here, where Forge's app owns the handler. */
    public static final AtomicLong UNCAUGHT = new AtomicLong();

    private ForgeRuntime() {
    }

    static void ensureForge() {
        throw new UnsupportedOperationException("ForgeRuntime.ensureForge is a desktop entry point's boot; "
                + "Forge's app initialises Forge itself");
    }
}
