package forge.azbridge;

/**
 * Thrown to unwind a Forge game thread that has been deliberately halted.
 *
 * GameSession.haltGameThread has exactly one way to stop a game thread -- interrupt() then
 * join(5000) -- because Java cannot force-stop a RUNNABLE thread. The interrupt surfaces wherever
 * the thread happens to be blocked (in practice AbstractMulligan's Thread.sleep(100)), and the
 * patched catch there re-asserts the flag and throws THIS, which terminates the thread body
 * `() -> match.startGame(game)`. That is the halt working as designed, not a failure.
 *
 * It exists as its own type purely so the uncaught-exception handler can tell an ordinary halt
 * apart from a real crash. Before it did, both arrived as a bare RuntimeException and Forge's
 * ExceptionHandler -> BugReporter -> GuiDesktop.showBugReportDialog opened a MODAL SWING DIALOG on
 * the desktop for every game killed during a mulligan -- which is every game a collection run
 * times out, with nobody watching. See ForgeRuntime.installQuietExceptionHandler.
 */
public final class GameHaltedException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    public GameHaltedException(String message, Throwable cause) {
        // No suppression, no writable stack trace: this is control flow on a thread that is going
        // away, and nothing ever reads the trace.
        super(message, cause, false, false);
    }
}
