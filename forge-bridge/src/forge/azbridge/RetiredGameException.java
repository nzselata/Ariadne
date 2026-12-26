package forge.azbridge;

/**
 * Thrown on a retired game's thread when it asks for its next decision: the worker has already recorded the game
 * (timed out, or a rollout replay truncated at its label horizon) and nothing it does now may reach the corpus. It is
 * how such a thread is made to stop, not a crash, so the uncaught-exception handler counts it apart from real failures.
 */
final class RetiredGameException extends IllegalStateException {
    RetiredGameException() {
        super("decision from a retired game: refused");
    }
}
