package forge.azbridge;

import forge.game.Game;

/**
 * *** EVERY FAILURE LINE NAMES ITS GAME. *** Twelve game threads write one log, and a line such as Forge's "AI failed to
 * play" said which card but not which game: a failure seen once in a collection could only be found again by replaying
 * every game that might have produced it. The tag is the thread's game label (selfplay-N: the deal to replay with
 * --deal-indices), the game object's id, and whether the line came from a lookahead copy or from a game whose session
 * had already closed (a truncated replay's thread finishing its last action: no row or label reads what it does).
 */
public final class LogTag {
    private LogTag() {
    }

    /** " | selfplay-N game#id" (with " (lookahead copy)" while the thread simulates, " (closed game)" after its session
     *  closed); "" when there is no game label. */
    public static String where(Game g) {
        final String label = SelfPlay.GAME_LABEL.get();
        if (label == null && g == null) {
            return "";
        }
        return " | " + (label == null ? "?" : label) + (g == null ? "" : " game#" + g.getId())
                + (ExternalController.isSimulating() ? " (lookahead copy)" : "")
                + (GameSession.isClosedGame(g) ? " (closed game)" : "");
    }
}
