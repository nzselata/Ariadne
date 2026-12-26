package forge.azbridge;

/**
 * The between-games context a sideboarding decision is asked with ({@link #context}): what the match has shown of the
 * opponent, who won the previous game, whether game 3 is next, and a skill bucket. The rollout board
 * (DraftRollout.BOARD) builds it for the spell net's sideboard head ({@link NetBuilder#board}).
 */
final class BoardRebuild {
    private BoardRebuild() {
    }

    /**
     * The skill bucket a rebuild is asked for: a strong player's. The warm start learns boarding from 17lands
     * Traditional Draft, where the plan differs by skill (weak players mostly board only after a loss), so the
     * bucket is an input and this picks which players' plan to follow. Kept inside the range those players cover.
     */
    static final float SKILL = 0.70f;
    /** The skill bucket the builder's SIDEBOARD HEAD is asked for: a strong player's, as the 17lands sideboarder it
     *  follows was served. */
    static final float HEAD_SKILL = 0.65f;

    /** DeckBuilderNet.BOARD_CTX: [opp W,U,B,R,G as known, won the previous game, game 3 is next, skill bucket]. */
    static float[] context(int oppColours, boolean prevWon, boolean toGame3) {
        final float[] c = new float[BuilderNet.BOARD_CTX];
        for (int i = 0; i < 5; i++) {
            c[i] = (oppColours >> i & 1) != 0 ? 1f : 0f;
        }
        c[5] = prevWon ? 1f : 0f;
        c[6] = toGame3 ? 1f : 0f;
        c[7] = SKILL;
        return c;
    }
}
