package forge.azbridge;

import forge.game.Game;

import java.util.Collections;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * Which {@link Game} objects never have their stashed state restored, so the periodic stash is skipped for them.
 *
 * WHY THIS EXISTS: {@code Game.stashGameState()} -> {@code GameSnapshot.makeCopy} ->
 * {@code CardFactory.copyCard} copies every card in the game. That runs from
 * {@code PhaseHandler.mainLoopStep()}, once per priority iteration, and is gated only on
 * {@code Game.EXPERIMENTAL_RESTORE_SNAPSHOT}:
 *
 * <pre>
 *   public void stashGameState() {
 *       if (EXPERIMENTAL_RESTORE_SNAPSHOT) {
 *           previousGameState = new GameSnapshot(this);
 *           previousGameState.makeCopy();
 *       }
 *   }
 * </pre>
 *
 * The flag has to stay true for COPYING -- it makes GameCopier take the snapshot path, and without
 * it the NEXT generation of copier uses the BiMap path and can throw "Couldn't map ..." on a token
 * that has left the battlefield -- while the periodic stashing it also enables is pure waste for a
 * game nobody restores.
 *
 * Hence a marker rather than clearing the flag: patched PhaseHandler skips the stash for a marked
 * game and leaves every other game's behaviour exactly as it was, so the checkpoint/restore paths keep
 * working.
 *
 * Weak keys: a finished game must not be pinned by this map. Marking is idempotent and cheap
 * relative to the full-game copy it avoids.
 */
public final class CloneMarks {

    private CloneMarks() {
    }

    /** Games marked as never-restored. */
    private static final Map<Game, Boolean> NO_RESTORE =
            Collections.synchronizedMap(new WeakHashMap<>());

    /**
     * *** THE LIVE GAME STOPS STASHING. NOT ALWAYS SAFE. ***
     * On a Forge-AI collection worker nearly all of a decision's time is in
     * {@code applyMoveInternal}, not the lock, the safe-point wait or the AI decision itself. The
     * live game stashes once per priority iteration, copying every card in the game.
     *
     * A collection game driven by forge_ai never restores: no search, no determinize, no
     * checkpoint. For that configuration the live stash is pure waste.
     * But restore IS used elsewhere (GameSession's restore paths), and skipping the stash there
     * would make restoreGameState() reinstate a stale or absent snapshot -- silent state
     * corruption rather than an error.
     */
    public static void markNoRestore(Game g) {
        if (g != null) {
            NO_RESTORE.put(g, Boolean.TRUE);
        }
    }


    /** True when this game's stashed state is one nobody will ever restore. */
    public static boolean skipStash(Game g) {
        if (g == null) {
            return false;
        }
        return NO_RESTORE.containsKey(g);
    }

    /** Drop every entry. LeakProbe bisection, and generation-end teardown in serve mode. */
    public static void azClear() {
        NO_RESTORE.clear();
    }
}
