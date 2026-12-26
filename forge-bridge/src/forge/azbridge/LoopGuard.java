package forge.azbridge;

import forge.game.Game;

import java.util.concurrent.atomic.AtomicLong;

/**
 * NetAgent.LOOP_FORCED on GAME COPIES: a copy that resolves that many stack items within one turn is in a loop, and ends as a
 * draw (rule 104.4b).
 *
 * <p>A live game or a rollout replay detects a loop by its forced decisions (NetAgent: a run of single-option windows),
 * but a copy -- a combat roll-forward, a precombat or X-expansion probe, a copy advanced through its phases -- is played
 * by Forge's AI on both seats (RolloutController), so no window of ours ever opens there. What a loop does on a copy is
 * resolve the stack forever (three Oblivion Rings with nothing else to exile), holding its worker until the game cap.
 * Ending the copy with Forge's own setGameOver(Draw) makes it a finished game with no winner, which every copy consumer
 * already scores as a draw (CombatRollout: 0), so no valuation path needs to know about loops.
 *
 * <p>The count lives on the Game (azLoopTurn, azLoopRes), never in a static map keyed by games.
 */
public final class LoopGuard {

    public static final AtomicLong COPY_DRAWS = new AtomicLong();

    private LoopGuard() {
    }

    /** One stack item resolved on copy {@code g}; returns true when this ended the copy as a loop draw. */
    public static boolean resolvedOnCopy(Game g) {
        if (NetAgent.LOOP_FORCED <= 0 || g == null || g.isGameOver() || g.getPhaseHandler() == null) {
            return false;
        }
        final int turn = g.getPhaseHandler().getTurn();
        if (turn != g.azLoopTurn) {
            g.azLoopTurn = turn;
            g.azLoopRes = 0;
        }
        if (++g.azLoopRes < NetAgent.LOOP_FORCED) {
            return false;
        }
        final long n = COPY_DRAWS.incrementAndGet();
        if (n <= 20) {
            System.out.println("[loop] copy: " + NetAgent.LOOP_FORCED + " stack resolutions on turn " + turn + " ("
                    + g.getPhaseHandler().getPhase() + "), stack " + g.getStack().size() + ": "
                    + (g.getStack().isEmpty() ? "-" : g.getStack().peekAbility()) + " -> draw");
            System.out.flush();
        }
        g.setGameOver(forge.game.GameEndReason.Draw);
        return true;
    }

    public static String report() {
        return String.format("LOOP DRAWS (%d forced windows): %,d live or replay games, %,d copies",
                NetAgent.LOOP_FORCED, NetAgent.LOOP_DRAWS.get(), COPY_DRAWS.get()) + " | " + LoopBreak.report();
    }
}
