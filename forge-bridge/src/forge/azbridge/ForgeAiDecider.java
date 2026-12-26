package forge.azbridge;

import java.util.List;

/**
 * Forge's own AI answering through the in-process decider seam, so a game with no net can run.
 *
 * <p>*** WHY THIS EXISTS AT ALL. ***
 * {@link ExternalController} PARKS at every decision waiting for someone to answer. {@link SelfPlay}
 * installs {@link NetAgent}; the draft harness has no net for gameplay -- the drafter is the learned
 * component and the games are meant to be played by Forge on both sides -- so it installed nothing,
 * and every game sat until {@code awaitGameOver}'s 120-second timeout, finishing none. The symptom
 * reads as "the engine is slow", which it is not.
 *
 * <p>*** AND WHY NOT -Daz.autopilot=1, WHICH ALSO MAKES THESE GAMES RUN. ***
 * Autopilot short-circuits the same computation one branch earlier. It is default OFF because an
 * A/B found it hung some games and changed the winner in others -- but that A/B
 * compared it against the HTTP-PARKED path, which is the thing being retired and which does not
 * exist here. Going through the decider instead keeps the harness on the one seam that is
 * exercised by every R-NaD game already, rather than switching on a flag whose warning is about a
 * comparison that no longer applies. If a draft game ever hangs, that flag is the first suspect to
 * rule out, and the two are directly comparable because they compute the same move id.
 *
 * <p>*** THESE GAMES PRODUCE NO POLICY ROWS, DELIBERATELY. ***
 * Forge's heuristic AI has no action distribution: it cannot be evaluated at a state and it is not
 * the policy being improved, so a {@code mu} recorded for it would be undefined rather than merely
 * off-policy. The draft corpus records PICKS, whose mu comes from the drafter. What these games
 * contribute is the pod's win share -- the reward -- and nothing else.
 */
final class ForgeAiDecider implements ExternalController.InProcessDecider {

    /**
     * {@code -Daz.tracedecisions=1}: log every decision this seat is asked.
     *
     * <p>*** THIS IS WHAT SEPARATES "SLOW" FROM "LOOPING". *** A game that is merely expensive
     * makes a few hundred decisions that each cost a lot. A game that is stuck makes the SAME
     * decision thousands of times at one turn and phase, and only a per-decision trace shows which
     * one. Pair it with DraftPlay --onlygame so the trace covers one reproducible game rather than eight
     * interleaved ones.
     */
    private static final boolean TRACE = AzFlags.on("tracedecisions");

    private final java.util.concurrent.atomic.AtomicLong n =
            new java.util.concurrent.atomic.AtomicLong();

    @Override
    public int decide(ExternalController controller, String type, String prompt,
                      List<ExternalDecisionOption> options) {
        final int mv = controller.computeForgeAiMoveId();
        if (TRACE) {
            final long i = n.incrementAndGet();
            final forge.game.Game g = controller.getGame();
            final forge.game.phase.PhaseHandler ph = g == null ? null : g.getPhaseHandler();
            System.out.printf("  [dec %6d] turn=%s phase=%s type=%-18s opts=%-3d -> move=%d  %s%n",
                    i,
                    ph == null ? "?" : String.valueOf(ph.getTurn()),
                    ph == null || ph.getPhase() == null ? "?" : ph.getPhase().toString(),
                    type, options.size(), mv,
                    prompt == null ? "" : prompt.replace('\n', ' '));
            if (i % 2000 == 0) {
                System.out.flush();
            }
        }
        return mv;
    }
}
