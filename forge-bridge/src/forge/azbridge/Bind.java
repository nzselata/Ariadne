package forge.azbridge;

import forge.game.Game;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.spellability.SpellAbilityStackInstance;

import java.util.concurrent.atomic.AtomicLong;

/**
 * *** ON THE OPPONENT'S TURN, PLANS ARE BINDING. *** Our seat decides there only where its plan can
 * change: their spell or ability on the stack (respond, or re-time a held card), the first empty-stack stop after it
 * resolved (answer what just landed -- except in their second main phase, where anything worth casting is better at
 * their end step), their combat (blocks, ambushes, tricks), their end step (the last window of the turn), and a held
 * card's early window. Every other priority stop passes BEFORE the legal plays are enumerated and the net is run: the
 * decision our last main phase made (hold this, or hold nothing) stands.
 *
 * <p>Replay-exact: the rule reads only the game and this controller's own flag, which a replay's prefix updates at the
 * same priority stops as its base game (the stops are reached the same way; only the deciding is skipped).
 */
final class Bind {
    private Bind() {
    }

    static final AtomicLong PASSED = new AtomicLong();
    static final AtomicLong DECIDED = new AtomicLong();

    /** True: this priority stop of the opponent's turn is not a decision point, pass it. */
    static boolean passes(ExternalController ctl) {
        final Game g = ctl.getGame();
        final Player me = ctl.getPlayer();
        final PhaseHandler ph = g.getPhaseHandler();
        if (ph == null || ph.getPhase() == null) {
            return false;
        }
        if (me.equals(ph.getPlayerTurn())) {
            return PreCombat.bindsOurTurn(ctl);         // our own turn: only the pre-combat root's line binds
        }
        final PhaseType p = ph.getPhase();
        if (!g.getStack().isEmpty()) {
            final SpellAbilityStackInstance top = g.getStack().peek();
            if (top != null && top.getActivatingPlayer() != null && !top.getActivatingPlayer().equals(me)) {
                ctl.bindTheirItemSeen = true;
            }
            DECIDED.incrementAndGet();
            return false;                                // something on the stack: respond or re-plan
        }
        if (ctl.bindTheirItemSeen) {
            ctl.bindTheirItemSeen = false;
            if (p != PhaseType.MAIN2) {
                DECIDED.incrementAndGet();
                return false;                            // it resolved: answer what landed, or re-time
            }
        }
        final boolean combat = ph.getCombat() != null && !ph.getCombat().getAttackers().isEmpty()
                && (p == PhaseType.COMBAT_DECLARE_ATTACKERS || p == PhaseType.COMBAT_DECLARE_BLOCKERS
                || p == PhaseType.COMBAT_FIRST_STRIKE_DAMAGE || p == PhaseType.COMBAT_DAMAGE);
        if (combat || p == PhaseType.END_OF_TURN || earlyDue(ctl, ph)) {
            DECIDED.incrementAndGet();
            return false;                                // combat: reached for the solvers only (solverOnly)
        }
        if (p == PhaseType.COMBAT_BEGIN) {
            DECIDED.incrementAndGet();
            return false;                                // their last stop before attackers: OppPreCombat's alone
        }
        PASSED.incrementAndGet();
        return true;
    }

    /**
     * Their combat is the solvers': the ambush, the after-blocks trick plan, lethal and a held card's combat window pick
     * there; the policy's own pick is replaced by pass. The stop is still reached because those solvers act in it.
     */
    static boolean solverOnly(ExternalController ctl) {
        final PhaseHandler ph = ctl.getGame().getPhaseHandler();
        if (ph == null || ph.getPhase() == null || ctl.getPlayer().equals(ph.getPlayerTurn())) {
            return false;
        }
        if (!ctl.getGame().getStack().isEmpty()) {
            return false;                                // their spell in combat: a response, the policy's (re-plan)
        }
        final PhaseType p = ph.getPhase();
        return p == PhaseType.COMBAT_DECLARE_ATTACKERS || p == PhaseType.COMBAT_DECLARE_BLOCKERS
                || p == PhaseType.COMBAT_FIRST_STRIKE_DAMAGE || p == PhaseType.COMBAT_DAMAGE;
    }

    static final AtomicLong POLICY_REPLACED = new AtomicLong();

    /** A card held for their EARLY window, which is now (their upkeep, draw step or first main phase). */
    private static boolean earlyDue(ExternalController ctl, PhaseHandler ph) {
        final PhaseType p = ph.getPhase();
        if (p != PhaseType.UPKEEP && p != PhaseType.DRAW && p != PhaseType.MAIN1) {
            return false;
        }
        for (HoldOptions.Plan plan : ctl.holdPlans) {
            if (plan.window == HoldOptions.EARLY && ph.getTurn() == plan.turn + 1) {
                return true;
            }
        }
        return false;
    }

    static String readout() {
        return String.format("BIND PLANS: %,d priority stops on their turn passed unenumerated, %,d decided, "
                + "%,d policy picks in their combat replaced by pass%n", PASSED.get(), DECIDED.get(), POLICY_REPLACED.get());
    }
}
