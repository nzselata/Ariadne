package forge.azbridge;

import forge.ai.simulation.GameCopier;
import forge.game.Game;
import forge.game.GameObject;
import forge.game.player.Player;

/**
 * The copy-probe harness: play something on an exact copy of the live game and read the result. It owns the steps every
 * probe repeats: saving the thread's generator and the simulating flag before the probe and putting them back after it
 * ({@link #save}, {@link Saved#restore}), the simulating flag itself ({@link #simulate}), the seeded generator a probe
 * draws from ({@link #seed}), the copy and our player on it ({@link #copy}), and hiding on the copy what our seat cannot
 * see ({@link #hide}). A caller writes only what it plays on the copy and what it reads from it.
 *
 * <p>*** THE LIVE GAME MUST NOT NOTICE A PROBE. *** Copying and resolving draw from the thread's generator; a probe that
 * does not seed its own, or does not put the live one back, moves every later draw of the live game.
 *
 * <p>Which of these steps a caller takes is still the caller's (what it saves, where it seeds, whether it hides): the
 * callers differ there, and making them agree changes play, so it is not done by moving them onto this harness.
 */
public final class CopyProbe {
    private CopyProbe() {
    }

    /** What a probe saved before it ran: put back by {@link #restore}. */
    public static final class Saved {
        /** Null when only the simulating flag was saved. */
        private final java.util.Random random;
        private final boolean simulating;

        private Saved(java.util.Random random, boolean simulating) {
            this.random = random;
            this.simulating = simulating;
        }

        /** The generator (when saved), then the simulating flag, as they were before the probe. */
        public void restore() {
            if (random != null) {
                forge.util.MyRandom.setRandom(random);
            }
            ExternalController.setSimulating(simulating);
        }
    }

    /** Saves the thread's generator and the simulating flag; nothing changes yet. */
    public static Saved save() {
        final java.util.Random random = forge.util.MyRandom.getRandom();
        return new Saved(random, ExternalController.isSimulating());
    }

    /**
     * Saves only the simulating flag: the generator is put back by an enclosing scope, or the probe draws from the live
     * one (named at the caller).
     */
    public static Saved saveSimulating() {
        return new Saved(null, ExternalController.isSimulating());
    }

    /** From here the thread is simulating: the controllers answer for a copy, not the live seat. */
    public static void simulate() {
        ExternalController.setSimulating(true);
    }

    /** The probe draws from a generator seeded with {@code seed}. */
    public static void seed(long seed) {
        forge.util.MyRandom.setRandom(forge.util.MyRandom.seeded(seed));
    }

    /** An exact copy of a live game, the copier that maps live objects onto it, and our player on it. */
    public static final class Copy {
        public final GameCopier copier;
        public final Game game;
        /** Our player on the copy; null if the copy has none. */
        public final Player me;

        private Copy(GameCopier copier, Game game, Player me) {
            this.copier = copier;
            this.game = game;
            this.me = me;
        }

        /** The copy's object for live object {@code o} (null if it has none). */
        public GameObject find(GameObject o) {
            return copier.find(o);
        }
    }

    /** An exact copy of {@code live}, with {@code me}'s player on it. */
    public static Copy copy(Game live, Player me) {
        final GameCopier copier = new GameCopier(live);
        final Game game = copier.makeCopy();
        return new Copy(copier, game, (Player) copier.find(me));
    }

    /**
     * Hides on the copy what our seat cannot see (Determinization.hideOnCopy: under the opponent estimate the copy's
     * estimate starts from the live game's evidence).
     */
    public static void hide(ExternalController ctl, NetAgent agent, Game live, Player me, Copy c) {
        Determinization.hideOnCopy(live, me, c.game, c.me, agent.pool(ctl.seatIndex()));
    }
}
