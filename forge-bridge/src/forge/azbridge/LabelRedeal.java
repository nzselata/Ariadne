package forge.azbridge;

import forge.game.Game;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.List;
import java.util.Random;

/**
 * *** A ROLLOUT LABEL IS ONE FUTURE; A REDEALT SAMPLE IS ANOTHER. ***
 *
 * <p>A replay and its base share the deal's seed, so pick and alternative meet the same library order: the pair's
 * difference is exact for THAT order and says nothing about the others the deciding player could not rule out.
 * Extra samples of an aimed decision (SelfPlay -Daz.rollredeal) replay the prefix exactly, then at the deviation redeal
 * what the deciding player cannot see and play the pick and the alternative from the SAME redeal. Pairing both legs on
 * one redeal is what cancels the draw luck; unpaired samples would add it instead.
 *
 * <p>What is redealt, from the deciding player's information set: their own library, except the positions they know
 * (scry, a mulligan tuck: GameSession's library knowledge); every opponent's hand and library as one pool, the hand
 * redealt at its size without drawing, so no draw trigger fires. Public zones and the decider's hand are untouched. The
 * game's generator is reseeded from the same seed, so both legs also share every later random event.
 *
 * <p>Applied on the game thread, at the deviation decision, after the choice and before Forge executes it: the move
 * casts from the decider's hand, which the redeal does not touch.
 */
final class LabelRedeal {
    private LabelRedeal() {
    }

    static final java.util.concurrent.atomic.AtomicLong APPLIED = new java.util.concurrent.atomic.AtomicLong();

    static void atDeviation(ExternalController ctl, long seed) {
        final Game game = ctl.getGame();
        final Player me = ctl.getPlayer();
        if (game == null || me == null || game.isGameOver()) {
            return;
        }
        final GameSession session = ctl.ownerSession();
        final List<Player> players = game.getPlayers();
        final Random rng = new Random(seed);
        final int mine = players.indexOf(me);
        final int kt = session == null ? 0 : session.knownLibraryTop(mine);
        final int kb = session == null ? 0 : session.knownLibraryBottom(mine);
        LibraryOrder.shufflePreservingKnown(me, rng, kt, kb);
        for (int i = 0; i < players.size(); i++) {
            final Player p = players.get(i);
            if (p == me) {
                continue;
            }
            final int handSize = LibraryOrder.returnHandToLibrary(p);
            LibraryOrder.shuffle(p, rng);
            LibraryOrder.dealToHand(p, handSize);
            if (session != null) {
                session.forgetLibraryKnowledge(i);    // their scry positions no longer hold
            }
        }
        forge.util.MyRandom.setRandom(new forge.util.MyRandom.CountingRandom(seed * 0x9E3779B97F4A7C15L + 1L));
        APPLIED.incrementAndGet();
    }

    /** The redeal seed of sample {@code s} (1..) of aimed replay {@code j} of deal {@code di}; never 0. */
    static long seed(long runSeed, int di, int j, int s) {
        long z = ((runSeed * 1_000_003L + di) * 131L + j) * 1_009L + s;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z ^= z >>> 31;
        return z == 0 ? 1 : z;
    }
}
