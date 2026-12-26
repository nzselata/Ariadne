package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * What is ONE creature worth to each seat? (-Daz.trace=creatureprobe, a diagnostic writing <tracedir>/creatureprobe.tsv.)
 *
 * <p>At a deterministic sample of a game's main-phase spell decisions (CreatureProbe.EVERY=N: one in N), an exact copy
 * of the live game has one of the OPPONENT's creatures put into its graveyard, and both seats' values -- the policy net's
 * and the solver's value net -- are read on the live game and on the copy, each through that seat's own encoder (its own
 * hand, its estimate of the other's). The live game's value minus the copy's is what each seat thinks the creature is
 * worth to it: in a zero-sum game the two seats' answers should be equal and opposite, up to what each cannot see.
 *
 * <p>The copy is re-encoded from scratch, so everything derived from the board -- counts, totals, the race clocks -- is
 * what the encoder writes for that board, never an edit of the inputs. The card goes to the graveyard as a destroyed
 * creature's would, without its triggers resolving (the copy is read at once).
 *
 * <p>*** THE LIVE GAME MUST NOT NOTICE A PROBE. *** The copy is made and read under a saved, seeded generator that is put
 * back after (CopyProbe.save / seed / restore), and nothing is played on the live game.
 *
 * <p>One flushed line per probed decision, the header first: a stopped run leaves every line it read.
 */
final class CreatureProbe {
    private CreatureProbe() {
    }

    static final String PATH = AzFlags.tracePath("creatureprobe");
    static final int EVERY = 40;
    static final String HEADER = "game\tturn\tphase\tseat\tcreature\tcontroller\tpower\ttoughness\tcmc\ttheir_creatures"
            + "\tmy_creatures\tv_judge_me\tv_judge_me_gone\tv_judge_them\tv_judge_them_gone\tv_pol_me\tv_pol_me_gone"
            + "\tv_pol_them\tv_pol_them_gone\n";
    private static final AppendLog OUT = PATH.isEmpty() ? null
            : AppendLog.at(Path.of(PATH)).header(HEADER).createParent().onFail(AppendLog.loud(PATH)).lazy();
    static final java.util.concurrent.atomic.AtomicLong PROBED = new java.util.concurrent.atomic.AtomicLong();

    /** At a decision of {@code seat}: probe it when this decision is in the sample. */
    static void maybe(NetAgent agent, Game g, int seat, String type, int decision) {
        if (OUT == null || !"spell".equals(type) || seat < 0 || seat > 1 || ExternalController.isSimulating()
                || g.getPhaseHandler() == null || !g.getPhaseHandler().getPhase().isMain()) {
            return;
        }
        final long key = agent.gameId() * 1_000_003L + decision;
        if (Math.floorMod(key * 0x9E3779B97F4A7C15L >>> 17, (long) EVERY) != 0) {
            return;
        }
        final List<Player> ps = g.getRegisteredPlayers();
        if (ps.size() != 2) {
            return;
        }
        final Player me = ps.get(seat);
        final Player them = ps.get(1 - seat);
        final List<Card> theirs = new ArrayList<>();
        for (Card c : them.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature()) {
                theirs.add(c);
            }
        }
        if (theirs.isEmpty()) {
            return;
        }
        final Card victim = theirs.get((int) Math.floorMod(key, (long) theirs.size()));
        int mine = 0;
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.isCreature()) {
                mine++;
            }
        }
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            CopyProbe.seed(key);
            final float[] liveMe = agent.valuer().probeValues(g, seat, type);
            final float[] liveThem = agent.valuer().probeValues(g, 1 - seat, type);
            final CopyProbe.Copy c = CopyProbe.copy(g, me);
            final Card cv = (Card) c.find(victim);
            if (cv == null) {
                return;
            }
            c.game.getAction().moveToGraveyard(cv, null);
            final float[] goneMe = agent.valuer().probeValues(c.game, seat, type);
            final float[] goneThem = agent.valuer().probeValues(c.game, 1 - seat, type);
            OUT.line(agent.gameId() + "\t" + g.getPhaseHandler().getTurn() + "\t" + g.getPhaseHandler().getPhase()
                    + "\t" + seat + "\t" + victim.getName() + "\t" + (1 - seat) + "\t" + victim.getNetPower() + "\t"
                    + victim.getNetToughness() + "\t" + victim.getCMC() + "\t" + theirs.size() + "\t" + mine + "\t"
                    + String.format("%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f\t%.5f", liveMe[1], goneMe[1], liveThem[1],
                    goneThem[1], liveMe[0], goneMe[0], liveThem[0], goneThem[0]));
            PROBED.incrementAndGet();
        } catch (RuntimeException e) {
            Failures.expected("CreatureProbe.maybe", e);
        } finally {
            saved.restore();
        }
    }
}
