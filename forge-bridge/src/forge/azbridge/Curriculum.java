package forge.azbridge;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;

/**
 * *** THE ROLLOUT CURRICULA, ONE TABLE. *** Each curriculum gives a base game EXTRA replays, on top of its ordinary
 * ones (at most {@link #ordinaryReplays} of those), at decisions of one kind the ordinary draw almost never tests: an
 * end-step pass with a card castable (-Daz.rolleotall), an idle cast (-Daz.rollidleall), a creature cast into our own
 * sweeper (-Daz.rollsweephold), a sweep passed on (-Daz.rollsweepnow). A row names its per-base-game count, the decision's options it deviates to, the salt of its own
 * deal-seeded shuffle, how it takes an option, and its counter. The counts and option lists stay SelfPlay's statics,
 * because NetAgent reads them to record the options while the base game is played.
 *
 * <p>*** THE ORDER OF DRAWS FROM THE DEAL-SEEDED {@code pick} RANDOM MUST NOT CHANGE. *** The ordinary replays draw
 * from it first, then each curriculum in table order: a one-random row draws one option per scheduled decision, the
 * others draw nothing. Reordering the rows or the draws silently changes which deviations a batch plays, and a resumed
 * batch then disagrees with the queue it rebuilds. Each row's choice of decisions has its own Random (seed * salt +
 * deal), so it does not touch {@code pick}.
 */
final class Curriculum {
    /** How a scheduled decision's options become replays. */
    enum Take {
        /** One option, uniformly, drawn from {@code pick}. */
        ONE_RANDOM,
        /** One replay per option (no draw). */
        EVERY,
        /** The first option (no draw). */
        FIRST
    }

    final String flag;
    final int perBase;
    final Function<NetAgent.Decision, int[]> options;
    final long salt;
    final Take take;
    final AtomicLong points;

    private Curriculum(String flag, int perBase, Function<NetAgent.Decision, int[]> options, long salt, Take take,
                       AtomicLong points) {
        this.flag = flag;
        this.perBase = perBase;
        this.options = options;
        this.salt = salt;
        this.take = take;
        this.points = points;
    }

    /** In scheduling order; see the class comment before changing it. */
    static final List<Curriculum> TABLE = List.of(
            new Curriculum("rolleotall", SelfPlay.ROLL_EOT_ALL, d -> d.eotIdx, 2_654_435_761L, Take.ONE_RANDOM,
                    SelfPlay.ROLL_EOT_ALL_POINTS),
            new Curriculum("rollidleall", SelfPlay.ROLL_IDLE_ALL, d -> d.idleIdx, 32_452_843L, Take.FIRST,
                    SelfPlay.ROLL_IDLE_ALL_POINTS),
            new Curriculum("rollsweephold", SelfPlay.ROLL_SWEEP_HOLD, d -> d.sweepIdx, 49_979_687L, Take.FIRST,
                    SelfPlay.ROLL_SWEEP_HOLD_POINTS),
            new Curriculum("rollsweepnow", SelfPlay.ROLL_SWEEP_NOW, d -> d.sweepNowIdx, 67_867_967L, Take.FIRST,
                    SelfPlay.ROLL_SWEEP_NOW_POINTS));

    /**
     * -Daz.rollord=N: at most N ORDINARY replays per base game (default -1: the whole rollout count). 0 leaves only the
     * curricula's extra replays: a run that trains one kind of decision, holding every other with the trainer's keep-KL.
     */
    static final int ROLL_ORD = Job.i("rollord", -1);

    /** The ordinary replays a base game gets: the rollout count, capped by -Daz.rollord. */
    static int ordinaryReplays(int rollK) {
        return ROLL_ORD >= 0 ? Math.min(ROLL_ORD, rollK) : rollK;
    }

    /**
     * This row's extra deviations of one base game, in replay order, each {decision index, option}: decisions offering
     * its options that no earlier replay of the game used, not of a skipped type, not a solver's pick when solver picks
     * are skipped, shuffled by (seed, deal), the first {@link #perBase} taken. Each scheduled decision joins
     * {@code used}; each deviation counts once in {@link #points}.
     */
    List<int[]> schedule(List<NetAgent.Decision> ds, Set<Integer> used, Set<String> rollSkip, boolean skipSolver,
                         long seed, int di, Random pick) {
        final List<int[]> out = new ArrayList<>();
        if (perBase <= 0) {
            return out;
        }
        final List<Integer> at = new ArrayList<>();
        for (int i = 0; i < ds.size(); i++) {
            final NetAgent.Decision d = ds.get(i);
            final int[] o = options.apply(d);
            if (o != null && o.length > 0 && !used.contains(i)
                    && !rollSkip.contains(d.type) && !(skipSolver && d.solver != null)) {
                at.add(i);
            }
        }
        Collections.shuffle(at, new Random(seed * salt + di));
        for (int k = 0; k < Math.min(perBase, at.size()); k++) {
            final int t = at.get(k);
            final int[] o = options.apply(ds.get(t));
            switch (take) {
                case ONE_RANDOM:
                    out.add(new int[]{t, o[pick.nextInt(o.length)]});
                    points.incrementAndGet();
                    break;
                case EVERY:
                    for (final int alt : o) {
                        out.add(new int[]{t, alt});
                        points.incrementAndGet();
                    }
                    break;
                default:
                    out.add(new int[]{t, o[0]});
                    points.incrementAndGet();
                    break;
            }
            used.add(t);
        }
        return out;
    }
}
