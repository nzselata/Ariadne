package forge.azbridge;

import forge.game.GameEntity;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * How damage or +1/+1 counters "divided as you choose" are split among targets, chosen by the judge.
 *
 * <p>Like X, a division is a small enumerable set of plans, each with a board computable from the live one: damage
 * kills a creature it reaches lethal on, marks the rest and comes off a player's life; counters grow creatures. So
 * every non-dominated split is applied as an overlay and the solver value net ranks the boards. Non-dominated: damage
 * past a creature's lethal is wasted, so no creature gets more than its lethal while another target could take the
 * rest. A split that kills an opponent is taken outright (the value net never sees a finished game). A target the
 * spell candidate bundled is in every split. Anything else -- planeswalkers, other divided effects -- stays Forge's.
 */
final class DivisionSolver {
    private DivisionSolver() {
    }

    static final AtomicLong DECIDED = new AtomicLong();
    static final AtomicLong FORGE = new AtomicLong();
    private static final int MAX_SPLITS = 4000;

    static String readout() {
        return String.format("DIVISION SOLVER: %,d splits chosen by the judge, %,d left to Forge",
                DECIDED.get(), FORGE.get());
    }

    /** Sets the targets and the split; null leaves the whole choice to Forge. */
    static Boolean choose(ExternalController ctl, NetAgent agent, SpellAbility sa, int forcedKey) {
        try {
            sa.setActivatingPlayer(ctl.getPlayer());
            sa.clearTargets();                         // also computes the amount to divide, which nothing else may have
            final Integer total = sa.getDividedValue();
            final ApiType api = sa.getApi();
            final boolean dmg = api == ApiType.DealDamage;
            final boolean ctr = api == ApiType.PutCounter && "P1P1".equals(sa.getParamOrDefault("CounterType", ""));
            final TargetRestrictions tr = sa.getTargetRestrictions();
            if (total == null || total <= 0 || (!dmg && !ctr) || tr == null) {
                FORGE.incrementAndGet();
                // expected: a division other than damage or +1/+1 counters is outside the solver by design: Forge splits
                Failures.expected("DivisionSolver.notModelled", "a division the solver does not model: Forge splits it");
                return null;
            }
            final Player me = ctl.getPlayer();
            sa.setActivatingPlayer(me);
            final List<GameEntity> all = new ArrayList<>();
            GameEntity forced = null;
            for (GameEntity e : ExternalDecisionSupport.filterTargetCandidates(sa, tr)) {
                if (e instanceof Card c && !c.isCreature()) {
                    continue;                          // planeswalkers and the rest: not modelled here
                }
                all.add(e);
                if (forcedKey >= 0 && ExternalController.targetKey(e) == forcedKey) {
                    forced = e;
                }
            }
            // damage goes to the other side, counters to ours; the other side only when ours offers nothing
            final List<GameEntity> pref = new ArrayList<>();
            for (GameEntity e : all) {
                final Player owner = e instanceof Player p ? p : ((Card) e).getController();
                if ((owner == me) != dmg || e == forced) {
                    pref.add(e);
                }
            }
            final List<GameEntity> cands = pref.isEmpty() ? all : pref;
            if (cands.isEmpty()) {
                FORGE.incrementAndGet();
                Failures.fail("DivisionSolver.noCandidates", "no target to divide among: Forge splits it");
                return null;
            }
            final int minT = Math.max(1, sa.getMinTargets());
            final int maxT = Math.max(minT, sa.getMaxTargets());
            List<int[]> splits = splits(cands, total, minT, maxT, dmg, forced, true);
            if (splits != null && splits.isEmpty()) {
                splits = splits(cands, total, minT, maxT, dmg, forced, false);
            }
            if (splits == null || splits.isEmpty()) {
                FORGE.incrementAndGet();
                Failures.fail("DivisionSolver.noSplits", "no split enumerated: Forge splits it");
                return null;
            }
            int pick = -1;
            if (dmg) {
                for (int i = 0; i < splits.size() && pick < 0; i++) {
                    for (int j = 0; j < cands.size(); j++) {
                        if (cands.get(j) instanceof Player p && p != me && splits.get(i)[j] >= p.getLife()) {
                            pick = i;                  // lethal is arithmetic, not the net's to judge
                            break;
                        }
                    }
                }
            }
            if (pick < 0) {
                final List<CombatOverlay> os = new ArrayList<>(splits.size());
                for (int[] s : splits) {
                    final CombatOverlay o = new CombatOverlay();
                    o.postCombat = false;
                    o.phase = null;
                    for (int j = 0; j < cands.size(); j++) {
                        if (s[j] == 0) {
                            continue;
                        }
                        final GameEntity e = cands.get(j);
                        if (e instanceof Player p) {
                            o.life.put(p, p.getLife() - s[j]);
                        } else {
                            final Card c = (Card) e;
                            if (ctr) {
                                o.counters.merge(c.getId(), s[j], Integer::sum);
                            } else if (s[j] >= lethal(c)) {
                                o.kill(c);
                            } else {
                                o.damage.put(c.getId(), c.getDamage() + s[j]);
                            }
                        }
                    }
                    os.add(o);
                }
                final float[] v = agent.valuer().handValues(ctl.getGame(), ctl.seatIndex(), os, "spell");
                if (v == null) {
                    FORGE.incrementAndGet();
                    Failures.fail("DivisionSolver.noValues", "the value net gave no values: Forge splits it");
                    return null;
                }
                pick = 0;
                for (int i = 1; i < v.length; i++) {
                    if (v[i] > v[pick]) {
                        pick = i;
                    }
                }
            }
            sa.resetTargets();
            final int[] s = splits.get(pick);
            for (int j = 0; j < cands.size(); j++) {
                if (s[j] > 0) {
                    sa.getTargets().add(cands.get(j));
                    sa.addDividedAllocation(cands.get(j), s[j]);
                }
            }
            DECIDED.incrementAndGet();
            return sa.isTargetNumberValid();
        } catch (RuntimeException e) {
            Failures.fail("DivisionSolver.choose", e);
            FORGE.incrementAndGet();
            return null;
        }
    }

    private static int lethal(Card c) {
        return Math.max(1, c.getNetToughness() - c.getDamage());
    }

    /** Every split of {@code total} over the candidates (each target at least 1, minT..maxT targets, the forced one
     *  included), with creatures capped at lethal when {@code capped}; null past MAX_SPLITS. */
    private static List<int[]> splits(List<GameEntity> cands, int total, int minT, int maxT, boolean dmg,
                                      GameEntity forced, boolean capped) {
        final List<int[]> out = new ArrayList<>();
        final int n = cands.size();
        final int[] caps = new int[n];
        int forcedIdx = -1;
        for (int j = 0; j < n; j++) {
            final GameEntity e = cands.get(j);
            caps[j] = capped && dmg && e instanceof Card c ? Math.min(total, lethal(c)) : total;
            if (e == forced) {
                forcedIdx = j;
            }
        }
        if (!fill(out, new int[n], 0, total, 0, caps, minT, maxT, forcedIdx)) {
            return null;
        }
        return out;
    }

    private static boolean fill(List<int[]> out, int[] cur, int j, int left, int used, int[] caps, int minT, int maxT,
                                int forcedIdx) {
        if (j == cur.length) {
            if (left == 0 && used >= minT && used <= maxT && (forcedIdx < 0 || cur[forcedIdx] > 0)) {
                out.add(cur.clone());
                return out.size() <= MAX_SPLITS;
            }
            return true;
        }
        for (int a = 0; a <= Math.min(caps[j], left); a++) {
            if (a > 0 && used >= maxT) {
                break;
            }
            cur[j] = a;
            if (!fill(out, cur, j + 1, left - a, used + (a > 0 ? 1 : 0), caps, minT, maxT, forcedIdx)) {
                return false;
            }
        }
        cur[j] = 0;
        return true;
    }
}
