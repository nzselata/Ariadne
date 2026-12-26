package forge.azbridge;

import forge.ai.ComputerUtilCard;
import forge.game.card.Card;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * *** A MULTI-BLOCKED ATTACKER SPLITS ITS DAMAGE AS IT CHOOSES. *** Under the rules our games run there is no damage
 * assignment order: the attacker divides its damage freely among its blockers. Assigning exactly lethal down the order the
 * blockers happen to be listed in let that order decide which blockers died: a 3-power attacker blocked by a 2/4 listed
 * before two 1/1s poured everything into the 2/4 and killed nothing, where it could kill both 1/1s. The attacker's choice
 * is the set of blockers it can kill with its damage (lethal summed) worth the most, by Forge's creature value, the more
 * blockers on a tie, the less damage spent on a tie of that; those get lethal first, then the rest as before.
 *
 * <p>*** WHICH BLOCKERS DIE IS THE ATTACKER'S CHOICE, MADE BY VALUE. *** {@link #killSets} lists the candidates: the
 * MAXIMAL sets of blockers the attacker can kill (each given exactly lethal; a set that could still kill one more is
 * dominated). Our live seat picks among them with the value head (CombatSolver.chooseDamage), and the search values
 * each as its own outcome and takes the attacker's best (CombatSolver.outcomeOf, overlayValues). {@link #chooseKill} is
 * the default a band is predicted with where no choice is made: a game copy's assignment
 * (ExternalController.assignLethalDownOrder), a rolled outcome, and the search's cheap tests.
 *
 * <p>Positions are those of the list given. Callers pass blockers in a canonical order (CombatSolver: by card id), so a
 * prediction is a function of its blockers, never of the order a caller happened to list them in: ties between equal
 * blockers break by position.
 */
final class DamageSplit {
    private DamageSplit() {
    }

    /** Past this many blockers it can hurt, the kill set is chosen greedily (most value per point of damage). */
    private static final int EXACT_MAX = 12;
    static final AtomicLong REORDERED = new AtomicLong();

    /** Blocker i's lethal damage from attacker {@code a}: 1 with deathtouch, else what Forge says is lethal. */
    static int[] need(Card a, List<Card> bl) {
        final boolean dt = a.hasKeyword(forge.game.keyword.Keyword.DEATHTOUCH);
        final int[] need = new int[bl.size()];
        for (int i = 0; i < need.length; i++) {
            need[i] = dt ? 1 : Math.max(0, bl.get(i).getLethalDamage());
        }
        return need;
    }

    /** Blocker i takes no damage from {@code a} (all of it prevented: protection from its colour, Fog Bank). */
    static boolean[] immune(Card a, List<Card> bl, int[] need) {
        final boolean[] immune = new boolean[bl.size()];
        for (int i = 0; i < immune.length; i++) {
            immune[i] = forge.ai.ComputerUtilCombat.predictDamageTo(bl.get(i), Math.max(1, need[i]), a, true) <= 0;
        }
        return immune;
    }

    /** Blocker i can be killed by damage from this attacker: it takes damage, needs some, and is not indestructible. */
    private static boolean killable(List<Card> bl, int[] need, boolean[] immune, int i) {
        return !immune[i] && need[i] > 0 && !bl.get(i).hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE);
    }

    /**
     * The attacker's candidate kills: every MAXIMAL set of blockers it can give lethal from {@code capacity} (a mask
     * over positions), in mask order. Empty past {@link #EXACT_MAX} killable blockers: the default stands.
     */
    static int[] killSets(List<Card> bl, int[] need, boolean[] immune, int capacity) {
        final List<Integer> k = new ArrayList<>();
        for (int i = 0; i < bl.size(); i++) {
            if (killable(bl, need, immune, i)) {
                k.add(i);
            }
        }
        if (k.size() > EXACT_MAX) {
            return new int[0];
        }
        final List<Integer> out = new ArrayList<>();
        for (int m = 0; m < (1 << k.size()); m++) {
            int sum = 0;
            for (int j = 0; j < k.size(); j++) {
                if ((m >> j & 1) != 0) {
                    sum += need[k.get(j)];
                }
            }
            if (sum > capacity) {
                continue;
            }
            boolean maximal = true;
            for (int j = 0; j < k.size() && maximal; j++) {
                maximal = (m >> j & 1) != 0 || sum + need[k.get(j)] > capacity;
            }
            if (maximal) {
                int mask = 0;
                for (int j = 0; j < k.size(); j++) {
                    if ((m >> j & 1) != 0) {
                        mask |= 1 << k.get(j);
                    }
                }
                out.add(mask);
            }
        }
        final int[] r = new int[out.size()];
        for (int i = 0; i < r.length; i++) {
            r[i] = out.get(i);
        }
        return r;
    }

    /** The order to assign lethal damage in: {@link #chooseKill}'s set first. */
    static int[] order(List<Card> bl, int[] need, boolean[] immune, int capacity) {
        final int[] ord = orderFor(chooseKill(bl, need, immune, capacity), bl, need, immune);
        for (int i = 0; i < ord.length; i++) {
            if (ord[i] != i) {
                REORDERED.incrementAndGet();
                break;
            }
        }
        return ord;
    }

    /**
     * The order that kills exactly {@code kill} (a mask over positions): its blockers first, fewest needed first, then
     * the other blockers it can hurt the same way, then those it cannot hurt or that need nothing.
     */
    static int[] orderFor(int kill, List<Card> bl, int[] need, boolean[] immune) {
        final int n = bl.size();
        final List<Integer> ord = new ArrayList<>();
        final Comparator<Integer> byNeed = Comparator.comparingInt(i -> need[i]);
        final List<Integer> hurt = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (!immune[i] && need[i] > 0) {
                hurt.add(i);
            }
        }
        hurt.stream().filter(i -> (kill >> i & 1) != 0).sorted(byNeed).forEach(ord::add);
        hurt.stream().filter(i -> (kill >> i & 1) == 0).sorted(byNeed).forEach(ord::add);
        for (int i = 0; i < n; i++) {
            if (!ord.contains(i)) {
                ord.add(i);
            }
        }
        final int[] out = new int[n];
        for (int i = 0; i < n; i++) {
            out[i] = ord.get(i);
        }
        return out;
    }

    /**
     * The default kill (a mask over positions): the set of killable blockers within {@code capacity} worth the most by
     * Forge's creature value, the more blockers on a tie, the less damage on a tie of that, then by position.
     */
    static int chooseKill(List<Card> bl, int[] need, boolean[] immune, int capacity) {
        final int n = bl.size();
        final List<Integer> hurt = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            if (killable(bl, need, immune, i)) {
                hurt.add(i);
            }
        }
        final long[] value = new long[n];
        for (int i : hurt) {
            value[i] = ComputerUtilCard.evaluateCreature(bl.get(i));
        }
        final boolean[] kill = new boolean[n];
        final int m = hurt.size();
        if (m <= EXACT_MAX) {
            int best = 0;
            long bestV = -1;
            int bestK = -1;
            int bestD = Integer.MAX_VALUE;
            for (int mask = 0; mask < (1 << m); mask++) {
                int d = 0;
                long v = 0;
                for (int j = 0; j < m; j++) {
                    if ((mask & (1 << j)) != 0) {
                        d += need[hurt.get(j)];
                        v += value[hurt.get(j)];
                    }
                }
                if (d > capacity) {
                    continue;
                }
                final int k = Integer.bitCount(mask);
                if (v > bestV || (v == bestV && (k > bestK || (k == bestK && d < bestD)))) {
                    best = mask;
                    bestV = v;
                    bestK = k;
                    bestD = d;
                }
            }
            for (int j = 0; j < m; j++) {
                kill[hurt.get(j)] = (best & (1 << j)) != 0;
            }
        } else {
            final List<Integer> g = new ArrayList<>(hurt);
            g.sort(Comparator.comparingDouble(i -> -(double) value[i] / need[i]));
            int left = capacity;
            for (int i : g) {
                if (need[i] <= left) {
                    kill[i] = true;
                    left -= need[i];
                }
            }
        }
        int mask = 0;
        for (int i = 0; i < n; i++) {
            if (kill[i]) {
                mask |= 1 << i;
            }
        }
        return mask;
    }
}
