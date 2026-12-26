package forge.azbridge;

import forge.game.card.Card;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * One attack declaration's options, held as parallel lists that must stay aligned: per option its attackers
 * ({@link #legal}), the slice of {@link #outs} holding its defender responses ({@link #span}: first, count), its number
 * in the unfiltered option list ({@link #origIdx}), and what the search kept of its block-plan search ({@link #stOpt},
 * {@link #stPlans}, {@link #stEaters}; the free-eat filter and the diagnostics read them).
 *
 * <p>*** AN OPTION IS DROPPED AND RESTORED HERE, NEVER LIST BY LIST. *** Every filter that removes an option goes through
 * {@link #drop}, and the crack-back loop's "every option is unsafe" restore through {@link #restore}. A list missed by a
 * hand-written removal would misalign the others: a wrong {@link #origIdx} misnumbers the pick a replay re-drives by
 * number (NetAgent.combatPiano), so the replay diverges.
 */
final class OptionTable {
    final List<CombatOverlay> outs = new ArrayList<>();
    final List<int[]> span = new ArrayList<>();
    final List<List<Card>> legal = new ArrayList<>();
    final List<Integer> origIdx = new ArrayList<>();
    List<int[]> stOpt = new ArrayList<>();
    List<List<List<Card[]>>> stPlans = new ArrayList<>();
    List<Map<Card, Set<Integer>>> stEaters = new ArrayList<>();

    /** The lists as they stood at {@link #save}, for {@link #restore}. */
    record Saved(List<CombatOverlay> outs, List<int[]> span, List<List<Card>> legal, List<Integer> origIdx,
                 List<List<List<Card[]>>> stPlans, List<int[]> stOpt, List<Map<Card, Set<Integer>>> stEaters) {
    }

    /** Remove option {@code drop} from every list, re-basing every later option's span. */
    void drop(int drop) {
        final List<CombatOverlay> o2 = new ArrayList<>(outs.size());
        final List<int[]> s2 = new ArrayList<>(span.size());
        for (int i = 0; i < span.size(); i++) {
            if (i == drop) {
                continue;
            }
            final int[] sp = span.get(i);
            s2.add(new int[]{o2.size(), sp[1]});
            o2.addAll(outs.subList(sp[0], sp[0] + sp[1]));
        }
        outs.clear();
        outs.addAll(o2);
        span.clear();
        span.addAll(s2);
        legal.remove(drop);
        origIdx.remove(drop);
        if (stPlans != null && stPlans.size() > drop) {
            stPlans.remove(drop);
            stOpt.remove(drop);
            stEaters.remove(drop);
        }
    }

    Saved save() {
        return new Saved(new ArrayList<>(outs), new ArrayList<>(span), new ArrayList<>(legal), new ArrayList<>(origIdx),
                stPlans == null ? null : new ArrayList<>(stPlans), stOpt == null ? null : new ArrayList<>(stOpt),
                stEaters == null ? null : new ArrayList<>(stEaters));
    }

    /** Every list back as it was at {@code s}. The outcomes are the ones saved: a caller that resolved some since maps
     *  them to their leaves itself. */
    void restore(Saved s) {
        outs.clear();
        outs.addAll(s.outs());
        span.clear();
        span.addAll(s.span());
        legal.clear();
        legal.addAll(s.legal());
        origIdx.clear();
        origIdx.addAll(s.origIdx());
        if (stPlans != null) {
            stPlans.clear();
            stPlans.addAll(s.stPlans());
            stOpt.clear();
            stOpt.addAll(s.stOpt());
            stEaters.clear();
            stEaters.addAll(s.stEaters());
        }
    }
}
