package forge.azbridge;

import forge.deck.Deck;
import forge.item.PaperCard;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * *** SLOT-HELD DEALS: THE ONE PERMUTATION, AND WHAT IS ASKED OF IT. *** A slot-held library's order is a function of
 * (library seed, seat, the deck's slot list) only ({@link GameSession}'s applySlotLibraries deals it with
 * {@link #slotOrder}), so a deck with cards substituted in place ({@link #substitute}) replays with each new card exactly
 * where the old one was, and a paired game is identical until a changed slot is seen. The draft step's sideboard and
 * deviation pairs, SelfPlay's fill pairs and sideboard pairs and variant pairs all ask the same questions of it: where
 * the first changed slot lies in a deal ({@link #changedTopPos}, to search a deal that draws it), and whether a game
 * exposed one ({@link #changedSlotSeen}).
 *
 * <p>*** THE PERMUTATION MUST STAY BIT-IDENTICAL. *** Every dump, resume log and searched deal of a run already on disk
 * replays through it; a changed shuffle (another Random, another mix of seed and seat, another loop direction) silently
 * deals every one of them differently.
 */
final class SlotDeals {
    /** A searched deal puts a changed slot within the top BOARD_TOPN library cards. */
    static final int BOARD_TOPN = 14;
    /** Candidate deals tried per search. */
    static final int BOARD_TRIES = 64;

    private SlotDeals() {
    }

    /** The library as dealt: entry q is the slot at library position q (0 = top). Fisher-Yates over slot indices. */
    static int[] slotOrder(long librarySeed, int seat, int n) {
        final int[] perm = new int[n];
        for (int q = 0; q < n; q++) {
            perm[q] = q;
        }
        final java.util.Random rnd = new java.util.Random(librarySeed * 0x9E3779B97F4A7C15L
                + 0x632BE59BD9B4E019L * (seat + 1));
        for (int q = n - 1; q > 0; q--) {
            final int j = rnd.nextInt(q + 1);
            final int t = perm[q];
            perm[q] = perm[j];
            perm[j] = t;
        }
        return perm;
    }

    /** The first library position (0 = top) holding a slot where the two slot lists differ; n if none differs. */
    static int changedTopPos(long librarySeed, int seat, List<String> pol, List<String> alt) {
        final int[] order = slotOrder(librarySeed, seat, pol.size());
        for (int q = 0; q < order.length; q++) {
            if (!pol.get(order[q]).equals(alt.get(order[q]))) {
                return q;
            }
        }
        return order.length;
    }

    /** Was any slot where the two lists differ exposed in the game ({@code seen}: per slot, GameSession.slotExposure)?
     *  True when exposure is unknown. */
    static boolean changedSlotSeen(boolean[] seen, List<String> polSlots, List<String> altSlots) {
        if (seen == null || seen.length != polSlots.size()) {
            return true;
        }
        for (int j = 0; j < polSlots.size(); j++) {
            if (!polSlots.get(j).equals(altSlots.get(j)) && seen[j]) {
                return true;
            }
        }
        return false;
    }

    /** A deck's main as sorted card names: its canonical slot list. */
    static List<String> names(Deck d) {
        final List<String> out = new ArrayList<>();
        for (PaperCard pc : d.getMain().toFlatList()) {
            out.add(pc.getName());
        }
        Collections.sort(out);
        return out;
    }

    /**
     * The base deck's slots with the deviated deck's changes IN PLACE: each slot whose card was removed takes the
     * next added card (both in sorted order), every other slot keeps its card -- so a replay's library differs from
     * its base game's only where a card changed.
     */
    static List<String> substitute(List<String> slots0, Deck deviated) {
        return substitute(slots0, names(deviated));
    }

    /** The pure core: base slots + the deviated deck's names (any order) -> the deviated slots. */
    static List<String> substitute(List<String> slots0, List<String> deviatedNames) {
        final Map<String, Integer> have = new HashMap<>();
        for (String n : deviatedNames) {
            have.merge(n, 1, Integer::sum);
        }
        final Map<String, Integer> base = new HashMap<>();
        for (String n : slots0) {
            base.merge(n, 1, Integer::sum);
        }
        final List<String> added = new ArrayList<>();
        for (Map.Entry<String, Integer> e : have.entrySet()) {
            for (int i = base.getOrDefault(e.getKey(), 0); i < e.getValue(); i++) {
                added.add(e.getKey());
            }
        }
        Collections.sort(added);
        final Map<String, Integer> keep = new HashMap<>(have);
        final List<String> out = new ArrayList<>(slots0.size());
        int ai = 0;
        for (String n : slots0) {
            final int k = keep.getOrDefault(n, 0);
            if (k > 0) {
                keep.put(n, k - 1);          // this copy survives: same card, same slot
                out.add(n);
            } else {
                out.add(ai < added.size() ? added.get(ai++) : n);   // a removed copy's slot takes an added card
            }
        }
        if (deviatedNames.size() != slots0.size() || ai != added.size()) {
            throw new IllegalStateException("substitute: deck sizes differ (" + slots0.size() + " slots, "
                    + deviatedNames.size() + " cards) -- a deviation must keep the deck size");
        }
        return out;
    }

    /** Self-test of the slot substitution and the permutation, no Forge needed: {@code java -cp out forge.azbridge.SlotDeals}. */
    public static void main(String[] args) {
        final List<String> base = List.of("Forest", "Forest", "Giant Growth", "Grizzly Bears", "Mountain",
                "Shock", "Shock");
        // one swap: a Shock out, a Lightning Bolt in -> ONLY the second Shock's slot changes
        final List<String> dev = List.of("Forest", "Forest", "Giant Growth", "Grizzly Bears", "Mountain",
                "Shock", "Lightning Bolt");
        final List<String> got = substitute(base, dev);
        check(got.equals(List.of("Forest", "Forest", "Giant Growth", "Grizzly Bears", "Mountain", "Shock",
                "Lightning Bolt")), "one swap", got);
        // identity: the same deck in any order -> the same slots
        final List<String> shuffled = new ArrayList<>(base);
        Collections.reverse(shuffled);
        check(substitute(base, shuffled).equals(base), "identity", substitute(base, shuffled));
        // two changes: a Forest and Giant Growth out, two Plains in -> exactly those two slots change
        final List<String> dev2 = List.of("Forest", "Plains", "Plains", "Grizzly Bears", "Mountain", "Shock",
                "Shock");
        final List<String> got2 = substitute(base, dev2);
        int changed = 0;
        for (int i = 0; i < base.size(); i++) {
            changed += base.get(i).equals(got2.get(i)) ? 0 : 1;
        }
        check(changed == 2 && java.util.Collections.frequency(got2, "Plains") == 2, "two changes", got2);
        // the permutation is a permutation, and the changed slot's position is where slotOrder puts it
        final int[] order = slotOrder(911L, 1, base.size());
        final boolean[] hit = new boolean[base.size()];
        for (int q : order) {
            hit[q] = true;
        }
        for (boolean h : hit) {
            check(h, "permutation", java.util.Arrays.toString(order));
        }
        int at = -1;
        for (int q = 0; q < order.length && at < 0; q++) {
            at = order[q] == base.size() - 1 ? q : -1;
        }
        check(changedTopPos(911L, 1, base, got) == at, "changed position", changedTopPos(911L, 1, base, got));
        System.out.println("SlotDeals: all checks passed");
    }

    private static void check(boolean ok, String what, Object got) {
        if (!ok) {
            throw new AssertionError("SlotDeals " + what + ": got " + got);
        }
    }
}
