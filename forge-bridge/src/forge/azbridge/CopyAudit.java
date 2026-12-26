package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * -Daz.copyaudit: does a game copy equal its original? Right after GameSnapshot.makeCopy, every copied card is compared
 * with the card it was copied from, field by field: every row of CopiedFields, the list the copier carries its fields by. A faithful copier makes every field equal; anything a copy is left
 * to be corrected by later (a restore from the live game, its own static pass) shows here as a difference.
 */
public final class CopyAudit {
    public static final boolean ON = AzFlags.on("copyaudit");
    static final LongAdder COPIES = new LongAdder(), CARDS = new LongAdder(), DIFFER = new LongAdder();
    static final Map<String, LongAdder> BY_FIELD = new ConcurrentHashMap<>(), EXAMPLES = new ConcurrentHashMap<>();

    private CopyAudit() {
    }

    static final Map<String, LongAdder> UNRESOLVED = new ConcurrentHashMap<>();
    static final LongAdder EARLY = new LongAdder(), DETACHED = new LongAdder();

    /** A referenced object no zone lists (a last-known-information snapshot), copied as one. */
    public static void detached() {
        DETACHED.increment();
    }

    /** A reference the copier could not translate (never left pointing at the original). */
    public static void unresolved(final String what) {
        UNRESOLVED.computeIfAbsent(what, k -> new LongAdder()).increment();
    }

    /** A card copied ahead of the main loop because another card referred to it. */
    public static void early() {
        EARLY.increment();
    }

    private static String traitIds(final Card c) {
        final List<Integer> ids = new ArrayList<>();
        for (final forge.game.staticability.StaticAbility s : c.getStaticAbilities()) {
            ids.add(s.getId());
        }
        for (final forge.game.trigger.Trigger t : c.getTriggers()) {
            ids.add(t.getId());
        }
        for (final forge.game.spellability.SpellAbility s : c.getCurrentState().getPersistentSpellAbilities()) {
            ids.add(s.getId());
        }
        ids.addAll(c.getCurrentState().azTraitIdsAsIs());
        java.util.Collections.sort(ids);
        return ids.toString();
    }

    /** Every copied card against its original ({@code copyOf}: original -> copy, as the copier made them). */
    public static void compare(final Game orig, final Game copy, final Map<Card, Card> copyOf) {
        if (!ON || copyOf == null) {
            return;
        }
        COPIES.increment();
        for (final Map.Entry<Card, Card> e : copyOf.entrySet()) {
            final Card o = e.getKey(), c = e.getValue();
            if (o == null || c == null) {
                continue;
            }
            CARDS.increment();
            // trait ids first, for both cards: reading the other fields builds traits on demand, in each game apart
            final String io = traitIds(o), ic = traitIds(c);
            final List<String> fo = CopiedFields.values(o), fc = CopiedFields.values(c);
            fo.add(0, "traitids=" + io);
            fc.add(0, "traitids=" + ic);
            boolean any = false;
            for (int i = 0; i < fo.size(); i++) {
                if (!fo.get(i).equals(fc.get(i))) {
                    any = true;
                    final String field = fo.get(i).substring(0, fo.get(i).indexOf('='));
                    BY_FIELD.computeIfAbsent(field, k -> new LongAdder()).increment();
                    final String zone = o.getZone() == null ? "-" : o.getZone().getZoneType().toString();
                    final String ex = field + " | " + zone + " | " + o.getName() + " | original " + trim(fo.get(i)) + " copy " + trim(fc.get(i));
                    if (EXAMPLES.size() < 4000 || EXAMPLES.containsKey(ex)) {
                        EXAMPLES.computeIfAbsent(ex, k -> new LongAdder()).increment();
                    }
                }
            }
            if (any) {
                DIFFER.increment();
            }
        }
    }

    private static String trim(final String s) {
        final String v = s.substring(s.indexOf('=') + 1);
        return v.length() > 90 ? v.substring(0, 90) + "..." : v;
    }

    public static String report() {
        final StringBuilder sb = new StringBuilder();
        sb.append(String.format("FAITHFUL COPY: %,d cards copied ahead of the main loop (a reference made them), %,d of them "
                + "objects no zone lists (last-known snapshots); references not translated:%s%n  ", EARLY.sum(), DETACHED.sum(),
                UNRESOLVED.isEmpty() ? " none" : UNRESOLVED.toString()));
        sb.append(String.format("COPY AUDIT (-Daz.copyaudit): %,d copies, %,d cards compared with their originals, %,d differ "
                + "(MUST be 0 for a faithful copier); by field:", COPIES.sum(), CARDS.sum(), DIFFER.sum()));
        BY_FIELD.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum()))
                .forEach(x -> sb.append(String.format("%n      %,10d  %s", x.getValue().sum(), x.getKey())));
        sb.append(String.format("%n    examples, the most frequent of each field:"));
        for (final String field : BY_FIELD.keySet()) {
            EXAMPLES.entrySet().stream().filter(x -> x.getKey().startsWith(field + " |"))
                    .sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(4)
                    .forEach(x -> sb.append(String.format("%n      %,10d  %s", x.getValue().sum(), x.getKey())));
        }
        return sb.toString();
    }
}
