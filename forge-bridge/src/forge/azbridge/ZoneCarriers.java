package forge.azbridge;

import forge.game.card.Card;
import forge.game.zone.Zone;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;

/**
 * per zone, which of its cards carry a trigger ({@link #TRIGGERS}), a replacement effect
 * ({@link #REPLACEMENTS}), a static ability ({@link #STATICS}), anything the static sweep reads ({@link #SWEEP}), or are
 * tokens ({@link #TOKENS}). MEMBERSHIP ONLY, maintained at each mutation: a zone is read in full once, when first asked
 * (or after its cards were replaced wholesale), and never walked again.
 *
 * <h2>Why</h2>
 * Forge answers "which triggers / replacement effects / statics exist" by asking every card in every zone, both
 * libraries' lands included, on every rebuild. Here each mutation touches only the card it moves or changes:
 * <ul>
 *   <li>a card entering the zone, a lazy library slot being built, or a card whose own lists changed
 *       (the change channel's trait note, Deltas.noteTraits) is queued and tested alone when the zone is next read -- never mid-mutation;</li>
 *   <li>a card leaving the zone leaves its lists and the queue;</li>
 *   <li>shuffles and reorders change nothing here.</li>
 * </ul>
 *
 * <h2>Order</h2>
 * A list is in the order its cards became carriers, not zone order. Where Forge's walk order is visible at all -- the
 * order two simultaneous triggers or replacement candidates are offered to the player who orders them, or ties between
 * equal-timestamp statics -- the player chooses, so any order is a legal game; games are not bit-identical to the
 * zone-order walk there (user decision 2026-10-21). The audits compare as multisets.
 *
 * Held on the Zone (Zone.azCarr), never in a static map.
 */
public final class ZoneCarriers {
    public static final int TRIGGERS = 0, REPLACEMENTS = 1, STATICS = 2, TOKENS = 3, SWEEP = 4,
            CREATURES = 5, LANDS = 6, ARTIFACTS = 7, ENCHANTMENTS = 8, PLANESWALKERS = 9, CASTABLE = 10,
            CANTBLOCKBY_GLOBAL = 11, CANTBLOCK_GLOBAL = 12, CANTATTACK_GLOBAL = 13, BATTLES = 14, SAVES = 15,
            LEGENDARY = 16, PUMPS = 17, REGENERATORS = 18, KINDS = 19;
    /** The type word each type kind tests, exactly as Card.isValid tests a restriction's leading type. */
    public static final String[] TYPE_WORDS = {"Creature", "Land", "Artifact", "Enchantment", "Planeswalker"};
    public static final int ALL_KINDS = (1 << KINDS) - 1;
    /** What a type change can move. */
    public static final int TYPE_KINDS = (1 << CREATURES) | (1 << LANDS) | (1 << ARTIFACTS) | (1 << ENCHANTMENTS)
            | (1 << PLANESWALKERS) | (1 << BATTLES) | (1 << LEGENDARY);
    /** What a keyword change can move (keywords bring triggers, replacements, statics and play-from-zone permissions). */
    public static final int TRAIT_KINDS = (1 << TRIGGERS) | (1 << REPLACEMENTS) | (1 << STATICS) | (1 << SWEEP)
            | (1 << CASTABLE) | (1 << CANTBLOCKBY_GLOBAL) | (1 << CANTBLOCK_GLOBAL) | (1 << CANTATTACK_GLOBAL) | (1 << SAVES)
            | (1 << PUMPS) | (1 << REGENERATORS);
    public static final int CASTABLE_KIND = 1 << CASTABLE;
    /** What a change to a state's own spell-ability list can move. */
    public static final int ABILITY_KINDS = (1 << CASTABLE) | (1 << SAVES) | (1 << PUMPS) | (1 << REGENERATORS);

    /** The type kind of a restriction's leading word, or -1. */
    public static int typeKind(final String word) {
        for (int i = 0; i < TYPE_WORDS.length; i++) {
            if (TYPE_WORDS[i].equals(word)) {
                return CREATURES + i;
            }
        }
        return -1;
    }

    /**
     * Per kind, its carriers' ids in the order they became carriers. *** SHARED WITH COPIES UNTIL WRITTEN. *** A copy's
     * index takes its original's lists by reference; whichever writes a list first takes its own copy of
     * that one list (IdList.own). The ids resolve through the zone's own id table, so the same list serves both games.
     */
    private final IdList[] lists = new IdList[KINDS];
    /** This index's write token: a list it does not own is copied before it writes it. */
    private Object token = new Object();
    /**
     * Per member id, its entries ({@link Entry}, immutable: a write puts a new one). *** SHARED WITH COPIES UNTIL WRITTEN ***
     * (PIntMap): a copy takes the root at inherit, and a write by either side copies only the path to the entry it writes.
     * Keyed by id, owned by the index -- never stored on the card, so no copier, restore or second zone can touch it.
     */
    private PIntMap<Entry> entries = new PIntMap<>();
    /** Diagnostics: the zone's name. */
    private String name = "?";

    /** One member's entries: its stamp per kind, static-mode mask, replacement-mode mask, sequence numbers, Moved flag. */
    static final class Entry {
        final long[] st, stat;
        final long rep, repSeq, trigSeq;
        final int moved;
        static final Entry EMPTY = new Entry(null, null, 0L, Long.MAX_VALUE, Long.MAX_VALUE, -2);

        Entry(long[] st, long[] stat, long rep, long repSeq, long trigSeq, int moved) {
            this.st = st;
            this.stat = stat;
            this.rep = rep;
            this.repSeq = repSeq;
            this.trigSeq = trigSeq;
            this.moved = moved;
        }

        Entry withSt(long[] v) {
            return new Entry(v, stat, rep, repSeq, trigSeq, moved);
        }

        Entry withStat(long[] v) {
            return new Entry(st, v, rep, repSeq, trigSeq, moved);
        }

        Entry withRep(long v) {
            return new Entry(st, stat, v, repSeq, trigSeq, moved);
        }

        Entry withRepSeq(long v) {
            return new Entry(st, stat, rep, v, trigSeq, moved);
        }

        Entry withTrigSeq(long v) {
            return new Entry(st, stat, rep, repSeq, v, moved);
        }

        Entry withMoved(int v) {
            return new Entry(st, stat, rep, repSeq, trigSeq, v);
        }
    }

    private long nextStamp = 1L;
    /** per static mode, the STATICS members holding a static of that mode, in the STATICS list's order. */
    static final int STAT_MODES = forge.game.staticability.StaticAbilityMode.values().length;
    private final IdList[] statLists = new IdList[STAT_MODES];
    public static final java.util.concurrent.atomic.AtomicLong STAMP_MISS = new java.util.concurrent.atomic.AtomicLong();
    /** How many members the index holds (a copy whose zone holds another number reads itself again). */
    private int memberCount;

    /** The card's entries when it is the member this index holds for its id (the zone's id table names this object). */
    private Entry entry(final Card c) {
        if (c == null) {
            return null;
        }
        final Entry e = entries.get(c.getId());
        return e != null && ids.get(c.getId()) == c ? e : null;
    }

    private boolean in(final Card c) {
        return entry(c) != null;
    }

    private void put(final Card c, final Entry e) {
        entries.put(token, c.getId(), e);
    }

    /** {@code c} becomes a member with no entries. */
    private void join(final Card c) {
        if (!in(c)) {
            put(c, Entry.EMPTY);
            memberCount++;
        }
    }

    private void leave(final Card c) {
        if (in(c)) {
            put(c, null);
            memberCount--;
        }
    }

    private long stamp(final Card c, final int k) {
        final Entry e = entry(c);
        return e == null || e.st == null ? 0L : e.st[k];
    }

    /** A member's stamp written: a new entry with a new array (an entry is shared with copies). */
    private void setStamp(final Card c, final int k, final long v) {
        final Entry e = entry(c);
        if (e == null) {
            return;
        }
        final long[] n = e.st == null ? new long[KINDS] : e.st.clone();
        n[k] = v;
        put(c, e.withSt(n));
    }

    private Card card(final int id) {
        return ids.get(id);
    }

    private IdList own(final IdList l) {
        return l == null ? new IdList(token) : l.own(token);
    }

    private void listAdd(final int k, final Card c) {
        lists[k] = own(lists[k]);
        lists[k].add(c.getId());
        setStamp(c, k, nextStamp++);
    }

    /** The card's index in kind k's list (binary search on its stamp), or -1 when it is not listed. */
    private int listIndex(final int k, final Card c) {
        final long s = stamp(c, k);
        final IdList l = lists[k];
        if (s == 0L || l == null) {
            return -1;
        }
        int lo = 0, hi = l.size() - 1;
        while (lo <= hi) {
            final int mid = (lo + hi) >>> 1;
            final Card mc = card(l.get(mid));
            final long m = mc == null ? Long.MAX_VALUE : stamp(mc, k);
            if (m < s) {
                lo = mid + 1;
            } else if (m > s) {
                hi = mid - 1;
            } else {
                return l.get(mid) == c.getId() ? mid : -1;
            }
        }
        STAMP_MISS.incrementAndGet();   // listed by its stamp but not where the stamp puts it: MUST be 0
        return l.indexOf(c.getId());
    }

    private void listRemoveAt(final int k, final int i, final Card c) {
        lists[k] = own(lists[k]);
        lists[k].remove(i);
        setStamp(c, k, 0L);
    }

    private void listRemove(final int k, final Card c) {
        final int i = listIndex(k, c);
        if (i >= 0) {
            listRemoveAt(k, i, c);
        } else if (stamp(c, k) != 0L) {
            setStamp(c, k, 0L);
        }
    }

    /** An id list read as the zone's cards (resolved through its id table when read). */
    private static final class View extends java.util.AbstractList<Card> implements java.util.RandomAccess {
        private final int[] a;
        private final int n;
        private final IntObjMap<Card> ids;

        View(final IdList l, final IntObjMap<Card> ids) {
            this.a = l.a;
            this.n = l.n;
            this.ids = ids;
        }

        @Override
        public Card get(final int i) {
            return ids.get(a[i]);
        }

        @Override
        public int size() {
            return n;
        }
    }

    private java.util.List<Card> view(final IdList l) {
        return l == null || l.size() == 0 ? java.util.List.of() : new View(l, ids);
    }

    private static long[] statMaskOf(final Card c) {
        final long[] m = new long[(STAT_MODES + 63) / 64];
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            for (final forge.game.staticability.StaticAbilityMode md : st.getMode()) {
                m[md.ordinal() >>> 6] |= 1L << (md.ordinal() & 63);
            }
        }
        return m;
    }

    /** The card's static modes now ({@code m}; null: none), its per-mode list entries moved to match. */
    private void setStatMask(final Card c, final long[] m) {
        final Entry e = entry(c);
        final long[] o = e == null ? null : e.stat;
        if (e != null) {
            put(c, e.withStat(m));
        }
        for (int w = 0; w < (STAT_MODES + 63) / 64; w++) {
            final long ow = o == null ? 0L : o[w], nw = m == null ? 0L : m[w];
            for (long d = ow & ~nw; d != 0L; d &= d - 1) {
                final int b = (w << 6) + Long.numberOfTrailingZeros(d);
                if (statLists[b] != null) {
                    final int i = statLists[b].indexOf(c.getId());
                    if (i >= 0) {
                        statLists[b] = own(statLists[b]);
                        statLists[b].remove(i);
                        countMode(b, -1);
                    }
                }
            }
            for (long d = nw & ~ow; d != 0L; d &= d - 1) {
                insertByStamp((w << 6) + Long.numberOfTrailingZeros(d), c);
                countMode((w << 6) + Long.numberOfTrailingZeros(d), 1);
            }
        }
    }

    private void insertByStamp(final int b, final Card c) {
        final IdList l = own(statLists[b]);
        statLists[b] = l;
        final long s = stamp(c, STATICS);
        int lo = 0, hi = l.size();
        while (lo < hi) {
            final int mid = (lo + hi) >>> 1;
            if (stamp(card(l.get(mid)), STATICS) <= s) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        l.add(lo, c.getId());
    }

    /** Diagnostics: the card's STATICS stamp, its index in the STATICS list, and its zone's origin. */
    public static String debugStatics(final Card c) {
        final Zone z = c.getZone();
        final ZoneCarriers zc = z == null ? null : (ZoneCarriers) z.azCarr;
        if (zc == null) {
            return c + ": no tracker";
        }
        return c + " zone " + z + " origin " + zc.origin + " stamp " + zc.stamp(c, STATICS) + " listed at "
                + (zc.lists[STATICS] == null ? -1 : zc.lists[STATICS].indexOf(c.getId())) + " queued " + zc.queued.get(c);
    }

    /** The members of z holding a static of any of the modes {@code ords}, in the STATICS list's order. */
    public static java.util.List<Card> getStatModes(final Zone z, final int[] ords, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        if (ords.length == 1) {
            return getStatMode(z, ords[0], cardsOf);
        }
        final ZoneCarriers zc = of(z);
        getStatMode(z, ords[0], cardsOf);   // read or drained
        final java.util.Set<Card> seen = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        final ArrayList<Card> out = new ArrayList<>();
        for (final int o : ords) {
            for (final Card c : zc.view(zc.statLists[o])) {
                if (seen.add(c)) {
                    out.add(c);
                }
            }
        }
        if (out.size() > 1) {
            out.sort((a, b) -> Long.compare(zc.stamp(a, STATICS), zc.stamp(b, STATICS)));
        }
        return out;
    }

    /** The members of z holding a static of mode {@code ord}, in the STATICS list's order. */
    public static java.util.List<Card> getStatMode(final Zone z, final int ord, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        final IdList l = zc.statLists[ord];
        WalkCensus.table("zone index: a mode's carrier list read", l == null ? 0 : l.size());
        return zc.view(l);
    }
    /** Queued cards, each with the kinds to re-test (a bit per kind). */
    private final IdentityHashMap<Card, Integer> queued = new IdentityHashMap<>();
    /** Diagnostic (-Daz.dzdiag): the last re-test of each card, with what the card held then. */
    private final IdentityHashMap<Card, String> lastSeen = new IdentityHashMap<>();
    private boolean read;
    /** Diagnostics: how this zone's lists were last set (an audit names it beside a missing card). */
    private String origin = "new";

    /** The card's trigger order number when the zone's list is read and nothing is queued (a lookup); else null. */
    public static Long trigSeqDirect(final Zone z, final Card c) {
        if (z != null) {
            pump(z);   // pending deltas reach the queues first, so an empty queue means current
        }
        final Object o = z == null ? null : z.azCarr;
        if (o instanceof ZoneCarriers zc && zc.read && zc.queued.isEmpty()) {
            return zc.trigSeqOfCard(c);
        }
        return null;
    }

    /** Whether this zone's carrier list (and so its order numbers) was taken from its source game's and not re-read since. */
    public static boolean inherited(final Zone z) {
        final Object o = z == null ? null : z.azCarr;
        return o instanceof ZoneCarriers zc && zc.read && zc.origin.startsWith("inherited");
    }
    /** id -> a card of the zone with it (Game.findById), null when none; valid once read. */
    private final IntObjMap<Card> ids = new IntObjMap<>();

    private ZoneCarriers() {
    }

    private static ZoneCarriers of(final Zone z) {
        Object o = z.azCarr;
        if (o == null) {
            final ZoneCarriers zc = new ZoneCarriers();
            zc.name = String.valueOf(z);
            zc.cntGame = z.azGame();
            // a zone of the game's own (its stack, a player's zone of that type), never a last-known copy of one
            zc.cntSource = forge.game.zone.ZoneType.STATIC_ABILITIES_SOURCE_ZONES.contains(z.getZoneType()) && zc.cntGame != null
                    && (z == zc.cntGame.getStackZone() || z.getPlayer() != null && z.getPlayer().getZone(z.getZoneType()) == z);
            o = zc;
            z.azCarr = o;
        }
        return (ZoneCarriers) o;
    }

    // per game, how many cards of the static-source zones hold a static of each mode (Game.azModeCount),
    // and how many of those zones are read with nothing queued (Game.azZcCertain): with every source zone certain and the
    // zone index's sink empty, a mode counted 0 has no carrier, and the question is answered without reading a zone.
    private forge.game.Game cntGame;
    private boolean cntSource, cntCertain;

    private void countMode(final int b, final int d) {
        if (cntSource && cntGame != null && d != 0) {
            int[] a = cntGame.azModeCount;
            if (a == null) {
                a = new int[STAT_MODES];
                cntGame.azModeCount = a;
            }
            a[b] += d;
        }
    }

    private void uncountModes() {
        for (int b = 0; b < STAT_MODES; b++) {
            if (statLists[b] != null && statLists[b].size() != 0) {
                countMode(b, -statLists[b].size());
            }
        }
    }

    private void syncCertain() {
        final boolean now = cntSource && read && queued.isEmpty();
        if (now != cntCertain && cntGame != null) {
            cntGame.azZcCertain += now ? 1 : -1;
            cntCertain = now;
        }
    }

    /** Whether no static-source card of {@code g} holds a static of any of the modes {@code ords} (false: not known). */
    public static boolean noneOfModes(final forge.game.Game g, final int[] ords) {
        if (g.azZcCertain < g.getPlayers().size() * 4 + 1) {
            return false;   // a source zone unread or with re-tests queued
        }
        if (!Deltas.sink(g, Deltas.ZONES).isEmpty()) {
            return false;
        }
        final int[] a = g.azModeCount;
        if (a != null) {
            for (final int o : ords) {
                if (a[o] != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean carries(final Card c, final int kind) {
        switch (kind) {
            case TRIGGERS:
                return !c.getTriggers().isEmpty();
            case REPLACEMENTS:
                return !c.getReplacementEffects().isEmpty();
            case STATICS:
                return !c.getStaticAbilities().isEmpty();
            case SWEEP:   // everything the static sweep reads off a card
                return !c.getStaticAbilities().isEmpty() || !c.getStaticCommandList().isEmpty()
                        || !c.getHiddenStaticAbilities().isEmpty();
            case TOKENS:   // what the SBA token rule (704.5d) acts on
                return c.isRealToken();
            case CASTABLE:
                return castable(c);
            case CANTBLOCKBY_GLOBAL:
                return blockGlobal(c, forge.game.staticability.StaticAbilityMode.CantBlockBy);
            case CANTBLOCK_GLOBAL:
                return blockGlobal(c, forge.game.staticability.StaticAbilityMode.CantBlock);
            case CANTATTACK_GLOBAL:
                return blockGlobal(c, forge.game.staticability.StaticAbilityMode.CantAttack);
            case BATTLES:
                return c.isBattle();
            case SAVES:
                return Saves.carrier(c);
            case LEGENDARY:
                return c.getType().isLegendary();
            case PUMPS:
                return AiScans.pumpCarrier(c);
            case REGENERATORS:
                return CombatRollout.regenCarrier(c);
            default:
                return c.getType().hasStringType(TYPE_WORDS[kind - CREATURES]);
        }
    }

    /**
     * CASTABLE: every card of a graveyard, exile, command zone or sideboard that PlayerZone.getCardsPlayerCanActivate
     * could return, for its owner or anyone else -- a superset, since the caller still applies the stock filter to each.
     * The stock filters pass a card only if some player may look at it or play it, or (owner only) it holds a
     * play-from-graveyard keyword in a graveyard, is foretold or on an adventure in exile, or has a spell ability whose
     * zone is the card's zone. Each input tells the zone when it changes: mayLook/mayPlay (Card.updateMayLook/
     * updateMayPlay), foretold (Card.setForetold), keywords (IncStatics KW), abilities (CardState, trait changes). An
     * adventure card in exile is filed whether or not it is on an adventure, so its exiled-with link needs no signal.
     */
    private static boolean castable(final Card c) {
        final Zone z = c.getZone();
        if (z == null) {
            return false;
        }
        final forge.game.zone.ZoneType zt = z.getZoneType();
        if (zt != forge.game.zone.ZoneType.Graveyard && zt != forge.game.zone.ZoneType.Exile
                && zt != forge.game.zone.ZoneType.Command && zt != forge.game.zone.ZoneType.Sideboard) {
            return false;
        }
        if (c.getView().azMayLookAny() || c.azHasMayPlay()) {
            return true;
        }
        if (zt == forge.game.zone.ZoneType.Graveyard && (c.hasKeyword(forge.game.keyword.Keyword.FLASHBACK)
                || c.hasKeyword(forge.game.keyword.Keyword.RETRACE) || c.hasKeyword(forge.game.keyword.Keyword.JUMP_START)
                || c.hasKeyword(forge.game.keyword.Keyword.ESCAPE) || c.hasKeyword(forge.game.keyword.Keyword.DISTURB))) {
            return true;
        }
        if (zt == forge.game.zone.ZoneType.Exile && (c.azForetoldRaw() || c.isAdventureCard())) {
            return true;
        }
        for (final forge.game.spellability.SpellAbility sa : c.getSpellAbilities()) {
            if (sa.getRestrictions().getZone() == zt) {
                return true;
            }
        }
        return false;
    }

    /**
     * CANTBLOCKBY_GLOBAL / CANTBLOCK_GLOBAL / CANTATTACK_GLOBAL: a card holding a static of that mode which can bear on a
     * pair (or blocker, or attacker)
     * it is not part of. A static hosted by the card itself whose subject parameter is Self-only (CantBlockBy's
     * ValidAttacker or ValidBlocker, CantBlock's ValidCard; not inverted) matches only cards equal to its host -- Forge's
     * Self is Card.equals, by id -- so it can apply only when its host is one of the subjects, and the scans read the
     * subjects' own statics first, as stock does. That is how Forge writes evasion (every flyer's CantBlockBy), so
     * leaving those out leaves only the statics that really reach other cards.
     */
    private static boolean blockGlobal(final Card c, final forge.game.staticability.StaticAbilityMode mode) {
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            if (!st.checkMode(mode)) {
                continue;
            }
            final Card host = st.getHostCard();
            final boolean own = host == c || (host != null && host.equals(c));
            final boolean self;
            if (mode == forge.game.staticability.StaticAbilityMode.CantBlockBy) {
                self = own && ((selfOnly(st.getParam("ValidAttacker")) && !st.hasParam("InvertValidAttacker"))
                        || selfOnly(st.getParam("ValidBlocker")));
            } else {   // CantBlock, CantAttack: the subject is ValidCard
                self = own && selfOnly(st.getParam("ValidCard")) && !st.hasParam("InvertValidCard");
            }
            if (!self) {
                return true;
            }
        }
        return false;
    }

    /** Every alternative of a Valid list requires the exact property Self (un-negated): it matches only its host. */
    static boolean selfOnly(final String valid) {
        if (valid == null || valid.isEmpty()) {
            return false;
        }
        for (final String alt : valid.split(",")) {
            if (alt.startsWith("!")) {
                return false;
            }
            final int dot = alt.indexOf('.');
            if (dot < 0) {
                return false;
            }
            boolean has = false;
            for (final String p : alt.substring(dot + 1).split("\\+")) {
                if (p.equals("Self")) {
                    has = true;
                    break;
                }
            }
            if (!has) {
                return false;
            }
        }
        return true;
    }

    // ---- the replacement types the zone's carriers hold ----
    /** Per mode, how many members hold one (each member's mask is its Entry.rep). */
    private final int[] repCount = new int[64];
    /** The modes some member holds. */
    private long repPresent;
    /**
     * per mode, the REPLACEMENTS members holding a replacement effect of it, in the REPLACEMENTS list's own
     * order (each member's place kept as its sequence number, Entry.repSeq). Shared with copies until written.
     */
    private final IdList[] modeLists = new IdList[64];
    private long nextSeq;
    /* Each TRIGGERS member's place in that list is its Entry.trigSeq. */
    private long nextTrigSeq;

    private Long trigSeqOfCard(final Card c) {
        final Entry e = entry(c);
        return e != null && e.trigSeq != Long.MAX_VALUE ? e.trigSeq : null;
    }

    private long repSeqOf(final Card c) {
        final Entry e = entry(c);
        return e == null ? Long.MAX_VALUE : e.repSeq;
    }

    /** The place of {@code c} in z's TRIGGERS list (the walk's order within the zone), or null when it carries none. */
    public static Long trigSeqOf(final Zone z, final Card c, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        return zc.trigSeqOfCard(c);
    }

    private void insertBySeq(final int b, final Card c) {
        final IdList l = own(modeLists[b]);
        modeLists[b] = l;
        final long s = repSeqOf(c);
        int lo = 0, hi = l.size();
        while (lo < hi) {
            final int mid = (lo + hi) >>> 1;
            if (repSeqOf(card(l.get(mid))) <= s) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        l.add(lo, c.getId());
    }

    /** The members of z holding a replacement effect of mode {@code bit}, in the REPLACEMENTS list's order. */
    public static java.util.List<Card> getMode(final Zone z, final int bit, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        final IdList l = zc.modeLists[bit];
        WalkCensus.table("zone index: a mode's carrier list read", l == null ? 0 : l.size());
        return zc.view(l);
    }

    /** A card's replacement modes as a mask (ReplacementType ordinals). */
    public static long modesOf(final Card c) {
        return repMaskOf(c);
    }

    static {
        if (forge.game.replacement.ReplacementType.values().length > 64) {
            throw new IllegalStateException("ZoneCarriers: ReplacementType no longer fits a 64-bit mask");
        }
    }

    private static long repMaskOf(final Card c) {
        long m = 0L;
        for (final forge.game.replacement.ReplacementEffect re : c.getReplacementEffects()) {
            m |= 1L << re.getMode().ordinal();
        }
        return m;
    }

    private void removeId(final IdList[] ls, final int b, final Card c) {
        if (ls[b] != null) {
            final int i = ls[b].indexOf(c.getId());
            if (i >= 0) {
                ls[b] = own(ls[b]);
                ls[b].remove(i);
            }
        }
    }

    private void setRepMask(final Card c, final long m) {
        final Entry e = entry(c);
        final long o = e == null ? 0L : e.rep;
        if (e != null) {
            put(c, e.withRep(m));
        }
        if (o == m) {
            return;
        }
        for (long d = o & ~m; d != 0L; d &= d - 1) {
            final int b = Long.numberOfTrailingZeros(d);
            if (--repCount[b] == 0) {
                repPresent &= ~(1L << b);
            }
        }
        for (long d = m & ~o; d != 0L; d &= d - 1) {
            final int b = Long.numberOfTrailingZeros(d);
            if (repCount[b]++ == 0) {
                repPresent |= 1L << b;
            }
        }
        for (long d = o & ~m; d != 0L; d &= d - 1) {
            removeId(modeLists, Long.numberOfTrailingZeros(d), c);
        }
        for (long d = m & ~o; d != 0L; d &= d - 1) {
            insertBySeq(Long.numberOfTrailingZeros(d), c);
        }
    }

    // ---- which Moved replacements can apply to a move other than their own host's ----
    /** movedFlag: no Moved replacement. */
    public static final int MOVED_NONE = -2;
    /** movedFlag: a Moved replacement that may apply to another card's move (not self-only, or hosted elsewhere). */
    public static final int MOVED_OTHER = -1;
    /** How many members hold a MOVED_OTHER replacement (each member's flag is its Entry.moved). */
    private int movedOther;
    /**
     * the MOVED_OTHER members, and the members per Self host id, each in the REPLACEMENTS list's order (by
     * its stamps): a Moved sweep visits these and the cards it may substitute, never every replacement carrier.
     */
    private IdList movedOtherList = new IdList(token);
    private HashMap<Integer, IdList> movedByHost = new HashMap<>();

    private IdList movedListAdd(final IdList l0, final Card c) {
        final IdList l = own(l0);
        final long s = stamp(c, REPLACEMENTS);
        int lo = 0, hi = l.size();
        while (lo < hi) {
            final int mid = (lo + hi) >>> 1;
            if (stamp(card(l.get(mid)), REPLACEMENTS) <= s) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        l.add(lo, c.getId());
        return l;
    }

    private IdList movedListRemove(final IdList l0, final Card c) {
        final int i = l0.indexOf(c.getId());
        if (i < 0) {
            return l0;
        }
        final IdList l = own(l0);
        l.remove(i);
        return l;
    }

    /**
     * The members of z a Moved sweep for the move of card {@code affId} must visit, in the REPLACEMENTS list's order: those
     * whose Moved replacements may apply to another card's move, those whose apply only to {@code affId}'s, and those with
     * an id in {@code extra} (cards the sweep may read as another object, whose replacements can differ).
     */
    public static java.util.List<Card> movedVisit(final Zone z, final int affId, final java.util.Set<Integer> extra,
                                                  final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        final IdList own = zc.movedByHost.get(affId);
        java.util.List<Card> extraCards = null;
        for (final int id : extra) {
            final Card c = zc.ids.get(id);
            if (c != null && zc.listIndex(REPLACEMENTS, c) >= 0) {
                if (extraCards == null) {
                    extraCards = new ArrayList<>(2);
                }
                extraCards.add(c);
            }
        }
        if (own == null && extraCards == null) {
            return zc.view(zc.movedOtherList);
        }
        final java.util.Set<Card> seen = java.util.Collections.newSetFromMap(new IdentityHashMap<>());
        final ArrayList<Card> out = new ArrayList<>();
        for (final java.util.List<Card> l : java.util.Arrays.asList(zc.view(zc.movedOtherList), own == null ? null : zc.view(own),
                extraCards)) {
            if (l != null) {
                for (final Card c : l) {
                    if (seen.add(c)) {
                        out.add(c);
                    }
                }
            }
        }
        out.sort((a, b) -> Long.compare(zc.stamp(a, REPLACEMENTS), zc.stamp(b, REPLACEMENTS)));
        return out;
    }
    /** Per host id, how many members hold only Self-restricted Moved replacements hosted by it. */
    private IntObjMap<int[]> movedHost = new IntObjMap<>();

    /**
     * MOVED_NONE, MOVED_OTHER, or a host id: every Moved replacement of {@code c} requires ValidCard Self (Card.equals, by
     * id) of the same host, so ReplaceMoved.canReplace refuses every move but that host's (ValidCard is tested before any
     * other effect of canReplace, and the replacement handler's other tests are pure).
     */
    public static int movedFlagOf(final Card c) {
        return movedFlagOf(c.getReplacementEffects());
    }

    /** {@link #movedFlagOf(Card)} of a replacement list. */
    public static int movedFlagOf(final Iterable<forge.game.replacement.ReplacementEffect> reps) {
        int host = MOVED_NONE;
        for (final forge.game.replacement.ReplacementEffect re : reps) {
            if (re.getMode() != forge.game.replacement.ReplacementType.Moved) {
                continue;
            }
            final Card h = re.getHostCard();
            if (h == null || !selfOnly(re.getParam("ValidCard"))) {
                return MOVED_OTHER;
            }
            if (host == MOVED_NONE) {
                host = h.getId();
            } else if (host != h.getId()) {
                return MOVED_OTHER;
            }
        }
        return host;
    }

    private void setMoved(final Card c, final int f) {
        final Entry e = entry(c);
        final int o = e == null ? MOVED_NONE : e.moved;
        if (e != null) {
            put(c, e.withMoved(f));
        }
        if (o == f) {
            return;
        }
        if (o == MOVED_OTHER) {
            movedOtherList = movedListRemove(movedOtherList, c);
        } else if (o >= 0) {
            final IdList hl = movedByHost.get(o);
            if (hl != null) {
                final IdList nl = movedListRemove(hl, c);
                if (nl.size() == 0) {
                    movedByHost.remove(o);
                } else {
                    movedByHost.put(o, nl);
                }
            }
        }
        if (f == MOVED_OTHER) {
            movedOtherList = movedListAdd(movedOtherList, c);
        } else if (f >= 0) {
            movedByHost.put(f, movedListAdd(movedByHost.get(f), c));
        }
        if (o == MOVED_OTHER) {
            movedOther--;
        } else if (o >= 0) {
            final int[] n = movedHost.get(o);
            if (--n[0] == 0) {
                movedHost.put(o, null);
            }
        }
        if (f == MOVED_OTHER) {
            movedOther++;
        } else if (f >= 0) {
            int[] n = movedHost.get(f);
            if (n == null) {
                n = new int[1];
                movedHost.put(f, n);
            }
            n[0]++;
        }
    }

    /**
     * Can a Moved replacement held in z apply to a move of the card with id {@code id}: one of its carriers holds one that
     * is not Self-restricted, or one Self-restricted to that card. Reads or re-tests the zone first, as {@link #get} does.
     */
    public static boolean movedCanSee(final Zone z, final int id, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        final ZoneCarriers zc = synced(z, cardsOf);
        return zc.movedOther > 0 || zc.movedHost.get(id) != null;
    }

    /** The replacement modes the zone's carriers hold, reading or re-testing it first as {@link #get} does. */
    public static long repPresent(final Zone z, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        return synced(z, cardsOf).repPresent;
    }

    /** Anything that can move a read zone's replacement modes tells its game to OR the zones' masks again. */
    private static void repDirty(final Zone z) {
        final forge.game.Game g = z.azGame();
        if (g != null) {
            g.azRepDirty = true;
        }
    }

    /** The encoder-side speed paths' readout: saves carriers, the estimate's sparse key, the attack scans. */
    public static String speedReport() {
        return OppEstimate.unseenReport() + "; " + CopyTraits.report() + "; " + String.format("savesindex%s; oppkey %,d hits%s; attackscans %,d fallbacks%s",
                Saves.INDEX_AUDIT ? String.format(" | SAVES AUDIT: %,d compared, %,d mismatches",
                        Saves.AUDITED.get(), Saves.MISMATCH.get()) : "",
                OppNetEstimate.SPARSE_HITS.get(),
                AzFlags.on("oppkeyaudit") ? String.format(" | OPP KEY AUDIT: %,d compared, %,d mismatches",
                        OppNetEstimate.SPARSE_AUDITED.get(), OppNetEstimate.SPARSE_MISMATCH.get()) : "",
                forge.game.staticability.StaticAbilityCantAttackBlock.AZ_AS_FALLBACK.get(),
                forge.game.staticability.StaticAbilityCantAttackBlock.AZ_ATTACK_SCANS_AUDIT ? String.format(
                        " | ATTACK SCANS AUDIT: %,d compared, %,d mismatches",
                        forge.game.staticability.StaticAbilityCantAttackBlock.AZ_AS_AUDITED.get(),
                        forge.game.staticability.StaticAbilityCantAttackBlock.AZ_AS_MISMATCH.get()) : "");
    }

    /** {@code c} was put into {@code z}'s card list. Its id is filed whether or not the zone is read: a copy's index
     *  resolves its shared lists through this table, filled as the copier places each card. */
    public static void added(final Zone z, final Card c) {
        final ZoneCarriers zc = of(z);
        // the table names the object the LIST holds: Forge's card collections match cards by id, so adding a card whose id
        // the list already holds keeps the list's own object (refused, or only moved) and nothing joins
        final Card cur = zc.ids.get(c.getId());
        if (cur != null && cur != c) {
            return;
        }
        zc.ids.put(c.getId(), c);
        if (zc.read) {
            repDirty(z);
            zc.join(c);
            zc.queued.put(c, ALL_KINDS);
            zc.syncCertain();
        }
    }

    /** A lazy library slot was built into {@code c}: it joins the cards the walk sees. */
    public static void built(final Zone z, final Card c) {
        added(z, c);
    }

    /** The card with {@code c}'s id left {@code z}'s card list (the list removes by id: the object it held left). */
    public static void removed(final Zone z, final Card asked) {
        final ZoneCarriers zc = (ZoneCarriers) z.azCarr;
        if (zc == null) {
            return;
        }
        final Card own = zc.ids.get(asked.getId());
        final Card c = own != null ? own : asked;
        if (!zc.read) {
            zc.ids.put(c.getId(), null);
            return;
        }
        zc.queued.remove(c);
        zc.syncCertain();
        if (zc.in(c)) {
            zc.setRepMask(c, 0L);
            zc.setMoved(c, MOVED_NONE);
            zc.setStatMask(c, null);
            for (int k = 0; k < KINDS; k++) {
                if (zc.stamp(c, k) != 0L) {
                    zc.listRemove(k, c);
                }
            }
            zc.leave(c);
        }
        // the id table last: membership is the entry AND the table naming this object, so it is read above first
        zc.ids.put(c.getId(), null);
        repDirty(z);
    }

    /** {@code z}'s cards were replaced wholesale: read again in full when next asked. */
    public static void reset(final Zone z) {
        final ZoneCarriers zc = (ZoneCarriers) z.azCarr;
        if (zc != null) {
            if (zc.read) {
                // the walk's order within this zone is read again; its trigger carriers are re-keyed
                final forge.game.Game g = z.azGame();
                if (g != null && zc.lists[TRIGGERS] != null) {
                    for (int i = 0; i < zc.lists[TRIGGERS].size(); i++) {
                        g.getTriggerHandler().azForceRetest(zc.lists[TRIGGERS].get(i));   // its place moved, not the card
                    }
                }
            }
            zc.read = false;
            zc.syncCertain();
            repDirty(z);
        }
    }

    /** Something {@code c}'s trigger, replacement or static lists are built from changed: re-test it at the next read. */
    public static void touched(final Card c) {
        touched(c, ALL_KINDS);
    }

    /** As {@link #touched(Card)}, re-testing only the kinds in {@code kinds} (a bit per kind). */
    public static void touched(final Card c, final int kinds) {
        final Zone z = c.getZone();
        if (z != null && z.azCarr != null) {
            final ZoneCarriers zc = (ZoneCarriers) z.azCarr;
            if (zc.read) {
                if (DZ_DIAG && zc.in(c) && z.azGame() != null) {
                    // diagnostic: an untyped touch whose kinds no pending typed delta covers -- where does it come from
                    final int covered = zoneKinds(Deltas.sink(z.azGame(), Deltas.ZONES).pendingKinds(c.getId()));
                    final int missing = kinds & ~covered;
                    if (missing != 0) {
                        final StringBuilder sb = new StringBuilder();
                        for (int k = 0; k < KINDS; k++) {
                            if ((missing & (1 << k)) != 0) {
                                sb.append(KIND_NAMES[k]).append(' ');
                            }
                        }
                        sb.append("| ");
                        StackWalker.getInstance().walk(fs -> fs.skip(1).limit(5).map(f -> f.getClassName()
                                .substring(f.getClassName().lastIndexOf('.') + 1) + "." + f.getMethodName()).reduce((a, b) -> a + " < " + b))
                                .ifPresent(sb::append);
                        DZ_DIAG_BY.computeIfAbsent(sb.toString(), x -> new java.util.concurrent.atomic.LongAdder()).increment();
                    }
                }
                if ((kinds & (1 << REPLACEMENTS)) != 0) {
                    repDirty(z);
                }
            }
        }
    }

    // ---------------------------------------------------------------- the typed deltas

    static final java.util.concurrent.atomic.LongAdder DZ_CARDS = new java.util.concurrent.atomic.LongAdder(),
            DZ_QUEUED = new java.util.concurrent.atomic.LongAdder(), DZ_NONE = new java.util.concurrent.atomic.LongAdder();

    /** The kinds a delta can move (the zone index's subscription table, design section 4); a ZONE delta moves none here. */
    static int zoneKinds(final long k) {
        int z = 0;
        if ((k & Deltas.TYPES) != 0) {
            z |= TYPE_KINDS;
        }
        if ((k & Deltas.TRIGGER_LIST) != 0) {
            z |= 1 << TRIGGERS;
        }
        if ((k & Deltas.REPLACEMENT_LIST) != 0) {
            z |= 1 << REPLACEMENTS;
        }
        if ((k & Deltas.STATIC_LIST) != 0) {
            z |= (1 << STATICS) | (1 << SWEEP) | (1 << CANTBLOCKBY_GLOBAL) | (1 << CANTBLOCK_GLOBAL) | (1 << CANTATTACK_GLOBAL);
        }
        if ((k & Deltas.SPELL_ABILITY_LIST) != 0) {
            z |= ABILITY_KINDS;
        }
        if ((k & (Deltas.KEYWORDS | Deltas.MAY_PLAY | Deltas.MAY_LOOK | Deltas.MONSTROUS)) != 0) {
            z |= CASTABLE_KIND;
        }
        return z;
    }

    /**
     * The game's pending zone-index deltas, each card queued in its current zone for the kinds its delta can move. A card
     * in no read zone, or not built, is left: its zone files it when read or built. Nothing pending: one check.
     */
    private static void pump(final Zone z) {
        final forge.game.Game g = z.azGame();
        if (g == null) {
            return;
        }
        final Deltas.Sink sink = Deltas.sink(g, Deltas.ZONES);
        if (sink.isEmpty()) {
            return;
        }
        sink.drainCards((id, k) -> {
            DZ_CARDS.increment();
            final int kinds = zoneKinds(k);
            if (kinds == 0) {
                DZ_NONE.increment();
                return;
            }
            final Card c = g.azFindBuilt(id);
            final Zone cz = c == null ? null : c.getZone();
            if (cz == null || !(cz.azCarr instanceof ZoneCarriers zc) || !zc.read || !zc.in(c)) {
                return;
            }
            zc.queued.merge(c, kinds, (a, b) -> a | b);
            zc.syncCertain();
            DZ_QUEUED.increment();
        });
    }

    // -Daz.zonecarraudit: a sampled read re-tests every member of the zone for every kind against its lists
    static final boolean ZC_AUDIT = AzFlags.on("zonecarraudit");
    static final java.util.concurrent.atomic.LongAdder ZC_AUDITED = new java.util.concurrent.atomic.LongAdder(),
            ZC_WRONG = new java.util.concurrent.atomic.LongAdder();
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> ZC_WRONG_BY = new java.util.concurrent.ConcurrentHashMap<>();
    private static final ThreadLocal<int[]> ZC_TICK = ThreadLocal.withInitial(() -> new int[1]);
    private static final String[] KIND_NAMES = {"TRIGGERS", "REPLACEMENTS", "STATICS", "TOKENS", "SWEEP", "CREATURES", "LANDS",
            "ARTIFACTS", "ENCHANTMENTS", "PLANESWALKERS", "CASTABLE", "CANTBLOCKBY_GLOBAL", "CANTBLOCK_GLOBAL",
            "CANTATTACK_GLOBAL", "BATTLES", "SAVES", "LEGENDARY", "PUMPS", "REGENERATORS"};

    private static void audit(final Zone z, final ZoneCarriers zc) {
        if ((++ZC_TICK.get()[0] & 15) != 0 || !zc.read) {
            return;
        }
        for (final Card c : new ArrayList<>(z.azBuiltCards())) {
            if (!zc.in(c)) {
                ZC_AUDITED.increment();
                if (ZC_WRONG.sum() < 20) {
                    System.out.println("[zonecarr] NOT A MEMBER " + c + " in " + z + ": entry " + zc.entries.get(c.getId())
                            + ", id table holds " + zc.ids.get(c.getId()) + " (same object " + (zc.ids.get(c.getId()) == c)
                            + ") origin " + zc.origin);
                }
                zcWrong(z, c, "a card of the zone not a member", TRIGGERS);
                continue;
            }
            for (int k = 0; k < KINDS; k++) {
                ZC_AUDITED.increment();
                final boolean has = carries(c, k);
                if (has != (zc.listIndex(k, c) >= 0)) {
                    zcWrong(z, c, KIND_NAMES[k] + (has ? " missing" : " extra"), k);
                }
            }
            final Entry ce = zc.entry(c);
            final long[] m = ce == null ? null : ce.stat;
            final long[] now = carries(c, STATICS) ? statMaskOf(c) : null;
            if (!(m == null ? now == null || java.util.Arrays.stream(now).allMatch(w -> w == 0L) : now != null && java.util.Arrays.equals(m, now))) {
                zcWrong(z, c, "static modes", STATICS);
            }
        }
    }

    private static void zcWrong(final Zone z, final Card c, final String what, final int kind) {
        ZC_WRONG.increment();
        // the card's original, in the game this one was copied from: does it carry the kind, and is it listed there
        final forge.game.Game g = z.azGame();
        final forge.game.Game from = g == null ? null : g.azMStaticsCarriedFrom;
        final Card o = from == null ? null : from.azFindBuilt(c.getId());
        final String orig = from == null ? "no original game" : o == null ? "original not found"
                : "original carries " + carries(o, kind) + ", listed there " + (o.getZone() != null && o.getZone().azCarr instanceof ZoneCarriers oz
                && oz.read ? oz.listIndex(kind, o) >= 0 : "?") + ", same types " + o.getType().toString().equals(c.getType().toString())
                + ", same statics " + (o.getStaticAbilities().size() == c.getStaticAbilities().size())
                + ", same triggers " + (o.getTriggers().size() == c.getTriggers().size());
        final String k = what + " | " + z.getZoneType() + " | " + c.getName();
        ZC_WRONG_BY.computeIfAbsent(k + " | " + Deltas.history(g, c.getId()), x -> new java.util.concurrent.atomic.LongAdder()).increment();
        if (ZC_WRONG.sum() <= 40) {
            final Entry ze = ((ZoneCarriers) z.azCarr).entry(c);
            final long[] m = ze == null ? null : ze.stat;
            System.out.println("[zonecarr] WRONG " + k + " | " + Deltas.history(g, c.getId()) + " | last: "
                    + ((ZoneCarriers) z.azCarr).lastSeen.getOrDefault(c, "never re-tested in this zone") + " | kw now "
                    + c.getKeywords().size() + " | type now " + c.getType()
                    + " | statics now " + c.getStaticAbilities().size() + " modes now " + modeNames(carries(c, STATICS) ? statMaskOf(c) : null)
                    + " indexed " + modeNames(m) + " | triggers now " + c.getTriggers().size() + " reps now " + c.getReplacementEffects().size()
                    + " | zone origin " + ((ZoneCarriers) z.azCarr).origin + " | " + (g == null ? "" : LogTag.where(g))
                    + " || SEQUENCE " + Deltas.sequence(g, c.getId()));
            System.out.flush();
        }
    }

    static final boolean DZ_DIAG = AzFlags.on("dzdiag");

    private static String modeNames(final long[] m) {
        if (m == null) {
            return "-";
        }
        final StringBuilder sb = new StringBuilder();
        final forge.game.staticability.StaticAbilityMode[] all = forge.game.staticability.StaticAbilityMode.values();
        for (int i = 0; i < all.length; i++) {
            if ((m[i >>> 6] & (1L << (i & 63))) != 0) {
                sb.append(all[i]).append(',');
            }
        }
        return sb.toString();
    }
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> DZ_DIAG_BY = new java.util.concurrent.ConcurrentHashMap<>();

    public static String dzReport() {
        final StringBuilder sb = new StringBuilder();
        if (DZ_DIAG) {
            sb.append(String.format("%n    untyped touches no pending delta covers (kinds | call site):"));
            DZ_DIAG_BY.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(15)
                    .forEach(e -> sb.append(String.format("%n      %,10d  %s", e.getValue().sum(), e.getKey())));
            sb.append(String.format("%n    keyword / static-list emissions dropped outside assembly (1 in 16, call site):"));
            Deltas.DROP_BY.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().get(), a.getValue().get())).limit(10)
                    .forEach(e -> sb.append(String.format("%n      %,10d  %s", e.getValue().get(), e.getKey())));
            sb.append(String.format("%n    WRONG:"));
        }
        ZC_WRONG_BY.entrySet().stream().sorted((a, b) -> Long.compare(b.getValue().sum(), a.getValue().sum())).limit(15)
                .forEach(e -> sb.append(String.format("%n      %,10d  %s", e.getValue().sum(), e.getKey())));
        return String.format("ZONE INDEX: %,d cards drained from the sink, %,d queued for a re-test, %,d with "
                        + "no kind to re-test%s", DZ_CARDS.sum(),
                DZ_QUEUED.sum(), DZ_NONE.sum(),
                ZC_AUDIT ? String.format(" | AUDIT (-Daz.zonecarraudit): %,d card-kinds compared, %,d WRONG (MUST be 0):%s",
                        ZC_AUDITED.sum(), ZC_WRONG.sum(), sb) : "");
    }

    /** The zone's one full read: every kind, the members and the ids, from {@code cardsOf} (its cards as walked). */
    private void readAll(final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        uncountModes();
        // a new map and token: nothing from before is a member, and no list or node is shared
        entries = new PIntMap<>();
        token = new Object();
        memberCount = 0;
        java.util.Arrays.fill(lists, null);
        nextStamp = 1L;
        java.util.Arrays.fill(statLists, null);
        queued.clear();
        ids.clear();
        java.util.Arrays.fill(repCount, 0);
        repPresent = 0L;
        java.util.Arrays.fill(modeLists, null);
        nextSeq = 0L;
        nextTrigSeq = 0L;
        movedOther = 0;
        movedHost = new IntObjMap<>();
        movedOtherList = new IdList(token);
        movedByHost = new HashMap<>();
        for (final Card c : cardsOf.get()) {
            join(c);
            if (ids.get(c.getId()) == null) {
                ids.put(c.getId(), c);
            }
            for (int k = 0; k < KINDS; k++) {
                if (carries(c, k)) {
                    listAdd(k, c);
                    if (k == STATICS) {
                        setStatMask(c, statMaskOf(c));
                    }
                    if (k == TRIGGERS) {
                        put(c, entry(c).withTrigSeq(nextTrigSeq++));
                    }
                    if (k == REPLACEMENTS) {
                        put(c, entry(c).withRepSeq(nextSeq++));
                        setRepMask(c, repMaskOf(c));
                        setMoved(c, movedFlagOf(c));
                    }
                }
            }
        }
        read = true;
        syncCertain();
        origin = "read";
        READS.increment();
    }

    /** Re-test the queued cards, each alone. */
    private void drain() {
        if (queued.isEmpty()) {
            return;
        }
        for (final java.util.Map.Entry<Card, Integer> e : queued.entrySet()) {
            final Card c = e.getKey();
            final int mask = e.getValue();
            if (DZ_DIAG) {
                final StringBuilder kn = new StringBuilder();
                for (int k = 0; k < KINDS; k++) {
                    if ((mask & (1 << k)) != 0) {
                        kn.append(KIND_NAMES[k], 0, Math.min(4, KIND_NAMES[k].length())).append(',');
                    }
                }
                Deltas.note(c.getGame(), c.getId(), "retest [" + kn + "] kw " + c.getKeywords().size() + " statics " + c.getStaticAbilities().size());
                lastSeen.put(c, "re-tested [" + kn + "] statics " + c.getStaticAbilities().size() + " reps "
                        + c.getReplacementEffects().size() + " triggers " + c.getTriggers().size() + " kw " + c.getKeywords().size());
            }
            final boolean in = in(c);
            for (int k = 0; k < KINDS; k++) {
                if (in && (mask & (1 << k)) == 0) {
                    continue;   // nothing this kind is filed by changed
                }
                final int at = listIndex(k, c);
                final boolean has = in && carries(c, k);
                if (has && at < 0) {
                    listAdd(k, c);
                    if (k == TRIGGERS) {
                        put(c, entry(c).withTrigSeq(nextTrigSeq++));
                    }
                    if (k == REPLACEMENTS) {
                        put(c, entry(c).withRepSeq(nextSeq++));
                    }
                } else if (!has && at >= 0) {
                    listRemoveAt(k, at, c);
                    if (k == TRIGGERS) {
                        put(c, entry(c).withTrigSeq(Long.MAX_VALUE));
                    }
                    if (k == REPLACEMENTS) {
                        put(c, entry(c).withRepSeq(Long.MAX_VALUE));
                    }
                }
                if (k == REPLACEMENTS) {
                    setRepMask(c, has ? repMaskOf(c) : 0L);
                    setMoved(c, has ? movedFlagOf(c) : MOVED_NONE);
                }
                if (k == STATICS) {
                    setStatMask(c, has ? statMaskOf(c) : null);
                }
            }
        }
        queued.clear();
        syncCertain();
    }

    /** The carriers of {@code kind} in z; {@code cardsOf} (z's cards as the walk reads them) is read only the first time. */
    public static java.util.List<Card> get(final Zone z, final int kind, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        WalkCensus.table("zone index: a kind's carrier list read", zc.lists[kind] == null ? 0 : zc.lists[kind].size());
        return zc.view(zc.lists[kind]);
    }

    /** The zone's tables brought up to date, as {@link #get} does, for a caller that reads a count, not a list. */
    private static ZoneCarriers synced(final Zone z, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        pump(z);
        final ZoneCarriers zc = of(z);
        if (!zc.read) {
            zc.readAll(cardsOf);
        } else {
            zc.drain();
        }
        if (ZC_AUDIT) {
            audit(z, zc);
        }
        return zc;
    }

    /** A card of z with this id, or null. */
    public static Card byId(final Zone z, final int id, final java.util.function.Supplier<Iterable<Card>> cardsOf) {
        final ZoneCarriers zc = of(z);
        final forge.game.Game g = z.azGame();
        if (!zc.read && !(g != null && g.azBfQuiet && g.azDeltaLoud == 0)) {
            // a copier's lookup while it assembles reads the id table (filed as each card is placed), never the zone: a
            // copy zone read while half-built is indexed card by card instead of adopting the original's maps
            zc.readAll(cardsOf);
        }
        return zc.ids.get(id);
    }

    private static String state(final Card c) {
        return "state=" + c.getCurrentStateName() + " faceDown=" + c.isFaceDown() + " removeIntrinsic=" + c.hasRemoveIntrinsic()
                + " traits=" + c.getChangedCardTraitsList(c.getCurrentState()) + " statics=" + c.getStaticAbilities()
                + " stateStatics=" + c.getCurrentState().getStaticAbilities() + " keywords=" + c.getKeywords();
    }

    /** Diagnostics: what this zone's tracker knows about {@code c}. */
    public static String explain(final Card c) {
        final Zone z = c.getZone();
        if (z == null) {
            return c + ": no zone";
        }
        final ZoneCarriers zc = (ZoneCarriers) z.azCarr;
        if (zc == null) {
            return c + " in " + z + ": no tracker";
        }
        final StringBuilder sb = new StringBuilder(c + " in " + z + ": origin=" + zc.origin + " read=" + zc.read
                + " member=" + zc.in(c) + " queued=" + zc.queued.containsKey(c) + " carries now:");
        for (int k = 0; k < KINDS; k++) {
            sb.append(' ').append(k).append('=').append(carries(c, k)).append(zc.lists[k] != null && zc.lists[k].indexOf(c.getId()) >= 0 ? "(listed)" : "");
        }
        return sb.toString();
    }

    private static final java.util.concurrent.atomic.AtomicLong DIAG = new java.util.concurrent.atomic.AtomicLong();

    public static final java.util.concurrent.atomic.LongAdder EARLY_READ = new java.util.concurrent.atomic.LongAdder();
    public static final java.util.concurrent.atomic.LongAdder READS = new java.util.concurrent.atomic.LongAdder(),
            INHERITED = new java.util.concurrent.atomic.LongAdder();

    /**
     * A game copy's zone {@code to} takes zone {@code from}'s lists, each card mapped to its copy: a copy carries what its
     * original carries, so the copy never reads the zone. An unbuilt (lazy) library starts empty -- its unbuilt slots
     * carry nothing, and each built slot joins through {@link #built}. A card the copy did not map leaves {@code to} to
     * its one full read.
     */
    public static void inherit(final Zone from, final Zone to, final java.util.Map<Card, Card> copyOf, final boolean unbuilt) {
        final ZoneCarriers src = (ZoneCarriers) from.azCarr;
        if (to == null) {
            return;
        }
        if (src == null || !src.read) {
            // the original's zone is unread: the copy's reads itself when asked (the copier may have read it early,
            // while it was empty, and its placed cards carry the original's entries, not this index's)
            if (to.azCarr instanceof ZoneCarriers d) {
                d.read = false;
                d.syncCertain();
            }
            return;
        }
        pump(from);   // the original's pending deltas are filed before its lists are shared
        src.drain();
        final ZoneCarriers dst = of(to);
        if (!unbuilt && to.size() != src.memberCount) {
            // a card the copier did not place (or placed beyond the original's): this zone reads itself when asked
            dst.read = false;
            dst.syncCertain();
            return;
        }
        dst.uncountModes();
        dst.queued.clear();
        dst.repDirtyOf(to);
        if (unbuilt) {
            // an unbuilt (lazy) library starts empty -- its unbuilt slots carry nothing -- and each built slot joins
            dst.entries = new PIntMap<>();
            dst.token = new Object();
            dst.memberCount = 0;
            java.util.Arrays.fill(dst.lists, null);
            java.util.Arrays.fill(dst.statLists, null);
            java.util.Arrays.fill(dst.modeLists, null);
            java.util.Arrays.fill(dst.repCount, 0);
            dst.repPresent = 0L;
            dst.nextStamp = 1L;
            dst.nextSeq = 0L;
            dst.nextTrigSeq = 0L;
            dst.movedOther = 0;
            dst.movedHost = new IntObjMap<>();
            dst.movedOtherList = new IdList(dst.token);
            dst.movedByHost = new HashMap<>();
            dst.read = true;
            dst.syncCertain();
            dst.origin = "inherited (unbuilt library)";
            INHERITED.increment();
            return;
        }
        // the entries and lists are the original's, by id (the copy keeps its cards' ids); the copy's id table resolves
        // them to its own objects. A copy zone that read itself while assembled is replaced the same way: its cards are
        // the original's ids.
        dst.memberCount = src.memberCount;
        src.token = new Object();
        dst.token = new Object();
        dst.entries = src.entries.share();
        // *** NOTHING PER ENTRY. *** Both indexes took new tokens above, so neither owns the shared lists: the first
        // write by either copies the one list it writes.
        System.arraycopy(src.lists, 0, dst.lists, 0, KINDS);
        System.arraycopy(src.statLists, 0, dst.statLists, 0, STAT_MODES);
        System.arraycopy(src.modeLists, 0, dst.modeLists, 0, src.modeLists.length);
        dst.movedOtherList = src.movedOtherList;
        // usually empty: copied only when some member's Moved replacements name a host
        dst.movedByHost = src.movedByHost.isEmpty() ? new HashMap<>() : new HashMap<>(src.movedByHost);
        for (int b = 0; b < STAT_MODES; b++) {
            if (dst.statLists[b] != null) {
                dst.countMode(b, dst.statLists[b].size());
            }
        }
        dst.nextStamp = src.nextStamp;
        System.arraycopy(src.repCount, 0, dst.repCount, 0, src.repCount.length);
        dst.repPresent = src.repPresent;
        dst.nextSeq = src.nextSeq;
        dst.nextTrigSeq = src.nextTrigSeq;
        dst.movedOther = src.movedOther;
        // the per-host counts are written in place: a copy of the few hosts that have one
        dst.movedHost = new IntObjMap<>();
        if (!src.movedByHost.isEmpty()) {   // a host count exists only where movedByHost lists a host
            src.movedHost.forEachEntry((id, n) -> {
                if (n != null) {
                    dst.movedHost.put(id, new int[]{n[0]});
                }
            });
        }
        dst.read = true;
        dst.syncCertain();
        dst.origin = "inherited";
        INHERITED.increment();
    }

    private void repDirtyOf(final Zone z) {
        repDirty(z);
    }
}
