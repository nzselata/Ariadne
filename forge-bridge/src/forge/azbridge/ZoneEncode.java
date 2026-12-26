package forge.azbridge;

import forge.deck.CardPool;
import forge.item.PaperCard;
import java.util.LinkedHashMap;
import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.zone.MagicStack;
import forge.game.zone.ZoneType;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * The zone half of the encoder: which embedding row sits in which slot.
 *
 * <p>Mirrors {@code mtg_az.encoding.zone_spec_for} + {@code _named_cards} + the truncating walk in
 * {@code state_to_indices}. Verified against Python NUMBER FOR NUMBER on live positions by
 * {@code tools/encoder_value_parity.py}; the layout guard ({@link EncoderLayout}) covers the names,
 * this covers the values.
 *
 * <p>*** THREE THINGS HERE ARE LOAD-BEARING AND EASY TO GET SILENTLY WRONG. ***
 * <ul>
 *   <li><b>Zone ORDER is the wire format.</b> Slot (zone, index) is referenced by the per-zone
 *       attention queries and by the attachment/exile edges. Reordering zones does not error; it
 *       re-points every feature.</li>
 *   <li><b>The canonical SORT.</b> A zone is a SET but the encoder is order-variant -- slot 0's
 *       weights differ from slot 7's -- so the same board must always sort the same way. Python
 *       sorts by (lowercased name, tapped, power, toughness) and NOT by card id, which is not
 *       stable across a clone. The STACK is exempt: it is a sequence, and sorting it discards
 *       "my removal on top of their creature".</li>
 *   <li><b>Face-down masking is PERSPECTIVE-DEPENDENT.</b> Only the OPPONENT's face-down cards are
 *       blanked. Ours are ours -- we knew what we played -- and blanking them would discard
 *       information we are entitled to. Bodies stay visible either way: a morph is a public 2/2.</li>
 * </ul>
 */
final class ZoneEncode {
    private ZoneEncode() {}

    /** Must match mtg_az.encoding.NUM_ZONES / MAX_CARDS; verified via the layout spec. */
    static final int NUM_ZONES = 8;
    static final int MAX_CARDS = 20;

    /** mtg_az.encoding.FACE_DOWN_NAME -- the pad-row sentinel for a hidden identity. */
    static final String FACE_DOWN_NAME = "__face_down__";

    // ---- card index table -------------------------------------------------------------------

    private static Map<String, Integer> nameToIdx;
    private static int padIdx = -1;
    private static String matrixSig = "";

    /**
     * Load {@code data/card_index.txt}. Idempotent.
     *
     * <p>An index is meaningful only against the matrix it was generated from -- row 21822 is
     * "plains" for one matrix and nothing for another -- so the file carries that matrix's
     * identity and callers are expected to check it against the weights they loaded. A wrong index
     * is not an error downstream; it is a different card, embedded confidently.
     */
    static synchronized void loadCardIndex(Path file) {
        if (nameToIdx != null) {
            return;
        }
        Map<String, Integer> map = new HashMap<>(1 << 16);
        int pad = -1;
        String sig = "";
        try (BufferedReader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.isEmpty()) {
                    continue;
                }
                if (line.charAt(0) == '#') {
                    String[] h = line.substring(1).trim().split("\\s+", 2);
                    if (h.length == 2 && h[0].equals("pad_idx")) {
                        pad = Integer.parseInt(h[1].trim());
                    } else if (h.length == 2 && h[0].equals("matrix")) {
                        sig = h[1].trim();
                    }
                    continue;
                }
                int tab = line.indexOf('\t');
                if (tab <= 0) {
                    continue;
                }
                map.put(line.substring(tab + 1), Integer.parseInt(line.substring(0, tab)));
            }
        } catch (IOException e) {
            throw new IllegalStateException("cannot read card index " + file + " (" + e
                    + "). Generate it with: python -m tools.gen_card_index", e);
        }
        if (pad < 0) {
            throw new IllegalStateException("card index " + file + " has no '# pad_idx' header; "
                    + "without it an unknown card cannot be encoded as padding and would take "
                    + "row 0, which is a real card.");
        }
        nameToIdx = map;
        RAW_IDX.clear();   // a new table: the resolved names were resolved against the old one
        padIdx = pad;
        matrixSig = sig;
    }

    /** Card name for an embedding row, for human-readable artefacts. "" when unknown. */
    static String nameOfRow(int row) {
        if (nameToIdx == null) {
            return "";
        }
        for (Map.Entry<String, Integer> e : nameToIdx.entrySet()) {
            if (e.getValue() == row) {
                return e.getKey();
            }
        }
        return "";
    }

    static int padIdx() {
        return padIdx;
    }

    static String matrixSig() {
        return matrixSig;
    }

    /** Embedding row for a card name, or the pad row. Lowercased, as Python looks it up. */
    static int indexOf(String name) {
        // An EMPTY name means "this option has no card" -- the pass option, a mode choice, a
        // confirm. That is not an unresolved card and must not be counted as one: the first run
        // with the counter reported 902 sightings of "", which is a real answer to the wrong
        // question and would have buried a genuine unknown card among them.
        if (name == null || name.isEmpty() || nameToIdx == null) {
            return padIdx;
        }
        // a name already resolved, by its own string: no lower-casing (a new string per call) and no second lookup.
        // Only resolved names are kept, so an unresolved one still reaches the count below every time.
        final Integer azRaw = RAW_IDX.get(name);
        if (azRaw != null) {
            return azRaw;
        }
        Integer i = nameToIdx.get(name.toLowerCase(Locale.ROOT));
        if (i != null) {
            RAW_IDX.put(name, i);
        }
        if (i == null) {
            // *** COUNTED HERE, WHERE THE NAME STILL EXISTS. ***
            // Downstream an unresolvable card is the pad row and an EMPTY SLOT is also the pad row,
            // so nothing after this point can tell them apart -- a counter placed in CardTable
            // reports pad hits that are overwhelmingly empty slots, not unresolvable cards. This
            // is the only place the distinction is available.
            unknownNames.merge(name.toLowerCase(Locale.ROOT), 1L, Long::sum);
            return padIdx;
        }
        return i;
    }

    /** Name as given -> its row, for names that resolved (indexOf). */
    private static final java.util.concurrent.ConcurrentHashMap<String, Integer> RAW_IDX =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** Card names the index could not resolve, with counts. Tokens live here, and so do bugs. */
    private static final Map<String, Long> unknownNames = new java.util.concurrent.ConcurrentHashMap<>();

    static Map<String, Long> unknownNames() {
        return unknownNames;
    }

    // ---- the zone walk ----------------------------------------------------------------------

    // ---- per-card features ------------------------------------------------------------------

    static final int CARD_FEAT_DIM = EncoderLayout.CARD_FEAT_SLOTS.length;

    /** Python's _ZONE_SEAT: which seat owns each zone. Zone 3 (the stack) has no owner. */
    private static final int[] ZONE_SEAT = {0, 0, 1, -1, 0, 1, 0, 1};

    /** A placed card: the Forge object plus where the truncated walk put it. */
    private record Placed(Card card, int zone, int slot, boolean mine,
                          forge.game.spellability.SpellAbilityStackInstance si) {}

    /**
     * The canonical, TRUNCATED walk -- the same one {@link #zoneIdx} performs.
     *
     * <p>Truncation is part of the contract: a card past MAX_CARDS has no slot, so it is absent
     * from the reference map and anything pointing at it reads "no host" rather than a wrong host.
     *
     * <p>The walk happens AFTER masking, and that ordering is load-bearing: a masked name sorts
     * before every real card, so annotating the UNMASKED order makes a slot reference name a
     * different card than it meant. Python hit exactly that with a morph whose true name sorted
     * late -- the feature said host slot 0 and the host was at slot 1.
     */
    // The canonical placement is computed once per encode (CombatOverlay.encodeMemo) and shared by the zone grid, the
    // features, the edges and the mean draws. Callers only read the list.
    private record PlacedKey(Game g, int seat) {
    }

    private static List<Placed> placedWalk(Game g, int perspSeat) {
        return walk(g, perspSeat).placed();
    }

    /**
     * *** A ZONE TOO BIG FOR ITS SLOTS SHARES THEM AMONG IDENTICAL CARDS. *** A zone holds
     * MAX_CARDS slots; past them its cards had none and were simply absent (by name order). Under the flag, a zone of more
     * cards gives cards with the same identity and the same whole feature row ONE slot, weighted by how many they are:
     * the net pools a slot of weight w as w copies of its card (+ log w on its attention score, x w in the sum), the
     * library's rule, so twenty-seven Saprolings cost one slot and read as twenty-seven. A card in a relation keeps a slot
     * of its own (attached, carrying an attachment, exiled with or exiling a card, aimed at from the stack, in combat, a
     * mean-drawn placeholder): its edges and placement features name a slot, which must be its own. A zone that fits is
     * placed exactly as without the flag (every weight 1), so only boards that lost cards change.
     */
    static final java.util.concurrent.atomic.LongAdder COLLAPSED_ZONES = new java.util.concurrent.atomic.LongAdder();
    static final java.util.concurrent.atomic.LongAdder COLLAPSED_CARDS = new java.util.concurrent.atomic.LongAdder();

    /** The walk: its placements, each zone slot's weight (null: every slot one card), and a collapsed slot's other
     *  members (card id -> {zone, slot} of the slot that stands for it). */
    private record Walk(List<Placed> placed, float[] w, Map<Integer, int[]> members) {
    }

    private static Walk walk(Game g, int perspSeat) {
        return CombatOverlay.encodeMemo(new PlacedKey(g, perspSeat), () -> placedWalk0(g, perspSeat));
    }

    /** Each zone slot's weight for this encode, NUM_ZONES * MAX_CARDS; null when every slot holds one card. */
    static float[] zoneWeights(Game g, int perspSeat) {
        return walk(g, perspSeat).w();
    }

    /** Does a visible zone of this seat's view hold more cards than it has slots (so the walk collapses it)? */
    static boolean collapsing(Game g, int perspSeat) {
        if (g == null) {
            return false;
        }
        final List<Player> players = g.getPlayers();
        for (int k = 0; k < 2; k++) {
            final int s = k == 0 ? perspSeat : 1 - perspSeat;
            if (s < 0 || s >= players.size()) {
                continue;
            }
            final Player p = players.get(s);
            if ((k == 0 && CombatOverlay.zoneSize(p, ZoneType.Hand) > MAX_CARDS)
                    || CombatOverlay.zoneSize(p, ZoneType.Battlefield) > MAX_CARDS
                    || CombatOverlay.zoneSize(p, ZoneType.Graveyard) > MAX_CARDS
                    || CombatOverlay.zoneSize(p, ZoneType.Exile) > MAX_CARDS) {
                return true;
            }
        }
        return false;
    }

    private static Walk placedWalk0(Game g, int perspSeat) {
        List<Placed> out = new ArrayList<>();
        List<Player> players = g.getPlayers();
        int me = perspSeat;
        Player myP = me >= 0 && me < players.size() ? players.get(me) : null;
        Player opP = (1 - me) >= 0 && (1 - me) < players.size() ? players.get(1 - me) : null;
        final Collapse cl = new Collapse(g, perspSeat);

        // *** A CARD WE MAY PLAY FROM EXILE NOW IS IN OUR HAND. *** (Chandra, Flameshaper's +2 card, Tinybones' stash on
        // our turn, an impulse draw.) Encoded in exile it reads as gone; for the seat that may play it, it is a card in
        // hand, as playable as one. The other seat still sees it in exile, where it is.
        final List<Card> playable = playableFromExile(myP, opP);
        if (TargetSearch.TRACE && !playable.isEmpty()) {
            System.out.printf("  [encode] seat %d: playable from exile encoded in hand %s%n", perspSeat, playable);
        }
        collect(out, 0, myP, ZoneType.Hand, true, cl, playable, java.util.Set.of());
        collect(out, 1, myP, ZoneType.Battlefield, true, cl);
        collect(out, 2, opP, ZoneType.Battlefield, false, cl);
        collectStack(out, g, me);
        collect(out, 4, myP, ZoneType.Graveyard, true, cl);
        collect(out, 5, opP, ZoneType.Graveyard, false, cl);
        collect(out, 6, myP, ZoneType.Exile, true, cl, List.of(), new java.util.HashSet<>(playable));
        collect(out, 7, opP, ZoneType.Exile, false, cl, List.of(), new java.util.HashSet<>(playable));
        return new Walk(out, cl.w, cl.members);
    }

    /** The cards in either player's exile that {@code me} may play now (Forge's may-play options for {@code me}), in
     *  id order; empty for none. */
    static List<Card> playableFromExile(Player me, Player other) {
        if (me == null) {
            return List.of();
        }
        List<Card> out = null;
        for (Player p : new Player[]{me, other}) {
            if (p == null) {
                continue;
            }
            for (Card c : CombatOverlay.cardsIn(p, ZoneType.Exile)) {
                if (c != null && c.getName() != null && !c.getName().isEmpty() && !c.mayPlay(me).isEmpty()) {
                    if (out == null) {
                        out = new ArrayList<>();
                    }
                    out.add(c);
                }
            }
        }
        if (out == null) {
            return List.of();
        }
        out.sort(java.util.Comparator.comparingDouble(c -> handPos(c, me)));
        return out;
    }

    /**
     * *** ONE ORDER FOR THE HAND ZONE, IN THE WALK AND IN THE KEPT LAYOUT. *** A card in hand keeps its own place in
     * the hand; a card played from exile orders after every card in hand, ours before theirs, each by its place in its
     * exile. The walk appends them to the hand in this order before its stable sort, and the kept layout breaks ties by
     * this position: a different tie rule would put two cards of one name in different slots, and a hand card and an
     * exiled card sharing one in-zone position would make the kept binary search meet two cards with one tuple.
     */
    static double handPos(Card c, Player me) {
        final double p = forge.game.zone.Zone.azPosIn(c);
        final forge.game.zone.Zone z = c.getZone();
        if (z == null || z.getZoneType() != ZoneType.Exile) {
            return p;
        }
        return (z.getPlayer() == me ? EXILE_IN_HAND_BASE : 2 * EXILE_IN_HAND_BASE) + p;
    }

    /** Above every in-zone position (Zone.azRenumber numbers a zone from 0), and small enough that a midpoint key
     *  added to it keeps its fraction. */
    private static final double EXILE_IN_HAND_BASE = 1e6;

    private static void collect(List<Placed> out, int zone, Player p, ZoneType zt, boolean mine, Collapse cl) {
        collect(out, zone, p, zt, mine, cl, List.of(), java.util.Set.of());
    }

    /** {@link #collect}, with {@code extra} cards counted in this zone and {@code skip} left out of it. */
    private static void collect(List<Placed> out, int zone, Player p, ZoneType zt, boolean mine, Collapse cl,
                                List<Card> extra, java.util.Set<Card> skip) {
        List<Card> cards = new ArrayList<>();
        if (p != null) {
            for (Card c : CombatOverlay.cardsIn(p, zt)) {
                if (c != null && c.getName() != null && !c.getName().isEmpty() && !skip.contains(c)) {
                    cards.add(c);
                }
            }
        }
        cards.addAll(extra);
        sortCanonical(cards, mine);
        if (cards.size() > MAX_CARDS) {
            cl.place(out, zone, cards, mine);
            return;
        }
        for (int i = 0; i < Math.min(cards.size(), MAX_CARDS); i++) {
            out.add(new Placed(cards.get(i), zone, i, mine, null));
        }
    }

    /** A card's identity and whole feature row: cards equal under it are interchangeable to the net. */
    private record RowKey(int idx, float[] f) {
        @Override
        public boolean equals(Object o) {
            return o instanceof RowKey k && k.idx == idx && java.util.Arrays.equals(k.f, f);
        }

        @Override
        public int hashCode() {
            return 31 * idx + java.util.Arrays.hashCode(f);
        }
    }

    /** One walk's collapsing (see the zone collapse above): what the slots weigh, and the members a slot stands for. */
    private static final class Collapse {
        final Game g;
        final int seat;
        float[] w;
        final Map<Integer, int[]> members = new HashMap<>();
        private java.util.Set<Integer> named;

        Collapse(Game g, int seat) {
            this.g = g;
            this.seat = seat;
        }

        /** {@code cards} (canonical order, more than MAX_CARDS) into slots: equal rows share one, first-seen order. */
        void place(List<Placed> out, int zone, List<Card> cards, boolean mine) {
            final Map<Integer, Integer> none = new HashMap<>();
            final List<List<Card>> groups = new ArrayList<>();
            final Map<RowKey, List<Card>> byKey = new HashMap<>();
            for (Card c : cards) {
                if (inRelation(c)) {
                    groups.add(List.of(c));
                    continue;
                }
                // a card in no relation reads no slot of another (placement features are relations' only), so its row
                // computed alone is the row the zone grid gives it
                final float[] f = features(new Placed(c, zone, 0, mine, null), seat, none, none, none, none, none);
                final List<Card> grp = byKey.computeIfAbsent(new RowKey(rowOf(c, mine), f), k -> {
                    final List<Card> l = new ArrayList<>();
                    groups.add(l);
                    return l;
                });
                grp.add(c);
            }
            if (w == null) {
                w = new float[NUM_ZONES * MAX_CARDS];
                java.util.Arrays.fill(w, 1f);
            }
            COLLAPSED_ZONES.increment();
            COLLAPSED_CARDS.add(cards.size());
            for (int i = 0; i < Math.min(groups.size(), MAX_CARDS); i++) {
                final List<Card> grp = groups.get(i);
                out.add(new Placed(grp.get(0), zone, i, mine, null));
                w[zone * MAX_CARDS + i] = grp.size();
                for (int k = 1; k < grp.size(); k++) {
                    members.putIfAbsent(grp.get(k).getId(), new int[]{zone, i});
                }
            }
        }

        private boolean inRelation(Card c) {
            if (hostCardId(c) >= 0 || hostPlayerSeat(c, g) >= 0 || exiledWithId(c) >= 0 || CombatOverlay.isMeanDrawn(c)) {
                return true;
            }
            if (named == null) {
                named = namedIds();
            }
            return named.contains(c.getId());
        }

        /** The cards something else names: hosts, exilers, what the stack aims at, combat's attackers and blockers. */
        private java.util.Set<Integer> namedIds() {
            final java.util.Set<Integer> s = new java.util.HashSet<>();
            for (Player p : g.getPlayers()) {
                for (Card c : CombatOverlay.cardsIn(p, ZoneType.Battlefield)) {
                    final int h = hostCardId(c);
                    if (h >= 0) {
                        s.add(h);
                    }
                }
                for (Card c : CombatOverlay.cardsIn(p, ZoneType.Exile)) {
                    final int e = exiledWithId(c);
                    if (e >= 0) {
                        s.add(e);
                    }
                }
            }
            s.addAll(stackTargets(g).values());
            final forge.game.combat.Combat combat = CombatOverlay.combatVisible() ? g.getCombat() : null;
            if (combat != null) {
                for (Card a : combat.getAttackers()) {
                    s.add(a.getId());
                    for (Card b : combat.getBlockers(a)) {
                        s.add(b.getId());
                    }
                }
            }
            return s;
        }
    }

    private static void collectStack(List<Placed> out, Game g, int me) {
        MagicStack ms = g.getStack();
        if (ms == null) {
            return;
        }
        List<Player> players = g.getPlayers();
        int i = 0;
        for (var si : ms) {
            Card host = si == null ? null : si.getSourceCard();
            if (host == null || host.getName() == null || host.getName().isEmpty()) {
                continue;
            }
            if (i >= MAX_CARDS) {
                break;
            }
            boolean mine = host.getController() != null
                    && players.indexOf(host.getController()) == me;
            out.add(new Placed(host, 3, i++, mine, si));   // a SEQUENCE: never sorted
        }
    }

    /** Card name -> its lower-case form: the sort key's first field, which the comparator used to rebuild per comparison. */
    private static final java.util.concurrent.ConcurrentHashMap<String, String> LOWER =
            new java.util.concurrent.ConcurrentHashMap<>();

    private record SortKey(Card card, String name, int tapped, int power, int toughness) {
    }

    private static final Comparator<SortKey> SORT_KEY_ORDER = Comparator.comparing(SortKey::name)
            .thenComparingInt(SortKey::tapped).thenComparingInt(SortKey::power).thenComparingInt(SortKey::toughness);

    /**
     * Canonical slot order: masked name (lower case), then tapped, then power, then toughness. Each card's key is built
     * ONCE and the keys sorted with the same stable sort and the same comparisons, so the order is exactly what sorting
     * the cards with a key-computing comparator gives -- without rebuilding a lower-cased string and re-reading the
     * overlay on every comparison. Power and toughness are ABSENT for non-creatures in Python's card JSON, so they sort
     * as 0 there and must here too: sorting a non-creature by its printed P/T would order the zone differently.
     */
    private static void sortCanonical(List<Card> cards, boolean mine) {
        final int n = cards.size();
        if (n < 2) {
            return;
        }
        final SortKey[] keys = new SortKey[n];
        for (int i = 0; i < n; i++) {
            final Card c = cards.get(i);
            final String name = LOWER.computeIfAbsent(maskedName(c, mine), k -> k.toLowerCase(Locale.ROOT));
            final boolean creature = c.isCreature();
            keys[i] = new SortKey(c, name, CombatOverlay.isTapped(c) ? 1 : 0,
                    creature ? CombatOverlay.power(c) : 0, creature ? CombatOverlay.toughness(c) : 0);
        }
        java.util.Arrays.sort(keys, SORT_KEY_ORDER);
        for (int i = 0; i < n; i++) {
            cards.set(i, keys[i].card());
        }
    }

    /** A placed card's matrix row: its name's, or the censored row the current overlay reads it as. */
    private static int rowOf(Card c, boolean mine) {
        final Integer censored = CombatOverlay.censoredRow(c);
        return censored != null ? censored : indexOf(maskedName(c, mine));
    }

    private static String maskedName(Card c, boolean mine) {
        String n = c.getName() == null ? "" : c.getName();
        return (!mine && c.isFaceDown()) ? FACE_DOWN_NAME : n;
    }

    private static int hostCardId(Card c) {
        try {
            final Integer moved = CombatOverlay.attachedOverride(c);
            if (moved != null) {
                return moved;                                // the overlay attached it (an Aura cast, an equip laid)
            }
            forge.game.GameEntity host = c.getEntityAttachedTo();
            if (host instanceof Card hc && CombatOverlay.isGone(hc) && !CombatOverlay.isGone(c)) {
                return -1;                                   // the overlay killed the host: the equipment stays, unattached
            }
            return (host instanceof Card) ? ((Card) host).getId() : -1;
        } catch (RuntimeException e) {
            Failures.fail("ZoneEncode.hostCardId", e);
            return -1;
        }
    }

    private static int hostPlayerSeat(Card c, Game g) {
        try {
            forge.game.GameEntity host = c.getEntityAttachedTo();
            return (host instanceof Card || host == null) ? -1 : g.getPlayers().indexOf(host);
        } catch (RuntimeException e) {
            Failures.fail("ZoneEncode.hostPlayerSeat", e);
            return -1;
        }
    }

    /**
     * {@code zone_feat}: (NUM_ZONES, MAX_CARDS, CARD_FEAT_DIM).
     *
     * <p>Slot meanings come from {@code data/encoder_layout.txt} and are checked by
     * {@link EncoderLayout}; the VALUES are checked against Python on live positions by
     * {@code tools/encoder_value_parity.py}. Every expression mirrors the one
     * {@code GameSession.cardJson} uses, because that JSON is what Python reads -- deriving a
     * value differently here would be a divergence with no symptom.
     *
     * <p>RARITY WAS REMOVED FROM THE LAYOUT (2026-09-04), which is why the keyword block now
     * starts at 27 rather than 32. It was filled from a process-global Python table whose value
     * depended on a hardcoded set list's ORDER, so it was not a function of the game state and
     * could not be ported -- Forge's Card.getRarity() is the rarity of the PRINTING IN PLAY, a
     * different quantity.
     */
    /**
     * Each player's untapped mana sources, computed once per zoneFeat call rather than once per creature: the scan
     * walks every permanent's mana abilities, and a board of creatures would repeat it for each of them.
     */
    private static final ThreadLocal<Map<Player, int[]>> SOURCES = ThreadLocal.withInitial(java.util.IdentityHashMap::new);

    /**
     * A slot holding a card that was hidden from us when its lookahead copy was made: the cards it could
     * have been, their probabilities, and each one's features in that zone, flat. {@code slot} is the flat zone-grid
     * slot (zone * MAX_CARDS + slot in zone).
     */
    /**
     * *** A SEAT ENCODED WITH ONLY WHAT ANOTHER SEAT KNOWS OF IT (a seat valued from another's view: CombatSolver.passValues, the bluffer's type rows). ***
     * While set, an encode from {@code seat} reads that seat's hidden cards as the encoding seat could not: the hand
     * slots its overlay marks drawn (CombatOverlay.withHiddenHand) are each the mean over {@code hidden}, the reader's
     * estimate of that seat's unseen cards, and its own library zone is {@code library}, the same estimate in whole
     * cards. Without it the encode would read that seat's real hand and its true remaining deck: information the
     * reading seat does not have.
     */
    record TheirView(int seat, Map<String, Double> hidden, Map<String, Integer> library) {
    }

    static final ThreadLocal<TheirView> THEIR_VIEW = new ThreadLocal<>();

    record MeanDraw(int slot, int[] idx, float[] p, float[] feat) {
    }

    /**
     * The hand slots a combat overlay fills with a card DRAWN in its hypothetical (CombatOverlay.meanDrawn), each as the
     * mean over our library as it stands: its composition is ours to know, its order is not. Null when there are none.
     */
    private static List<MeanDraw> overlayDraws(Game g, int perspSeat) {
        final java.util.Set<Integer> ids = CombatOverlay.meanDrawnIds();
        final java.util.Set<Integer> stashed = CombatOverlay.meanStashedIds();
        if (ids.isEmpty() && stashed.isEmpty()) {
            return null;
        }
        final List<Player> ps = g.getPlayers();
        final Player me = perspSeat >= 0 && perspSeat < ps.size() ? ps.get(perspSeat) : null;
        if (me == null) {
            return null;
        }
        final TheirView view = THEIR_VIEW.get();
        final Map<String, ? extends Number> lib;
        if (view != null && view.seat() == perspSeat) {
            lib = view.hidden();                         // their hidden cards as WE estimate them, not their library
        } else {
            final Map<String, Integer> own = new HashMap<>();
            for (Card c : me.getCardsIn(ZoneType.Library)) {
                if (c.getName() != null && !c.getName().isEmpty()) {
                    own.merge(c.getName().toLowerCase(Locale.ROOT), 1, Integer::sum);
                }
            }
            lib = own;
        }
        List<MeanDraw> out = null;
        Cands cs = null;
        Cands ss = null;
        Cands cc = null;
        final java.util.Set<Integer> creatureIds = CombatOverlay.meanCreatureIds();
        for (Placed pl : placedWalk(g, perspSeat)) {
            if (pl.zone == 0 && stashed.contains(pl.card.getId())) {
                // an opponent's card stashed for us: the mean over their hidden cards as we estimate them
                // (CombatOverlay.meanStashed), never the card the placeholder is
                if (ss == null) {
                    ss = candidates(g, CombatOverlay.stashFrom(), pl, perspSeat, new HashMap<>());
                    if (ss == null) {
                        continue;
                    }
                }
                if (out == null) {
                    out = new ArrayList<>();
                }
                out.add(new MeanDraw(pl.zone * MAX_CARDS + pl.slot, ss.idx(), ss.p(), ss.feat()));
                MEAN_DRAW_SLOTS.incrementAndGet();
                continue;
            }
            if (pl.zone != 0 || !ids.contains(pl.card.getId())) {
                continue;
            }
            if (!creatureIds.isEmpty() && creatureIds.contains(pl.card.getId())) {
                // a creature card dug for: the mean over the creature cards of the same source
                if (cc == null) {
                    final Map<String, Double> cl = new HashMap<>();
                    final java.util.Set<String> creatures = new java.util.HashSet<>();
                    for (Player p : g.getPlayers()) {
                        for (Card c : p.getCardsIn(ZoneType.Library)) {
                            if (c.getName() != null && c.isCreature()) {
                                creatures.add(c.getName().toLowerCase(Locale.ROOT));
                            }
                        }
                    }
                    for (Map.Entry<String, ? extends Number> e : lib.entrySet()) {
                        if (creatures.contains(e.getKey())) {
                            cl.put(e.getKey(), e.getValue().doubleValue());
                        }
                    }
                    cc = cl.isEmpty() ? null : candidates(g, cl, pl, perspSeat, new HashMap<>());
                    if (cc == null) {
                        return null;
                    }
                }
                if (out == null) {
                    out = new ArrayList<>();
                }
                out.add(new MeanDraw(pl.zone * MAX_CARDS + pl.slot, cc.idx(), cc.p(), cc.feat()));
                MEAN_DRAW_SLOTS.incrementAndGet();
                continue;
            }
            if (cs == null) {
                final long tc = PROF ? System.nanoTime() : 0L;
                cs = candidates(g, lib, pl, perspSeat, new HashMap<>());
                if (PROF) {
                    CAND_NS.addAndGet(System.nanoTime() - tc);
                    CAND_CALLS.incrementAndGet();
                }
                if (cs == null) {
                    return null;
                }
            }
            if (out == null) {
                out = new ArrayList<>();
            }
            out.add(new MeanDraw(pl.zone * MAX_CARDS + pl.slot, cs.idx(), cs.p(), cs.feat()));
            MEAN_DRAW_SLOTS.incrementAndGet();
        }
        return out;
    }

    /** Candidates of one hidden source, as they would sit in one zone: indices, probabilities, features. */
    private record Cands(int[] idx, float[] p, float[] feat) {
    }

    /** The heaviest {@code cap} names of a source's distribution, probabilities renormalised over them. */
    private static List<Map.Entry<String, Double>> topSource(Map<String, ? extends Number> dist, int cap) {
        final List<Map.Entry<String, Double>> es = new ArrayList<>();
        for (Map.Entry<String, ? extends Number> e : dist.entrySet()) {
            final double v = e.getValue().doubleValue();
            if (v > 0 && indexOf(e.getKey()) != padIdx) {
                es.add(Map.entry(e.getKey(), v));
            }
        }
        es.sort((a, b) -> b.getValue().compareTo(a.getValue()) != 0 ? b.getValue().compareTo(a.getValue())
                : a.getKey().compareTo(b.getKey()));
        return es.size() > cap ? new ArrayList<>(es.subList(0, cap)) : es;
    }

    static final java.util.concurrent.atomic.AtomicLong MEAN_DRAW_SLOTS = new java.util.concurrent.atomic.AtomicLong();
    /** Measurement (-Daz.trace=readprof): time building mean-card candidate lists, and how many were built. */
    static final boolean PROF = !AzFlags.tracePath("readprof").isEmpty();
    static final java.util.concurrent.atomic.AtomicLong CAND_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAND_CALLS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The slots of this state that hold cards hidden from us when its lookahead copy was made -- drawn, milled,
     * discarded, revealed or put onto the battlefield inside the copy -- each as the mean over its source, or null.
     * Our cards come from our library's known composition; the opponent's from the estimate of their hidden cards.
     * Tokens were never hidden, and the stack keeps its engine order, so both are left as they are. Call after
     * zoneFeat.
     */
    static List<MeanDraw> meanDraws(Game g, int perspSeat) {
        final Determinization.DrawInfo di = Determinization.DRAWS.get(g);
        if (di == null) {
            return overlayDraws(g, perspSeat);
        }
        List<MeanDraw> out = overlayDraws(g, perspSeat);
        final Map<Integer, Integer> none = new HashMap<>();
        for (Placed pl : placedWalk(g, perspSeat)) {
            if (pl.zone == 3 || pl.card.isToken() || di.knownIds().contains(pl.card.getId())) {
                continue;
            }
            final boolean ours = pl.card.getOwner() != null && pl.card.getOwner().getId() == di.meId();
            final String key = (ours ? "me|" : "opp|") + pl.zone;
            Cands cs = (Cands) di.cache().get(key);
            if (cs == null) {
                final long tc = PROF ? System.nanoTime() : 0L;
                cs = candidates(g, ours ? di.library() : di.oppHidden(), pl, perspSeat, none);
                if (PROF) {
                    CAND_NS.addAndGet(System.nanoTime() - tc);
                    CAND_CALLS.incrementAndGet();
                }
                if (cs == null) {
                    continue;
                }
                di.cache().put(key, cs);
            }
            if (out == null) {
                out = new ArrayList<>();
            }
            out.add(new MeanDraw(pl.zone * MAX_CARDS + pl.slot, cs.idx(), cs.p(), cs.feat()));
            MEAN_DRAW_SLOTS.incrementAndGet();
        }
        return out;
    }

    /**
     * One source's candidates as they would sit where {@code pl} sits. Features come from a real card of that name in
     * the copy when there is one (a library or hand card), else from the revealed card itself -- features describe
     * the card's state in its zone, which for a card that just arrived there is close to its name's.
     */
    private static Cands candidates(Game g, Map<String, ? extends Number> dist, Placed pl, int perspSeat,
                                    Map<Integer, Integer> none) {
        final List<Map.Entry<String, Double>> es = topSource(dist, MAX_LIB_CARDS);
        if (es.isEmpty()) {
            return null;
        }
        final Map<String, Card> rep = new HashMap<>();
        for (Player p : g.getPlayers()) {
            for (ZoneType z : new ZoneType[]{ZoneType.Library, ZoneType.Hand}) {
                for (Card c : p.getCardsIn(z)) {
                    if (c.getName() != null && !c.getName().isEmpty()) {
                        rep.putIfAbsent(c.getName().toLowerCase(Locale.ROOT), c);
                    }
                }
            }
        }
        double total = 0;
        for (Map.Entry<String, Double> e : es) {
            total += e.getValue();
        }
        final int n = es.size();
        final int[] idx = new int[n];
        final float[] p = new float[n];
        final float[] feat = new float[n * CARD_FEAT_DIM];
        for (int k = 0; k < n; k++) {
            final String nm = es.get(k).getKey();
            idx[k] = indexOf(nm);
            p[k] = (float) (es.get(k).getValue() / total);
            final Card src = rep.getOrDefault(nm, pl.card);
            final float[] f = features(new Placed(src, pl.zone, pl.slot, pl.mine, null), perspSeat,
                    none, none, none, none, none);
            System.arraycopy(f, 0, feat, k * CARD_FEAT_DIM, CARD_FEAT_DIM);
        }
        return new Cands(idx, p, feat);
    }

    /** Where the save columns (Saves.NAMES) begin in a card's feature row. */
    static final int SAVES_AT = java.util.Arrays.asList(EncoderLayout.CARD_FEAT_SLOTS).indexOf(Saves.NAMES[0]);

    /** The bloodthirst_on column. */
    static final int BLOODTHIRST_AT = java.util.Arrays.asList(EncoderLayout.CARD_FEAT_SLOTS).indexOf("bloodthirst_on");

    /** The kw_ward column; ward_mana, ward_life and kw_prowess follow it. */
    static final int WARD_AT = java.util.Arrays.asList(EncoderLayout.CARD_FEAT_SLOTS).indexOf("kw_ward");

    /**
     * Ward and prowess from the card's LIVE keyword list, so a granted one counts as a printed one does (the card vector
     * carries only the printed keywords). Ward's cost: its mana value and the life it asks, each /10; with two wards, the
     * larger of each. A ward whose cost is neither (a discard) is the flag alone.
     */
    private static void wardProwess(Card c, float[] f) {
        int mana = 0;
        int life = 0;
        boolean ward = false;
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            if (k.getKeyword() == forge.game.keyword.Keyword.WARD
                    && !CombatOverlay.lostKeyword(c, forge.game.keyword.Keyword.WARD)) {
                ward = true;
                final String orig = k.getOriginal();
                final int at = orig.indexOf(':');
                if (at < 0) {
                    continue;
                }
                final forge.game.cost.Cost cost = new forge.game.cost.Cost(orig.substring(at + 1), false);
                if (cost.getTotalMana() != null) {
                    mana = Math.max(mana, cost.getTotalMana().getCMC());
                }
                for (forge.game.cost.CostPart part : cost.getCostParts()) {
                    if (part instanceof forge.game.cost.CostPayLife pl) {
                        final Integer n = pl.convertAmount();
                        if (n != null) {
                            life = Math.max(life, n);
                        }
                    }
                }
            }
        }
        f[WARD_AT] = ward ? 1f : 0f;
        f[WARD_AT + 1] = mana / 10f;
        f[WARD_AT + 2] = life / 10f;
        f[WARD_AT + 3] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.PROWESS) ? 1f : 0f;
    }

    /** The shared feature row of an empty slot. Read-only by contract: nothing may write into a zoneFeat row. */
    private static final float[] ZERO_FEAT_ROW = new float[CARD_FEAT_DIM];

    /** Whether {@code row} is the shared row of an empty slot (all zeros by contract). */
    static boolean isZeroRow(float[] row) {
        return row == ZERO_FEAT_ROW;
    }

    /** Every row computed in full: the combat overlay's board, and the kept layout's audit. */
    static float[][][] zoneFeat(Game g, int perspSeat) {
        SOURCES.get().clear();
        Saves.reset();
        // Empty slots share one all-zero row: every consumer only reads these rows (flattening, candidate lookup).
        float[][][] out = new float[NUM_ZONES][MAX_CARDS][];
        for (float[][] zone : out) {
            java.util.Arrays.fill(zone, ZERO_FEAT_ROW);
        }
        List<Placed> placed = placedWalk(g, perspSeat);

        Map<Integer, Integer> slotOf = new HashMap<>();
        Map<Integer, Integer> zoneOf = new HashMap<>();
        Map<Integer, Integer> controller = new HashMap<>();
        for (Placed pl : placed) {
            // RELATIVE seats (0 = me, 1 = them), as ZONE_SEAT is, for stack items too; and the FIRST placement wins, so
            // a permanent whose ability is on the stack keeps its battlefield slot rather than the stack's.
            int id = pl.card.getId();
            slotOf.putIfAbsent(id, pl.slot);
            zoneOf.putIfAbsent(id, pl.zone);
            int seat = ZONE_SEAT[pl.zone];
            controller.putIfAbsent(id, seat < 0 ? (pl.mine ? 0 : 1) : seat);
        }

        // Attachment counts, over BATTLEFIELDS ONLY -- an aura attaches from play.
        Map<Integer, Integer> nHere = new HashMap<>();
        Map<Integer, Integer> nHostile = new HashMap<>();
        for (Placed pl : placed) {
            if (pl.zone != 1 && pl.zone != 2) {
                continue;
            }
            int host = hostCardId(pl.card);
            if (host < 0) {
                continue;
            }
            nHere.merge(host, 1, Integer::sum);
            int seat = ZONE_SEAT[pl.zone];
            if (controller.getOrDefault(host, seat) != seat) {
                nHostile.merge(host, 1, Integer::sum);
            }
        }

        for (Placed pl : placed) {
            out[pl.zone][pl.slot] = features(pl, perspSeat, slotOf, zoneOf, controller, nHere, nHostile);
        }
        return out;
    }

    private static float[] features(Placed pl, int perspSeat, Map<Integer, Integer> slotOf,
                                    Map<Integer, Integer> zoneOf, Map<Integer, Integer> controller,
                                    Map<Integer, Integer> nHere, Map<Integer, Integer> nHostile) {
        float[] f = new float[CARD_FEAT_DIM];
        Card c = pl.card;
        Game g = c.getGame();
        boolean creature = c.isCreature();

        f[0] = CombatOverlay.isTapped(c) ? 1f : 0f;
        if (creature) {
            // Under a CombatOverlay the state is AFTER combat: no combat, attacks are over for the
            // turn, and a card that left the battlefield can neither attack nor block.
            final boolean post = !CombatOverlay.combatVisible();
            final boolean gone = CombatOverlay.isGone(c);
            Combat combat = (g == null || post) ? null : g.getCombat();
            boolean attacking = combat != null && c.isAttacking();
            boolean blocking = combat != null && combat.isBlocking(c);
            boolean canAttack = false;
            boolean canBlock = false;
            // a creature pinned by a pre-combat aura the overlay laid (Pacifism) is live on the board, and only the
            // overlay knows it can neither attack nor block: the live card would read free
            if (CombatOverlay.isPinned(c)) {
                // neither
            } else if (!post) {
                try { canAttack = CombatUtil.canAttack(c); } catch (Exception ignored) { Failures.fail("ZoneEncode.canAttack", ignored); }
                try { canBlock = CombatUtil.canBlock(c); } catch (Exception ignored) { Failures.fail("ZoneEncode.canBlock", ignored); }
            } else if (gone) {
                // CombatUtil.canBlock does not look at the zone: a creature card in a graveyard
                // reads true unless it can never block (measured by the overlay parity probe).
                canBlock = !c.hasKeyword("CARDNAME can't block.")
                        && !c.hasKeyword("CARDNAME can't attack or block.");
            } else if (!CombatOverlay.isTapped(c)) {
                try { canBlock = CombatOverlay.canBlockLive(c); } catch (Exception ignored) { Failures.fail("ZoneEncode.canBlockLive", ignored); }
            }

            f[1] = CombatOverlay.power(c) / 10f;
            f[2] = CombatOverlay.toughness(c) / 10f;
            f[3] = 1f;
            f[4] = canAttack ? 1f : 0f;
            f[5] = canBlock ? 1f : 0f;
            f[6] = CombatOverlay.damage(c) / 10f;
            f[7] = attacking ? 1f : 0f;
            f[8] = blocking ? 1f : 0f;
            f[9] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.FLYING) ? 1f : 0f;
            f[10] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.REACH) ? 1f : 0f;
            f[11] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.FIRST_STRIKE) ? 1f : 0f;
            int blockedBy = 0;
            int bp = 0;
            int bt = 0;
            if (attacking) {
                forge.game.card.CardCollection blockers = combat.getBlockers(c);
                if (blockers != null) {
                    blockedBy = blockers.size();
                    for (Card b : blockers) {
                        bp += b.getNetPower();
                        bt += Math.max(0, b.getNetToughness() - b.getDamage());     // toughness LEFT
                    }
                }
            }
            f[12] = blockedBy / 10f;
            f[13] = bp / 10f;
            f[14] = bt / 10f;
            if (attacking) {
                try {
                    f[52] = combat.getDefenderByAttacker(c) instanceof Card ? 1f : 0f;   // a planeswalker, not a player
                    f[53] = combat.isBlocked(c) ? 1f : 0f;          // stays true after its blocker is removed
                } catch (RuntimeException ignored) {
                    Failures.fail("ZoneEncode.combatState", ignored);
                    // combat mid-transition
                }
            }
        }
        placementFeatures(pl, perspSeat, slotOf, zoneOf, controller, nHere, nHostile, f);

        f[22] = (creature && !CombatOverlay.isGone(c) ? c.getNumAllCounters() + CombatOverlay.addedCounters(c) : 0) / 5f;

        if (creature) {
            f[27] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.DEATHTOUCH) ? 1f : 0f;
            f[28] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.TRAMPLE) ? 1f : 0f;
            f[29] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.VIGILANCE) ? 1f : 0f;
            f[30] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.MENACE) ? 1f : 0f;
            f[31] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.LIFELINK) ? 1f : 0f;
            f[32] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.INDESTRUCTIBLE) ? 1f : 0f;
            f[33] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.HEXPROOF) ? 1f : 0f;
            f[34] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.PROTECTION) ? 1f : 0f;
            // *** THE FOUR THAT ACTUALLY EXIST IN THIS FORMAT. ***
            // Measured on 2.4M rows: deathtouch, first strike, menace, lifelink, indestructible,
            // hexproof and protection fire ZERO times in 124M non-zeros -- M19 welcome decks
            // contain none of them -- while the keywords that change positions here had no slot.
            // PRINTED keywords already survive through the 414-d card identity vector, so what a
            // slot buys is the GRANTED case, which identity cannot express.
            f[35] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.HASTE) ? 1f : 0f;
            f[36] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.DEFENDER) ? 1f : 0f;
            f[37] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.DOUBLE_STRIKE) ? 1f : 0f;
            // *** SLEEP. *** It applies "doesn't untap during your next untap step" as a HIDDEN
            // keyword to every creature its target controls -- the most position-changing card in
            // the pool, and before this a board tapped down by it was byte-identical to one that
            // will untap normally. Forge stores it as a hidden keyword string rather than a
            // Keyword enum constant, so it is matched textually; `hasKeyword(String)` covers both
            // the visible and hidden lists.
            f[38] = cantUntap(c) ? 1f : 0f;
            // *** can_attack CONFLATES THREE DIFFERENT ZEROS. *** It is phase-relative, so
            // off-turn and after the declare-attackers step it reads 0 whether the
            // creature is summoning-sick, tapped, or simply out of window. Whether a creature will
            // be able to attack NEXT turn is a property of the board; whether it can right now is a
            // property of the moment, and only the first survives a phase change.
            // A card that changes zones is a NEW object whose sickness flag starts true, so a
            // creature that just died reads sick in its graveyard (the overlay parity probe
            // catches post-combat states that differ here).
            final boolean sick = CombatOverlay.isGone(c)
                    ? !CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.HASTE) : c.isSick();
            f[39] = (sick && c.isCreature()) ? 1f : 0f;
        }
        extraFeatures(pl, c, creature, f);
        return f;
    }

    /**
     * The features that come from the placement, not from the card's own state: mine (15), the attachment block (16-21)
     * and the exile block (23-26), which read other cards' slots, zones and controllers. Every one of them is written
     * (zero where it does not apply), so a kept row can take them fresh at every encode.
     */
    private static void placementFeatures(Placed pl, int perspSeat, Map<Integer, Integer> slotOf, Map<Integer, Integer> zoneOf,
                                          Map<Integer, Integer> controller, Map<Integer, Integer> nHere,
                                          Map<Integer, Integer> nHostile, float[] f) {
        final Card c = pl.card;
        final Game g = c.getGame();
        java.util.Arrays.fill(f, 15, 22, 0f);
        java.util.Arrays.fill(f, 23, 27, 0f);
        f[15] = pl.mine ? 1f : 0f;

        int seat = ZONE_SEAT[pl.zone] < 0
                ? (pl.mine ? perspSeat : 1 - perspSeat) : ZONE_SEAT[pl.zone];

        if (pl.zone == 1 || pl.zone == 2) {
            int host = hostCardId(c);
            int hostPlayer = hostPlayerSeat(c, g);
            boolean onCard = host >= 0;
            boolean onPlayer = !onCard && hostPlayer >= 0;
            boolean hostile;
            int hostSlot;
            if (onCard) {
                hostile = controller.getOrDefault(host, seat) != seat;
                hostSlot = slotOf.getOrDefault(host, -1);
            } else if (onPlayer) {
                hostile = hostPlayer != seat;
                hostSlot = -1;
            } else {
                hostile = false;
                hostSlot = -1;
            }
            f[16] = (onCard || onPlayer) ? 1f : 0f;
            f[17] = hostile ? 1f : 0f;
            f[18] = (hostSlot >= 0 ? hostSlot : 0) / (float) MAX_CARDS;
            f[19] = (onPlayer && !onCard) ? 1f : 0f;
            f[20] = nHere.getOrDefault(c.getId(), 0) / 5f;
            f[21] = nHostile.getOrDefault(c.getId(), 0) / 5f;
        }

        if (pl.zone == 6 || pl.zone == 7) {
            int ex = -1;
            try {
                Card by = c.getExiledWith();
                if (by != null) {
                    ex = by.getId();
                }
            } catch (RuntimeException ignored) { Failures.fail("ZoneEncode.placementFeatures", ignored); }
            if (ex >= 0) {
                f[23] = 1f;
                f[24] = slotOf.getOrDefault(ex, 0) / (float) MAX_CARDS;
                f[25] = zoneOf.getOrDefault(ex, 0) / (float) NUM_ZONES;
                f[26] = controller.getOrDefault(ex, seat) == seat ? 1f : 0f;
            }
        }

    }

    /** The appended live slots 40..63 (mtg_az.encoding.CARD_FEAT_LIVE_EXTRA); combat's 52/53 are filled above. */
    private static void extraFeatures(Placed pl, Card c, boolean creature, float[] f) {
        final boolean gone = CombatOverlay.isGone(c);
        final boolean inPlay = !gone && (pl.zone == 1 || pl.zone == 2);
        try {
            if (creature && inPlay) {
                f[40] = c.getTempPowerBoost() / 10f;
                f[41] = c.getTempToughnessBoost() / 10f;
                f[43] = c.getShieldCount() > 0 ? 1f : 0f;
                final Player ctl = c.getController();
                if (ctl != null && RaceFeatures.hasManaActivatedPumpOrRegen(c)) {
                    final int[] kept = UntappedSources.kept(ctl);   // maintained; else this encode's walk
                    final int[] src = kept != null ? kept : SOURCES.get().computeIfAbsent(ctl, RaceFeatures::untappedSources);
                    f[42] = RaceFeatures.pumpNow(c, src) / 10f;
                    f[44] = RaceFeatures.regenNow(c, src) ? 1f : 0f;
                }
                Saves.fill(c, f, SAVES_AT);
                nextTurnAndThisTurn(c, f);
            }
            if (creature) {
                f[45] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.INTIMIDATE) ? 1f : 0f;
                f[46] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.FEAR) ? 1f : 0f;
                f[47] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.LANDWALK) ? 1f : 0f;
                f[48] = (c.hasKeyword("Unblockable") || c.hasKeyword("CARDNAME can't be blocked.")) ? 1f : 0f;
                f[49] = CombatOverlay.hasKeyword(c, forge.game.keyword.Keyword.SHROUD) ? 1f : 0f;
                f[50] = (c.hasKeyword("CARDNAME can't block.") || c.hasKeyword("CARDNAME can't attack or block.")
                        || c.hasKeyword("CARDNAME can't block creatures.")) ? 1f : 0f;
            }
            if (c.isPlaneswalker() && !gone) {
                f[51] = CombatOverlay.loyalty(c) / 10f;
            }
            if (pl.zone == 3) {
                f[54] = pl.slot / 10f;                           // 0 = the top of the stack
                if (pl.si != null && pl.si.getSpellAbility() != null) {
                    f[55] = pl.si.getSpellAbility().isActivatedAbility() ? 1f : 0f;
                    f[56] = pl.si.getSpellAbility().isTrigger() ? 1f : 0f;
                }
            }
            // a bloodthirst card that has not entered yet: would its counters be on? (in hand or on the stack only; a
            // card the overlay casts sits in a battlefield zone and has its counters already)
            if ((pl.zone == 0 || pl.zone == 3) && Bloodthirst.isBloodthirst(c) && c.getController() != null) {
                final boolean on = CombatOverlay.bloodthirstOn(c.getController());
                f[BLOODTHIRST_AT] = on ? 1f : 0f;
                (on ? Bloodthirst.FEATURE_ON : Bloodthirst.FEATURE_OFF).incrementAndGet();
            }
            if (!gone) {
                f[57] = (c.getCounters(forge.game.card.CounterEnumType.P1P1) + CombatOverlay.addedCounters(c)) / 5f;
                f[58] = c.getCounters(forge.game.card.CounterEnumType.M1M1) / 5f;
                wardProwess(c, f);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("ZoneEncode.extraFeatures", ignored);
            // a card mid-transition: the extra slots read as nothing
        }
    }

    /**
     * Slots 59..63, on a creature in play.
     *
     * <p>attack_prevented / block_prevented ask Forge whether the creature could attack / block on a LATER turn, so
     * tapped, sick and out-of-phase do not count and what remains is a lasting restriction (a Pacifism, a static). An
     * aura that lands on such a creature is visible on the creature, not only on the aura.
     *
     * <p>eot_effect_*: Forge keys every power/toughness boost by (timestamp, static ability id), and an effect's pump
     * is registered under id 0 while a static's boost carries its ability's id. Only the id-0 part ends with the turn;
     * eot_power_boost (slot 40) sums both, so a lord's +1/+1 reads there as if it ended. Keywords are keyed the same
     * way, so eot_keyword is a keyword granted by an effect. Both sit on the creature that was pumped, which is how a
     * board after a spent pump spell can read as worse than one where the spell is still in hand. An effect that
     * outlasts the turn (a permanent grant, an animated land) is keyed the same way and reads here too.
     */
    private static void nextTurnAndThisTurn(Card c, float[] f) {
        final Player ctl = c.getController();
        if (ctl != null) {
            final boolean canAttack = LiveMemo.get(c, LiveMemo.ATTACK_LATER, () -> {
                for (Player opp : ctl.getOpponents()) {
                    if (forge.game.combat.CombatUtil.canAttackNextTurn(c, opp)) {
                        return true;
                    }
                }
                return false;
            });
            f[59] = canAttack && !CombatOverlay.isPinned(c) ? 0f : 1f;
        }
        f[60] = !CombatOverlay.isPinned(c)
                && LiveMemo.get(c, LiveMemo.BLOCK_LATER, () -> forge.game.combat.CombatUtil.canBlock(c, true)) ? 0f : 1f;
        // the table copy only when a boost exists: most creatures carry none
        if (c.getTempPowerBoost() != 0 || c.getTempToughnessBoost() != 0) {
            int p = 0;
            int t = 0;
            for (java.util.Map.Entry<Long, org.apache.commons.lang3.tuple.Pair<Integer, Integer>> e
                    : c.getPTBoostTable().column(0L).entrySet()) {
                p += e.getValue().getLeft();
                t += e.getValue().getRight();
            }
            f[61] = p / 10f;
            f[62] = t / 10f;
        }
        final com.google.common.collect.Table<Long, Long, forge.game.keyword.KeywordsChange> kws = c.getChangedCardKeywords();
        if (!kws.isEmpty()) {
            for (forge.game.keyword.KeywordsChange kc : kws.column(0L).values()) {
                if (!kc.getKeywords().isEmpty()) {
                    f[63] = 1f;
                    break;
                }
            }
        }
    }

    /**
     * {@code zone_idx}: (NUM_ZONES, MAX_CARDS) embedding rows, padded.
     *
     * <p>Zone order is Python's, and it is the wire format:
     * 0 my hand, 1 my battlefield, 2 opp battlefield, 3 stack, 4 my graveyard, 5 opp graveyard,
     * 6 my exile, 7 opp exile.
     */
    static int[][] zoneIdx(Game g, int perspSeat) {
        // the placement's slots in the grid; the stack keeps engine order
        final int[][] out = new int[NUM_ZONES][MAX_CARDS];
        for (final int[] row : out) {
            java.util.Arrays.fill(row, padIdx);
        }
        for (final Placed pl : placedWalk(g, perspSeat)) {
            out[pl.zone()][pl.slot()] = rowOf(pl.card(), pl.mine());
        }
        return out;
    }

    // ------------------------------------------------------------------ library zones

    /**
     * Library zones: 0 my library, 1 the opponent's unseen pool, and under -Daz.handzone (the constructed profile) 2 the
     * opponent's estimated HAND. The hand zone changes the net's shape (lib_query), so a net is loaded only into the
     * profile it was trained in (Net refuses a mismatch).
     *
     * <p>*** FIXED PER JVM, EXCEPT IN AN APP THAT HOSTS TWO PILOTS. *** The library layout is read once from the flags;
     * only {@link #setLayout} changes it, which AppProfile calls between games when Forge's app switches to the other
     * pilot. Everything sized from it is sized per agent, per net or per call, and only the active profile's nets run,
     * so a switch is never seen mid-game. Training and evaluation never call setLayout.
     */
    static volatile boolean HAND_ZONE = Pilot.flag("handzone");
    /**
     * -Daz.topzones: three more library zones after the others, holding what a seat KNOWS of a library's top: its own
     * next draw, its own other known top cards, and the opponent's top card when it is revealed to it. The order the
     * GPU forward cannot carry as a per-card feature (library features are zero there by construction) is carried by
     * which zone a card is in; the next draw is the one that decides a fetch or a shuffle.
     */
    static volatile boolean TOP_ZONES = Pilot.flag("topzones");
    static volatile int TOP_ZONE0 = HAND_ZONE ? 3 : 2;
    static volatile int NUM_LIB_ZONES = TOP_ZONE0 + (TOP_ZONES ? 3 : 0);
    static final int MAX_LIB_CARDS = 60;

    /** The library layout of the pilot about to play (AppProfile); never called by training or evaluation. */
    static synchronized void setLayout(boolean handZone, boolean topZones) {
        HAND_ZONE = handZone;
        TOP_ZONES = topZones;
        TOP_ZONE0 = handZone ? 3 : 2;
        NUM_LIB_ZONES = TOP_ZONE0 + (topZones ? 3 : 0);
        HAND_TAIL_SLOT = handZone ? 2 * MAX_LIB_CARDS + MAX_LIB_CARDS - 1 : -1;
    }

    /**
     * What one seat knows of the libraries' tops, as global card rows: its next draw (-1 = unknown), its further known
     * top cards in order, and the opponent's revealed top card (-1 = none). Read from the LIVE game at a decision and
     * reused for every lookahead copy encoded for it: a copy's library may be shuffled or redealt, and the knowledge is
     * the seat's, not the copy's.
     */
    record TopKnown(int myNext, int[] myRest, int theirTop) {
        static final TopKnown NONE = new TopKnown(-1, new int[0], -1);

        /** {@code knownTop}: how many of its own library's top cards the seat knows (GameSession.knownLibraryTop). */
        static TopKnown of(Game g, int seat, int knownTop) {
            final List<Player> ps = g.getPlayers();
            if (seat < 0 || seat >= ps.size() || ps.size() != 2) {
                return NONE;
            }
            final Player me = ps.get(seat);
            final Player op = ps.get(1 - seat);
            return ofTop(me, op, knownTop);
        }

        /** the same, reading only the top cards it uses (Zone.azCardAt), never the whole library. */
        private static TopKnown ofTop(Player me, Player op, int knownTop) {
            final forge.game.zone.Zone lib = me.getZone(ZoneType.Library);
            final int size = lib.size();
            int k = Math.min(knownTop, size);
            if (k == 0 && size > 0 && lib.azCardAt(0).mayPlayerLook(me)) {
                k = 1;
            }
            final int next = k >= 1 ? indexOf(lib.azCardAt(0).getName()) : -1;
            final int[] rest = new int[Math.max(0, Math.min(k - 1, MAX_LIB_CARDS))];
            for (int i = 0; i < rest.length; i++) {
                rest[i] = indexOf(lib.azCardAt(i + 1).getName());
            }
            final Card theirTop = op.getZone(ZoneType.Library).azTopCard();
            final int top = theirTop != null && theirTop.mayPlayerLook(me) ? indexOf(theirTop.getName()) : -1;
            return new TopKnown(next, rest, top);
        }
    }

    /**
     * (NUM_LIB_ZONES, MAX_LIB_CARDS) card rows for what each player has left unseen.
     *
     * <p>Zone 0 = MY remaining library, exactly: deck minus hand, battlefield, graveyard and
     * face-up exile. Zone 1 = the OPPONENT'S unseen pool: deck minus battlefield, graveyard and
     * face-up exile -- their HAND is deliberately not subtracted, because from this seat a card in
     * their hand and a card in their library are the same unknown.
     *
     * <p>*** FACE-DOWN CARDS ARE NOT SUBTRACTED, FOR EITHER PLAYER. ***
     * A face-down exiled card (morph, "exile face down until", suspend under a cover) has a name
     * the ENGINE knows and the players do not. Subtracting it would be reasoning from information
     * no player has, and on the opponent's side it is a straight leak into anything that consumes
     * this. Note this test is {@code isFaceDown()} alone -- NOT the perspective-dependent
     * {@code !mine && isFaceDown()} used for zone masking above. The masking question is "may I see
     * this card's identity"; this one is "is this card's identity public", and the second is
     * symmetric. Python states the same rule at `face_up_cards`: "for BOTH players: symmetric, and
     * never dependent on whose card it is."
     *
     * <p>*** THE FEATURE BLOCK FOR THESE ZONES IS ALL ZEROS, and that is the definition rather than
     * an omission. *** `library_to_tensors` pads every library slot with
     * {@code torch.zeros(MAX_LIB_CARDS, CARD_FEAT_DIM)}: a card nobody can see has no observable
     * state, so only its identity is encoded. Callers therefore pass a zero array rather than
     * calling any feature builder, and {@link Net} memoises these slots on (identity, zeros) --
     * which is why the library is nearly free to re-encode between decisions.
     *
     * <p>ORDER IS CANONICAL (by name, then by row), NOT Python's. Python emits Counter insertion
     * order, i.e. whatever order the decklist parsed in. Both are arbitrary and the zone is
     * ATTENTION-POOLED, so any permutation gives the same pooled vector -- the order is only
     * observable through truncation at MAX_LIB_CARDS. A 40-card limited deck never reaches it; a
     * 60-card constructed deck does, and there the two would select different cards. The parity
     * harness therefore compares these zones as MULTISETS and separately reports truncation.
     */
    static final java.util.concurrent.atomic.AtomicLong MEAN_ZONES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong MEAN_TAILS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The opponent library zone's LAST slot when it holds the tail: the global rows of the cards past the
     * first 59 and their probabilities within the tail, fp16-exact (the corpus records them; the trainer rebuilds the
     * slot from the same numbers). The slot's weight -- the tail's total mass -- is its ordinary weight.
     */
    record Tail(int[] rows, float[] p) {
    }

    /**
     * A library grid built by {@link #libIdx} and what it was built from, returned together: per slot h = w - 1 of its
     * weight (fp32 weight 1 + h; null: every slot one copy), the opponent pool's tail and the hand zone's tail (null: no
     * tail, every card has its own slot; the hand tail only under -Daz.handzone), and the opponent's estimated unseen
     * cards (name -> expected copies; null under the oracle view) that AltAnswers.breadth reads for the decision the
     * grid encodes. A grid the solver reuses across one declaration's outcomes carries all of it with it. Nothing writes
     * a grid after libIdx returns it.
     */
    record LibGrid(int[][] grid, float[][] h, Tail tail, Tail handTail, Map<String, Double> oppPool) {
    }

    /** The flat library slot the opponent pool's tail occupies: zone 1's last, in every profile. */
    static final int TAIL_SLOT = MAX_LIB_CARDS + MAX_LIB_CARDS - 1;
    /** The hand zone's tail slot (-Daz.handzone): zone 2's last; -1 without the hand zone. */
    static volatile int HAND_TAIL_SLOT = HAND_ZONE ? 2 * MAX_LIB_CARDS + MAX_LIB_CARDS - 1 : -1;
    /**
     * fillWeighted is a function of the estimate map and the row's length alone, and the estimates are frozen maps the
     * estimator's memo hands out again and again, so the slots, weights and tail are kept per map (by identity, weakly:
     * they go with the map) and copied out.
     */
    private static final java.util.concurrent.ConcurrentMap<Map<String, Double>, Object[]> FILLED =
            new com.google.common.collect.MapMaker().weakKeys().concurrencyLevel(16).makeMap();

    /**
     * One slot per distinct card, heaviest first, each weighted by its expected copies. Past row.length distinct
     * cards, the last slot is the TAIL: the mean of the remaining cards, weighted by their total mass (tailOut[0]).
     * Nothing is dropped and nothing rescaled.
     */
    static float[] fillWeighted(int[] row, Map<String, Double> expected, Tail[] tailOut) {
        Object[] f = FILLED.get(expected);
        if (f == null || (Integer) f[3] != row.length) {
            final int[] r = new int[row.length];
            java.util.Arrays.fill(r, Integer.MIN_VALUE);
            final Tail[] t = new Tail[1];
            final float[] w = fillWeightedStock(r, expected, t);
            int n = 0;
            while (n < r.length && r[n] != Integer.MIN_VALUE) {
                n++;
            }
            f = new Object[]{java.util.Arrays.copyOf(r, n), w, t[0], row.length};
            FILLED.put(expected, f);
        } else {
            MEAN_ZONES.incrementAndGet();
            if (f[2] != null) {
                MEAN_TAILS.incrementAndGet();
            }
        }
        final int[] prefix = (int[]) f[0];
        System.arraycopy(prefix, 0, row, 0, prefix.length);
        final Tail t = (Tail) f[2];
        if (t != null) {
            tailOut[0] = new Tail(t.rows().clone(), t.p().clone());
        }
        return ((float[]) f[1]).clone();
    }

    private static float[] fillWeightedStock(int[] row, Map<String, Double> expected, Tail[] tailOut) {
        final List<Map.Entry<String, Double>> es = new ArrayList<>(expected.entrySet());
        es.removeIf(e -> e.getValue() <= 0 || indexOf(e.getKey()) == padIdx);   // unresolvable: the pad row
        es.sort((a, b) -> b.getValue().compareTo(a.getValue()) != 0 ? b.getValue().compareTo(a.getValue())
                : a.getKey().compareTo(b.getKey()));
        final float[] w = new float[row.length];
        final boolean tail = es.size() > row.length;
        final int head = tail ? row.length - 1 : es.size();
        for (int i = 0; i < head; i++) {
            row[i] = indexOf(es.get(i).getKey());
            // h = w - 1 through the corpus's fp16, and w rebuilt from it: the corpus records h, and 1 + h is then the
            // same fp32 sum here as in the trainer. A weight not built this way would train on a different input.
            w[i] = CorpusWriter.halfRound((float) (double) es.get(i).getValue() - 1f);
        }
        if (tail) {
            double mass = 0;
            for (int i = head; i < es.size(); i++) {
                mass += es.get(i).getValue();
            }
            final int nt = es.size() - head;
            final int[] rows = new int[nt];
            final float[] p = new float[nt];
            for (int i = 0; i < nt; i++) {
                rows[i] = indexOf(es.get(head + i).getKey());
                p[i] = CorpusWriter.halfRound((float) (es.get(head + i).getValue() / mass));
            }
            row[head] = rows[0];                       // a real card, so the slot is occupied; its vector is replaced
            w[head] = CorpusWriter.halfRound((float) mass - 1f);
            tailOut[0] = new Tail(rows, p);
            MEAN_TAILS.incrementAndGet();
        }
        MEAN_ZONES.incrementAndGet();
        return w;
    }

    /**
     * @param zi      this state's encoded zone grid ({@link #zoneIdx}) and
     * @param scalars its encoded scalars: the estimator nets' inputs under -Daz.oppnet (OppNetEstimate)
     * @param knownOpp the cards of the opponent's hand this seat knows (KnownHand; global row -> copies), read by an
     *                 OPPNET2 estimator; empty or null = none
     */
    static LibGrid libIdx(Game g, int perspSeat, CardPool myPool, CardPool oppPool, int[][] zi, float[] scalars,
                          Map<Integer, Integer> knownOpp, TopKnown top) {
        final LibGrid built = libIdxBase(g, perspSeat, myPool, oppPool, zi, scalars, knownOpp);
        final int[][] out = built.grid();
        if (TOP_ZONES) {
            final TopKnown t = top == null ? TopKnown.NONE : top;
            if (t.myNext() >= 0) {
                out[TOP_ZONE0][0] = t.myNext();
            }
            for (int i = 0; i < t.myRest().length; i++) {
                out[TOP_ZONE0 + 1][i] = t.myRest()[i];
            }
            if (t.theirTop() >= 0) {
                out[TOP_ZONE0 + 2][0] = t.theirTop();
            }
            TOP_FILLED.addAndGet((t.myNext() >= 0 ? 1 : 0) + t.myRest().length + (t.theirTop() >= 0 ? 1 : 0));
        }
        return built;
    }

    /** Known-top cards encoded (-Daz.topzones), for the readout. */
    static final java.util.concurrent.atomic.AtomicLong TOP_FILLED = new java.util.concurrent.atomic.AtomicLong();

    private static LibGrid libIdxBase(Game g, int perspSeat, CardPool myPool, CardPool oppPool, int[][] zi,
                                      float[] scalars, Map<Integer, Integer> knownOpp) {
        int[][] out = new int[NUM_LIB_ZONES][MAX_LIB_CARDS];
        for (int[] row : out) {
            java.util.Arrays.fill(row, padIdx);
        }
        List<Player> players = g.getPlayers();
        int me = perspSeat;
        Player myP = me >= 0 && me < players.size() ? players.get(me) : null;
        Player opP = (1 - me) >= 0 && (1 - me) < players.size() ? players.get(1 - me) : null;

        final TheirView view = THEIR_VIEW.get();
        final boolean viewed = view != null && view.seat() == perspSeat;
        Map<String, Integer> mine = viewed ? new HashMap<>(view.library()) : poolCounts(myPool);
        if (!viewed) {
            subtractZone(mine, myP, ZoneType.Hand);
            subtractZone(mine, myP, ZoneType.Battlefield);
            subtractZone(mine, myP, ZoneType.Graveyard);
            subtractZone(mine, myP, ZoneType.Exile);
        }
        fillFromCounts(out[0], mine);

        // The opponent's HAND is NOT subtracted: it is part of what is unseen from here.
        // -Daz.oppview=estimate: the same zone from what they have revealed and our own pods' decks, never from
        // their decklist (OppEstimate). The oracle view below reads a list no real opponent shows.
        Map<String, Integer> theirs;
        if (OppNetEstimate.ON) {
            // the estimator nets the constructed nets trained on: zone 1 their unseen pool, zone 2 (handzone) their hand
            final float[][] w = new float[NUM_LIB_ZONES][MAX_LIB_CARDS];
            final int unseen = unseenPublic(opP, oppPool == null ? 60 : oppPool.countAll());
            if (OppNetEstimate.LOG_ON && oppPool != null) {
                Map<String, Integer> oracle = poolCounts(oppPool);
                subtractZone(oracle, opP, ZoneType.Battlefield);
                subtractZone(oracle, opP, ZoneType.Graveyard);
                subtractZone(oracle, opP, ZoneType.Exile);
                OppNetEstimate.noteOracleCount(unseen, oracle.values().stream().mapToInt(Integer::intValue).sum());
            }
            // through the overlay: a hypothetical's draw on their side is one more hidden card in their hand
            final int handSize = opP == null ? 0 : CombatOverlay.zoneSize(opP, ZoneType.Hand);
            final float[] kv = OppNetEstimate.usesKnown() && knownOpp != null && !knownOpp.isEmpty()
                    ? OppNetEstimate.knownVector(knownOpp, handSize) : null;
            final Tail[] tail = new Tail[1];
            final Map<String, Double> est = OppNetEstimate.pool(zi, scalars, unseen, kv);
            w[1] = fillWeighted(out[1], est, tail);
            final Tail[] ht = new Tail[1];
            if (HAND_ZONE) {
                w[2] = fillWeighted(out[2], OppNetEstimate.hand(zi, scalars, handSize, kv), ht);
            }
            return new LibGrid(out, w, tail[0], ht[0], est);
        }
        if (HAND_ZONE) {
            throw new IllegalStateException("-Daz.handzone needs the pilot's oppnet: the hand zone comes from its hand net");
        }
        if (OppEstimate.ON) {
            final Map<String, Double> ex = OppEstimate.unseenExpected(g, opP, myPool);
            final Tail[] tail = new Tail[1];
            final float[] w1 = fillWeighted(out[1], ex, tail);
            final float[][] w = new float[NUM_LIB_ZONES][MAX_LIB_CARDS];     // our library: h = 0, unweighted
            w[1] = w1;
            Map<String, Integer> mineW = viewed ? new HashMap<>(view.library()) : poolCounts(myPool);
            if (!viewed) {
                subtractZone(mineW, myP, ZoneType.Hand);
                subtractZone(mineW, myP, ZoneType.Battlefield);
                subtractZone(mineW, myP, ZoneType.Graveyard);
                subtractZone(mineW, myP, ZoneType.Exile);
            }
            java.util.Arrays.fill(out[0], padIdx);
            fillFromCounts(out[0], mineW);
            return new LibGrid(out, w, tail[0], null, ex);
        }
        theirs = poolCounts(oppPool);
        subtractZone(theirs, opP, ZoneType.Battlefield);
        subtractZone(theirs, opP, ZoneType.Graveyard);
        subtractZone(theirs, opP, ZoneType.Exile);
        fillFromCounts(out[1], theirs);
        return new LibGrid(out, null, null, null, null);
    }

    /**
     * The opponent's unseen-card count from public information: their deck size (a count, not the list) minus their
     * face-up, non-token cards in their battlefield, graveyard and exile -- the oracle pool's count (deck minus what
     * {@link #subtractZone} removes) without reading the list. A face-down card, a spell on the stack and their card
     * under our control stay unseen, as they do in the oracle pool the estimator's labels came from; counting library
     * plus hand instead drops them.
     */
    static int unseenPublic(Player opP, int deckSize) {
        if (opP == null) {
            return 0;
        }
        // the buckets' totals -- owned by them, not a token, named, not face down in exile
        int shown = VisibleCounts.total(opP, new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile},
                VisibleCounts.OWNED, VisibleCounts.TOKEN | VisibleCounts.NAMELESS, VisibleCounts.FACE_DOWN);
        for (final Card c : CombatOverlay.graveExtra(opP)) {
            if (c != null && c.getName() != null && !c.getName().isEmpty() && !c.isToken() && c.getOwner() == opP) {
                shown++;
            }
        }
        final int out = Math.max(0, deckSize - shown);
        if (VisibleCounts.AUDIT) {
            VisibleCounts.audit(out, unseenPublicWalk(opP, deckSize), "unseen count");
        }
        return out;
    }

    private static int unseenPublicWalk(Player opP, int deckSize) {
        int shown = 0;
        for (ZoneType z : new ZoneType[]{ZoneType.Battlefield, ZoneType.Graveyard, ZoneType.Exile}) {
            if (opP.getZone(z) == null) {
                continue;
            }
            final List<Card> cards = new ArrayList<>(opP.getZone(z).getCards());
            if (z == ZoneType.Graveyard) {
                cards.addAll(CombatOverlay.graveExtra(opP));
            }
            for (Card c : cards) {
                if (c == null || c.getName() == null || c.getName().isEmpty() || c.isToken()
                        || (z == ZoneType.Exile && c.isFaceDown()) || c.getOwner() != opP) {
                    continue;
                }
                shown++;
            }
        }
        return Math.max(0, deckSize - shown);
    }

    /** The zero feature block these zones always carry. Sized here so no caller invents it. */
    static float[][][] libFeatZeros() {
        return new float[NUM_LIB_ZONES][MAX_LIB_CARDS][CARD_FEAT_DIM];
    }

    /** Lowercased name -> copy count for a decklist's main pool. */
    private static Map<String, Integer> poolCounts(CardPool pool) {
        Map<String, Integer> counts = new LinkedHashMap<>();
        if (pool == null) {
            return counts;
        }
        for (Map.Entry<PaperCard, Integer> e : pool) {
            PaperCard pc = e.getKey();
            if (pc == null || pc.getName() == null) {
                continue;
            }
            counts.merge(pc.getName().toLowerCase(Locale.ROOT), e.getValue(), Integer::sum);
        }
        return counts;
    }

    /**
     * Remove one copy per visible card, never below zero.
     *
     * <p>Clamping at zero rather than trusting the arithmetic is deliberate: a token, a card that
     * changed name, or a copy effect can put a name on the battlefield that the decklist never
     * contained, and Python's `_remaining_cards` guards the same way ({@code if name in remaining
     * and remaining[name] > 0}). Going negative would inflate the count of some OTHER card when the
     * list is rebuilt.
     */
    private static void subtractZone(Map<String, Integer> counts, Player p, ZoneType zone) {
        if (p == null || p.getZone(zone) == null) {
            return;
        }
        // the zone's maintained name counts (a whole count subtracted with a floor at zero is the per-card
        // subtraction with that floor), unless a hypothetical hand replaces the live one
        if (!(zone == ZoneType.Hand && CombatOverlay.handOverride(p) != null)) {
            final Map<String, Integer> before = VisibleCounts.AUDIT ? new java.util.HashMap<>(counts) : null;
            final Map<String, Integer> vis = VisibleCounts.names(p, new ZoneType[]{zone}, 0, 0, VisibleCounts.FACE_DOWN);
            if (zone == ZoneType.Graveyard) {
                for (final Card c : CombatOverlay.graveExtra(p)) {
                    if (c != null && c.getName() != null) {
                        vis.merge(c.getName().toLowerCase(Locale.ROOT), 1, Integer::sum);
                    }
                }
            }
            if (zone == ZoneType.Battlefield) {
                // *** A CARD THE HYPOTHETICAL MOVES FROM HAND ONTO THE BATTLEFIELD LEAVES THE LIBRARY VIEW TOO. *** The
                // overlay's hand no longer shows it and the live battlefield's counts do not hold it, so without this the
                // library view gained a copy (an Aura cast before combat, a bloodthirst creature cast in main 2). A card the
                // overlay puts into play from elsewhere keeps its own zone's handling.
                for (final Card c : CombatOverlay.fieldAddsOf(p)) {
                    if (c != null && c.getName() != null && c.isInZone(ZoneType.Hand)) {
                        vis.merge(c.getName().toLowerCase(Locale.ROOT), 1, Integer::sum);
                    }
                }
            }
            for (final Map.Entry<String, Integer> e : vis.entrySet()) {
                final Integer have = counts.get(e.getKey());
                if (have != null && have > 0) {
                    counts.put(e.getKey(), Math.max(0, have - e.getValue()));
                }
            }
            if (before != null) {
                subtractZoneWalk(before, p, zone);
                VisibleCounts.audit(new java.util.TreeMap<>(counts), new java.util.TreeMap<>(before), "subtract " + zone);
            }
            return;
        }
        subtractZoneWalk(counts, p, zone);
    }

    private static void subtractZoneWalk(Map<String, Integer> counts, Player p, ZoneType zone) {
        // A hypothetical hand (mulligan/discard solver) replaces the live one here too, so the
        // library view is the deck minus the hand the encoder is SHOWN; a hypothetical DISCARD's
        // card (graveExtra) is subtracted via the graveyard instead of the hand. NOT the combat
        // overlay's dead creatures: they are already subtracted via the live battlefield, and
        // routing the graveyard through cardsIn would count them twice. No overlay: no-op.
        List<Card> cards = new java.util.ArrayList<>(p.getZone(zone).getCards());
        final List<Card> ho = zone == ZoneType.Hand ? CombatOverlay.handOverride(p) : null;
        if (ho != null) {
            cards = ho;
            if (!CombatOverlay.meanDrawnIds().isEmpty() || !CombatOverlay.meanStashedIds().isEmpty()) {
                // a drawn card's placeholder is not a card taken out of the library: the draw is a mean over it,
                // which leaves its composition as it was in expectation; a stashed one is the opponent's card
                cards = new java.util.ArrayList<>(ho);
                cards.removeIf(c -> CombatOverlay.isMeanDrawn(c) || CombatOverlay.isMeanStashed(c));
            }
        } else if (zone == ZoneType.Graveyard) {
            cards.addAll(CombatOverlay.graveExtra(p));
        } else if (zone == ZoneType.Battlefield) {
            for (final Card c : CombatOverlay.fieldAddsOf(p)) {      // as subtractZone: moved from hand onto the battlefield
                if (c != null && c.isInZone(ZoneType.Hand)) {
                    cards.add(c);
                }
            }
        }
        for (Card c : cards) {
            if (c == null || c.getName() == null) {
                continue;
            }
            // Symmetric, unlike the display masking: identity-is-public, not may-I-see-it.
            if (zone == ZoneType.Exile && c.isFaceDown()) {
                continue;
            }
            String n = c.getName().toLowerCase(Locale.ROOT);
            Integer have = counts.get(n);
            if (have != null && have > 0) {
                counts.put(n, have - 1);
            }
        }
    }

    /** One row index per remaining copy, in canonical name order, padded. */
    private static void fillFromCounts(int[] row, Map<String, Integer> counts) {
        List<String> names = new ArrayList<>(counts.keySet());
        java.util.Collections.sort(names);
        int i = 0;
        for (String n : names) {
            int c = counts.getOrDefault(n, 0);
            for (int k = 0; k < c && i < row.length; k++) {
                row[i++] = indexOf(n);
            }
            if (i >= row.length) {
                break;
            }
        }
    }

    // ------------------------------------------------------------------ card edges

    /** mtg_az.encoding.MAX_CARD_EDGES / CARD_EDGE_COLS. */
    static final int MAX_CARD_EDGES = 24;
    static final int CARD_EDGE_COLS = 5;      // [dst_zone, dst_slot, src_zone, src_slot, rel]

    static final int EDGE_REL_ATTACHED = 0;
    static final int EDGE_REL_EXILED_WITH = 1;
    static final int EDGE_REL_TARGETS = 2;
    static final int EDGE_REL_TARGETS_SELF = 3;
    static final int EDGE_REL_TARGETS_OPP = 4;
    /**
     * Which blocker is blocking which attacker -- previously UNRECOVERABLE from the encoding.
     *
     * <p>An attacker carried {@code n_blockers}, {@code blockers_power} and
     * {@code blockers_toughness}: SUMS, not a pairing. A blocker carried only {@code is_blocking},
     * with nothing saying whom. With two or more attackers the assignment graph is destroyed -- a
     * 2/2 blocking a 5/5 and a 2/2 blocking a 1/1 encode identically -- and the aggregates cannot
     * be reattributed to the blockers that produced them.
     *
     * <p>The consequence is not merely a missing feature: it makes the STATE AFTER A BLOCK
     * ambiguous, so the return that grades a block decision cannot separate a good assignment from
     * a bad one. Combat is a large part of the gap to Forge, and adding per-candidate
     * pairing features to the DECISION changed nothing -- consistent with the position, rather than
     * the choice, being what was unrepresentable.
     *
     * <p>Both directions: message passing is directional, and the blocker needs to see what it
     * faces while the attacker needs to see what is in front of it.
     */
    static final int EDGE_REL_BLOCKS = 5;
    static final int EDGE_REL_BLOCKED_BY = 6;

    /**
     * (MAX_CARD_EDGES, 5) card-to-card relations: attachment, exile, and what a spell targets.
     *
     * <p>These are RELATIONS between two specific cards, and a relation cannot live in a per-card
     * feature vector. A slot index cannot carry it either, because every zone is pooled to one
     * vector before the trunk, so a slot reference points into a structure that no longer exists.
     * And what matters about an aura is its IDENTITY -- Pacifism and Armored Ascension have nearly
     * identical features and opposite meanings -- which exists only in the name embedding. Hence a
     * message-passing edge, consumed by {@code Net.passMessages}.
     *
     * <p>*** BUILT FROM THE SAME TRUNCATED WALK AS THE FEATURES, ON PURPOSE. ***
     * A card past MAX_CARDS has no slot, so anything pointing at it finds no referent and the edge
     * is DROPPED rather than repointed. Dropping loses a relation; repointing would deliver a real
     * message from the wrong card, and no shape check anywhere would catch that.
     *
     * <p>Both directions are emitted from one fact -- an aura tells the creature what is on it and
     * tells itself what it is on -- matching Python's `for dst, src in ((self_at, at), (at,
     * self_at))`. The per-card relation ORDER is attached_to, exiled_with, target_id, which is
     * Python's EDGE_KEY_TO_REL insertion order; it is observable only through truncation at 24.
     */
    /**
     * One edge per (blocker, attacker) assignment, in both directions.
     *
     * <p>Read off the live {@code Combat} rather than reconstructed from card flags, because
     * {@code is_blocking} does not say WHOM and the attacker's aggregates cannot be inverted. Emits
     * nothing outside the declare-blockers window and after, when {@code getCombat()} is null.
     */
    private static int addCombatEdges(Game g, int[][] e, int n, Map<Integer, int[]> where,
                                      int perspSeat) {
        final forge.game.combat.Combat combat =
                (g == null || !CombatOverlay.combatVisible()) ? null : g.getCombat();
        if (combat == null) {
            return n;
        }
        for (Card attacker : combat.getAttackers()) {
            final int[] aPos = where.get(attacker.getId());
            if (aPos == null) {
                continue;
            }
            for (Card blocker : combat.getBlockers(attacker)) {
                final int[] bPos = where.get(blocker.getId());
                if (bPos == null) {
                    continue;
                }
                if (n < MAX_CARD_EDGES) {
                    e[n][0] = aPos[0];      // dst: the attacker receives from its blocker
                    e[n][1] = aPos[1];
                    e[n][2] = bPos[0];
                    e[n][3] = bPos[1];
                    e[n][4] = EDGE_REL_BLOCKED_BY;
                    n++;
                }
                if (n < MAX_CARD_EDGES) {
                    e[n][0] = bPos[0];      // dst: the blocker receives from what it blocks
                    e[n][1] = bPos[1];
                    e[n][2] = aPos[0];
                    e[n][3] = aPos[1];
                    e[n][4] = EDGE_REL_BLOCKS;
                    n++;
                }
            }
        }
        return n;
    }


    /**
     * Does this permanent never untap during its controller's untap step? A "can't happen" Untap replacement on it, or on
     * a card attached to it, that applies to it (Encrust, Claustrophobia). Forge applies these as replacements, so no
     * keyword shows them; {@link #cantUntap} reads the keyword form, a skip of the NEXT untap only (Sleep).
     */
    static boolean neverUntaps(Card c) {
        if (neverUntapsBy(c, c)) {
            return true;
        }
        for (Card a : c.getAttachedCards()) {
            if (neverUntapsBy(a, c)) {
                return true;
            }
        }
        return false;
    }

    private static boolean neverUntapsBy(Card host, Card c) {
        for (forge.game.replacement.ReplacementEffect re : host.getReplacementEffects()) {
            if (re.getMode() == forge.game.replacement.ReplacementType.Untap
                    && re.getLayer() == forge.game.replacement.ReplacementLayer.CantHappen
                    && re.matchesValidParam("ValidCard", c)) {
                return true;
            }
        }
        return false;
    }

    private static boolean cantUntap(Card c) {
        // *** HIDDEN KEYWORDS ARE A SEPARATE COLLECTION. *** Sleep grants
        // `KW$ HIDDEN This card doesn't untap during your next untap step.`, and Forge keeps hidden
        // extrinsic keywords in their own table (Card.hiddenExtrinsicKeywords, :101) which
        // getKeywords() does not iterate. Scanning only the visible list found nothing over 400
        // games with the deck that contains Sleep -- indistinguishable from "the card was never
        // cast", which is why this needed a card known to be in the pool to test against.
        for (String t : c.getHiddenExtrinsicKeywords()) {
            if (t != null && t.contains("untap during your next untap step")) {
                return true;
            }
        }
        for (forge.game.keyword.KeywordInterface k : c.getKeywords()) {
            final String t = k == null ? null : k.getOriginal();
            if (t != null && t.contains("untap during your next untap step")) {
                return true;
            }
        }
        return false;
    }

    static int[][] cardEdges(Game g, int perspSeat) {
        int[][] e = new int[MAX_CARD_EDGES][CARD_EDGE_COLS];
        for (int[] row : e) {
            java.util.Arrays.fill(row, -1);
        }
        List<Placed> placed = placedWalk(g, perspSeat);
        Map<Integer, int[]> where = new HashMap<>();
        for (Placed pl : placed) {
            if (pl.card() != null) {
                where.putIfAbsent(pl.card().getId(), new int[]{pl.zone(), pl.slot()});
            }
        }
        Map<Integer, Integer> stackTargets = stackTargets(g);    // stack SLOT -> typed target key

        int n = 0;
        for (Placed pl : placed) {
            Card c = pl.card();
            if (c == null) {
                continue;
            }
            n = addRelation(e, n, where, pl, hostCardId(c), EDGE_REL_ATTACHED, perspSeat);
            n = addRelation(e, n, where, pl, exiledWithId(c), EDGE_REL_EXILED_WITH, perspSeat);
            if (pl.zone() == 3) {                    // only a stack item targets anything
                n = addRelation(e, n, where, pl, stackTargets.getOrDefault(pl.slot(), -1),
                        EDGE_REL_TARGETS, perspSeat);
            }
        }
        n = addCombatEdges(g, e, n, where, perspSeat);
        return e;
    }

    /**
     * Add one relation's edges, or none.
     *
     * <p>*** CARD FIRST, THEN PLAYER: THE ID SPACES OVERLAP. ***
     * A target names a GameEntity and nothing says which kind it is. Card ids start at 1 and player
     * ids are seat numbers, so `1` is ambiguous in isolation. Resolved card-first, which is the
     * order Forge itself resolves, so a real card always wins and only a genuinely unmatched id
     * falls through to a seat.
     */
    private static int addRelation(int[][] e, int n, Map<Integer, int[]> where, Placed self,
                                   int otherId, int rel, int perspSeat) {
        if (otherId < 0) {
            return n;
        }
        if (otherId >= PLAYER_KEY) {
            // A PLAYER target, in its own key range: a SELF-LOOP carrying "aimed at me" or "aimed at them".
            if (rel == EDGE_REL_TARGETS && n < MAX_CARD_EDGES) {
                final int pid = otherId - PLAYER_KEY;
                int prel = (pid == Math.floorMod(perspSeat, 2)) ? EDGE_REL_TARGETS_SELF : EDGE_REL_TARGETS_OPP;
                e[n][0] = self.zone();
                e[n][1] = self.slot();
                e[n][2] = self.zone();
                e[n][3] = self.slot();
                e[n][4] = prel;
                n++;
            }
            return n;
        }
        int[] at = where.get(otherId);
        if (at == null) {
            // Not a card on the board. A TARGET may still name a player, in which case the edge is
            // a SELF-LOOP: the message is this card's own vector plus the relation embedding, so
            // the learned relation vector carries the whole meaning of "aimed at me" vs "aimed at
            // them". Any other unresolved referent was truncated or has left the game -- dropped.
            if (false) {                                      // player targets are keyed apart (PLAYER_KEY)
                int prel = (otherId == Math.floorMod(perspSeat, 2))
                        ? EDGE_REL_TARGETS_SELF : EDGE_REL_TARGETS_OPP;
                e[n][0] = self.zone();
                e[n][1] = self.slot();
                e[n][2] = self.zone();
                e[n][3] = self.slot();
                e[n][4] = prel;
                n++;
            }
            return n;
        }
        // Both directions from one fact.
        if (n < MAX_CARD_EDGES) {
            e[n][0] = self.zone();
            e[n][1] = self.slot();
            e[n][2] = at[0];
            e[n][3] = at[1];
            e[n][4] = rel;
            n++;
        }
        if (n < MAX_CARD_EDGES) {
            e[n][0] = at[0];
            e[n][1] = at[1];
            e[n][2] = self.zone();
            e[n][3] = self.slot();
            e[n][4] = rel;
            n++;
        }
        return n;
    }

    private static int exiledWithId(Card c) {
        try {
            Card by = c.getExiledWith();
            return by == null ? -1 : by.getId();
        } catch (RuntimeException e) {
            Failures.fail("ZoneEncode.exiledWithId", e);
            return -1;
        }
    }

    /**
     * Host card id -> the id of the FIRST entity its spell targets.
     *
     * <p>First, not all, because the encoding carries one target per stack item -- the same choice
     * GameSession's stack JSON makes ("for (GameObject go : sa.getTargets()) { ... break; }"). A
     * modal or multi-target spell contributes its first target and the rest are not represented.
     */
    /**
     * *** A PLAYER AND A CARD CAN SHARE AN ID, AND ONE CARD CAN HAVE TWO ITEMS ON THE STACK. *** Forge numbers cards
     * from 1 and players from 0, so a bare id 1 aimed at seat 1's face resolved to card #1 whenever that card was
     * visible; and keying by the SOURCE card gave two activations of one card the first one's target. Targets are
     * keyed by the item's STACK SLOT (the walk collectStack makes, in the same order), players in their own range.
     */
    static final int PLAYER_KEY = 1 << 28;

    private static Map<Integer, Integer> stackTargets(Game g) {
        Map<Integer, Integer> out = new HashMap<>();
        MagicStack ms = g.getStack();
        if (ms == null) {
            return out;
        }
        int slot = 0;
        for (var si : ms) {
            Card host = si == null ? null : si.getSourceCard();
            if (host == null || host.getName() == null || host.getName().isEmpty()) {
                continue;                                     // exactly collectStack's skip, so slots agree
            }
            if (slot >= MAX_CARDS) {
                break;
            }
            final int here = slot++;
            try {
                var sa = si.getSpellAbility();
                if (sa == null) {
                    continue;
                }
                for (forge.game.GameObject go : sa.getTargets()) {
                    if (go instanceof forge.game.player.Player p) {
                        out.put(here, PLAYER_KEY + p.getId());
                        break;
                    }
                    if (go instanceof Card tc) {
                        out.put(here, tc.getId());
                        break;
                    }
                }
            } catch (RuntimeException ignored) {
                Failures.fail("ZoneEncode.stackTargets", ignored);
                // A stack item mid-resolution can throw here; a missing edge is the safe outcome.
            }
        }
        return out;
    }

    /**
     * Card id -> {zone, slot} over the canonical walk.
     *
     * <p>*** A CANDIDATE'S FEATURES MUST COME FROM THE SAME WALK AS THE STATE'S. ***
     * A candidate names a card; the net needs that card's feature vector. Recomputing it
     * independently would be a second implementation of the per-card encoding, free to drift from
     * the one the zones use -- and a candidate scored against features that disagree with the board
     * it is being played onto is precisely the class of silent divergence this port exists to avoid.
     * So this returns a position in the walk, and the caller reads the vector out of the SAME
     * {@code zoneFeat} array it passed to the trunk.
     *
     * <p>A card past MAX_CARDS has no slot and is absent here, exactly as it is absent from the
     * encoding. The caller must treat "not found" as "no features", not as an error: truncation is
     * part of the contract.
     */
    static Map<Integer, int[]> entitySlots(Game g, int perspSeat) {
        if (!CombatOverlay.active() && !collapsing(g, perspSeat)) {
            final Kept k = keptFresh(g, perspSeat);   // the kept layout answers (lookups only)
            if (k != null) {
                return k.slotView();
            }
        }
        Map<Integer, int[]> out = new HashMap<>();
        final Walk wk = walk(g, perspSeat);
        for (Placed pl : wk.placed()) {
            if (pl.card() != null) {
                out.putIfAbsent(pl.card().getId(), new int[]{pl.zone(), pl.slot()});
            }
        }
        for (Map.Entry<Integer, int[]> e : wk.members().entrySet()) {
            out.putIfAbsent(e.getKey(), e.getValue());      // a collapsed slot stands for each of its cards
        }
        return out;
    }

    // ------------------------------------------------------------------ the kept encode

    /**
     * Each seat's encoded zones are KEPT per game -- the slot layout, every slot's finished row (placement
     * included), its zone index, its record words for the GPU, and the edges -- and updated from the deltas EncodeRows
     * drains, so an encode does work for what changed and nothing else:
     * <ul>
     *   <li>a card a delta names is taken out of its zone list and put back where its fresh sort key says (or dropped,
     *   or added); the cards between its old and new place change slots, and only their slot data moves;</li>
     *   <li>a card whose row EncodeRows dropped, that entered the slots, or whose placement reads a card that moved (its
     *   host, what exiled it, an attachment's count) has its row finished again: part A kept unless marked, placement
     *   written from the kept layout;</li>
     *   <li>the stack's entries follow MagicStack's own events (Deltas.stackEntry); an entry's row is computed when it
     *   arrives or its host has a delta;</li>
     *   <li>each placement that carries a relation keeps its own edges, recomputed when it or a card it names moves; the
     *   combat's edges when the combat does.</li>
     * </ul>
     * Rows are immutable once finished (a new array per recompute), so a shallow copy of the slot table is a snapshot.
     * The full walk and this layout must agree slot for slot: -Daz.encodeaudit compares zone indices, rows and edges
     * with the full computation at every encode.
     */
    private static final int KZS = NUM_ZONES * MAX_CARDS;
    private static final boolean[] ZONE_MINE = {true, true, false, false, true, false, true, false};
    private static final ZoneType[] ZONE_TYPE = {ZoneType.Hand, ZoneType.Battlefield, ZoneType.Battlefield, ZoneType.Stack,
            ZoneType.Graveyard, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Exile};
    static final java.util.concurrent.atomic.LongAdder K_BUILT = new java.util.concurrent.atomic.LongAdder(),
            K_ENCODES = new java.util.concurrent.atomic.LongAdder(), K_QUIET = new java.util.concurrent.atomic.LongAdder(),
            K_MOVED = new java.util.concurrent.atomic.LongAdder(), K_ROWS = new java.util.concurrent.atomic.LongAdder(),
            K_STACK = new java.util.concurrent.atomic.LongAdder(), K_EDGES = new java.util.concurrent.atomic.LongAdder(),
            K_AUDITED = new java.util.concurrent.atomic.LongAdder();
    static final java.util.concurrent.atomic.AtomicLong K_WRONG = new java.util.concurrent.atomic.AtomicLong();

    /** The seat's kept encode, brought up to date and emitted (its changed slots handed to the next reader). */
    static Kept kept(Game g, int seat) {
        final Kept k = keptFresh(g, seat);
        if (k != null) {
            k.emit();
            if (EncodeRows.AUDIT) {
                k.audit();
            }
        }
        return k;
    }

    /** The seat's kept encode brought up to date, not emitted; null where it does not apply. */
    private static Kept keptFresh(Game g, int seat) {
        if (g == null || seat < 0 || seat > 1 || g.getPlayers().size() != 2) {
            return null;
        }
        final EncodeRows.State st = EncodeRows.state(g);
        Kept k = st.seats[seat];
        if (k == null) {
            k = new Kept(g, seat, st);
            st.seats[seat] = k;
            k.build();
        } else {
            k.process();
        }
        return k;
    }

    static String keptReport() {
        return String.format(" | ZONE COLLAPSE: %,d zones over their slots collapsed (%,d cards)",
                COLLAPSED_ZONES.sum(), COLLAPSED_CARDS.sum())
                + String.format(" | KEPT ZONES: %,d encodes (%,d with no change), %,d layouts built, %,d cards moved, "
                        + "%,d rows finished, %,d stack slot passes, %,d edge updates, zone keys missing (MUST be none): %s%s",
                K_ENCODES.sum(), K_QUIET.sum(), K_BUILT.sum(), K_MOVED.sum(), K_ROWS.sum(), K_STACK.sum(), K_EDGES.sum(),
                forge.game.zone.Zone.AZ_POS_MISSING,
                EncodeRows.AUDIT ? String.format(" | layout audit: %,d compared, %,d WRONG (MUST be 0)", K_AUDITED.sum(),
                        K_WRONG.get()) : "");
    }

    /** A map that answers lookups from the kept layout (placementFeatures reads only getOrDefault). */
    private abstract static class IntView extends java.util.AbstractMap<Integer, Integer> {
        /** The value the full walk's map would hold for {@code id}, or null when it would hold none. */
        abstract Integer at(int id);

        @Override
        public Integer get(Object k) {
            return k instanceof Integer i ? at(i) : null;
        }

        @Override
        public Integer getOrDefault(Object k, Integer d) {
            final Integer v = get(k);
            return v == null ? d : v;
        }

        @Override
        public boolean containsKey(Object k) {
            return get(k) != null;
        }

        @Override
        public java.util.Set<Map.Entry<Integer, Integer>> entrySet() {
            throw new UnsupportedOperationException("a kept view answers lookups only");
        }
    }

    static final class Kept {
        /** A card in a kept zone list: its zone, its canonical key and its zone order key when it was placed. */
        private record Spot(int zone, SortKey key, Card card, double pos) {
        }

        private record Out(float[] row, int[] words, int zi) {
        }

        final Game g;
        final int seat;
        private final EncodeRows.State st;
        private final Player me, opp;
        /** Per zone (the stack apart): every card the zone shows, in slot order; the slots are the first MAX_CARDS. */
        @SuppressWarnings("unchecked")
        private final ArrayList<Card>[] zones = new ArrayList[NUM_ZONES];
        private final HashMap<Integer, Spot> spot = new HashMap<>();
        /** Placed card id -> zone * MAX_CARDS + slot, outside the stack. */
        private final HashMap<Integer, Integer> where = new HashMap<>();
        private Placed[] stack = new Placed[0];
        /** Card id -> its first stack slot. */
        private final HashMap<Integer, Integer> stackWhere = new HashMap<>();
        private final HashMap<Integer, Out> out = new HashMap<>();
        final int[] zi = new int[KZS];
        final float[][] rows = new float[KZS][];
        /** The same slots as the encoder's flat and per-zone forms, written in place with them (readers take references). */
        final float[] flatZf = new float[KZS * CARD_FEAT_DIM];
        final int[][] zi2 = new int[NUM_ZONES][MAX_CARDS];
        final float[][][] rows2 = new float[NUM_ZONES][MAX_CARDS][];
        /** A slot's record words for the GPU (its row's float bits), null for an empty or all-zero row. */
        final int[][] words = new int[KZS][];
        private final HashMap<Integer, Integer> hostOf = new HashMap<>(), exilerOf = new HashMap<>();
        private final HashMap<Integer, java.util.Set<Integer>> attachedTo = new HashMap<>();
        private final HashMap<Integer, java.util.Set<Integer>> exiledBy = new HashMap<>();
        private final java.util.Set<Integer> pending = new java.util.HashSet<>(), dirty = new java.util.HashSet<>();
        private long pendingGame;
        // ---- the stack: its entries in stack order, applied from MagicStack's own events (stackEntry) ----
        private final ArrayList<forge.game.spellability.SpellAbilityStackInstance> entries = new ArrayList<>();
        private final java.util.IdentityHashMap<forge.game.spellability.SpellAbilityStackInstance, Out> entryOut =
                new java.util.IdentityHashMap<>();
        private final java.util.IdentityHashMap<forge.game.spellability.SpellAbilityStackInstance, Boolean> entryMine =
                new java.util.IdentityHashMap<>();
        /** The slot an entry's row was computed at: a stack row reads its own position (extraFeatures' stack depth). */
        private final java.util.IdentityHashMap<forge.game.spellability.SpellAbilityStackInstance, Integer> entrySlot =
                new java.util.IdentityHashMap<>();
        private final java.util.Set<forge.game.spellability.SpellAbilityStackInstance> entryDirty =
                java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        /** Host card id -> its entries (a host delta recomputes those entries only). */
        private final HashMap<Integer, List<forge.game.spellability.SpellAbilityStackInstance>> hostEntries = new HashMap<>();
        private boolean stackShape;
        // ---- the edges: each relation-bearing placement's own, keyed by its walk position, and the combat's ----
        private final java.util.TreeMap<Integer, int[]> edgesAt = new java.util.TreeMap<>();
        private final HashMap<Integer, Integer> edgeKeyOf = new HashMap<>();
        private final java.util.Set<Integer> edgeDirty = new java.util.HashSet<>();
        private boolean edgeStackDirty, combatDirty;
        private int[] combatEdges = new int[0];
        /** The cards the combat's edges name (attackers and blockers), and those the stack's edges name. */
        private final java.util.Set<Integer> combatIds = new java.util.HashSet<>(), stackEdgeIds = new java.util.HashSet<>();
        /** Each stack entry's first target as its edge keys it (stackTargets' rule), taken when its row is computed. */
        private final java.util.IdentityHashMap<forge.game.spellability.SpellAbilityStackInstance, Integer> entryTarget =
                new java.util.IdentityHashMap<>();
        int version;
        final int[] edges = new int[MAX_CARD_EDGES * CARD_EDGE_COLS];
        int nEdges;
        private final IntView slotV, zoneV, ctlV, hereV, hostileV;
        private final Map<Integer, int[]> whereV;

        Kept(Game g, int seat, EncodeRows.State st) {
            this.g = g;
            this.seat = seat;
            this.st = st;
            me = g.getPlayers().get(seat);
            opp = g.getPlayers().get(1 - seat);
            for (int z = 0; z < NUM_ZONES; z++) {
                zones[z] = new ArrayList<>();
            }
            java.util.Arrays.fill(zi, padIdx);
            java.util.Arrays.fill(rows, ZERO_FEAT_ROW);
            for (int z = 0; z < NUM_ZONES; z++) {
                java.util.Arrays.fill(zi2[z], padIdx);
                java.util.Arrays.fill(rows2[z], ZERO_FEAT_ROW);
            }
            slotV = new IntView() {
                Integer at(int id) {
                    final Integer p = pos(id);
                    return p == null ? null : p % MAX_CARDS;
                }
            };
            zoneV = new IntView() {
                Integer at(int id) {
                    final Integer p = pos(id);
                    return p == null ? null : p / MAX_CARDS;
                }
            };
            ctlV = new IntView() {
                Integer at(int id) {
                    return seatAt(id);
                }
            };
            hereV = new IntView() {
                Integer at(int id) {
                    return attachments(id, false);
                }
            };
            hostileV = new IntView() {
                Integer at(int id) {
                    return attachments(id, true);
                }
            };
            whereV = new java.util.AbstractMap<>() {
                @Override
                public int[] get(Object k) {
                    final Integer p = k instanceof Integer i ? pos(i) : null;
                    return p == null ? null : new int[]{p / MAX_CARDS, p % MAX_CARDS};
                }

                @Override
                public java.util.Set<Map.Entry<Integer, int[]>> entrySet() {
                    throw new UnsupportedOperationException("a kept view answers lookups only");
                }
            };
        }

        /** The first placement in walk order (zones 0..7, the stack third): what the full walk's putIfAbsent keeps. */
        private Integer pos(int id) {
            final Integer w = where.get(id);
            if (w != null && w < 3 * MAX_CARDS) {
                return w;
            }
            final Integer s = stackWhere.get(id);
            if (s != null) {
                return 3 * MAX_CARDS + s;
            }
            return w;
        }

        private Integer seatAt(int id) {
            final Integer p = pos(id);
            if (p == null) {
                return null;
            }
            final int z = p / MAX_CARDS;
            return z == 3 ? (stack[p % MAX_CARDS].mine() ? 0 : 1) : ZONE_SEAT[z];
        }

        /** The battlefield attachments placed on this host (nHere), or those on the other side from it (nHostile). */
        private Integer attachments(int host, boolean hostile) {
            final java.util.Set<Integer> xs = attachedTo.get(host);
            if (xs == null) {
                return null;
            }
            int n = 0;
            for (final int x : xs) {
                final Integer w = where.get(x);
                if (w == null) {
                    continue;
                }
                final int z = w / MAX_CARDS;
                if (z != 1 && z != 2) {
                    continue;
                }
                final int s = ZONE_SEAT[z];
                final Integer hs = seatAt(host);
                if (!hostile || (hs == null ? s : hs) != s) {
                    n++;
                }
            }
            return n == 0 ? null : n;
        }

        private Player owner(int z) {
            return z == 0 || z == 1 || z == 4 || z == 6 ? me : opp;
        }

        /** The zone this card shows in for this seat (the full walk's collect), or -1. */
        private int zoneFor(Card c) {
            if (c == null || c.getName() == null || c.getName().isEmpty()) {
                return -1;
            }
            final forge.game.zone.Zone zn = c.getZone();
            if (zn == null) {
                return -1;
            }
            final Player p = zn.getPlayer();
            final boolean mine = p == me;
            if (!mine && p != opp) {
                return -1;
            }
            switch (zn.getZoneType()) {
                case Hand:
                    return mine ? 0 : -1;
                case Battlefield:
                    return c.isPhasedOut() ? -1 : mine ? 1 : 2;
                case Graveyard:
                    return mine ? 4 : 5;
                case Exile:
                    // a card we may play from exile now shows in our hand (playableFromExile, the walk's rule)
                    return !c.mayPlay(me).isEmpty() ? 0 : mine ? 6 : 7;
                default:
                    return -1;
            }
        }

        private static SortKey keyOf(Card c, boolean mine) {
            final String name = LOWER.computeIfAbsent(maskedName(c, mine), k -> k.toLowerCase(Locale.ROOT));
            final boolean creature = c.isCreature();
            return new SortKey(c, name, CombatOverlay.isTapped(c) ? 1 : 0,
                    creature ? CombatOverlay.power(c) : 0, creature ? CombatOverlay.toughness(c) : 0);
        }

        private static boolean sameKey(SortKey a, SortKey b) {
            return a.name().equals(b.name()) && a.tapped() == b.tapped() && a.power() == b.power()
                    && a.toughness() == b.toughness();
        }

        /**
         * The kept order: the canonical key, then the zone order key (Zone.azPosIn) -- the full walk's stable sort breaks a
         * key tie by list order, which the order key follows. Every entry's stored tuple is current: a renumber names
         * each card it moved (Deltas.POSITION), and a named card is taken out and placed again.
         */
        /** A card's order key in kept zone {@code z}: its place in its own zone, or in the hand zone {@link #handPos}. */
        private double posFor(Card c, int z) {
            return z == 0 ? handPos(c, me) : forge.game.zone.Zone.azPosIn(c);
        }

        private static int order(SortKey ak, double ap, SortKey bk, double bp) {
            final int k = SORT_KEY_ORDER.compare(ak, bk);
            return k != 0 ? k : Double.compare(ap, bp);
        }

        /** Where a card with this tuple goes: after every entry that orders before or equal. */
        private int insertAt(int z, SortKey k, double pos) {
            final ArrayList<Card> l = zones[z];
            int lo = 0, hi = l.size();
            while (lo < hi) {
                final int mid = (lo + hi) >>> 1;
                final Spot m = spot.get(l.get(mid).getId());
                if (order(m.key(), m.pos(), k, pos) <= 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        /** The index of the entry holding this spot, by its stored tuple (tuples are distinct within a zone). */
        private int findSpot(Spot s, int id) {
            final ArrayList<Card> l = zones[s.zone()];
            int lo = 0, hi = l.size() - 1;
            while (lo <= hi) {
                final int mid = (lo + hi) >>> 1;
                final Spot m = spot.get(l.get(mid).getId());
                final int c = order(m.key(), m.pos(), s.key(), s.pos());
                if (c == 0) {
                    if (l.get(mid).getId() != id) {
                        throw new IllegalStateException("kept zone " + s.zone() + ": tuple of card " + id + " held by "
                                + l.get(mid).getId());
                    }
                    return mid;
                }
                if (c < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            throw new IllegalStateException("kept zone " + s.zone() + " lost card " + id);
        }

        void note(Map<Integer, Long> changed, long gameKinds) {
            pending.addAll(changed.keySet());
            pendingGame |= gameKinds;
            for (final long k : changed.values()) {
                if ((k & Deltas.COMBAT) != 0L) {
                    combatDirty = true;
                    break;
                }
            }
        }

        /** MagicStack's event (Deltas.stackEntry), applied to the entry list in place. */
        void stackEntry(forge.game.spellability.SpellAbilityStackInstance si, int how) {
            if (how == 0) {
                entries.clear();
                entryOut.clear();
                entryMine.clear();
                entrySlot.clear();
                entryTarget.clear();
                hostEntries.clear();
            } else if (how > 0) {
                entries.add(how == 1 ? 0 : entries.size(), si);
                entryDirty.add(si);
                final Card h = si.getSourceCard();
                if (h != null) {
                    hostEntries.computeIfAbsent(h.getId(), x -> new ArrayList<>()).add(si);
                }
            } else {
                for (int i = 0; i < entries.size(); i++) {
                    if (entries.get(i) == si) {
                        entries.remove(i);
                        break;
                    }
                }
                entryOut.remove(si);
                entryMine.remove(si);
                entrySlot.remove(si);
                entryTarget.remove(si);
                final Card h = si.getSourceCard();
                final List<forge.game.spellability.SpellAbilityStackInstance> l = h == null ? null : hostEntries.get(h.getId());
                if (l != null) {
                    l.removeIf(x -> x == si);
                }
            }
            stackShape = true;
        }

        void rowDirty(int id) {
            dirty.add(id);
        }

        private void mark(java.util.Set<Integer> ids) {
            if (ids != null) {
                dirty.addAll(ids);
            }
        }

        /**
         * A card's place changed: what reads its place (its attachments, what it exiled, its host's counts), and the edges
         * that name it (its own, its attachments', what it exiled', a stack entry's, the combat's).
         */
        private void positionChanged(int id) {
            mark(attachedTo.get(id));
            mark(exiledBy.get(id));
            final Integer h = hostOf.get(id);
            if (h != null) {
                dirty.add(h);
            }
            edgeDirty.add(id);
            final java.util.Set<Integer> at = attachedTo.get(id), ex = exiledBy.get(id);
            if (at != null) {
                edgeDirty.addAll(at);
            }
            if (ex != null) {
                edgeDirty.addAll(ex);
            }
            if (stackEdgeIds.contains(id)) {
                edgeStackDirty = true;
            }
            if (combatIds.contains(id)) {
                combatDirty = true;
            }
        }

        /** stackTargets' answer for one entry: its first target, a player in its own key range; -1 for none. */
        private static int targetOf(forge.game.spellability.SpellAbilityStackInstance si) {
            try {
                final var sa = si.getSpellAbility();
                if (sa == null) {
                    return -1;
                }
                for (final forge.game.GameObject go : sa.getTargets()) {
                    if (go instanceof forge.game.player.Player p) {
                        return PLAYER_KEY + p.getId();
                    }
                    if (go instanceof Card tc) {
                        return tc.getId();
                    }
                }
            } catch (RuntimeException ignored) {
                Failures.fail("ZoneEncode.targetOf", ignored);
                // a stack item mid-resolution can throw here; a missing edge is the safe outcome
            }
            return -1;
        }

        /** Its host and exiler, and the reverse maps; a change marks the card, its old and new host, and the edges. */
        private void relations(int id, Card c) {
            final int h = c == null ? -1 : hostCardId(c);
            final Integer oh = h < 0 ? hostOf.remove(id) : hostOf.put(id, h);
            if (oh == null ? h >= 0 : oh != h) {
                if (oh != null) {
                    final java.util.Set<Integer> s = attachedTo.get(oh);
                    if (s != null) {
                        s.remove(id);
                    }
                    dirty.add(oh);
                }
                if (h >= 0) {
                    attachedTo.computeIfAbsent(h, x -> new java.util.HashSet<>()).add(id);
                    dirty.add(h);
                }
                dirty.add(id);
                edgeDirty.add(id);
            }
            final int e = c == null ? -1 : exiledWithId(c);
            final Integer oe = e < 0 ? exilerOf.remove(id) : exilerOf.put(id, e);
            if (oe == null ? e >= 0 : oe != e) {
                if (oe != null) {
                    final java.util.Set<Integer> s = exiledBy.get(oe);
                    if (s != null) {
                        s.remove(id);
                    }
                }
                if (e >= 0) {
                    exiledBy.computeIfAbsent(e, x -> new java.util.HashSet<>()).add(id);
                }
                dirty.add(id);
                edgeDirty.add(id);
            }
        }

        private void put(int w, Out o) {
            rows[w] = o.row();
            words[w] = o.words();
            zi[w] = o.zi();
            zi2[w / MAX_CARDS][w % MAX_CARDS] = o.zi();
            rows2[w / MAX_CARDS][w % MAX_CARDS] = o.row();
            System.arraycopy(o.row(), 0, flatZf, w * CARD_FEAT_DIM, CARD_FEAT_DIM);
        }

        private void clear(int w) {
            if (rows[w] != ZERO_FEAT_ROW || words[w] != null || zi[w] != padIdx) {
                rows[w] = ZERO_FEAT_ROW;
                words[w] = null;
                zi[w] = padIdx;
                zi2[w / MAX_CARDS][w % MAX_CARDS] = padIdx;
                rows2[w / MAX_CARDS][w % MAX_CARDS] = ZERO_FEAT_ROW;
                java.util.Arrays.fill(flatZf, w * CARD_FEAT_DIM, (w + 1) * CARD_FEAT_DIM, 0f);
            }
        }

        /**
         * Re-place zone z's slots {@code from}..{@code to}; {@code pushed} net insertions may have pushed cards past the
         * last slot.
         */
        private void refreshZone(int z, int from, int to, int pushed) {
            final ArrayList<Card> l = zones[z];
            WalkCensus.table("kept: slots re-placed in a zone a named card moved in", to - from + 1);
            for (int i = from; i <= to; i++) {
                final int w = z * MAX_CARDS + i;
                if (i < l.size()) {
                    final int id = l.get(i).getId();
                    final Integer was = where.put(id, w);
                    if (was == null || was != w) {
                        positionChanged(id);
                        final Out o = out.get(id);
                        if (was == null || o == null) {
                            dirty.add(id);   // entering the slots: its output may predate deltas it saw unplaced
                        }
                        if (o != null) {
                            put(w, o);
                        }
                    }
                } else {
                    clear(w);
                }
            }
            for (int i = MAX_CARDS; i < Math.min(l.size(), MAX_CARDS + pushed); i++) {
                final int id = l.get(i).getId();
                if (where.remove(id) != null) {
                    positionChanged(id);
                }
            }
        }

        void build() {
            K_BUILT.increment();
            for (int z = 0; z < NUM_ZONES; z++) {
                if (z == 3) {
                    continue;
                }
                final List<Card> cs = new ArrayList<>();
                for (final Card c : CombatOverlay.cardsIn(owner(z), ZONE_TYPE[z])) {
                    if (c != null && c.getName() != null && !c.getName().isEmpty() && (z < 6 || zoneFor(c) == z)) {
                        cs.add(c);
                    }
                }
                if (z == 0) {
                    cs.addAll(playableFromExile(me, opp));   // after the hand, in handPos order, as the walk adds them
                }
                sortCanonical(cs, ZONE_MINE[z]);
                zones[z].addAll(cs);
                for (final Card c : cs) {
                    spot.put(c.getId(), new Spot(z, keyOf(c, ZONE_MINE[z]), c, posFor(c, z)));
                    relations(c.getId(), c);
                }
                refreshZone(z, 0, MAX_CARDS - 1, 0);
            }
            for (final forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
                stackEntry(si, 2);   // the stack as it is, in order; later entries arrive as MagicStack's events
            }
            assignStack();
            finishDirty();
            edgeDirty.addAll(hostOf.keySet());
            edgeDirty.addAll(exilerOf.keySet());
            edgeStackDirty = true;
            combatDirty = true;
            updateEdges();
            pending.clear();
            pendingGame = 0L;
            dirty.clear();
        }

        void process() {
            if (pending.isEmpty() && pendingGame == 0L && dirty.isEmpty() && !stackShape && entryDirty.isEmpty()) {
                K_QUIET.increment();
                return;
            }
            final int[] minIdx = new int[NUM_ZONES];
            java.util.Arrays.fill(minIdx, Integer.MAX_VALUE);
            final int[] maxIdx = new int[NUM_ZONES];
            final int[] inserted = new int[NUM_ZONES], removed = new int[NUM_ZONES];
            final List<Integer> toInsert = new ArrayList<>();
            // every named card out of its zone list first, then each back where its fresh key says: a binary search
            // must only meet keys that are current
            for (final int id : pending) {
                final Card c = g.azFindBuilt(id);
                final int nz = zoneFor(c);
                final Spot old = spot.get(id);
                final SortKey nk = nz < 0 ? null : keyOf(c, ZONE_MINE[nz]);
                final double np = nz < 0 ? Double.NaN : posFor(c, nz);
                relations(id, nz < 0 ? null : c);
                dirty.add(id);
                if (old != null && old.zone() == nz && old.card() == c && sameKey(old.key(), nk) && old.pos() == np) {
                    continue;
                }
                K_MOVED.increment();
                if (old != null) {
                    final int i = findSpot(old, id);
                    zones[old.zone()].remove(i);
                    minIdx[old.zone()] = Math.min(minIdx[old.zone()], i);
                    maxIdx[old.zone()] = Math.max(maxIdx[old.zone()], i);
                    removed[old.zone()]++;
                    spot.remove(id);
                    if (where.remove(id) != null) {
                        positionChanged(id);
                    }
                }
                if (nz >= 0) {
                    spot.put(id, new Spot(nz, nk, c, np));
                    toInsert.add(id);
                } else {
                    out.remove(id);
                }
            }
            for (final int id : toInsert) {
                final Spot s = spot.get(id);
                final int i = insertAt(s.zone(), s.key(), s.pos());
                zones[s.zone()].add(i, s.card());
                minIdx[s.zone()] = Math.min(minIdx[s.zone()], i);
                maxIdx[s.zone()] = Math.max(maxIdx[s.zone()], i);
                inserted[s.zone()]++;
            }
            for (int z = 0; z < NUM_ZONES; z++) {
                if (minIdx[z] < MAX_CARDS) {
                    // one card out and back in (a key change): only the slots between its two places moved; any other
                    // mix of moves can shift slots up to the last one
                    final int to = inserted[z] == 1 && removed[z] == 1 ? Math.min(maxIdx[z], MAX_CARDS - 1) : MAX_CARDS - 1;
                    refreshZone(z, minIdx[z], to, inserted[z]);
                }
            }
            // a host's delta: its entries' rows (and their place, if its name or controller moved)
            for (final int id : pending) {
                final List<forge.game.spellability.SpellAbilityStackInstance> es = hostEntries.get(id);
                if (es != null && !es.isEmpty()) {
                    entryDirty.addAll(es);
                    stackShape = true;
                }
            }
            if (stackShape || !entryDirty.isEmpty()) {
                assignStack();
            }
            finishDirty();
            updateEdges();
            pending.clear();
            pendingGame = 0L;
            dirty.clear();
        }

        /** Each marked placed card's row finished again: part A from EncodeRows (kept unless marked), placement here. */
        private void finishDirty() {
            // a copy: EncodeRows.row drops an entry whose card is a new object, which marks it here again
            for (final Integer id : dirty.toArray(new Integer[0])) {
                final Integer w = where.get(id);
                if (w == null) {
                    continue;
                }
                final int z = w / MAX_CARDS, s = w % MAX_CARDS;
                final Card c = zones[z].get(s);
                final Placed pl = new Placed(c, z, s, ZONE_MINE[z], null);
                final float[] a = EncodeRows.row(st, c, () -> features(pl, seat, slotV, zoneV, ctlV, hereV, hostileV));
                final float[] f = a.clone();
                placementFeatures(pl, seat, slotV, zoneV, ctlV, hereV, hostileV, f);
                final Out o = new Out(f, wordsOf(f), indexOf(maskedName(c, ZONE_MINE[z])));
                out.put(id, o);
                put(w, o);
                K_ROWS.increment();
            }
        }

        private static int[] wordsOf(float[] f) {
            boolean any = false;
            for (final float v : f) {
                if (v != 0f) {
                    any = true;
                    break;
                }
            }
            if (!any) {
                return null;
            }
            final int[] w = new int[f.length];
            for (int i = 0; i < f.length; i++) {
                w[i] = Float.floatToRawIntBits(f[i]);
            }
            return w;
        }

        /**
         * The stack's slots from the kept entries (collectStack's rule: named hosts, in stack order, the first MAX_CARDS):
         * an entry's row is computed only when it is new, its host had a delta, whose it is changed, or its slot moved (a
         * stack row reads its own depth); a card whose first placement moved is re-placed.
         */
        private void assignStack() {
            K_STACK.increment();
            WalkCensus.table("kept: stack entries re-placed (a stack event or a host's delta)", entries.size());
            final List<Player> ps = g.getPlayers();
            final ArrayList<Placed> np = new ArrayList<>();
            for (final forge.game.spellability.SpellAbilityStackInstance si : entries) {
                final Card host = si == null ? null : si.getSourceCard();
                if (host == null || host.getName() == null || host.getName().isEmpty()) {
                    continue;
                }
                if (np.size() >= MAX_CARDS) {
                    break;
                }
                final boolean mine = host.getController() != null && ps.indexOf(host.getController()) == seat;
                np.add(new Placed(host, 3, np.size(), mine, si));
            }
            final Placed[] ns = np.toArray(new Placed[0]);
            final HashMap<Integer, Integer> nw = new HashMap<>();
            for (int i = 0; i < ns.length; i++) {
                nw.putIfAbsent(ns[i].card().getId(), i);
            }
            final java.util.Set<Integer> moved = new java.util.HashSet<>();
            for (final Map.Entry<Integer, Integer> e : stackWhere.entrySet()) {
                if (!e.getValue().equals(nw.get(e.getKey()))) {
                    moved.add(e.getKey());
                }
            }
            for (final Integer id : nw.keySet()) {
                if (!stackWhere.containsKey(id)) {
                    moved.add(id);
                }
            }
            final int was = stack.length;
            boolean reshaped = ns.length != was;
            for (int i = 0; i < Math.min(was, ns.length) && !reshaped; i++) {
                reshaped = stack[i].si() != ns[i].si();
            }
            stack = ns;
            stackWhere.clear();
            stackWhere.putAll(nw);
            for (final int id : moved) {
                positionChanged(id);
                if (where.containsKey(id)) {
                    dirty.add(id);   // its controller and slot as the views answer them come from its first placement
                }
            }
            for (int i = 0; i < ns.length; i++) {
                final Placed pl = ns[i];
                Out o = entryOut.get(pl.si());
                if (o == null || entryDirty.contains(pl.si()) || !Boolean.valueOf(pl.mine()).equals(entryMine.get(pl.si()))
                        || !Integer.valueOf(i).equals(entrySlot.get(pl.si()))) {
                    final float[] f = features(pl, seat, slotV, zoneV, ctlV, hereV, hostileV);
                    o = new Out(f, wordsOf(f), indexOf(maskedName(pl.card(), pl.mine())));
                    entryOut.put(pl.si(), o);
                    entryMine.put(pl.si(), pl.mine());
                    entrySlot.put(pl.si(), i);
                    entryTarget.put(pl.si(), targetOf(pl.si()));
                    reshaped = true;   // its relations as the edges read them may have moved with it
                    K_ROWS.increment();
                }
                final int w = 3 * MAX_CARDS + i;
                if (rows[w] != o.row() || zi[w] != o.zi()) {
                    put(w, o);
                }
            }
            for (int i = ns.length; i < Math.max(was, ns.length); i++) {
                clear(3 * MAX_CARDS + i);
            }
            entryDirty.clear();
            stackShape = false;
            if (reshaped) {
                edgeStackDirty = true;
            }
        }

        /** One placement's own edges (cardEdges' relations for it, in its order), flat; empty when it carries none. */
        private int[] placementEdges(Placed pl, int target) {
            final int[][] e = new int[6][CARD_EDGE_COLS];
            for (final int[] row : e) {
                java.util.Arrays.fill(row, -1);
            }
            int n = 0;
            final Card c = pl.card();
            n = addRelation(e, n, whereV, pl, hostCardId(c), EDGE_REL_ATTACHED, seat);
            n = addRelation(e, n, whereV, pl, exiledWithId(c), EDGE_REL_EXILED_WITH, seat);
            if (pl.zone() == 3) {
                n = addRelation(e, n, whereV, pl, target, EDGE_REL_TARGETS, seat);
            }
            final int[] out = new int[n * CARD_EDGE_COLS];
            for (int i = 0; i < n; i++) {
                System.arraycopy(e[i], 0, out, i * CARD_EDGE_COLS, CARD_EDGE_COLS);
            }
            return out;
        }

        /**
         * The edges: the placements a change named get their own edges again (removed first, then placed, so a slot one
         * card left and another took is not confused); the stack's entries when the stack moved; the combat's when the
         * combat did. The output is their walk-order concatenation and then the combat's, cut at MAX_CARD_EDGES as
         * cardEdges' sequential check cuts it.
         */
        private void updateEdges() {
            if (edgeDirty.isEmpty() && !edgeStackDirty && !combatDirty) {
                return;
            }
            K_EDGES.increment();
            for (final int id : edgeDirty) {
                final Integer k = edgeKeyOf.remove(id);
                if (k != null) {
                    edgesAt.remove(k);
                }
            }
            for (final int id : edgeDirty) {
                final Integer w = where.get(id);
                if (w == null || !hostOf.containsKey(id) && !exilerOf.containsKey(id)) {
                    continue;
                }
                final int z = w / MAX_CARDS, s = w % MAX_CARDS;
                final int[] e = placementEdges(new Placed(zones[z].get(s), z, s, ZONE_MINE[z], null), -1);
                if (e.length > 0) {
                    edgesAt.put(w, e);
                    edgeKeyOf.put(id, w);
                }
            }
            edgeDirty.clear();
            if (edgeStackDirty) {
                edgesAt.subMap(3 * MAX_CARDS, 4 * MAX_CARDS).clear();
                stackEdgeIds.clear();
                WalkCensus.table("kept: stack edges re-derived (the stack reshaped, or a card they name moved)", stack.length);
                for (int i = 0; i < stack.length; i++) {
                    final Card h = stack[i].card();
                    final int t = entryTarget.getOrDefault(stack[i].si(), -1);
                    stackEdgeIds.add(h.getId());
                    stackEdgeIds.add(hostCardId(h));
                    stackEdgeIds.add(exiledWithId(h));
                    if (t >= 0 && t < PLAYER_KEY) {
                        stackEdgeIds.add(t);
                    }
                    final int[] e = placementEdges(stack[i], t);
                    if (e.length > 0) {
                        edgesAt.put(3 * MAX_CARDS + i, e);
                    }
                }
                edgeStackDirty = false;
            }
            if (combatDirty) {
                final int[][] e = new int[MAX_CARD_EDGES][CARD_EDGE_COLS];
                for (final int[] row : e) {
                    java.util.Arrays.fill(row, -1);
                }
                combatIds.clear();
                final forge.game.combat.Combat combat = g.getCombat();
                if (combat != null) {
                    WalkCensus.table("kept: combat edges re-derived (a combatant changed or moved)", combat.getAttackers().size());
                    for (final Card a : combat.getAttackers()) {
                        combatIds.add(a.getId());
                        for (final Card b : combat.getBlockers(a)) {
                            combatIds.add(b.getId());
                        }
                    }
                }
                final int n = addCombatEdges(g, e, 0, whereV, seat);
                combatEdges = new int[n * CARD_EDGE_COLS];
                for (int i = 0; i < n; i++) {
                    System.arraycopy(e[i], 0, combatEdges, i * CARD_EDGE_COLS, CARD_EDGE_COLS);
                }
                combatDirty = false;
            }
            int n = 0;
            int visited = 0;
            for (final int[] e : edgesAt.values()) {
                if (n >= MAX_CARD_EDGES) {
                    break;   // the output is full: cardEdges' sequential check drops the rest
                }
                visited++;
                for (int i = 0; i < e.length && n < MAX_CARD_EDGES; i += CARD_EDGE_COLS) {
                    System.arraycopy(e, i, edges, n * CARD_EDGE_COLS, CARD_EDGE_COLS);
                    n++;
                }
            }
            WalkCensus.table("kept: edge entries assembled into the output (at most MAX_CARD_EDGES edges)", visited);
            for (int i = 0; i < combatEdges.length && n < MAX_CARD_EDGES; i += CARD_EDGE_COLS) {
                System.arraycopy(combatEdges, i, edges, n * CARD_EDGE_COLS, CARD_EDGE_COLS);
                n++;
            }
            nEdges = n;
        }

        void emit() {
            K_ENCODES.increment();
            version++;
        }

        Map<Integer, int[]> slotView() {
            return whereV;
        }

        /** -Daz.encodeaudit: the kept zone indices, rows and edges against the full walk's. */
        void audit() {
            if (collapsing(g, seat)) {
                return;                                     // the walk collapses a zone here; the kept layout is not read
            }
            K_AUDITED.increment();
            final int[][] fzi = zoneIdx(g, seat);
            final float[][][] fzf = zoneFeat(g, seat);
            final int[][] fce = cardEdges(g, seat);
            final StringBuilder d = new StringBuilder();
            for (int z = 0; z < NUM_ZONES; z++) {
                for (int s = 0; s < MAX_CARDS; s++) {
                    final int w = z * MAX_CARDS + s;
                    if (fzi[z][s] != zi[w]) {
                        d.append(String.format(" zi[%d][%d] %d->%d", z, s, zi[w], fzi[z][s]));
                    }
                    if (!java.util.Arrays.equals(rows[w], fzf[z][s])) {
                        final String nm = z == 3 ? (s < stack.length ? stack[s].card().getName() : "-")
                                : (s < zones[z].size() ? zones[z].get(s).getName() : "-");
                        d.append(String.format(" row[%d][%d] (%s)", z, s, nm));
                        for (int f = 0; f < CARD_FEAT_DIM; f++) {
                            if (rows[w][f] != fzf[z][s][f]) {
                                d.append(' ').append(f).append(':').append(rows[w][f]).append("->").append(fzf[z][s][f]);
                            }
                        }
                    }
                }
            }
            int fn = 0;
            for (final int[] row : fce) {
                if (row[0] < 0) {
                    continue;
                }
                if (fn >= nEdges || !java.util.Arrays.equals(row, java.util.Arrays.copyOfRange(edges, fn * CARD_EDGE_COLS,
                        (fn + 1) * CARD_EDGE_COLS))) {
                    d.append(" edge ").append(fn).append(' ').append(java.util.Arrays.toString(row));
                }
                fn++;
            }
            if (fn != nEdges) {
                d.append(" edges ").append(nEdges).append("->").append(fn);
            }
            if (d.length() > 0 && K_WRONG.incrementAndGet() <= 25) {
                System.out.println("[keptaudit] seat " + seat + ":" + d + " | " + SelfPlay.GAME_LABEL.get() + " turn "
                        + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase());
            }
        }
    }
}
