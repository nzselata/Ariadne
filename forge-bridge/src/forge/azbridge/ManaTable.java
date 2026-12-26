package forge.azbridge;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayLife;
import forge.game.cost.CostSacrifice;
import forge.game.cost.CostTap;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

/**
 * Each player's mana sources, MAINTAINED as the game changes, and what the planner can pay read from
 * them. Legal-move enumeration asks "can our seat pay for this?" of the planner (ManaPlans.hasPlan: the planner is what
 * pays for our seat), and the planner's input -- the player's sources -- was rebuilt by walking the battlefield and
 * modelling every mana ability at every question.
 *
 * <h2>The table</h2>
 * Per player: one entry per battlefield card that has a mana ability, holding ManaPlans.sourceOf's model of that card
 * (or none, while it makes no mana: tapped, summoning-sick). An entry is rebuilt when its card changes, and only then:
 * the changes are the typed deltas of the kinds a model reads (Deltas.MANA), and the start of a turn for the creatures (summoning sickness ends without an event). A card whose model reads beyond itself -- an activation condition, an amount that is a
 * formula, a cost that taps, sacrifices or exiles something else, a fodder outlet -- is board-reading: its entry is
 * rebuilt when a card on its side's battlefield joins, leaves or changes what it can read, when any card elsewhere is
 * named, or when a player's life moves. When a static modifies activation costs (ManaPlans.abilityCostsModified), every
 * entry is.
 *
 * <h2>What a question reads</h2>
 * The planner's answer for a cost is derived from the table and kept until the player's table changes: a source tapped,
 * one arriving, one granted or losing an ability re-matches the costs asked again; a card drawn, a creature without a
 * mana ability entering, the other player's changes do not. The cost due itself (raises, reductions) is read at each
 * question (ManaPlans.planKey). -Daz.incsourcesaudit compares the table with payableSources' walk, and its answers with
 * hasPlan's, at every question.
 */
public final class ManaTable {

    static final boolean AUDIT = AzFlags.on("incsourcesaudit");

    private ManaTable() {
    }

    /** One player's side of the table. */
    private static final class Side {
        final Player player;
        /** Battlefield cards with a mana ability, by id, in the order they were first seen. */
        final LinkedHashMap<Integer, Card> potential = new LinkedHashMap<>();
        final LinkedHashMap<Integer, ManaPlans.Source> entries = new LinkedHashMap<>();
        /** Per entry: its two models (with and without its {T} abilities) and the signature they were built at. */
        final HashMap<Integer, ManaPlans.Source[]> models = new HashMap<>();
        final HashMap<Integer, Object[]> sigs = new HashMap<>();
        /** Entries picked without their {T} abilities for summoning sickness (re-picked when the turn changes). */
        final Set<Integer> sick = new HashSet<>();
        /** Entries whose model reads "another untapped creature", and those reading the phase or the stack. */
        final Set<Integer> tapOthers = new HashSet<>(), phaseReaders = new HashSet<>();
        /** The player's battlefield as last seen (ids), what a board reader can read of each, the untapped creatures. */
        final Set<Integer> onField = new HashSet<>(), untapped = new HashSet<>();
        final HashMap<Integer, Object[]> boardSigs = new HashMap<>();
        boolean otherWas;
        final HashMap<Integer, String> shapes = new HashMap<>();
        final Set<Integer> boardReading = new HashSet<>();
        final Set<Integer> outlets = new HashSet<>();
        /** *** AN OUTLET'S MANA DEPENDS ON CARDS THAT ARE NOT SOURCES. *** The cards some outlet may tap or sacrifice
         *  now (Grand Architect's untapped blue creatures): a plan's mana changes when one taps, leaves or stops
         *  qualifying, though no source's entry does, so the set is kept per changed card and a change of it moves the
         *  version like a changed entry. The union of the outlets' own sets: each outlet's set is built once when it
         *  arrives or its own signature moves, dropped when it leaves, and otherwise kept per named card. */
        final Set<Integer> fodder = new HashSet<>();
        /** Each outlet's own fodder; how many outlets each fodder card serves (the union is the cards counted). */
        final HashMap<Integer, Set<Integer>> fodderOf = new HashMap<>();
        final HashMap<Integer, Integer> fodderCount = new HashMap<>();
        /** Outlets that arrived, left or were remodelled with a new signature since the table last looked. */
        final Set<Integer> outletsMoved = new HashSet<>();
        /** The untapped creatures and artifacts (what convoke and improvise tap), and a counter of its changes. */
        final Set<Integer> tapPayers = new HashSet<>();
        long tapPayVer;
        long version;
        List<ManaPlans.Source> list;
        final HashMap<String, Boolean> answers = new HashMap<>();
        long answersVersion = -1;
        /** Next-turn answers (ManaPlans.maxRepeatsNextTurn, paysTogetherNextTurn) at this version, keyed with the ids
         *  that stay tapped (a "doesn't untap" effect can arrive without moving the version). */
        final HashMap<String, Integer> nextAnswers = new HashMap<>();
        long nextAnswersVersion = -1;
        /** ManaHall: N(S) per colour subset over the entries the model expresses, and how many it does not. */
        final int[] hallN = new int[64];
        final int[] hallComplex = new int[1];
        /** Battlefield cards holding a ramp step's untapper (UntapRamp.isRampUntapper), kept as cards are named. */
        final Set<Integer> untapIds = new HashSet<>();

        Side(Player player) {
            this.player = player;
        }
    }

    private static final class Table {
        final Side[] sides;
        int turnSeen = Integer.MIN_VALUE;
        /** A copy's table just mapped from its parent's: the ids its changes name are remodelled at the next update,
         *  since the signatures were read from the copy's cards as they are now, which can hide those changes. */
        boolean fresh;
        /** a player's life moved since the table last looked (board readers may count it). */
        boolean lifeMoved;
        /** Updates that changed something (a copy holding this table maps it only if this has not moved). */
        long updates;
        /** The cards changes named since the table last looked (MStatics' change stream). */
        final Set<Integer> pending = new HashSet<>();
        boolean built;
        long phaseKey;

        Table(Game g) {
            final List<Player> ps = g.getRegisteredPlayers();
            sides = new Side[ps.size()];
            for (int i = 0; i < sides.length; i++) {
                sides[i] = new Side(ps.get(i));
            }
        }

        Side side(Player p) {
            for (final Side s : sides) {
                if (s.player == p) {
                    return s;
                }
            }
            return null;
        }
    }

    /**
     * *** A COPY TAKES NOTHING AT COPY TIME. *** It holds its parent's table (and how many updates the parent had made
     * then), the card mapping, and the names its own changes add; the table is mapped onto the copy's objects at the
     * copy's first question, if the parent's table has not moved since (a copy runs while its parent waits; if it has,
     * the copy builds its own: counted). A copy that never asks maps nothing.
     */
    private static final class Held {
        final Table live;
        final java.util.function.Function<Card, Card> map;
        final long liveUpdates;

        Held(Table live, java.util.function.Function<Card, Card> map, long liveUpdates) {
            this.live = live;
            this.map = map;
            this.liveUpdates = liveUpdates;
        }
    }

    static final java.util.concurrent.atomic.AtomicLong RESEEDED_REBUILT = new java.util.concurrent.atomic.AtomicLong(),
            FRESH_REMODELLED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong HELD = new java.util.concurrent.atomic.AtomicLong(),
            HELD_MOVED = new java.util.concurrent.atomic.AtomicLong(),
            SEED_IN_PAYMENT = new java.util.concurrent.atomic.AtomicLong();

    private static Table table(Game g) {
        Object o = g.azManaTable;
        if (o instanceof Held h) {
            g.azManaTable = null;
            if (h.live.updates != h.liveUpdates) {
                HELD_MOVED.incrementAndGet();
            } else {
                mapFrom(g, h.live, h.map);
            }
            o = g.azManaTable;
        }
        if (o == null) {
            o = new Table(g);
            g.azManaTable = o;
        }
        return (Table) o;
    }

    /**
     * *** A COPY TAKES ITS LIVE GAME'S TABLE; IT NEVER WALKS ITS BATTLEFIELD TO BUILD ONE. *** The copy is the live game
     * at copy time: each entry's two models are remapped to the copy's objects (ManaPlans.remap), its signature is read
     * again on the copy's card, and the sets of ids carry over; the live table is brought up to date first, so the live
     * game's unread names become the copy's. When a
     * model does not map the copy builds its own at its first question (counted). {@code liveMark} is unused.
     */
    public static void seed(Game copy, Game live, long liveMark, java.util.function.Function<Card, Card> map) {
        if (copy == null) {
            return;
        }
        if (copy.azManaTable instanceof Table own && own.built) {
            // the copy asked before and drained its own changes into its table: re-seeded (restored to the live game),
            // it reads its battlefield again rather than take a parent's table that would hide what it drained
            own.built = false;
            RESEEDED_REBUILT.incrementAndGet();
            return;
        }
        copy.azManaTable = null;
        if (live == null || map == null) {
            return;
        }
        if (live.azManaTable instanceof Held lh) {
            // a copy of a copy that never asked: the grandparent's table, through both mappings
            final Held h = new Held(lh.live, lh.map.andThen(c -> c == null ? null : map.apply(c)), lh.liveUpdates);
            copy.azManaTable = h;
            HELD.incrementAndGet();
        } else if (live.azManaTable instanceof Table lt && lt.built) {
            // *** THE COPY TAKES THE TABLE AS OF NOW, NOT AS OF ITS LAST QUESTION. *** Changes the live game made since its
            // table last looked sit undrained in its delta sink, which the copy does not inherit: taken as it stands, the
            // table hands the copy a card in a state the board has left (a creature a pre-combat layer tapped to pay,
            // untapped since). Brought up to date first -- except inside a payment, where the table must not model a
            // half-paid cost: there the copy builds its own from its battlefield.
            if (ManaPlans.inPayment()) {
                SEED_IN_PAYMENT.incrementAndGet();
                return;
            }
            update(live, lt);
            copy.azManaTable = new Held(lt, map, lt.updates);
            HELD.incrementAndGet();
        }
    }

    /** The parent's table mapped onto the copy's objects (the copy's first question). */
    private static void mapFrom(Game copy, Table lt, java.util.function.Function<Card, Card> map) {
        final Table ct = new Table(copy);
        if (ct.sides.length != lt.sides.length) {
            SEED_FAILED.incrementAndGet();
            Failures.fail("ManaTable.mapFrom", "the parent's mana table did not map onto the copy: the copy builds its own");
            return;
        }
        for (int i = 0; i < ct.sides.length; i++) {
            final Side ls = lt.sides[i];
            final Side cs = ct.sides[i];
            if (ls.player.getId() != cs.player.getId()) {
                SEED_FAILED.incrementAndGet();
                Failures.fail("ManaTable.mapFrom", "the parent's mana table did not map onto the copy: the copy builds its own");
                return;
            }
            WalkCensus.table("mana table mapped per copy", ls.potential.size() + ls.boardSigs.size());
            for (final Map.Entry<Integer, Card> e : ls.potential.entrySet()) {
                final Card c = map.apply(e.getValue());
                final ManaPlans.Source[] lm = ls.models.get(e.getKey());
                if (c == null || lm == null) {
                    SEED_FAILED.incrementAndGet();
                    Failures.fail("ManaTable.mapFrom", "the parent's mana table did not map onto the copy: the copy builds its own");
                    return;
                }
                final ManaPlans.Source up = lm[0] == null ? null : ManaPlans.remap(lm[0], map);
                final ManaPlans.Source down = lm[1] == null ? null : ManaPlans.remap(lm[1], map);
                if (lm[0] != null && up == null || lm[1] != null && down == null) {
                    SEED_FAILED.incrementAndGet();
                    Failures.fail("ManaTable.mapFrom", "the parent's mana table did not map onto the copy: the copy builds its own");
                    return;
                }
                cs.potential.put(e.getKey(), c);
                cs.models.put(e.getKey(), new ManaPlans.Source[]{up, down});
                cs.sigs.put(e.getKey(), new Object[]{c, c.azGen, c.getController(), String.valueOf(c.getCounters())});
                final ManaPlans.Source cur = ls.entries.get(e.getKey());
                if (cur != null) {
                    cs.entries.put(e.getKey(), cur == lm[0] ? up : down);
                }
            }
            cs.shapes.putAll(ls.shapes);
            cs.boardReading.addAll(ls.boardReading);
            cs.outlets.addAll(ls.outlets);
            cs.fodder.addAll(ls.fodder);
            for (final Map.Entry<Integer, Set<Integer>> e : ls.fodderOf.entrySet()) {
                cs.fodderOf.put(e.getKey(), new HashSet<>(e.getValue()));
            }
            cs.fodderCount.putAll(ls.fodderCount);
            cs.outletsMoved.addAll(ls.outletsMoved);
            cs.tapPayers.addAll(ls.tapPayers);
            cs.untapIds.addAll(ls.untapIds);
            System.arraycopy(ls.hallN, 0, cs.hallN, 0, 64);
            cs.hallComplex[0] = ls.hallComplex[0];
            cs.tapPayVer = ls.tapPayVer;
            cs.sick.addAll(ls.sick);
            cs.tapOthers.addAll(ls.tapOthers);
            cs.phaseReaders.addAll(ls.phaseReaders);
            cs.onField.addAll(ls.onField);
            cs.untapped.addAll(ls.untapped);
            for (final Integer id : ls.boardSigs.keySet()) {
                final Card c = copy.findById(id);
                if (c != null) {
                    cs.boardSigs.put(id, boardSig(c));
                }
            }
            cs.otherWas = ls.otherWas;
            cs.version = ls.version;
            cs.answers.putAll(ls.answers);       // facts about the same state, keyed by text
            cs.answersVersion = ls.answersVersion;
        }
        ct.pending.addAll(lt.pending);
        ct.turnSeen = lt.turnSeen;
        ct.phaseKey = lt.phaseKey;
        ct.built = true;
        ct.fresh = true;
        copy.azManaTable = ct;
        SEEDED.incrementAndGet();
    }

    static final java.util.concurrent.atomic.AtomicLong FODDER_FROM_SETS = new java.util.concurrent.atomic.AtomicLong();

    /** The cards of these ids on the player's battlefield, in its order (the maintained order keys). */
    private static List<Card> byPosition(Side s, java.util.Collection<Integer> ids) {
        final List<Card> out = new ArrayList<>(ids.size());
        for (final int id : ids) {
            final Card c = onBattlefield(s.player, id);
            if (c != null) {
                out.add(c);
            }
        }
        if (out.size() > 1) {
            out.sort((a, b) -> Double.compare(forge.game.zone.Zone.azPosOf(a), forge.game.zone.Zone.azPosOf(b)));
        }
        return out;
    }

    // ---------------------------------------------------------------- the model of one card

    /** Parameters of a mana ability that say nothing beyond the card itself. */
    private static final Set<String> SELF_PARAMS = Set.of("AB", "Cost", "Produced", "SpellDescription", "Amount", "AILogic",
            "PrecostDesc", "CostDesc", "StackDescription", "RestrictValid", "Activator", "AnyPlayer", "NonBasicSpell",
            "SpellDescriptionTemplate");

    /** Whether this card's model reads beyond the card: rebuilt at any change, not only its own (see the class note). */
    private static boolean readsBoard(Card c) {
        return boardReason(c) != null;
    }

    /** Why readsBoard: the first thing in the card's mana abilities that reads beyond it, or null. */
    static String boardReason(Card c) {
        for (final SpellAbility ma : c.getManaAbilities()) {
            for (final String k : ma.getMapParams().keySet()) {
                if (!SELF_PARAMS.contains(k)) {
                    return "param " + k + "=" + ma.getParam(k);
                }
            }
            final String amount = ma.getParam("Amount");
            if (amount != null && !amount.trim().matches("\\d+")) {
                return "amount " + amount;
            }
            if (ma.getSubAbility() != null) {
                return "sub-ability";     // a rider, a self-damage whose amount may read the board: rebuilt with it
            }
            if (ma.getPayCosts() != null) {
                for (final CostPart part : ma.getPayCosts().getCostParts()) {
                    if (part instanceof CostTap || part instanceof CostPartMana) {
                        continue;
                    }
                    if (part instanceof CostPayLife && part.getAmount() != null && part.getAmount().matches("\\d+")) {
                        continue;
                    }
                    if (part instanceof CostSacrifice cs && cs.payCostFromSource()) {
                        continue;
                    }
                    if (part instanceof forge.game.cost.CostRemoveCounter && part.payCostFromSource()) {
                        continue;     // its own counters: in the signature
                    }
                    return "cost " + part.getClass().getSimpleName();
                }
            }
        }
        return null;
    }

    private static boolean isOutlet(Card c) {
        for (final SpellAbility ma : c.getManaAbilities()) {
            if (ManaPlans.fodderPart(ma) != null) {
                return true;
            }
        }
        return false;
    }

    /** The card with this id on the player's battlefield (phased-out excluded, as the zone's cards are read), or null. */
    private static Card onBattlefield(Player p, int id) {
        final forge.game.zone.Zone z = p.getZone(ZoneType.Battlefield);
        if (z == null) {
            return null;
        }
        final Card c = ZoneCarriers.byId(z, id, () -> ((forge.game.zone.PlayerZoneBattlefield) z).getCards(false));
        return c == null || c.isPhasedOut() ? null : c;
    }

    /** Whether {@code c} is fodder now for the outlet {@code a}: withFodder's test, for one card and one outlet. */
    private static boolean fodderFor(Side s, Card a, Card c) {
        for (final SpellAbility ma : a.getManaAbilities()) {
            final forge.game.cost.CostPart cs = ManaPlans.fodderPart(ma);
            if (cs == null) {
                continue;
            }
            ma.setActivatingPlayer(s.player);
            if (!c.isValid(cs.getType().split(";"), s.player, a, ma)) {
                continue;
            }
            final boolean ok = cs instanceof forge.game.cost.CostTapType ct
                    ? !c.isTapped() && (c != a || ct.canTapSource) : c.canBeSacrificedBy(ma, true);
            if (ok) {
                return true;
            }
        }
        return false;
    }

    /** {@code id} in or out of outlet {@code oid}'s fodder; the union follows the counts. True when the union moved. */
    private static boolean setFodder(Side s, int oid, int id, boolean in) {
        final Set<Integer> own = s.fodderOf.get(oid);
        if (own == null || own.contains(id) == in) {
            return false;
        }
        if (in) {
            own.add(id);
            if (s.fodderCount.merge(id, 1, Integer::sum) == 1) {
                s.fodder.add(id);
                return true;
            }
        } else {
            own.remove(id);
            if (s.fodderCount.merge(id, -1, Integer::sum) == 0) {
                s.fodderCount.remove(id);
                s.fodder.remove(id);
                return true;
            }
        }
        return false;
    }

    /** An outlet arrived, left or changed its own signature: its old set goes; an outlet now has its set built once. */
    private static void rebuildOutlet(Side s, int oid) {
        final Set<Integer> old = s.fodderOf.get(oid);
        if (old != null) {
            for (final Integer id : new ArrayList<>(old)) {
                setFodder(s, oid, id, false);
            }
            s.fodderOf.remove(oid);
        }
        final Card a = s.outlets.contains(oid) ? onBattlefield(s.player, oid) : null;
        if (a == null) {
            return;
        }
        s.fodderOf.put(oid, new HashSet<>());
        for (final Card c : s.player.getZone(ZoneType.Battlefield).getCards()) {
            if (fodderFor(s, a, c)) {
                setFodder(s, oid, c.getId(), true);
            }
        }
        FODDER_REBUILDS.incrementAndGet();
    }

    /** A named card against each outlet's set. True when the union moved. */
    private static boolean retestFodder(Side s, int id) {
        final Card c = onBattlefield(s.player, id);
        boolean moved = false;
        for (final Integer oid : new ArrayList<>(s.fodderOf.keySet())) {
            final Card a = c == null ? null : onBattlefield(s.player, oid);
            moved |= setFodder(s, oid, id, a != null && fodderFor(s, a, c));
        }
        return moved;
    }

    /**
     * *** A CARD IS MODELLED WHEN WHAT ITS MANA READS CHANGES, NEVER WHEN IT TAPS. *** Each entry holds two models: with
     * its {T} abilities (untapped, not summoning-sick) and without them. A tap, an untap or sickness ending picks the
     * other one. The card is re-modelled when its signature moves -- its object (a zone change makes a new one), its
     * trait version (Card.azGen: abilities, keywords, types, statics written to it), its controller, its counters, what
     * is attached to it -- or
     * when a count it reads moves (board-reading cards: a card on its controller's battlefield joined, left, or changed
     * its traits, power or cost; sorcery-speed cards: the phase or the stack moved; "tap another creature" cards: the
     * player went from some to no untapped creatures or back).
     */
    private static boolean sync(Side s, int id, Card c, boolean otherCreature) {
        if (c == null || c.getManaAbilities().isEmpty()) {
            return drop(s, id);
        }
        final Object[] sig = {c, c.azGen, c.getController(), String.valueOf(c.getCounters()), attachedIds(c)};
        final Object[] was = s.sigs.get(id);
        if (was == null || !java.util.Arrays.equals(was, sig) || !s.models.containsKey(id)) {
            return remodel(s, id, c, otherCreature);
        }
        AVAIL_ONLY.incrementAndGet();
        return reselect(s, id, c);
    }

    /** The ids of what is attached to {@code c}: its model reads an Aura's "tapped for mana" trigger (Verdant Haven),
     *  and an attachment moves no trait version, so it is part of the signature. */
    private static String attachedIds(Card c) {
        if (!c.hasCardAttachments()) {
            return "";
        }
        final StringBuilder sb = new StringBuilder();
        for (Card a : c.getAttachedCards()) {
            sb.append(a.getId()).append(',');
        }
        return sb.toString();
    }

    private static boolean drop(Side s, int id) {
        if (s.fodderOf.containsKey(id)) {
            s.outletsMoved.add(id);
        }
        s.potential.remove(id);
        s.shapes.remove(id);
        s.boardReading.remove(id);
        s.outlets.remove(id);
        s.models.remove(id);
        s.sigs.remove(id);
        s.sick.remove(id);
        s.tapOthers.remove(id);
        s.phaseReaders.remove(id);
        final ManaPlans.Source was = s.entries.remove(id);
        ManaHall.apply(s.hallN, s.hallComplex, was, -1);
        return was != null;
    }

    private static boolean remodel(Side s, int id, Card c, boolean otherCreature) {
        REMODELS.incrementAndGet();
        s.potential.put(id, c);
        mark(s.boardReading, id, readsBoard(c));
        mark(s.outlets, id, isOutlet(c));
        boolean tapOther = false, phase = false;
        for (final SpellAbility ma : c.getManaAbilities()) {
            if (ma.getPayCosts() != null) {
                for (final CostPart part : ma.getPayCosts().getCostParts()) {
                    tapOther |= part instanceof forge.game.cost.CostTapType && !part.payCostFromSource();
                }
            }
            phase |= ma.hasParam("Planeswalker") || ma.hasParam("SorcerySpeed") || ma.hasParam("ActivationPhases")
                    || ma.hasParam("ActivationLimit") || ma.hasParam("PlayerTurn") || ma.hasParam("OpponentTurn");
        }
        mark(s.tapOthers, id, tapOther);
        mark(s.phaseReaders, id, phase);
        s.models.put(id, new ManaPlans.Source[]{ManaPlans.sourceOf(c, s.player, otherCreature, false),
                ManaPlans.sourceOf(c, s.player, otherCreature, true)});
        final Object[] sig = {c, c.azGen, c.getController(), String.valueOf(c.getCounters()), attachedIds(c)};
        // an outlet's fodder test reads the outlet's object, abilities and controller: its set is rebuilt only when
        // they move, never on a board-reading or phase remodel that left them as they were
        if ((s.outlets.contains(id) || s.fodderOf.containsKey(id)) && !java.util.Arrays.equals(sig, s.sigs.get(id))) {
            s.outletsMoved.add(id);
        }
        s.sigs.put(id, sig);
        return reselect(s, id, c);
    }

    private static void mark(Set<Integer> set, int id, boolean in) {
        if (in) {
            set.add(id);
        } else {
            set.remove(id);
        }
    }

    /** The model for the card's availability now; true when the side's sources changed. */
    private static boolean reselect(Side s, int id, Card c) {
        final boolean sick = c.isCreature() && c.hasSickness();
        mark(s.sick, id, sick);
        final ManaPlans.Source[] m = s.models.get(id);
        final ManaPlans.Source src = m == null ? null : c.isTapped() || sick ? m[1] : m[0];
        final String shape = src == null ? null : shape(src);
        final String was = s.shapes.get(id);
        final ManaPlans.Source wasSrc;
        if (src == null) {
            wasSrc = s.entries.remove(id);
            s.shapes.remove(id);
        } else {
            wasSrc = s.entries.put(id, src);
            s.shapes.put(id, shape);
        }
        if (wasSrc != src) {
            ManaHall.apply(s.hallN, s.hallComplex, wasSrc, -1);   // the counts follow the entry, by its change alone
            ManaHall.apply(s.hallN, s.hallComplex, src, 1);
        }
        // the list hands its Source objects to payment: a card's new object at the same shape is a change too
        return !java.util.Objects.equals(was, shape) || wasSrc != src;
    }

    /** What a board-reading card can read of another card: present, traits, controller, power, cost. */
    private static Object[] boardSig(Card c) {
        return new Object[]{c, c.azGen, c.getController(), c.getNetPower(), String.valueOf(c.getManaCost())};
    }

    /** Everything a plan reads of a source, as text: two models with the same shape plan identically. */
    static String shape(ManaPlans.Source s) {
        return s.card.getId() + " " + java.util.Arrays.toString(s.colors) + java.util.Arrays.toString(s.amt)
                + java.util.Arrays.toString(s.life) + java.util.Arrays.toString(s.cost) + " " + s.amount + " "
                + s.nonFungible + s.convoke + s.choosesColor + " " + s.sideEffect + " " + s.bundlesKey() + " "
                + (s.tapOther == null ? "" : s.tapOther.toString());
    }

    /** A game's first question: the battlefield read once per player. */
    private static void rebuildAll(Side s) {
        for (final Integer id : new ArrayList<>(s.potential.keySet())) {
            drop(s, id);
        }
        s.onField.clear();
        s.boardSigs.clear();
        s.untapped.clear();
        s.tapPayers.clear();
        s.untapIds.clear();
        s.tapPayVer++;
        for (final Card c : s.player.getZone(ZoneType.Battlefield).getCards()) {
            s.onField.add(c.getId());
            mark(s.untapIds, c.getId(), UntapRamp.hasRampUntapper(c));
            s.boardSigs.put(c.getId(), boardSig(c));
            if (c.isCreature() && !c.isTapped()) {
                s.untapped.add(c.getId());
            }
            if ((c.isCreature() || c.isArtifact()) && !c.isTapped()) {
                s.tapPayers.add(c.getId());
            }
        }
        s.otherWas = !s.untapped.isEmpty();
        for (final Card c : s.player.getZone(ZoneType.Battlefield).getCards()) {
            sync(s, c.getId(), c, s.otherWas);
        }
        for (final Integer oid : new ArrayList<>(s.outletsMoved)) {
            rebuildOutlet(s, oid);
        }
        s.outletsMoved.clear();
        s.version++;
        s.list = null;
        FULL_REBUILDS.incrementAndGet();
    }

    private static long phaseKey(Game g) {
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        long h = ph.getPhase() == null ? -1 : ph.getPhase().ordinal();
        h = h * 1000003L + ph.getTurn();
        h = h * 1000003L + (ph.getPlayerTurn() == null ? -1 : ph.getPlayerTurn().getId());
        return h * 1000003L + (g.getStack() == null ? 0 : g.getStack().size());
    }

    /** Brings the table up to the game: the cards changes named since it last looked, and nothing else. */
    private static void update(Game g, Table t) {
        final int azWs = WalkCensus.enter(WalkCensus.MANA);
        try {
            updateAzW(g, t);
        } finally {
            WalkCensus.exit(azWs);
        }
    }

    private static void updateAzW(Game g, Table t) {
        // the cards a delta of a kind the table reads named since it last looked
        final Deltas.Sink sink = Deltas.sink(g, Deltas.MANA);
        if (sink.hasCards()) {
            sink.drainCards((id, k) -> t.pending.add(id));
        }
        final boolean[] life = {false};
        sink.drainPlayers((id, k) -> life[0] = true);
        t.lifeMoved |= life[0];
        if (t.fresh) {
            // a copy's first update: what its changes name is modelled again, its signature and board view dropped
            t.fresh = false;
            final Set<Integer> named = new HashSet<>(t.pending);
            for (final Side s : t.sides) {
                for (final Integer id : named) {
                    s.sigs.remove(id);
                    s.boardSigs.remove(id);
                    if (s.outlets.contains(id) || s.fodderOf.containsKey(id)) {
                        s.outletsMoved.add(id);
                    }
                }
            }
            FRESH_REMODELLED.addAndGet(named.size());
        }
        if (!t.built) {
            t.updates++;
            for (final Side s : t.sides) {
                rebuildAll(s);
            }
            t.built = true;
            t.pending.clear();
            t.turnSeen = g.getPhaseHandler().getTurn();
            t.phaseKey = phaseKey(g);
            return;
        }
        final int turn = g.getPhaseHandler().getTurn();
        final boolean newTurn = turn != t.turnSeen;
        t.turnSeen = turn;
        final long pk = phaseKey(g);
        final boolean phaseMoved = pk != t.phaseKey;
        t.phaseKey = pk;
        if (t.pending.isEmpty() && !newTurn && !phaseMoved && !t.lifeMoved) {
            return;
        }
        final boolean lifeMoved = t.lifeMoved;
        t.lifeMoved = false;
        t.updates++;
        final Set<Integer> ids = new HashSet<>(t.pending);
        t.pending.clear();
        final boolean costsModified = ManaPlans.abilityCostsModified(g);
        for (final Side s : t.sides) {
            boolean changed = false;
            boolean boardMoved = lifeMoved;
            // the untapped-creature count and the battlefield's membership, from the named cards
            final java.util.List<Object[]> here = new ArrayList<>(ids.size());
            for (final int id : ids) {
                final Card c = onBattlefield(s.player, id);
                final boolean on = c != null;
                if (on != s.onField.contains(id)) {
                    boardMoved = true;
                    mark(s.onField, id, on);
                } else if (!on) {
                    boardMoved = true;    // a card elsewhere (a graveyard, a hand, the other battlefield) changed
                }
                if (on) {
                    final Object[] bs = boardSig(c);
                    if (!java.util.Arrays.equals(bs, s.boardSigs.put(id, bs))) {
                        boardMoved = true;
                    }
                } else {
                    s.boardSigs.remove(id);
                }
                mark(s.untapped, id, on && c.isCreature() && !c.isTapped());
                mark(s.untapIds, id, on && UntapRamp.hasRampUntapper(c));
                final boolean payer = on && (c.isCreature() || c.isArtifact()) && !c.isTapped();
                if (payer != s.tapPayers.contains(id)) {
                    mark(s.tapPayers, id, payer);
                    s.tapPayVer++;
                    // *** A TAP-ANOTHER SOURCE'S MANA DEPENDS ON CREATURES THAT ARE NOT SOURCES. *** Springleaf Drum taps
                    // an untapped creature: the plan gives each Drum a distinct one (ManaPlans.assignTapOther), so going
                    // from two untapped creatures to one can unpay a cost while no source entry changes and the empty /
                    // non-empty test (otherMoved) does not fire. The version moves, so the kept answers and the
                    // castable set's items are asked again.
                    if (!s.tapOthers.isEmpty()) {
                        changed = true;
                    }
                }
                if (on || s.potential.containsKey(id)) {
                    here.add(new Object[]{id, c});
                }
            }
            final boolean other = !s.untapped.isEmpty();
            final boolean otherMoved = other != s.otherWas;
            s.otherWas = other;
            ENTRY_NAMED.addAndGet(here.size());
            for (final Object[] h : here) {
                changed |= sync(s, (Integer) h[0], (Card) h[1], other);
            }
            if (costsModified) {
                ENTRY_COSTMOD.addAndGet(s.potential.size());
                WalkCensus.table("mana table: every entry under a cost static", s.potential.size());
                for (final Map.Entry<Integer, Card> e : new ArrayList<>(s.potential.entrySet())) {
                    changed |= remodel(s, e.getKey(), e.getValue(), other);
                }
            } else {
                if (boardMoved && !s.boardReading.isEmpty()) {
                    ENTRY_BOARD.addAndGet(s.boardReading.size());
                    WalkCensus.table("mana table: every board reader on a change", s.boardReading.size());
                    for (final int id : new ArrayList<>(s.boardReading)) {
                        final Card c = onBattlefield(s.player, id);
                        changed |= c == null ? drop(s, id) : remodel(s, id, c, other);
                    }
                }
                if (phaseMoved && !s.phaseReaders.isEmpty()) {
                    WalkCensus.table("mana table: every phase reader on a phase move", s.phaseReaders.size());
                    for (final int id : new ArrayList<>(s.phaseReaders)) {
                        final Card c = onBattlefield(s.player, id);
                        changed |= c == null ? drop(s, id) : remodel(s, id, c, other);
                    }
                }
                if (otherMoved && !s.tapOthers.isEmpty()) {
                    for (final int id : new ArrayList<>(s.tapOthers)) {
                        final Card c = onBattlefield(s.player, id);
                        changed |= c == null ? drop(s, id) : remodel(s, id, c, other);
                    }
                }
            }
            if (newTurn && !s.sick.isEmpty()) {
                // summoning sickness ends with the turn and fires nothing: the creatures that were sick pick again
                ENTRY_TURN.addAndGet(s.sick.size());
                for (final int id : new ArrayList<>(s.sick)) {
                    final Card c = onBattlefield(s.player, id);
                    changed |= c == null ? drop(s, id) : reselect(s, id, c);
                }
            }
            if (!s.outletsMoved.isEmpty()) {
                for (final Integer oid : new ArrayList<>(s.outletsMoved)) {
                    rebuildOutlet(s, oid);
                }
                s.outletsMoved.clear();
                changed = true;
            }
            if (!s.fodderOf.isEmpty()) {
                for (final int id : ids) {
                    changed |= retestFodder(s, id);
                }
            }
            if (changed) {
                s.version++;
                s.list = null;
            }
        }
    }

    /** The player's sources as payableSources would return them, from the table (in the order they joined it). */
    private static List<ManaPlans.Source> list(Side s) {
        if (s.list == null) {
            WalkCensus.table("mana table: source list rebuilt whole", s.entries.size());
            final List<ManaPlans.Source> out = new ArrayList<>(s.entries.values());
            // *** IN BATTLEFIELD ORDER, AS THE WALK LISTS THEM. *** A plan's first choice and the judge's ties follow the
            // list's order, so the table's list is payableSources' list only in the walk's order (the position keys).
            if (out.size() > 1) {
                out.sort((a, b) -> Double.compare(forge.game.zone.Zone.azPosOf(a.card), forge.game.zone.Zone.azPosOf(b.card)));
            }
            if (s.outlets.isEmpty()) {
                s.list = out;
            } else {
                // the outlets and the fodder from the maintained sets, in battlefield order (the order keys)
                s.list = ManaPlans.withFodderOf(s.player, out, byPosition(s, s.outlets), byPosition(s, s.fodder), s.otherWas);
                FODDER_FROM_SETS.incrementAndGet();
            }
        }
        return s.list;
    }

    static final java.util.concurrent.atomic.AtomicLong ASKED = new java.util.concurrent.atomic.AtomicLong(),
            DERIVED = new java.util.concurrent.atomic.AtomicLong(), REUSED = new java.util.concurrent.atomic.AtomicLong(),
            FULL_REBUILDS = new java.util.concurrent.atomic.AtomicLong(),
            FODDER_REBUILDS = new java.util.concurrent.atomic.AtomicLong(),
            REMODELS = new java.util.concurrent.atomic.AtomicLong(), AVAIL_ONLY = new java.util.concurrent.atomic.AtomicLong(),
            ENTRY_NAMED = new java.util.concurrent.atomic.AtomicLong(), ENTRY_BOARD = new java.util.concurrent.atomic.AtomicLong(),
            ENTRY_COSTMOD = new java.util.concurrent.atomic.AtomicLong(), ENTRY_TURN = new java.util.concurrent.atomic.AtomicLong(),
            SEEDED = new java.util.concurrent.atomic.AtomicLong(), SEED_FAILED = new java.util.concurrent.atomic.AtomicLong(),
            FOREIGN = new java.util.concurrent.atomic.AtomicLong(),
            ENTRY_REBUILDS = new java.util.concurrent.atomic.AtomicLong(),
            AUDITED = new java.util.concurrent.atomic.AtomicLong(), TABLE_WRONG = new java.util.concurrent.atomic.AtomicLong(),
            ANSWER_WRONG = new java.util.concurrent.atomic.AtomicLong();

    static final java.util.concurrent.atomic.AtomicLong SOURCES_SERVED = new java.util.concurrent.atomic.AtomicLong(),
            SOURCES_AUDITED = new java.util.concurrent.atomic.AtomicLong(), SOURCES_WRONG = new java.util.concurrent.atomic.AtomicLong(),
            UNTAP_SERVED = new java.util.concurrent.atomic.AtomicLong(), UNTAP_WRONG = new java.util.concurrent.atomic.AtomicLong();

    /** The table's side for this player, brought up to the game; null where the table does not serve (payableSources walks). */
    private static Side served(Player player) {
        final Game g = player == null ? null : player.getGame();
        // the walk's order is battlefield order, which the position keys hold
        if (g == null || !MutationEpoch.isTracked(g) || ManaPlans.manaProductionIsReplaced(g)) {
            return null;
        }
        final Table t = table(g);
        update(g, t);
        return t.side(player);
    }

    /**
     * ManaPlans.payableSources from the table: the player's sources in battlefield order, the list rebuilt only when the
     * side's version moved. Null where the table does not serve. -Daz.incsourcesaudit compares each answer with the walk,
     * object by object.
     */
    static List<ManaPlans.Source> sources(Player player) {
        final Side s = served(player);
        if (s == null) {
            return null;
        }
        SOURCES_SERVED.incrementAndGet();
        final List<ManaPlans.Source> out = list(s);
        if (AUDIT) {
            SOURCES_AUDITED.incrementAndGet();
            // the walk sets each mana ability's activating player as it reads it: put them back after, so the audit
            // compares the table with the walk without changing what the table will read next
            final java.util.IdentityHashMap<SpellAbility, Player> was = new java.util.IdentityHashMap<>();
            for (Card c : player.getCardsIn(ZoneType.Battlefield)) {
                for (SpellAbility ma : c.getManaAbilities()) {
                    was.put(ma, ma.getActivatingPlayer());
                }
            }
            final List<ManaPlans.Source> walk = ManaPlans.payableSources(player);
            for (java.util.Map.Entry<SpellAbility, Player> e : was.entrySet()) {
                e.getKey().setActivatingPlayer(e.getValue());
            }
            boolean same = walk.size() == out.size();
            for (int i = 0; same && i < walk.size(); i++) {
                same = walk.get(i).card == out.get(i).card && shape(walk.get(i)).equals(shape(out.get(i)));
            }
            if (!same && SOURCES_WRONG.incrementAndGet() <= 20) {
                System.out.println("[incsourcesaudit] SOURCES differ for " + player + " ("
                        + (GameSession.isLiveGame(player.getGame()) ? "live" : "copy") + ")\n    walk:  "
                        + ManaPlans.describeSources(walk) + "\n    table: " + ManaPlans.describeSources(out));
            }
        }
        return out;
    }

    /**
     * ManaPlans.sourcesNextTurn from the table: each card's maintained model with its {T} abilities, except a tapped card
     * that stays tapped (ManaPlans.staysTapped), which keeps its model without them; in battlefield order, the outlets'
     * fodder as the table holds it now. Null where the table does not serve.
     */
    static List<ManaPlans.Source> sourcesNextTurn(Player player) {
        final Side s = served(player);
        if (s == null) {
            return null;
        }
        final List<ManaPlans.Source> out = new ArrayList<>();
        for (Map.Entry<Integer, Card> e : s.potential.entrySet()) {
            final ManaPlans.Source[] m = s.models.get(e.getKey());
            if (m == null) {
                continue;
            }
            final ManaPlans.Source pick = ManaPlans.staysTapped(e.getValue()) ? m[1] : m[0];
            if (pick != null) {
                out.add(pick);
            }
        }
        if (out.size() > 1) {
            out.sort((a, b) -> Double.compare(forge.game.zone.Zone.azPosOf(a.card), forge.game.zone.Zone.azPosOf(b.card)));
        }
        return s.outlets.isEmpty() ? out
                : ManaPlans.withFodderOf(s.player, out, byPosition(s, s.outlets), byPosition(s, s.fodder), true);
    }

    /**
     * A next-turn answer for {@code player}, kept until the player's sources change: {@code key} must name everything
     * else the answer reads (the ability, its cost due); the ids that stay tapped are added here. Computed each time
     * where the table does not serve.
     */
    static int nextTurnAnswer(Player player, String key, java.util.function.IntSupplier compute) {
        final Side s = served(player);
        if (s == null) {
            return compute.getAsInt();
        }
        if (s.nextAnswersVersion != s.version) {
            s.nextAnswers.clear();
            s.nextAnswersVersion = s.version;
        }
        final StringBuilder full = new StringBuilder(key).append("|held");
        for (Map.Entry<Integer, Card> e : s.potential.entrySet()) {
            if (e.getValue().isTapped() && ManaPlans.staysTapped(e.getValue())) {
                full.append(',').append(e.getKey());
            }
        }
        final String k = full.toString();
        final Integer kept = s.nextAnswers.get(k);
        if (kept != null) {
            NEXT_REUSED.incrementAndGet();
            return kept;
        }
        final int v = compute.getAsInt();
        s.nextAnswers.put(k, v);
        NEXT_DERIVED.incrementAndGet();
        return v;
    }

    static final java.util.concurrent.atomic.AtomicLong NEXT_REUSED = new java.util.concurrent.atomic.AtomicLong(),
            NEXT_DERIVED = new java.util.concurrent.atomic.AtomicLong();

    /** UntapRamp.untappers from the table: the untap-a-land abilities of the maintained hosts, in battlefield order; the
     *  tap state and Forge's canPlay are read at the question. Null where the table does not serve. */
    static List<SpellAbility> untappers(Player player) {
        final Side s = served(player);
        if (s == null) {
            return null;
        }
        UNTAP_SERVED.incrementAndGet();
        final List<SpellAbility> out = new ArrayList<>();
        if (!s.untapIds.isEmpty()) {
            for (final Card c : byPosition(s, s.untapIds)) {
                if (!c.isTapped()) {
                    UntapRamp.untappersOf(c, player, out);
                }
            }
        }
        if (AUDIT) {
            final List<SpellAbility> walk = new ArrayList<>();
            for (final Card c : player.getCardsIn(ZoneType.Battlefield)) {
                if (!c.isTapped()) {
                    UntapRamp.untappersOf(c, player, walk);
                }
            }
            if (!walk.equals(out) && UNTAP_WRONG.incrementAndGet() <= 20) {
                System.out.println("[incsourcesaudit] UNTAPPERS differ for " + player + ": walk " + walk + ", table " + out);
            }
        }
        return out;
    }

    /**
     * the player's Hall counts after the table is current -- {counts per subset, sources not expressed,
     * whether an outlet feeds, the table's version} -- or null when the table does not serve the player.
     */
    static Object[] hallState(Player player) {
        final Game g = player.getGame();
        if (g == null || !MutationEpoch.isTracked(g) || ManaPlans.manaProductionIsReplaced(g)) {
            return null;
        }
        final Table t = table(g);
        update(g, t);
        final Side s = t.side(player);
        if (s == null) {
            return null;
        }
        return new Object[]{s.hallN, s.hallComplex[0], !s.outlets.isEmpty(), s.version};
    }

    /** the colour mask of the unit the host contributes to the counts (0 when it is none). */
    static int hostUnit(Player player, Card host) {
        final Game g = player.getGame();
        if (g == null || !(g.azManaTable instanceof Table t)) {
            return 0;
        }
        final Side s = t.side(player);
        final ManaPlans.Source hs = s == null ? null : s.entries.get(host.getId());
        return hs == null ? 0 : Math.max(0, ManaHall.unitMask(hs));
    }

    /** ManaPlans.hasPlan, from the player's maintained sources. */
    static Boolean hasPlan(SpellAbility sa, Player player) {
        final Game g = player.getGame();
        if (g == null || !MutationEpoch.isTracked(g) || ManaPlans.manaProductionIsReplaced(g)) {
            return ManaPlans.hasPlan(sa, player);
        }
        final Table t = table(g);
        update(g, t);
        final Side s = t.side(player);
        if (s == null) {
            return ManaPlans.hasPlan(sa, player);
        }
        ASKED.incrementAndGet();
        final String key = ManaPlans.planKey(sa, player);
        if (key == null) {
            return null;
        }
        if (s.answersVersion != s.version) {
            s.answers.clear();
            s.answersVersion = s.version;
        }
        // the pool is part of what pays: read now, it is a few numbers
        final String full = key + "|" + java.util.Arrays.toString(ManaPlans.poolCounts(player))
                + (ManaPlans.delves(sa) ? "|gy" + player.getCardsIn(ZoneType.Graveyard).size() : "")
                + (ManaPlans.tapPays(sa) ? "|tap" + s.tapPayVer : "");
        Boolean out;
        if (s.answers.containsKey(full)) {
            out = s.answers.get(full);
            REUSED.incrementAndGet();
        } else {
            out = ManaPlans.hasPlanFrom(sa, player, list(s));
            s.answers.put(full, out);
            DERIVED.incrementAndGet();
        }
        if (ManaHall.AUDIT) {
            // -Daz.manahallaudit: the counts' answer beside the planner's
            // an ability planned without its own host's mana (the planner's withoutTappedHost)
            int without = 0;
            if (ManaPlans.hostStaysUntapped(sa)) {
                final ManaPlans.Source hs = s.entries.get(sa.getHostCard().getId());
                if (hs != null) {
                    without = Math.max(0, ManaHall.unitMask(hs));
                }
            }
            final Boolean h = ManaHall.answer(s.hallN, s.hallComplex[0], !s.outlets.isEmpty(), ManaPlans.poolCounts(player),
                    ManaPlans.requirementDue(sa, player), ManaPlans.tapPays(sa), ManaPlans.delves(sa), without);
            ManaHall.audit(h, out, sa);
        }
        if (AUDIT) {
            audit(sa, player, s, out);
        }
        return out;
    }

    private static void audit(SpellAbility sa, Player player, Side s, Boolean out) {
        AUDITED.incrementAndGet();
        final List<ManaPlans.Source> walk = ManaPlans.payableSources(player);
        final List<String> a = new ArrayList<>();
        for (final ManaPlans.Source x : walk) {
            a.add(shape(x));
        }
        final List<String> b = new ArrayList<>();
        for (final ManaPlans.Source x : list(s)) {
            b.add(shape(x));
        }
        for (final ManaPlans.Source x : list(s)) {
            if (!ManaPlans.ownedBy(x, player.getGame()) && FOREIGN.incrementAndGet() <= 20) {
                System.out.println("[incsourcesaudit] FOREIGN object in " + x.card + "'s entry ("
                        + (GameSession.isLiveGame(player.getGame()) ? "live" : "copy") + ")");
            }
        }
        java.util.Collections.sort(a);
        java.util.Collections.sort(b);
        if (!a.equals(b) && TABLE_WRONG.incrementAndGet() <= 20) {
            final Table t = (Table) player.getGame().azManaTable;
            System.out.println("[incsourcesaudit] TABLE differs for " + player + " turn " + player.getGame().getPhaseHandler()
                    .getTurn() + " " + player.getGame().getPhaseHandler().getPhase() + " ("
                    + (GameSession.isLiveGame(player.getGame()) ? "live" : "copy") + ", potential " + s.potential.keySet()
                    + ")\n    walk:  " + a + "\n    table: " + b);
            // each card the two disagree on: what the table holds of it, the card now, and what reached the table
            final java.util.Set<String> only = new java.util.HashSet<>(a);
            only.removeAll(b);
            final java.util.Set<String> onlyT = new java.util.HashSet<>(b);
            onlyT.removeAll(a);
            only.addAll(onlyT);
            for (final String x : only) {
                final int id = Integer.parseInt(x.substring(0, x.indexOf(' ')));
                final Card c = player.getGame().findById(id);
                System.out.println("    card " + id + " " + c + ": sig held " + java.util.Arrays.toString(s.sigs.get(id))
                        + " | now tapped=" + (c == null ? "?" : c.isTapped()) + " sick=" + (c == null ? "?" : c.hasSickness())
                        + " counters=" + (c == null ? "?" : c.getCounters()) + " azGen=" + (c == null ? "?" : c.azGen)
                        + " ctl=" + (c == null ? "?" : c.getController()) + " | models " + java.util.Arrays.toString(s.models.get(id))
                        + " entry " + s.entries.get(id) + " sick-set " + s.sick.contains(id) + " boardReading "
                        + s.boardReading.contains(id) + " | pending "
                        + Long.toBinaryString(Deltas.sink(player.getGame(), Deltas.MANA).pendingKinds(id))
                        + " | history " + Deltas.sequence(player.getGame(), id));
            }
        }
        final Boolean fresh = ManaPlans.hasPlanFrom(sa, player, walk);
        if (!java.util.Objects.equals(fresh, out) && ANSWER_WRONG.incrementAndGet() <= 20) {
            System.out.println("[incsourcesaudit] ANSWER differs for " + sa + ": table " + out + ", walk " + fresh);
        }
    }

    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> DISAGREE_BY =
            new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong PLAN_ONLY = new java.util.concurrent.atomic.AtomicLong(),
            FORGE_ONLY = new java.util.concurrent.atomic.AtomicLong();

    /** Audit: Forge's own mana check beside the planner's answer. Planner-only: Forge's quirks (held mana, attackers),
     *  expected. Forge-only: a payment the planner misses, to be read case by case. */
    static void auditLegality(SpellAbility sa, Player player, boolean plan) {
        final boolean forgePays;
        try {
            forgePays = forge.ai.ComputerUtilMana.canPayManaCost(sa.getPayCosts(), sa, player, 0, false);
        } catch (Throwable t) {
            Failures.fail("ManaTable.auditLegality", t);
            return;
        }
        if (plan == forgePays) {
            return;
        }
        final long n = (plan ? PLAN_ONLY : FORGE_ONLY).incrementAndGet();
        final boolean first = !DISAGREE_BY.containsKey((plan ? "planner only: " : "Forge only: ") + sa.getHostCard().getName());
        DISAGREE_BY.computeIfAbsent((plan ? "planner only: " : "Forge only: ") + sa.getHostCard().getName(),
                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        if (first) {   // one example per card
            System.out.println("[incsourcesaudit] " + (plan ? "planner pays, Forge does not" : "Forge pays, planner does not")
                    + ": " + sa + " host=" + sa.getHostCard() + " turn " + player.getGame().getPhaseHandler().getTurn() + " "
                    + player.getGame().getPhaseHandler().getPhase() + " | sources "
                    + ManaPlans.describeSources(ManaPlans.payableSources(player)) + " | pool "
                    + java.util.Arrays.toString(ManaPlans.poolCounts(player)));
        }
    }

    private static final java.util.Map<String, java.util.concurrent.atomic.AtomicLong> WHY =
            new java.util.concurrent.ConcurrentHashMap<>();

    private static String topWhy() {
        final List<Map.Entry<String, java.util.concurrent.atomic.AtomicLong>> es = new ArrayList<>(WHY.entrySet());
        es.sort((a, b) -> Long.compare(b.getValue().get(), a.getValue().get()));
        final StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(25, es.size()); i++) {
            sb.append(i == 0 ? "" : ", ").append(es.get(i).getKey()).append('=').append(es.get(i).getValue().get());
        }
        return sb.toString();
    }

    private static void why(String k) {
        WHY.computeIfAbsent(k, x -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
    }

    static String report() {
        return String.format("[incsources] %,d payability questions: %,d derived from the table, %,d answered from it unchanged; "
                        + "%,d card entries rebuilt (%,d models built, %,d availability-only picks), %,d whole-side rebuilds, %,d outlet fodder sets built; copies: %,d held "
                        + "their parent's table, %,d mapped it at their first question, %,d built their own, %,d found it moved "
                        + "(built their own) | entry rebuilds by rule: %,d this side's cards named by a change, "
                        + "%,d board-reading at any change, %,d every entry under a cost modifier, %,d at a new turn | why %s%s",
                ASKED.get(), DERIVED.get(), REUSED.get(),
                ENTRY_REBUILDS.get(), REMODELS.get(), AVAIL_ONLY.get(), FULL_REBUILDS.get(), FODDER_REBUILDS.get(),
                HELD.get(), SEEDED.get(), SEED_FAILED.get(), HELD_MOVED.get(),
                ENTRY_NAMED.get(), ENTRY_BOARD.get(), ENTRY_COSTMOD.get(), ENTRY_TURN.get(), topWhy()
                        + String.format(" | source lists served %,d, untap-step lists served %,d; copies re-seeded after "
                                + "asking %,d (rebuilt), ids remodelled at a copy's first update %,d%s", SOURCES_SERVED.get(),
                        UNTAP_SERVED.get(), RESEEDED_REBUILT.get(), FRESH_REMODELLED.get(), AUDIT ? String.format(" (audited %,d lists: %,d differed from the walk, "
                                + "%,d untap lists differed; MUST be 0)", SOURCES_AUDITED.get(), SOURCES_WRONG.get(),
                                UNTAP_WRONG.get()) : ""),
                AUDIT ? String.format(" | audit: %,d questions, %,d tables differed from the walk, %,d answers differed, %,d "
                        + "entries held another game's objects (all MUST be 0) | legality vs Forge's check: planner "
                        + "only %,d, Forge only %,d %s", AUDITED.get(), TABLE_WRONG.get(), ANSWER_WRONG.get(), FOREIGN.get(),
                PLAN_ONLY.get(), FORGE_ONLY.get(), new java.util.TreeMap<>(DISAGREE_BY)) : "");
    }
}
