package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.combat.Combat;
import forge.game.player.Player;

import java.util.HashMap;

/**
 * each card's feature row, the part its own state, combat, statics and mana decide (part A: ZoneEncode's
 * row with the placement features left out), MAINTAINED per game and shared by both seats. An encode reads the row and
 * writes the placement features (mine, the attachment and exile blocks, which read other cards' slots) fresh. Every
 * mark comes from a delta that names it, and touches only the rows it names, from kept index sets:
 * <ul>
 *   <li>a delta on the card itself: its row;</li>
 *   <li>the attack window (the phase crossing the end of declare attackers): leaving it, the rows that can attack;
 *   re-entering it, the rows that could not attack only because of it (untapped, not sick, not phased out);</li>
 *   <li>a mana kind on a card on player p's battlefield (or leaving it), p's life or pool: p's creature rows that read
 *   mana (a mana-paid pump or regeneration), or all p's creature rows while p has a save carrier;</li>
 *   <li>a save carrier arriving or leaving: its controller's creature rows;</li>
 *   <li>the attack / block static carriers changing, or the cards, turn or phase their conditions read moving while
 *   one exists: every creature row;</li>
 *   <li>a delta on a blocker: the rows of the attackers that read it (blocker count, power, toughness left).</li>
 * </ul>
 * A game's first encode reads its save carriers, battlefield owners and attack / block carriers once; after that
 * nothing reads the board. Stack cards and combat-overlay encodes are computed in full. -Daz.encodeaudit compares the
 * kept layout, rows included, with the full computation (ZoneEncode.Kept).
 */
final class EncodeRows {
    static final boolean AUDIT = AzFlags.on("encodeaudit");
    static final java.util.concurrent.atomic.LongAdder READ = new java.util.concurrent.atomic.LongAdder(),
            COMPUTED = new java.util.concurrent.atomic.LongAdder(), BUILT = new java.util.concurrent.atomic.LongAdder(),
            QUIET = new java.util.concurrent.atomic.LongAdder();
    static final java.util.Map<String, java.util.concurrent.atomic.LongAdder> MARKS = new java.util.concurrent.ConcurrentHashMap<>();
    /** Where canAttack sits in a card row (CombatUtil.canAttack: the attack window is one of its inputs). */
    private static final int CAN_ATTACK = 4;
    /** The static modes that can bear on attack or block legality, now or next turn. */
    /**
     * The static modes a creature row reads: CombatUtil.canAttack (CantAttack, the defender keyword's CanAttackDefender,
     * summoning sickness's CanAttackIfHaste) and canBlock (CantBlock, BlockTapped), now and next turn. Pairwise modes
     * (CantBlockBy: flying and the other evasion keywords, CanBlockIfReach, MinMaxBlocker) answer attacker-blocker
     * questions no row asks.
     */
    private static final forge.game.staticability.StaticAbilityMode[] AB_MODES = {
            forge.game.staticability.StaticAbilityMode.CantAttack, forge.game.staticability.StaticAbilityMode.CanAttackDefender,
            forge.game.staticability.StaticAbilityMode.CanAttackIfHaste, forge.game.staticability.StaticAbilityMode.CantBlock,
            forge.game.staticability.StaticAbilityMode.BlockTapped};
    /** A carrier whose every working static of AB_MODES names only its own card (ValidCard Card.Self, Creature.Self+...). */
    private static final int SELF_ONLY = 1 << 8;

    /** Its working AB_MODES statics all restrict ValidCard to the card itself: its effect can move only its own row. */
    private static boolean selfOnly(Card c) {
        boolean any = false;
        for (final forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            boolean mine = false;
            for (final forge.game.staticability.StaticAbilityMode md : AB_MODES) {
                mine |= st.checkMode(md);
            }
            if (!mine || !st.zonesCheck()) {
                continue;
            }
            final String v = st.getParam("ValidCard");
            if (v == null) {
                return false;
            }
            for (final String alt : v.split(",")) {
                if (!alt.trim().matches("[A-Za-z]+\\.Self([+.].*)?")) {
                    return false;
                }
            }
            any = true;
        }
        return any;
    }

    /** A carrier's entry (carrierInfo, or -1 for none) filed in the carriers map and the self-only sets. */
    private static void fileCarrier(State s, int id, int info) {
        s.selfCards.remove(id);
        s.selfTurn.remove(id);
        s.selfPhase.remove(id);
        if (info < 0) {
            s.statCarriers.remove(id);
            return;
        }
        s.statCarriers.put(id, info);
        if ((info & SELF_ONLY) != 0) {
            if ((info & LegalMoves.AZ_READS_CARDS) != 0) {
                s.selfCards.add(id);
            }
            if ((info & LegalMoves.AZ_READS_TURN) != 0) {
                s.selfTurn.add(id);
            }
            if ((info & LegalMoves.AZ_READS_PHASE) != 0) {
                s.selfPhase.add(id);
            }
        }
    }

    /** The carrier's reads, with SELF_ONLY when its statics can move only its own row; -1 when it carries none working. */
    private static int carrierInfo(Card c) {
        final int r = LegalMoves.azCarrierReads(c, AB_MODES);
        return r < 0 ? -1 : selfOnly(c) ? r | SELF_ONLY : r;
    }

    private EncodeRows() {
    }

    private static final class Entry {
        final Card card;
        final float[] a;
        final boolean creature;
        final int controller;
        /** Its row reads its controller's untapped sources (a mana-paid pump or regeneration). */
        final boolean readsMana;
        /** canAttack read 1. */
        final boolean attacks;
        /** canAttack read 0 while nothing but the attack window can have stopped it. */
        final boolean windowZero;
        /** The blockers its row read (an attacker in a combat). */
        final int[] blockersRead;

        Entry(Card card, float[] a) {
            this.card = card;
            this.a = a;
            this.creature = card.isCreature();
            this.controller = card.getController() == null ? -1 : card.getController().getId();
            boolean m;
            try {
                m = creature && RaceFeatures.hasManaActivatedPumpOrRegen(card);
            } catch (RuntimeException e) {
                Failures.fail("EncodeRows.readsMana", e);
                m = true;
            }
            this.readsMana = m;
            this.attacks = creature && a[CAN_ATTACK] != 0f;
            this.windowZero = creature && a[CAN_ATTACK] == 0f && !card.isTapped() && !card.isSick() && !card.isPhasedOut();
            final Combat combat = card.getGame() == null ? null : card.getGame().getCombat();
            int[] br = null;
            if (combat != null && card.isAttacking()) {
                final forge.game.card.CardCollection bs = combat.getBlockers(card);
                if (bs != null && !bs.isEmpty()) {
                    br = new int[bs.size()];
                    for (int i = 0; i < br.length; i++) {
                        br[i] = bs.get(i).getId();
                    }
                }
            }
            this.blockersRead = br;
        }
    }

    static final class State {
        final HashMap<Integer, Entry> rows = new HashMap<>();
        // index sets over the kept rows (each holds only ids whose row is kept)
        final java.util.Set<Integer> creatures = new java.util.HashSet<>();
        final HashMap<Integer, java.util.Set<Integer>> creaturesOf = new HashMap<>();
        final HashMap<Integer, java.util.Set<Integer>> manaReadersOf = new HashMap<>();
        final java.util.Set<Integer> attacks = new java.util.HashSet<>();
        final java.util.Set<Integer> windowZero = new java.util.HashSet<>();
        final HashMap<Integer, java.util.Set<Integer>> readBy = new HashMap<>();
        // board facts kept from deltas (seeded once per game)
        /** Battlefield card id -> its controller's id. */
        final HashMap<Integer, Integer> bfOwner = new HashMap<>();
        /** Save carrier id -> its controller's id. */
        final HashMap<Integer, Integer> saveCarriers = new HashMap<>();
        final HashMap<Integer, Integer> savesOf = new HashMap<>();
        /** Active attack / block static carrier id -> what its conditions read (AZ_READS_*). */
        final HashMap<Integer, Integer> statCarriers = new HashMap<>();
        int statReads;
        boolean built;
        /** Self-only carriers by what their condition reads: a move of that input marks exactly these hosts. */
        final java.util.Set<Integer> selfCards = new java.util.HashSet<>(), selfTurn = new java.util.HashSet<>(),
                selfPhase = new java.util.HashSet<>();
        /** Each seat's kept zone layout (ZoneEncode.Kept): told every drained delta and every dropped row. */
        final ZoneEncode.Kept[] seats = new ZoneEncode.Kept[2];
        /** Each player's untapped mana sources, maintained (what pump, regeneration and saves are paid from). */
        UntappedSources sources;
        /** Player id -> the saves it can pay for (Saves.available), dropped when its sources or a save carrier move. */
        final HashMap<Integer, java.util.List<Object[]>> saves = new HashMap<>();
    }

    private static void put(State s, int id, Entry e) {
        s.rows.put(id, e);
        if (e.creature) {
            s.creatures.add(id);
            s.creaturesOf.computeIfAbsent(e.controller, x -> new java.util.HashSet<>()).add(id);
            if (e.readsMana) {
                s.manaReadersOf.computeIfAbsent(e.controller, x -> new java.util.HashSet<>()).add(id);
            }
            if (e.attacks) {
                s.attacks.add(id);
            }
            if (e.windowZero) {
                s.windowZero.add(id);
            }
        }
        if (e.blockersRead != null) {
            for (final int b : e.blockersRead) {
                s.readBy.computeIfAbsent(b, x -> new java.util.HashSet<>()).add(id);
            }
        }
    }

    private static boolean drop(State s, int id) {
        final Entry e = s.rows.remove(id);
        if (e == null) {
            return false;
        }
        for (final ZoneEncode.Kept k : s.seats) {
            if (k != null) {
                k.rowDirty(id);
            }
        }
        if (e.creature) {
            s.creatures.remove(id);
            final java.util.Set<Integer> c = s.creaturesOf.get(e.controller);
            if (c != null) {
                c.remove(id);
            }
            final java.util.Set<Integer> m = s.manaReadersOf.get(e.controller);
            if (m != null) {
                m.remove(id);
            }
            s.attacks.remove(id);
            s.windowZero.remove(id);
        }
        if (e.blockersRead != null) {
            for (final int b : e.blockersRead) {
                final java.util.Set<Integer> r = s.readBy.get(b);
                if (r != null) {
                    r.remove(id);
                }
            }
        }
        return true;
    }

    /** Drops the rows of these ids (a copy: drop edits the sets the ids may come from). */
    private static void markIds(State s, String why, java.util.Collection<Integer> ids) {
        if (ids == null || ids.isEmpty()) {
            return;
        }
        int n = 0;
        for (final Integer id : ids.toArray(new Integer[0])) {
            if (drop(s, id)) {
                n++;
            }
        }
        if (n > 0) {
            MARKS.computeIfAbsent(why, k -> new java.util.concurrent.atomic.LongAdder()).add(n);
        }
    }

    private static void markMana(State s, int pid) {
        final Integer saves = s.savesOf.get(pid);
        if (saves != null && saves > 0) {
            markIds(s, "the controller's mana (all its creatures: a save carrier)", s.creaturesOf.get(pid));
        } else {
            markIds(s, "the controller's mana (creatures reading it)", s.manaReadersOf.get(pid));
        }
    }

    private static void saveCarrier(State s, int id, int pid, boolean add) {
        if (add) {
            s.saveCarriers.put(id, pid);
            s.savesOf.merge(pid, 1, Integer::sum);
        } else {
            s.saveCarriers.remove(id);
            s.savesOf.merge(pid, -1, Integer::sum);
        }
    }

    /** What the carriers that can move other creatures' rows read (a self-only carrier is answered by its host's row). */
    private static void recomputeStatReads(State s) {
        int r = 0;
        for (final int v : s.statCarriers.values()) {
            if ((v & SELF_ONLY) == 0) {
                r |= v;
            }
        }
        s.statReads = r;
    }

    /** A game's first encode: the board facts the marks need, read once. Nothing is kept yet, so nothing is marked. */
    private static void build(Game g, State s) {
        BUILT.increment();
        s.sources = new UntappedSources(g);
        for (final Player p : g.getPlayers()) {
            final forge.game.zone.Zone bf = p.getZone(forge.game.zone.ZoneType.Battlefield);
            for (final Card c : bf.getCards()) {
                s.bfOwner.put(c.getId(), p.getId());
            }
            for (final Card c : forge.game.Game.azCarriersIn(bf, ZoneCarriers.SAVES)) {
                saveCarrier(s, c.getId(), p.getId(), true);
            }
        }
        for (final Card c : g.azStaticSourceCarriers(AB_MODES[0], java.util.Arrays.copyOfRange(AB_MODES, 1, AB_MODES.length))) {
            final int r = carrierInfo(c);
            if (r >= 0) {
                fileCarrier(s, c.getId(), r);
            }
        }
        recomputeStatReads(s);
    }

    /** The game's rows, with the deltas since the last encode turned into marks. */
    static State state(Game g) {
        final State s = g.azEncodeRows instanceof State ss ? ss : new State();
        g.azEncodeRows = s;
        final Deltas.Sink sink = Deltas.sink(g, Deltas.ENCODE);
        final HashMap<Integer, Long> changed = new HashMap<>();
        sink.drainCards((id, k) -> changed.merge(id, k, (x, y) -> x | y));
        sink.drainPlayers((pid, k) -> { });
        final long gk = sink.drainGame();
        if (!s.built) {
            s.built = true;
            build(g, s);
            return s;
        }
        if (changed.isEmpty() && gk == 0L) {
            QUIET.increment();
            return s;
        }
        for (final ZoneEncode.Kept k : s.seats) {
            if (k != null) {
                k.note(changed, gk);
            }
        }
        boolean statsMoved = false;
        final java.util.List<Integer> readers = new java.util.ArrayList<>();
        for (final java.util.Map.Entry<Integer, Long> d : changed.entrySet()) {
            final int id = d.getKey();
            final long k = d.getValue();
            if (drop(s, id)) {
                MARKS.computeIfAbsent("its own delta", x -> new java.util.concurrent.atomic.LongAdder()).increment();
            }
            final java.util.Set<Integer> rd = s.readBy.remove(id);
            if (rd != null) {
                readers.addAll(rd);
            }
            final Card c = g.azFindBuilt(id);
            final forge.game.zone.Zone z = c == null ? null : c.getZone();
            final Integer now = z != null && z.getZoneType() == forge.game.zone.ZoneType.Battlefield && z.getPlayer() != null
                    ? z.getPlayer().getId() : null;
            final Integer was = now == null ? s.bfOwner.remove(id) : s.bfOwner.put(id, now);
            // a save carrier arriving, leaving or changing hands
            final Integer savedBy = s.saveCarriers.get(id);
            final boolean carries = now != null && Saves.carrier(c);
            // a save carrier's delta (it arrived, left, or changed): its controller's saves list and creatures
            if (savedBy != null && (!carries || !savedBy.equals(now))) {
                saveCarrier(s, id, savedBy, false);
            }
            if (carries && (savedBy == null || !savedBy.equals(now))) {
                saveCarrier(s, id, now, true);
            }
            for (final Integer pid : new Integer[]{savedBy, carries ? now : null}) {
                if (pid != null) {
                    s.saves.remove(pid);
                    markIds(s, "a save carrier's delta (its controller's creatures)", s.creaturesOf.get(pid));
                }
            }
            // attack / block statics, from this card alone
            final int r = c == null ? -1 : carrierInfo(c);
            final Integer wasR = s.statCarriers.get(id);
            fileCarrier(s, id, r);
            // a carrier changed, arrived or left: its effect may have moved -- a self-only one's only on its own row,
            // which its own delta already dropped
            if (r >= 0 && (r & SELF_ONLY) == 0 || wasR != null && (wasR & SELF_ONLY) == 0) {
                statsMoved = true;
            }
        }
        if (statsMoved) {
            recomputeStatReads(s);
        }
        if ((gk & Deltas.ATTACK_WINDOW) != 0L) {
            final forge.game.phase.PhaseType ph = g.getPhaseHandler().getPhase();
            // no phase yet (the mulligan) counts as closed: canAttack reads the phase and reads 0 without one
            if (ph == null || ph.isAfter(forge.game.phase.PhaseType.COMBAT_DECLARE_ATTACKERS)) {
                markIds(s, "the attack window closed (rows that could attack)", s.attacks);
            } else {
                markIds(s, "the attack window opened (rows stopped only by it)", s.windowZero);
            }
        }
        // a self-only carrier whose condition's input moved: its host's row alone, from the set that input names
        if (!changed.isEmpty()) {
            markIds(s, "a self-only static's input moved (its host)", s.selfCards);
        }
        if ((gk & Deltas.TURN) != 0L) {
            markIds(s, "a self-only static's input moved (its host)", s.selfTurn);
        }
        if ((gk & (Deltas.PHASE | Deltas.STACK)) != 0L) {
            markIds(s, "a self-only static's input moved (its host)", s.selfPhase);
        }
        if (statsMoved || s.statReads != 0
                && ((s.statReads & LegalMoves.AZ_READS_CARDS) != 0 && !changed.isEmpty()
                || (s.statReads & LegalMoves.AZ_READS_TURN) != 0 && (gk & Deltas.TURN) != 0L
                || (s.statReads & LegalMoves.AZ_READS_PHASE) != 0 && (gk & (Deltas.PHASE | Deltas.STACK)) != 0L)) {
            markIds(s, "attack / block statics moved (creatures)", s.creatures);
        }
        markIds(s, "a blocker's delta (the attackers reading it)", readers);
        final java.util.Set<Integer> manaOf = new java.util.HashSet<>();
        for (final int pid : s.sources.takeMoved()) {
            s.saves.remove(pid);   // what the saves are paid from moved
            manaOf.add(pid);
        }
        for (final int pid : manaOf) {
            markMana(s, pid);
        }
        return s;
    }

    /** The card's part-A row: kept, or computed now (and kept) when it was marked or is new. */
    static float[] row(State s, Card c, java.util.function.Supplier<float[]> compute) {
        READ.increment();
        final Entry e = s.rows.get(c.getId());
        if (e != null && e.card == c) {
            return e.a;
        }
        COMPUTED.increment();
        final float[] a = compute.get();
        if (e != null) {
            drop(s, c.getId());   // a new object under a kept id
        }
        put(s, c.getId(), new Entry(c, a));
        return a;
    }

    static String report() {
        final java.util.function.Function<java.util.Map<String, java.util.concurrent.atomic.LongAdder>, String> top = m ->
                m.entrySet().stream().sorted((x, y) -> Long.compare(y.getValue().sum(), x.getValue().sum()))
                        .map(e -> e.getKey() + "=" + e.getValue().sum()).collect(java.util.stream.Collectors.joining(", "));
        return String.format("ENCODE ROWS (-Daz.dencode): %,d rows read, %,d computed (%.1f%%) | %,d games built, %,d "
                + "encodes with no delta | marks: %s", READ.sum(), COMPUTED.sum(),
                100.0 * COMPUTED.sum() / Math.max(1, READ.sum()), BUILT.sum(), QUIET.sum(), top.apply(MARKS))
                + ZoneEncode.keptReport() + UntappedSources.report() + Saves.keptReport()
                + String.format("%n  ") + OppEstimate.kindReadout() + String.format("%n  ") + NetAgent.encodeSplitReport();
    }
}
