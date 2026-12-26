package forge.azbridge;

import forge.game.card.Card;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

/**
 * A HYPOTHETICAL post-combat view of the live game, applied to the ENCODER only.
 *
 * <p>*** WHY AN OVERLAY AND NOT A SECOND ENCODER. *** The combat solver ranks candidate combat
 * outcomes with the value net, so it needs the encoding of states that do not exist yet. Patching
 * the encoded arrays by hand would be a second implementation of the encoder -- canonical slot
 * order depends on tapped state and P/T, graveyard order on names, scalars on board sums -- and a
 * second implementation is exactly what drifted here in 2026-08. Instead the ONE encoder reads card
 * and player state through the accessors below, and an overlay installed on this thread answers a
 * handful of facts differently: which creatures left the battlefield for a graveyard, who is
 * tapped, damage, life, the phase, and "combat is over". Everything else is the live game.
 *
 * <p>With no overlay installed every accessor returns the live value, so ordinary encoding is
 * unchanged by construction. The overlay is thread-local and always removed in a finally block:
 * a leaked overlay would silently re-encode every later decision on this thread as a hypothetical.
 *
 * <p>What it does NOT model (the post-combat parity probe measures how much that costs): triggers
 * (dies / attacks / damage triggers other than lifelink), static effects that stop applying when
 * their source dies (a lord's anthem), combat tricks, and "while attacking" bonuses wearing off.
 */
final class CombatOverlay {

    private static final ThreadLocal<CombatOverlay> CURRENT = new ThreadLocal<>();

    /** Card ids that leave the battlefield for their owner's graveyard (tokens simply cease). */
    final Set<Integer> gone = new HashSet<>();
    /** Tapped-state overrides by card id. */
    final Map<Integer, Boolean> tapped = new HashMap<>();
    /** Damage overrides by card id. */
    final Map<Integer, Integer> damage = new HashMap<>();
    /** +1/+1 counters this hypothetical puts on a creature, by card id (a combat trick's counters outlast the turn). */
    final Map<Integer, Integer> counters = new HashMap<>();
    /**
     * Loyalty each planeswalker (by id) loses in this outcome to combat damage that does not kill it
     * (CombatSolver.damageWalkers). A planeswalker the damage kills is in {@link #gone} instead.
     */
    final Map<Integer, Integer> loyaltyLoss = new HashMap<>();
    /** Life overrides by player. */
    final Map<Player, Integer> life = new HashMap<>();
    /** Phase name to report instead of the live one, or null. */
    String phase = "MAIN2";
    /**
     * HAND SUBSTITUTION (the mulligan and discard solvers): the cards this player's hand holds in the
     * hypothetical, replacing the live hand. The library view follows automatically, because
     * ZoneEncode.libIdx subtracts the hand it is shown from the deck.
     */
    final Map<Player, List<Card>> hand = new HashMap<>();
    /** Extra cards in a player's graveyard (a hypothetical discard), beyond {@link #gone}. */
    final Map<Player, List<Card>> graveExtra = new HashMap<>();
    /** Card ids that leave a graveyard (delved), and the cards a player's exile gains by it. */
    final Set<Integer> graveGone = new HashSet<>();
    final Map<Player, List<Card>> exileExtra = new HashMap<>();
    /** Card ids that leave the battlefield for their owner's HAND (a return-to-hand cost): see {@link #bounce}. */
    final Set<Integer> bounced = new HashSet<>();
    private final Map<Player, List<Card>> handAdds = new HashMap<>();
    /** Card ids that leave the battlefield for exile (an exile cost), the exile itself in {@link #exileExtra}. */
    final Set<Integer> exiledFromPlay = new HashSet<>();
    /**
     * Card id -> the global card row the encoder reads it as instead of its own: a censored row (CensorRows), the card
     * with the activated abilities a Pithing Needle would stop taken out. Read by the judge only (TargetSearch.pinName).
     */
    final Map<Integer, Integer> censored = new HashMap<>();

    /** The row {@code c} reads as under the current overlay's censor, or null for its own. */
    static Integer censoredRow(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o == null || o.censored.isEmpty() ? null : o.censored.get(c.getId());
    }

    /** Card ids still on the battlefield but held out of combat through the next turn by a pre-combat aura
     *  (CombatTricks.PIN, Claustrophobia's tap): no attack and no block, in this combat and in the swing back. */
    final Set<Integer> pinned = new HashSet<>();
    /** Cards the overlay puts onto the battlefield (an Aura cast before combat), by controller: read there, not in hand. */
    final Map<Player, List<Card>> fieldAdds = new HashMap<>();
    /** Card id -> the card id the overlay attaches it to (an Aura cast onto its target). */
    final Map<Integer, Integer> attachTo = new HashMap<>();
    /**
     * The defender's token activation this outcome starts from (DefenderTokens): played on a roll-forward's copy once our
     * attackers are declared, its tokens standing in for {@link #defProtos} in the outcome's blocks. Null without one.
     */
    CombatTricks.Sel defAct;
    /** The prototype tokens {@link #defAct} makes, as the search's blocks name them, in the order the copy makes them. */
    List<Card> defProtos = List.of();
    /**
     * Ids of hand cards that stand for a card DRAWN in the hypothetical (TapEngine's draw): the card in the hand list is a
     * placeholder taken from the drawer's library, and the encoder shows its slot as the mean over that library
     * (ZoneEncode.meanDraws) and never subtracts it from the library view.
     */
    final Set<Integer> meanDrawn = new HashSet<>();
    /** The {@link #meanDrawn} cards that are a creature card dug for: encoded as the mean over the library's creatures. */
    final Set<Integer> meanCreature = new HashSet<>();
    /** What the board watchers' carried effects put on this outcome (CombatSolver.carryWatchers), for its memo key. */
    String carryTag = "";
    /**
     * Power and toughness a surviving card loses because a lord that gave them died in this outcome
     * (CombatSolver.lordLoss), {power, toughness}; subtracted wherever the overlay serves power and toughness.
     */
    final Map<Integer, int[]> lordLoss = new HashMap<>();
    /** Keywords a surviving card lost with the lord that granted them (CombatSolver.lordLoss). */
    final Map<Integer, Set<forge.game.keyword.Keyword>> lostKw = new HashMap<>();
    /**
     * Ids of hand cards that stand for an OPPONENT's card we may now play (TapEngine's discard into a stash: Tinybones,
     * Bauble Burglar): the placeholder is a card from their hand, and the encoder shows its slot as the mean over
     * {@link #stashFrom}, their hidden cards as we estimate them, so the hypothetical never reads which card they hold
     * (ZoneEncode.overlayDraws), and never subtracts it from our library's view.
     */
    final Set<Integer> meanStashed = new HashSet<>();
    Map<String, Double> stashFrom = Map.of();
    /** Cards the overlay puts into their owner's library (on top), by owner. */
    final Map<Player, List<Card>> libraryAdds = new HashMap<>();
    /**
     * Whether this outcome's combat is an attack of ours with at least one attacker (CombatSolver.outcomeOf): raid's
     * condition, "you attacked this turn", which Forge records only once attackers are really declared (Raid.attacked).
     */
    boolean attacked;
    /** Turn number and active seat to report instead of the live ones, or null. */
    Integer turn;
    Integer activeSeat;
    /**
     * Live {@code CombatUtil.canBlock(card)} answers, shared by every overlay of one solver
     * declaration (the board it asks about does not change between them), or null for no memo.
     */
    Map<Integer, Boolean> canBlockMemo;

    /**
     * Set by the combat solver when this outcome cannot be trusted to the overlay (a participant has a
     * combat trigger, a dying creature is a lord, or a board watcher sees the combat): the state is valued
     * by resolving the combat on a game COPY instead ({@link CombatRollout}). Null for an ordinary outcome.
     * {@code rollAttackers} are the live attackers of this outcome, {@code rollPlan} its blocks.
     */
    String rollKey;
    List<Card> rollAttackers;
    List<Card[]> rollPlan;
    /** The option's paid optional attack triggers (CombatSolver.optionPays); null for a block. */
    java.util.Set<Card> rollPays;
    /** What the option sacrifices to its attack triggers, attacker id to fodder id (CombatSolver.optionSac); null for
     *  none or a block. */
    java.util.Map<Integer, Integer> rollSac;
    /** The X each paid X attack trigger of the roll's option is paid at, by card id. */
    java.util.Map<Integer, Integer> rollX;
    /** The option's attack triggers' targets, by attacker id, a player as -(seat + 1); null for none or a block. */
    java.util.Map<Integer, Integer> rollTrig;
    /** The blocks this outcome resolves, {attacker, blocker} pairs. */
    List<Card[]> plan;
    /** CombatSolver's trick game: our actions after blocks and the opponent's answer this outcome assumes; null for none. */
    CombatTricks.Sel trickOurs;
    CombatTricks.Sel trickTheirs;
    /**
     * A hold line (CombatTricks, the stack order): we cast nothing after blocks ({@link #trickOurs} empty, so live play passes),
     * they act with {@link #trickTheirs}, and this is our answer, resolving before it. Null otherwise.
     */
    CombatTricks.Sel trickHold;
    /** Rolled only to MEASURE the rollout against the overlay (-Daz.combatrollctl); its value is not used. */
    boolean rollControl;
    /** Leaves of the trick game this outcome was resolved from (readout: trick leaves valued for nothing). */
    int trickLeaves;
    /** Why the gate sent this outcome to the engine (the first reason that fired), for per-reason error stats. */
    String rollReason;
    /**
     * The attacker's other divisions of its damage among several blockers (CombatSolver.divisionChoices), each a whole
     * outcome; the valuation makes this outcome the attacker's best of them and clears the list. {@code divisionMax}:
     * the attacker is the seat the values are for, so its best is the highest.
     */
    List<CombatOverlay> divisions;
    boolean divisionMax;
    /** A trick-grid leaf's divisions, composed by CombatSolver.leafIndex if the leaf is kept; null once run or dropped. */
    Runnable pendingDivisions;
    /**
     * The plan's creatures that block several attackers ("blocker>attacker" pairs), null for
     * none. Part of the outcome's key, because the overlay's prediction of such a plan is not its outcome and must
     * never stand for, or be stood for by, another plan's.
     */
    String multiBlock;
    /** The card(s) behind the gate, e.g. the participant whose trigger fires, or the board's watchers. For the report. */
    String rollCause;
    /** Won after blocks on the overlay: our pumps (CombatSolver.outcomeOf) or our hand's burn in the second main phase
     *  (burnReaches) take the opponent to 0; never sent to the engine, never open to a crack-back. */
    boolean pumpLethal;
    /** Their pump finishes US in this outcome (CombatSolver's their pumps): valued as the lost game it is. */
    boolean theirPumpLethal;
    /** Gated only by an attacker's own attack trigger: its attack's probe may settle it (CombatSolver.resolveByProbe). */
    boolean attackTriggerOnly;
    /**
     * Set when this outcome was rolled forward for an ATTACK: is the defender left with lethal on board against us next
     * turn, judged on the copy's resolved board (triggers, deaths and life as the engine played them)? Null when it
     * was not rolled, or the response was ruled out on the copy.
     */
    Boolean rolledCrackback;
    /**
     * Set when this outcome was rolled forward: the board the engine resolved it to ({@link Rolled}). Null when it was
     * not rolled, or the response was ruled out on the copy.
     */
    Rolled rolledBoard;

    /**
     * *** WHAT A ROLL LEFT ON THE BATTLEFIELD, BY LIVE ID. *** An outcome is gated because the overlay cannot model it
     * (a trigger, a lord dying, a watcher): Brink of Disaster destroys an attacker as it taps, which the overlay never
     * sees. The rules that read facts off an outcome's board -- the race clocks, a throw, a forced chump -- read these
     * for a rolled outcome ({@link #judging}), the board the value of that outcome was taken on. Each live permanent is
     * still there (tapped or not), bounced to a hand, exiled, or gone (the graveyard, or a token that ceased); each
     * player's life as the copy left it.
     */
    record Rolled(Set<Integer> gone, Set<Integer> bounced, Set<Integer> exiled, Map<Integer, Boolean> tapped,
                  Map<Integer, Integer> lifeBySeat) {
        static Rolled of(forge.game.Game live, forge.game.Game copy) {
            final Set<Integer> gone = new HashSet<>();
            final Set<Integer> bounced = new HashSet<>();
            final Set<Integer> exiled = new HashSet<>();
            final Map<Integer, Boolean> tapped = new HashMap<>();
            for (Card l : live.getCardsIn(ZoneType.Battlefield)) {
                final Card c = copy.findById(l.getId());
                final ZoneType z = c == null || c.getZone() == null ? null : c.getZone().getZoneType();
                if (z == ZoneType.Battlefield) {
                    tapped.put(l.getId(), c.isTapped());
                } else if (z == ZoneType.Hand) {
                    bounced.add(l.getId());
                } else if (z == ZoneType.Exile) {
                    exiled.add(l.getId());
                } else {
                    gone.add(l.getId());
                }
            }
            final Map<Integer, Integer> life = new HashMap<>();
            for (Player cp : copy.getPlayers()) {
                life.put(cp.getId(), cp.getLife());
            }
            return new Rolled(gone, bounced, exiled, tapped, life);
        }
    }

    /**
     * {@code o} on the board its roll resolved to: its blocks and trick sets, with what left play, what is tapped and
     * the life totals read from {@code r}. Not gated, so the race rules judge it as an outcome they are trusted with.
     */
    static CombatOverlay judging(CombatOverlay o, Rolled r, forge.game.Game live) {
        final CombatOverlay j = new CombatOverlay();
        for (int id : r.gone()) {
            final Card c = live.findById(id);
            if (c != null) {
                j.gone.add(id);
                j.goneCards.put(id, c);
            }
        }
        j.bounced.addAll(r.bounced());
        j.exiledFromPlay.addAll(r.exiled());
        j.tapped.putAll(r.tapped());
        for (Player p : live.getPlayers()) {
            final Integer v = r.lifeBySeat().get(p.getId());
            if (v != null) {
                j.life.put(p, v);
            }
        }
        j.plan = o.plan;
        j.trickOurs = o.trickOurs;
        j.trickTheirs = o.trickTheirs;
        j.trickHold = o.trickHold;
        j.canBlockMemo = o.canBlockMemo;
        return j;
    }

    /** Canonical identity of the hypothetical state, for de-duplicating valuations. */
    String key() {
        final StringBuilder sb = new StringBuilder();
        final int[] g = gone.stream().mapToInt(Integer::intValue).sorted().toArray();
        sb.append(java.util.Arrays.toString(g)).append('|');
        tapped.entrySet().stream().sorted(Map.Entry.comparingByKey())
                .forEach(e -> sb.append(e.getKey()).append(e.getValue() ? 'T' : 'u'));
        sb.append('|');
        damage.entrySet().stream().sorted(Map.Entry.comparingByKey())
                .forEach(e -> sb.append(e.getKey()).append(':').append(e.getValue()).append(','));
        sb.append('|');
        life.entrySet().stream().sorted(java.util.Comparator.comparingInt(e -> e.getKey().getId()))
                .forEach(e -> sb.append(e.getKey().getId()).append(':').append(e.getValue()).append(','));
        sb.append('|').append(phase);
        if (!bounced.isEmpty() || !exiledFromPlay.isEmpty() || !graveGone.isEmpty()) {
            sb.append("|b").append(new java.util.TreeSet<>(bounced)).append('x')
                    .append(new java.util.TreeSet<>(exiledFromPlay)).append('g').append(new java.util.TreeSet<>(graveGone));
        }
        if (!censored.isEmpty()) {
            sb.append("|c");
            censored.entrySet().stream().sorted(Map.Entry.comparingByKey())
                    .forEach(e -> sb.append(e.getKey()).append(':').append(e.getValue()).append(','));
        }
        if (!counters.isEmpty()) {
            sb.append("|+");
            counters.entrySet().stream().sorted(Map.Entry.comparingByKey())
                    .forEach(e -> sb.append(e.getKey()).append(':').append(e.getValue()).append(','));
        }
        return sb.toString();
    }

    /** The live canBlock answer, through the declaration's memo when there is one. */
    static boolean canBlockLive(Card c) {
        final CombatOverlay o = CURRENT.get();
        if (o == null || o.canBlockMemo == null) {
            return forge.game.combat.CombatUtil.canBlock(c);
        }
        return o.canBlockMemo.computeIfAbsent(c.getId(),
                k -> forge.game.combat.CombatUtil.canBlock(c));
    }

    /** Cards that go to the graveyard, grouped by owner (built lazily from {@link #gone}). */
    private Map<Player, List<Card>> graveAdds;
    /** Measurement only (CombatSolver's death probe): removed cards go to no zone at all, as if exiled unseen. */
    boolean exileGone;
    private final Map<Integer, Card> goneCards = new HashMap<>();

    void kill(Card c) {
        gone.add(c.getId());
        goneCards.put(c.getId(), c);
        graveAdds = null;
        // An aura on a dying creature goes to the graveyard with it (state-based action).
        try {
            for (Card a : c.getAttachedCards()) {
                if (a != null && a.isAura()) {
                    gone.add(a.getId());
                    goneCards.put(a.getId(), a);
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatOverlay.kill", ignored);
        }
    }

    /**
     * Make this overlay's moves {@code from}'s: the cards bounced (and the hands they join), put out of play, exiled, and
     * gone from graveyards. {@link #copyBoardFrom} copies the rest of a board.
     */
    void copyMovesFrom(CombatOverlay from) {
        bounced.clear();
        bounced.addAll(from.bounced);
        handAdds.clear();
        for (Map.Entry<Player, List<Card>> e : from.handAdds.entrySet()) {
            handAdds.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
        exiledFromPlay.clear();
        exiledFromPlay.addAll(from.exiledFromPlay);
        exileExtra.clear();
        for (Map.Entry<Player, List<Card>> e : from.exileExtra.entrySet()) {
            exileExtra.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
        graveGone.clear();
        graveGone.addAll(from.graveGone);
        pinned.clear();
        pinned.addAll(from.pinned);
        fieldAdds.clear();
        for (Map.Entry<Player, List<Card>> e : from.fieldAdds.entrySet()) {
            fieldAdds.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
        defAct = from.defAct;
        defProtos = from.defProtos;
        attachTo.clear();
        attachTo.putAll(from.attachTo);
        libraryAdds.clear();
        for (Map.Entry<Player, List<Card>> e : from.libraryAdds.entrySet()) {
            libraryAdds.put(e.getKey(), new ArrayList<>(e.getValue()));
        }
    }

    /*
     * *** AN OVERLAY'S FIELDS ARE COPIED HERE, AND ONLY HERE. *** A field added to the overlay is added to the copy it
     * belongs to: copyBoardFrom for what the board is, copyRollFrom for how the outcome is rolled and keyed. A field left
     * out of either is silently dropped from every outcome built by copying, and its outKey or its roll changes.
     */

    /**
     * Make this overlay the board {@code from} is: its deaths, tapped state, damage, life, hands, graveyards, counters,
     * loyalty, moves, trick plays and multi-block key (a pre-combat set's base board, or the trick memo's leaf for the
     * same combat and blocks).
     */
    void copyBoardFrom(CombatOverlay from) {
        gone.clear();
        gone.addAll(from.gone);
        tapped.clear();
        tapped.putAll(from.tapped);
        damage.clear();
        damage.putAll(from.damage);
        life.clear();
        life.putAll(from.life);
        hand.clear();
        hand.putAll(from.hand);
        graveExtra.clear();
        graveExtra.putAll(from.graveExtra);
        counters.clear();
        counters.putAll(from.counters);
        loyaltyLoss.clear();
        loyaltyLoss.putAll(from.loyaltyLoss);
        meanDrawn.clear();
        meanDrawn.addAll(from.meanDrawn);
        meanCreature.clear();
        meanCreature.addAll(from.meanCreature);
        carryTag = from.carryTag;
        lordLoss.clear();
        from.lordLoss.forEach((k, v) -> lordLoss.put(k, v.clone()));
        lostKw.clear();
        from.lostKw.forEach((k, v) -> lostKw.put(k, new HashSet<>(v)));
        meanStashed.clear();
        meanStashed.addAll(from.meanStashed);
        stashFrom = from.stashFrom;
        for (Card c : from.goneCards()) {
            kill(c);
        }
        copyMovesFrom(from);
        trickOurs = from.trickOurs;
        trickTheirs = from.trickTheirs;
        trickHold = from.trickHold;
        multiBlock = from.multiBlock;
        attacked = from.attacked;
    }

    /**
     * *** BOTH DAMAGE STEPS OF A COMBAT WITH FIRST STRIKE. *** {@code first} is the board after the first-strike step
     * and the sets played before it; {@code second} the regular step and the sets played after first-strike damage,
     * composed on that board (CombatSolver's first-strike node). Both were composed from {@code zero}, the board every
     * outcome of this search starts from (a pre-combat set's, or nothing done), so only the second's change from
     * {@code zero} is added: its deaths, moves, counters, taps and spent cards join the first's, and the damage it marked
     * and the life it changed add to the first's amounts. Added against the live values instead, a pre-combat set's
     * life, damage and counters would count twice.
     */
    static CombatOverlay afterSteps(CombatOverlay first, CombatOverlay second, CombatOverlay zero, forge.game.Game live) {
        final CombatOverlay o = new CombatOverlay();
        o.canBlockMemo = first.canBlockMemo;
        o.copyBoardFrom(first);
        o.plan = first.plan;
        for (Card c : second.goneCards()) {
            o.kill(c);
        }
        o.tapped.putAll(second.tapped);
        for (Map.Entry<Integer, Integer> e : second.damage.entrySet()) {
            final Card c = live.findById(e.getKey());
            final int z = zero.damage.getOrDefault(e.getKey(), c == null ? 0 : c.getDamage());
            o.damage.put(e.getKey(), o.damage.getOrDefault(e.getKey(), z) + e.getValue() - z);
        }
        o.damage.keySet().removeAll(o.gone);
        for (Map.Entry<Player, Integer> e : second.life.entrySet()) {
            final Player p = e.getKey();
            final int z = zero.life.getOrDefault(p, p.getLife());
            o.life.put(p, o.life.getOrDefault(p, z) + e.getValue() - z);
        }
        for (Map.Entry<Player, List<Card>> e : second.hand.entrySet()) {
            final List<Card> h = new ArrayList<>(o.hand.containsKey(e.getKey()) ? o.hand.get(e.getKey())
                    : e.getKey().getCardsIn(ZoneType.Hand));
            h.retainAll(e.getValue());
            o.hand.put(e.getKey(), h);
        }
        second.counters.forEach((k, v) -> o.counters.merge(k, v - zero.counters.getOrDefault(k, 0), Integer::sum));
        second.loyaltyLoss.forEach((k, v) -> o.loyaltyLoss.merge(k, v - zero.loyaltyLoss.getOrDefault(k, 0),
                Integer::sum));
        for (Map.Entry<Player, List<Card>> e : second.hand.entrySet()) {
            // the cards the second step's carried draws put in hand (placeholders the first's hand does not hold)
            final List<Card> h = o.hand.get(e.getKey());
            for (Card c : e.getValue()) {
                if (second.meanDrawn.contains(c.getId()) && !zero.meanDrawn.contains(c.getId()) && !h.contains(c)) {
                    h.add(c);
                }
            }
        }
        for (Integer id : second.meanDrawn) {
            if (!zero.meanDrawn.contains(id)) {
                o.meanDrawn.add(id);
                if (second.meanCreature.contains(id)) {
                    o.meanCreature.add(id);
                }
            }
        }
        o.carryTag += second.carryTag.startsWith(zero.carryTag) ? second.carryTag.substring(zero.carryTag.length())
                : second.carryTag;
        second.lostKw.forEach((k, v) -> o.lostKw.computeIfAbsent(k, z -> new HashSet<>()).addAll(v));
        second.lordLoss.forEach((k, v) -> {
            final int[] z = zero.lordLoss.getOrDefault(k, new int[2]);
            o.lordLoss.merge(k, new int[]{v[0] - z[0], v[1] - z[1]}, (a, b) -> new int[]{a[0] + b[0], a[1] + b[1]});
        });
        o.bounced.addAll(second.bounced);
        o.exiledFromPlay.addAll(second.exiledFromPlay);
        o.graveGone.addAll(second.graveGone);
        o.pinned.addAll(second.pinned);
        o.attachTo.putAll(second.attachTo);
        joinLists(o.graveExtra, second.graveExtra);
        joinLists(o.handAdds, second.handAdds);
        joinLists(o.exileExtra, second.exileExtra);
        joinLists(o.fieldAdds, second.fieldAdds);
        joinLists(o.libraryAdds, second.libraryAdds);
        return o;
    }

    /** Each player's cards in {@code more} added to {@code into}'s list for that player, a card at most once. */
    private static void joinLists(Map<Player, List<Card>> into, Map<Player, List<Card>> more) {
        for (Map.Entry<Player, List<Card>> e : more.entrySet()) {
            final List<Card> l = new ArrayList<>(into.getOrDefault(e.getKey(), List.of()));
            for (Card c : e.getValue()) {
                if (!l.contains(c)) {
                    l.add(c);
                }
            }
            into.put(e.getKey(), l);
        }
    }

    /** Take {@code base}'s roll and key fields: a trick game's leaf stays gated, keyed and planned as its outcome was. */
    void copyRollFrom(CombatOverlay base) {
        rollKey = base.rollKey;
        rollAttackers = base.rollAttackers;
        rollTrig = base.rollTrig;
        rollPlan = base.rollPlan;
        rollControl = base.rollControl;
        rollReason = base.rollReason;
        rollCause = base.rollCause;
        multiBlock = base.multiBlock;
        pumpLethal = base.pumpLethal;
        theirPumpLethal = base.theirPumpLethal;
        attackTriggerOnly = base.attackTriggerOnly;
        plan = base.plan;
    }

    /**
     * What {@code c} is attached to under the overlay, by card id: an attachment the overlay makes (an Aura cast onto its
     * target), or one an equip layer makes on the live cards ({@link #ATTACH_LIVE}); null when neither moves it.
     */
    static Integer attachedOverride(Card c) {
        final CombatOverlay o = CURRENT.get();
        if (o != null && !o.attachTo.isEmpty()) {
            final Integer t = o.attachTo.get(c.getId());
            if (t != null) {
                return t;
            }
        }
        final Map<Integer, Integer> live = ATTACH_LIVE.get();
        return live == null || live.isEmpty() ? null : live.get(c.getId());
    }

    /** An equip layer's move while its search runs (PreCombat.apply): equipment id -> the creature it now equips. */
    static final ThreadLocal<Map<Integer, Integer>> ATTACH_LIVE = ThreadLocal.withInitial(HashMap::new);

    /** The card returns from the battlefield to its owner's hand: gone from play, and in that hand. */
    void bounce(Card c) {
        bounced.add(c.getId());
        // a token returned to hand ceases to exist: it leaves the battlefield and goes to no zone, so a bounce (Aetherize
        // on attacking tokens) takes it away for good rather than handing its owner a card
        if (!c.isToken()) {
            handAdds.computeIfAbsent(c.getOwner(), k -> new ArrayList<>()).add(c);
        }
    }

    /** The card returns from its owner's graveyard to the battlefield (Alesha's return): gone from the graveyard, in play
     *  under its owner. The library view still subtracts it through its live graveyard zone (ZoneEncode). */
    void graveToField(Card c) {
        if (graveGone.add(c.getId())) {
            fieldAdds.computeIfAbsent(c.getOwner(), k -> new ArrayList<>()).add(c);
        }
    }

    /** The card returns from its owner's graveyard to that hand (Chandra's Phoenix): gone from the graveyard, in hand. */
    void graveToHand(Card c) {
        if (graveGone.add(c.getId())) {
            handAdds.computeIfAbsent(c.getOwner(), k -> new ArrayList<>()).add(c);
        }
    }

    /**
     * *** UNDYING AND PERSIST: IT DIES, THEN RETURNS. *** {@code c}, killed in this outcome, comes back as a new object:
     * on the battlefield, untapped, with no damage, its old counters gone and {@code counter} on it (+1 a +1/+1 counter,
     * undying; -1 a -1/-1 counter, persist); the auras that went with it stay gone. The counter is laid as this overlay's
     * net change over the card's real counters, which the new object no longer has. CombatSolver calls it after the
     * outcome's deaths are counted, since the creature did die.
     */
    void returnAsNew(Card c, int counter) {
        gone.remove(c.getId());
        goneCards.remove(c.getId());
        graveAdds = null;
        damage.remove(c.getId());
        tapped.put(c.getId(), false);
        final int real = c.getCounters(forge.game.card.CounterEnumType.P1P1)
                - c.getCounters(forge.game.card.CounterEnumType.M1M1);
        counters.put(c.getId(), counter - real);
    }

    /** Undo {@link #kill}: the creature stays (it regenerated), and so do the auras that would have gone with it. */
    void revive(Card c) {
        gone.remove(c.getId());
        goneCards.remove(c.getId());
        graveAdds = null;
        try {
            for (Card a : c.getAttachedCards()) {
                if (a != null && a.isAura()) {
                    gone.remove(a.getId());
                    goneCards.remove(a.getId());
                }
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatOverlay.revive", ignored);
        }
    }

    /** The cards that leave the battlefield (for the solver's cheap heuristic). */
    java.util.Collection<Card> goneCards() {
        return goneCards.values();
    }

    /** Run {@code body} with this overlay answering every encoder read on this thread. */
    <T> T apply(Supplier<T> body) {
        final CombatOverlay prior = CURRENT.get();
        CURRENT.set(this);
        try {
            return body.get();
        } finally {
            if (prior == null) {
                CURRENT.remove();
            } else {
                CURRENT.set(prior);
            }
        }
    }

    static boolean active() {
        return CURRENT.get() != null;
    }

    // ------------------------------------------------------------------ accessors

    /** The cards in a zone as the encoder should see them. */
    /** Under the current overlay, has {@code c} left the battlefield (died, bounced, exiled)? As {@link #cardsIn} reads it. */
    static boolean offBattlefield(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o != null && (o.gone.contains(c.getId()) || o.bounced.contains(c.getId()) || o.exiledFromPlay.contains(c.getId()));
    }

    /**
     * Inside one encode (NetAgent.encodeState) the board and the overlay do not change, and the
     * encoder, the race features and the scalars each read the same zones again -- the battlefield many times over. So
     * each (overlay, player, zone) list is built once per encode and handed out read-only, and the lands a player has
     * counted once.
     */
    private static final ThreadLocal<java.util.HashMap<Object, Object>> ENCODE = new ThreadLocal<>();

    private record ZoneKey(CombatOverlay o, Player p, ZoneType zt) {
    }

    private record LandsKey(CombatOverlay o, Player p) {
    }

    /** Opens the per-encode zone cache unless one is open; returns whether this call opened it. */
    static boolean encodeOpen() {
        if (ENCODE.get() != null) {
            return false;
        }
        ENCODE.set(new java.util.HashMap<>());
        return true;
    }

    static void encodeClose() {
        ENCODE.remove();
    }

    private record ScopedKey(CombatOverlay overlay, Object key) {
    }

    /**
     * Inside an encode scope, one computation per (installed overlay, key): the board cannot change within an encode.
     * Outside one, computed each time. Not computeIfAbsent: the computation may itself read the scope's map.
     */
    @SuppressWarnings("unchecked")
    static <T> T encodeMemo(final Object key, final java.util.function.Supplier<T> compute) {
        final java.util.HashMap<Object, Object> m = ENCODE.get();
        if (m == null) {
            return compute.get();
        }
        final ScopedKey k = new ScopedKey(CURRENT.get(), key);
        final Object hit = m.get(k);
        if (hit != null) {
            return (T) hit;
        }
        final T v = compute.get();
        m.put(k, v);
        return v;
    }

    /** The lands {@code p} has on the battlefield as {@link #cardsIn} reads it. */
    static int landsIn(Player p) {
        final java.util.HashMap<Object, Object> m = ENCODE.get();
        if (m == null) {
            return countLands(cardsIn(p, ZoneType.Battlefield));
        }
        // not computeIfAbsent: cardsIn fills the same map, and a nested insert breaks HashMap.computeIfAbsent
        final LandsKey k = new LandsKey(CURRENT.get(), p);
        final Integer hit = (Integer) m.get(k);
        if (hit != null) {
            return hit;
        }
        final int v = countLands(cardsIn(p, ZoneType.Battlefield));
        m.put(k, v);
        return v;
    }

    private static int countLands(List<Card> cs) {
        int n = 0;
        for (Card c : cs) {
            if (c.isLand()) {
                n++;
            }
        }
        return n;
    }

    @SuppressWarnings("unchecked")
    static List<Card> cardsIn(Player p, ZoneType zt) {
        final java.util.HashMap<Object, Object> m = p == null ? null : ENCODE.get();
        if (m != null) {
            final ZoneKey k = new ZoneKey(CURRENT.get(), p, zt);
            List<Card> l = (List<Card>) m.get(k);
            if (l == null) {
                l = java.util.Collections.unmodifiableList(cardsInStock(p, zt));
                m.put(k, l);
            }
            return l;
        }
        return cardsInStock(p, zt);
    }

    /**
     * The attacking player's id while the attack search values its outcomes (CombatSolver.declareAttacks), else -1.
     * Their creature that is tapped and can never untap again (ZoneEncode.neverUntaps) is then left off the battlefield:
     * an attack that taps it spends it for good, which a board that shows it, and a net that reads it as untapping next
     * turn, would value as one turn without it. Live decisions still see it (a bounce can free it).
     */
    static final ThreadLocal<int[]> SPENT_OWNER = ThreadLocal.withInitial(() -> new int[]{-1});

    private static boolean spent(Card c) {
        final int owner = SPENT_OWNER.get()[0];
        return owner >= 0 && c.isCreature() && c.getController() != null && c.getController().getId() == owner
                && isTapped(c) && ZoneEncode.neverUntaps(c);
    }

    private static List<Card> cardsInStock(Player p, ZoneType zt) {
        final List<Card> out = new ArrayList<>();
        if (p == null) {
            return out;
        }
        final CombatOverlay o = CURRENT.get();
        if (o != null && zt == ZoneType.Hand && o.hand.containsKey(p)) {
            out.addAll(o.hand.get(p));
            out.addAll(o.handAdds.getOrDefault(p, List.of()));
            return out;
        }
        for (Card c : p.getCardsIn(zt)) {
            if (o != null && zt == ZoneType.Battlefield && (o.gone.contains(c.getId()) || o.bounced.contains(c.getId())
                    || o.exiledFromPlay.contains(c.getId()))) {
                continue;
            }
            if (zt == ZoneType.Battlefield && spent(c)) {
                continue;
            }
            if (o != null && zt == ZoneType.Graveyard && o.graveGone.contains(c.getId())) {
                continue;
            }
            out.add(c);
        }
        if (o != null && zt == ZoneType.Exile) {
            out.addAll(o.exileExtra.getOrDefault(p, List.of()));
        }
        if (o != null && zt == ZoneType.Battlefield) {
            for (Card c : o.fieldAdds.getOrDefault(p, List.of())) {
                // a token the outcome made (the defender's blocker) and its combat killed has left the game
                if (!(c.isToken() && o.gone.contains(c.getId()))) {
                    out.add(c);
                }
            }
        }
        if (o != null && zt == ZoneType.Library && o.libraryAdds.containsKey(p)) {
            out.addAll(0, o.libraryAdds.get(p));
        }
        if (o != null && zt == ZoneType.Hand) {
            out.addAll(o.handAdds.getOrDefault(p, List.of()));
        }
        if (o != null && zt == ZoneType.Graveyard) {
            for (Card c : o.graveAdds().getOrDefault(p, List.of())) {
                out.add(c);
            }
            out.addAll(o.graveExtra.getOrDefault(p, List.of()));
        }
        return out;
    }

    private Map<Player, List<Card>> graveAdds() {
        if (graveAdds == null) {
            graveAdds = new HashMap<>();
            for (Card c : exileGone ? java.util.List.<Card>of() : goneCards.values()) {
                if (c.isToken()) {
                    continue;                    // a token in a graveyard ceases to exist
                }
                graveAdds.computeIfAbsent(c.getOwner(), k -> new ArrayList<>()).add(c);
            }
        }
        return graveAdds;
    }

    static int zoneSize(Player p, ZoneType zt) {
        if (p == null) {
            return 0;
        }
        // a library's size needs no cards (an unbuilt one stays unbuilt) and the overlay never changes a library
        if (zt == ZoneType.Library) {
            return p.getZone(zt).size();
        }
        if (CURRENT.get() == null) {
            return p.getCardsIn(zt).size();
        }
        return cardsIn(p, zt).size();
    }

    static boolean isGone(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o != null && o.gone.contains(c.getId());
    }

    /** Under the current overlay, is {@code c} held out of combat through the next turn ({@link #pinned})? */
    static boolean isPinned(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o != null && !o.pinned.isEmpty() && o.pinned.contains(c.getId());
    }

    static boolean isTapped(Card c) {
        final CombatOverlay o = CURRENT.get();
        if (o != null) {
            if (o.gone.contains(c.getId())) {
                return false;                    // cards untap on leaving the battlefield
            }
            final Boolean t = o.tapped.get(c.getId());
            if (t != null) {
                return t;
            }
        }
        return c.isTapped();
    }


    static int damage(Card c) {
        final CombatOverlay o = CURRENT.get();
        if (o != null) {
            if (o.gone.contains(c.getId())) {
                return 0;
            }
            final Integer d = o.damage.get(c.getId());
            if (d != null) {
                return d;
            }
        }
        return c.getDamage();
    }

    /** Net power, or the printed base for a card that has left the battlefield; with any +1/+1 counters added. */
    static int power(Card c) {
        if (isGone(c)) {
            try {
                return c.getCurrentState().getBasePower();
            } catch (RuntimeException e) {
                Failures.fail("CombatOverlay.power", e);
                return c.getNetPower();
            }
        }
        return c.getNetPower() + addedCounters(c) - lostToLords(c, 0);
    }

    static int toughness(Card c) {
        if (isGone(c)) {
            try {
                return c.getCurrentState().getBaseToughness();
            } catch (RuntimeException e) {
                Failures.fail("CombatOverlay.toughness", e);
                return c.getNetToughness();
            }
        }
        return c.getNetToughness() + addedCounters(c) - lostToLords(c, 1);
    }

    /**
     * {@code c.hasKeyword(k)} in the current hypothetical: false for a keyword it lost with the lord that granted it.
     * Every keyword the encoder reads goes through here, as power and toughness go through {@link #power}.
     */
    static boolean hasKeyword(Card c, forge.game.keyword.Keyword k) {
        return c.hasKeyword(k) && !lostKeyword(c, k);
    }

    /** {@code c} lost keyword {@code k} with a dead lord in the current hypothetical (false outside one). */
    static boolean lostKeyword(Card c, forge.game.keyword.Keyword k) {
        final CombatOverlay o = CURRENT.get();
        if (o == null || o.lostKw.isEmpty()) {
            return false;
        }
        final Set<forge.game.keyword.Keyword> l = o.lostKw.get(c.getId());
        return l != null && l.contains(k);
    }

    /** The power (0) or toughness (1) {@code c} lost to a dead lord in the current hypothetical (0 outside one). */
    static int lostToLords(Card c, int which) {
        final CombatOverlay o = CURRENT.get();
        if (o == null || o.lordLoss.isEmpty()) {
            return 0;
        }
        final int[] l = o.lordLoss.get(c.getId());
        return l == null ? 0 : l[which];
    }

    /**
     * {@code c}'s loyalty in the current hypothetical: the live loyalty less what this outcome's combat damage took
     * (the live loyalty outside one). The encoder reads it here, so a planeswalker chipped by an attack is valued at
     * what it has left.
     */
    static int loyalty(Card c) {
        final int l = c.getCurrentLoyalty();
        final CombatOverlay o = CURRENT.get();
        if (o == null || o.loyaltyLoss.isEmpty()) {
            return l;
        }
        return l - o.loyaltyLoss.getOrDefault(c.getId(), 0);
    }

    /** The +1/+1 counters the current hypothetical adds to {@code c} (0 outside one). */
    static int addedCounters(Card c) {
        final CombatOverlay o = CURRENT.get();
        if (o == null || o.counters.isEmpty()) {
            return 0;
        }
        return o.counters.getOrDefault(c.getId(), 0);
    }

    static int life(Player p) {
        final CombatOverlay o = CURRENT.get();
        if (o != null) {
            final Integer l = o.life.get(p);
            if (l != null) {
                return l;
            }
        }
        return p.getLife();
    }

    /**
     * Is this overlay's state AFTER combat? True for the combat solver's and the X solver's boards; the hand solver
     * sets it false, because a discard is valued at the live phase, where attacking and blocking are still ahead.
     */
    boolean postCombat = true;

    /** False while a post-combat overlay is installed: there is no combat left to show. */
    static boolean combatVisible() {
        final CombatOverlay o = CURRENT.get();
        return o == null || !o.postCombat;
    }

    static String phaseName(String live) {
        final CombatOverlay o = CURRENT.get();
        return (o != null && o.phase != null) ? o.phase : live;
    }

    /** Hypothetically discarded cards for this player (empty with no overlay). */
    static List<Card> graveExtra(Player p) {
        final CombatOverlay o = CURRENT.get();
        return o == null ? List.of() : o.graveExtra.getOrDefault(p, List.of());
    }

    /** Would a bloodthirst creature of {@code p}'s enter with its counters, in the current hypothetical (Bloodthirst.on)? */
    static boolean bloodthirstOn(Player p) {
        return Bloodthirst.on(p, CURRENT.get());
    }

    /** The cards the current hypothetical puts onto this player's battlefield (none outside one). */
    static List<Card> fieldAddsOf(Player p) {
        final CombatOverlay o = CURRENT.get();
        return o == null ? List.of() : o.fieldAdds.getOrDefault(p, List.of());
    }

    /**
     * The names of {@code p}'s non-token cards this hypothetical has spent (a trick cast, a cost paid), sorted: the one
     * way an overlay changes the opponent's estimated library (OppEstimate.revealed counts them as seen). Empty when it
     * spends none of theirs, so every such overlay shares the live game's estimate.
     */
    List<String> spentNames(Player p) {
        final List<Card> spent = graveExtra.get(p);
        if (spent == null || spent.isEmpty()) {
            return List.of();
        }
        final List<String> out = new ArrayList<>(spent.size());
        for (final Card c : spent) {
            if (c != null && c.getName() != null && !c.isToken()) {
                out.add(c.getName());
            }
        }
        java.util.Collections.sort(out);
        return out;
    }

    /** Whether {@code c} stands for a card drawn in the current hypothetical ({@link #meanDrawn}). */
    static boolean isMeanDrawn(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o != null && !o.meanDrawn.isEmpty() && o.meanDrawn.contains(c.getId());
    }

    /** Whether {@code c} stands for an opponent's card stashed for us in the current hypothetical ({@link #meanStashed}). */
    static boolean isMeanStashed(Card c) {
        final CombatOverlay o = CURRENT.get();
        return o != null && !o.meanStashed.isEmpty() && o.meanStashed.contains(c.getId());
    }

    /** The current hypothetical's stash placeholders' ids (empty outside one). */
    static Set<Integer> meanStashedIds() {
        final CombatOverlay o = CURRENT.get();
        return o == null ? Set.of() : o.meanStashed;
    }

    /** The distribution the current hypothetical's stash placeholders are shown as (empty outside one). */
    static Map<String, Double> stashFrom() {
        final CombatOverlay o = CURRENT.get();
        return o == null ? Map.of() : o.stashFrom;
    }

    /** The current hypothetical's drawn placeholders' ids (empty outside one). */
    static Set<Integer> meanCreatureIds() {
        final CombatOverlay o = CURRENT.get();
        return o == null ? Set.of() : o.meanCreature;
    }

    static Set<Integer> meanDrawnIds() {
        final CombatOverlay o = CURRENT.get();
        return o == null ? Set.of() : o.meanDrawn;
    }

    /** The hand override for this player, or null (no overlay, or the live hand). */
    /**
     * This outcome with {@code p}'s hand as a seat that cannot see it reads it from {@code p}'s side (trick reading's
     * cells, ZoneEncode.TheirView): the hand keeps its size; {@code known} (a reading type's trick, a template in no
     * zone) is one of its cards unless this outcome already cast it (a readable template in p's extra graveyard); every
     * other slot holds one of p's hand cards only as a placeholder, marked drawn, so the encoder shows it as the mean
     * card. A copy: the outcome itself is shared with the solver's memo and is not changed.
     */
    CombatOverlay withHiddenHand(Player p, Card known) {
        final CombatOverlay o = new CombatOverlay();
        o.copyBoardFrom(this);
        o.plan = plan;
        o.turn = turn;
        o.activeSeat = activeSeat;
        o.canBlockMemo = canBlockMemo;
        final List<Card> cur = new ArrayList<>(hand.containsKey(p) ? hand.get(p) : p.getCardsIn(ZoneType.Hand));
        cur.removeIf(CardTemplates::isReadable);
        boolean spent = false;
        for (Card c : graveExtra.getOrDefault(p, List.of())) {
            spent |= CardTemplates.isReadable(c);
        }
        final List<Card> h = new ArrayList<>(cur.size());
        int slots = cur.size();
        if (known != null && !spent && slots > 0) {
            h.add(known);
            slots--;
        }
        for (int i = 0; i < slots; i++) {
            h.add(cur.get(i));
            o.meanDrawn.add(cur.get(i).getId());
        }
        o.hand.put(p, h);
        return o;
    }

    static List<Card> handOverride(Player p) {
        final CombatOverlay o = CURRENT.get();
        return o == null ? null : o.hand.get(p);
    }

    static int turn(int live) {
        final CombatOverlay o = CURRENT.get();
        return (o != null && o.turn != null) ? o.turn : live;
    }

    static int activeSeat(int live) {
        final CombatOverlay o = CURRENT.get();
        return (o != null && o.activeSeat != null) ? o.activeSeat : live;
    }
}
