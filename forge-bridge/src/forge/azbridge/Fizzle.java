package forge.azbridge;

import forge.game.Game;
import forge.game.card.Card;
import forge.game.card.CounterType;
import forge.game.combat.CombatUtil;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * *** A CAST OR ACTIVATION THAT CHANGES NOTHING THAT MATTERS IS NOT MADE. *** The policy's pick at a
 * spell decision is cast on an exact game copy (the probe's cast: its bundled target and mana plan) and resolved; if the
 * board it leaves differs from the board before it only in what the cast itself spent, the pick falls to the policy's
 * next choice, and so on down its ranking: each cast is checked the same way until one changes something or the next
 * is a pass or a non-cast (MAX_CHECKS caps the casts checked; no cap). A
 * veto, not a search: the policy's ranking chooses, and other options are copied only when the pick was vetoed.
 *
 * <p>*** WHAT COUNTS AS DOING SOMETHING. *** A fact of the board, never a value. Any of:
 * <ul>
 * <li>a player's poison or counters change, or the game ends; a player's life changes, unless the cast targets a
 * creature (a drain or a pump that also gains life is judged by what it does to the creature: the life does not buy
 * the card back);</li>
 * <li>a card enters or leaves any player's hand, graveyard, exile or command zone (effects live there), or a library
 * changes size, other than the cast card itself;</li>
 * <li>a permanent enters or leaves the battlefield or changes controller, other than the cast card itself (sacrificed as
 * a cost); the cast card entering as a permanent counts;</li>
 * <li>a creature that can attack or block (next turn: a summoning-sick one still will) changes power, toughness,
 * keywords or counters, or becomes tapped or untapped other than by paying for the cast. Marked damage that does not
 * kill is not a change: it wears off, and damage that kills shows as the creature dying;</li>
 * <li>a creature gains an activated ability (other than a mana ability) it did not have, whether or not it can fight:
 * Pacifism leaves those usable;</li>
 * <li>a non-creature permanent's counters change -- except the loyalty a planeswalker ability removes from its own host
 * as its cost: a minus ability whose effect did nothing (Garruk, Caller of Beasts' -3 with no green creature in hand) is
 * a cast that changed nothing. A plus ability's loyalty still counts: the walker gained it.</li>
 * </ul>
 * A creature that can neither attack nor block (Pacifism, an always-defender wall that cannot block) takes stat and
 * keyword changes for nothing; a pump on it is a cast that changed nothing, while one that knocks an Ice Cage off it did
 * change something: the Ice Cage left. *** AN AURA OR EQUIPMENT THAT ENDS ON A CREATURE THAT COULD NOT FIGHT BEFORE THE
 * CAST CHANGED NOTHING, WHATEVER ELSE IT DID *** (Divine Favor's life does not buy the card back), unless the creature
 * gained an activated ability it can use. Anything the copy cannot fix as the net chose it (an unbundled target,
 * a choice during resolution), one that leaves anything on the stack, a mana
 * or information effect ({@link #notJudgedByBoard}) are not judged, and the pick stands. The caster
 * PAYS its own "unless" costs on the copy whenever it can (RolloutController.PAY_UNLESS): a Quickling with another
 * creature to return bounces it, and one on an empty board dies, a card thrown away like a 0/0 that dies on arrival.
 *
 * <p>*** THE ERRORS GO ONE WAY. *** Costs the cast pays are counted as changes where they cannot be told from effects
 * (a discard or a sacrifice of another card as a cost), so a cast that only pays a cost reads as "did something" and is
 * not vetoed. A veto needs the board to show nothing at all.
 */
final class Fizzle {
    /*
     * *** A SHRINK THE POLICY CHOOSES THAT KILLS NOTHING CHANGES NOTHING. *** A creature
     * whose power and toughness only went down (no keyword, counter, tap or zone change) is not a change, at any step,
     * when the pick is the POLICY's own -- its pick, or the next choice down its ranking after a veto. A pick a solver or
     * rule made (the combat-trick plan, lethal, ambush, the crack-back plan, a hold, precombat) is judged as before: a
     * shrink that saves a creature in combat is the solvers' to play. A shrink that kills shows as the creature leaving
     * the battlefield, and -1/-1 counters as counters, so both still count.
     */
    /**
     * *** A COMBAT EFFECT THAT ENDS WITH THE TURN IS WORTH NOTHING ONCE THIS TURN'S COMBAT IS OVER. *** (Seismic Stomp:
     * creatures without flying can't block this turn.) Its effect lives as a card in the command zone, which the
     * comparison would otherwise count as a change. Set while the cast being judged makes such an effect after this
     * turn's combat (NetAgent.combatEffectSpent): a card entering the command zone is then not a change, as a pump on a
     * creature that can no longer fight is not one (fightsNow).
     */
    static final ThreadLocal<Boolean> TEMP_COMMAND = new ThreadLocal<>();

    /** Set while the cast being judged is the policy's own pick (NetAgent.fizzles). */
    static final ThreadLocal<Boolean> POLICY_PICK = new ThreadLocal<>();
    /*
     * *** A SECOND COPY OF A LEGENDARY PERMANENT IS NOT CAST. *** A
     * legendary permanent spell whose caster already controls a permanent of that name only ends in the legend rule:
     * one of the two goes to the graveyard. The board judge reads that as a change (a card left the battlefield, a
     * planeswalker's loyalty reset) and lets it through, so it is refused here, before any copy: a fact of the board,
     * never a valuation.
     *
     * <p>*** A CAST THAT LOSES THE GAME IS NOT MADE. *** The board judge counts "the game ended" as a change, so a
     * creature cast at 1 life into Soul Warden and Sanguine Bond would pass: the copy resolves it, the triggers kill us,
     * and the cast has "done something". When the copy's game is over with us lost
     * and the opponent not, the pick falls to the policy's next choice as a fizzle does. The opponent's optional
     * triggers are taken on the copy (RolloutController.CONFIRM_YES): Blood Seeker's "may" is a loss it would choose.
     * Only what the copy shows: a cast it cannot resolve as chosen (a choice during resolution, an X, anything left on
     * the stack) is not judged, and a play that loses later is not this rule's.
     */
    static final java.util.concurrent.atomic.AtomicLong LOSS_VETOED = new java.util.concurrent.atomic.AtomicLong();

    /** Has {@code copyMe} lost the copy's game, and no other player (a draw)? Registered players: a loser leaves getPlayers. */
    static boolean lostOnCopy(Game copy, Player copyMe) {
        if (copyMe == null || !copyMe.hasLost()) {
            return false;
        }
        for (Player p : copy.getRegisteredPlayers()) {
            if (!p.equals(copyMe) && p.hasLost()) {
                return false;
            }
        }
        return true;
    }
    static final java.util.concurrent.atomic.AtomicLong LEGEND_VETOED = new java.util.concurrent.atomic.AtomicLong();

    /** Is {@code sa} a legendary permanent spell whose caster already controls a permanent of that name? */
    static boolean redundantLegend(SpellAbility sa) {
        if (sa == null || !sa.isSpell() || sa.getHostCard() == null) {
            return false;
        }
        final Card c = sa.getHostCard();
        try {
            if (!c.isPermanent() || !c.getType().isLegendary()) {
                return false;
            }
            final forge.game.player.Player p = sa.getActivatingPlayer() != null ? sa.getActivatingPlayer() : c.getController();
            if (p == null) {
                return false;
            }
            for (Card x : p.getCardsIn(ZoneType.Battlefield)) {
                if (x != c && x.getName().equals(c.getName()) && x.getType().isLegendary()) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("Fizzle.redundantLegend", e);
            return false;
        }
        return false;
    }
    static final int TRACE = AzFlags.on("fizzletrace") ? 50 : 0;
    /** Casts checked per decision at most (default: no limit): the pick, then the policy's next choices while they too
     *  change nothing. */
    static final int MAX_CHECKS = Integer.MAX_VALUE;
    private static final Map<String, Integer> FELL_TO = new TreeMap<>();
    private static final Map<String, Map<String, Integer>> UNJUDGED_BY = new TreeMap<>();

    /** The first game each reason was seen in, so a readout line names the game to replay. */
    private static final Map<String, String> UNJUDGED_FIRST = new HashMap<>();

    static synchronized void unjudged(String reason, String card) {
        UNJUDGED_BY.computeIfAbsent(reason, k -> new HashMap<>()).merge(card, 1, Integer::sum);
        final String label = SelfPlay.GAME_LABEL.get();
        if (label != null) {
            UNJUDGED_FIRST.putIfAbsent(reason, card + " in " + label);
        }
    }
    static final java.util.concurrent.atomic.AtomicLong CHECKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNJUDGED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNRESOLVED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong KIND_SKIPPED = new java.util.concurrent.atomic.AtomicLong();
    /** {@link #change}'s answer for a cast the board cannot judge (a creature spell that died on arrival). */
    static final String UNJUDGED_MARK = "(not judged)";

    /**
     * Casts whose effect the board does not show, never judged: mana (a ritual's mana is gone from the copy's pool
     * by the time the board is read), information (looking at, revealing, scrying or rearranging cards: the copy's
     * own ordering can leave the board as it was), and chance (a coin or a die the copy throws once says nothing about
     * the cast). Damage divided as the caster chooses IS judged: its option bundles one target, and the probe gives that
     * target the whole amount as the live cast does (ExternalController.applyBundledTarget).
     */
    static boolean notJudgedByBoard(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final forge.game.ability.ApiType a = x.getApi();
            if (a == forge.game.ability.ApiType.Mana || a == forge.game.ability.ApiType.ManaReflected
                    || a == forge.game.ability.ApiType.Dig || a == forge.game.ability.ApiType.Scry
                    || a == forge.game.ability.ApiType.Surveil || a == forge.game.ability.ApiType.RearrangeTopOfLibrary
                    || a == forge.game.ability.ApiType.RevealHand || a == forge.game.ability.ApiType.Reveal
                    || a == forge.game.ability.ApiType.PeekAndReveal || a == forge.game.ability.ApiType.FlipCoin
                    || a == forge.game.ability.ApiType.RollDice
                    // *** WHAT THE LIBRARY'S ORDER DECIDES IS NOT JUDGED. *** The copy resolves on the real hidden
                    // library, so judging these would veto by knowing what a player cannot (whether the reveal finds
                    // anything); judged on contents alone -- a search -- the player knows the decklist.
                    || a == forge.game.ability.ApiType.DigUntil || a == forge.game.ability.ApiType.Clash
                    || a == forge.game.ability.ApiType.Explore || a == forge.game.ability.ApiType.Discover) {
                return true;
            }
        }
        return false;
    }
    static final java.util.concurrent.atomic.AtomicLong VETOED = new java.util.concurrent.atomic.AtomicLong();
    /**
     * *** A VETOED SAMPLED PICK IS MASKED, NOT REPLACED BY THE NEXT IN RANK. *** When the
     * policy's own SAMPLED pick is vetoed, every cast at that decision is checked, the vetoed ones are masked, and the
     * pick is drawn again from the policy renormalised over what is left (NetAgent.resampleMasked). The row then records
     * the policy as it actually played -- mu = p(pick) / p(unmasked), the masked options flagged (cand_flags bit 2)
     * -- so it stays a policy row and trains with those options out of its softmax. Falling to the next in rank instead
     * plays an option at no probability the corpus can state, so such a row had to be dropped as a rule's. Greedy play
     * is untouched: the masked argmax IS the next in rank.
     */
    /** Sampled picks vetoed and drawn again from the masked policy. */
    static final java.util.concurrent.atomic.AtomicLong RESAMPLED = new java.util.concurrent.atomic.AtomicLong();
    /** Options masked at those decisions, the vetoed pick included. */
    static final java.util.concurrent.atomic.AtomicLong RESAMPLE_MASKED = new java.util.concurrent.atomic.AtomicLong();
    /** Of those, options masked by the sweep of the decision's other casts (never sampled, so not in VETOED). */
    static final java.util.concurrent.atomic.AtomicLong RESAMPLE_SWEPT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong NANOS = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicInteger TRACED = new java.util.concurrent.atomic.AtomicInteger();
    private static final Map<String, Integer> BY_CARD = new HashMap<>();

    static {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> System.out.println(report())));
    }

    private Fizzle() {
    }

    /**
     * Zero everything {@link #report} prints, at the start of every SelfPlay batch: a serve JVM plays many batches, and
     * without this each batch's readout and done.properties carried the JVM's lifetime. Read only for reports. TRACED
     * stays: it caps the traces per JVM.
     */
    static synchronized void resetCounters() {
        for (java.util.concurrent.atomic.AtomicLong a : new java.util.concurrent.atomic.AtomicLong[]{LOSS_VETOED,
                LEGEND_VETOED, CHECKED, UNJUDGED, UNRESOLVED, KIND_SKIPPED, VETOED, RESAMPLED, RESAMPLE_MASKED,
                RESAMPLE_SWEPT, NANOS}) {
            a.set(0);
        }
        FELL_TO.clear();
        UNJUDGED_BY.clear();
        UNJUDGED_FIRST.clear();
        BY_CARD.clear();
    }

    /** Diagnostic: one permanent as a snapshot holds it. */
    static String describe(Snap s, int id) {
        final Perm m = s.perms.get(id);
        if (m == null) {
            for (Map.Entry<String, Set<Integer>> e : s.zones.entrySet()) {
                if (e.getValue().contains(id)) {
                    return id + " in " + e.getKey();
                }
            }
            return id + " untracked";
        }
        return id + " " + m.power + "/" + m.toughness + " dmg " + m.damage + (m.tapped ? " tapped" : "") + " fights "
                + m.fights + (m.fightsWhy == null ? "" : " (" + m.fightsWhy + ")") + " ctl " + m.controller;
    }

    /** Diagnostic: where the cast card is on a snapshot, and how much each side has on the battlefield. */
    static String where(Snap s, int host) {
        final StringBuilder sb = new StringBuilder("host " + host + " in");
        boolean found = false;
        for (Map.Entry<String, Set<Integer>> e : s.zones.entrySet()) {
            if (e.getValue().contains(host)) {
                sb.append(' ').append(e.getKey());
                found = true;
            }
        }
        if (!found) {
            sb.append(" no tracked zone");
        }
        return sb.append(", stack ").append(s.stack).append(", hands ").append(s.hands).toString();
    }

    private static java.lang.reflect.Field extraTurnsField;

    /** Pending extra turns: Time Warp's whole effect, which no zone or permanent shows. */
    private static int extraTurns(Game g) {
        try {
            if (extraTurnsField == null) {
                final java.lang.reflect.Field f = forge.game.phase.PhaseHandler.class.getDeclaredField("extraTurns");
                f.setAccessible(true);
                extraTurnsField = f;
            }
            return ((java.util.Collection<?>) extraTurnsField.get(g.getPhaseHandler())).size();
        } catch (ReflectiveOperationException | RuntimeException e) {
            Failures.fail("Fizzle.extraTurns", e);
            return -1;
        }
    }

    /** One permanent's state, as far as "does it matter" reads it. */
    private static final class Perm {
        int controller;
        int power;
        int toughness;
        int damage;
        boolean tapped;
        boolean creature;
        boolean fights;
        /** It can still fight THIS turn: in combat now, or able to attack (its controller's turn, before attacks) or to
         *  block (the other player's turn, before blocks) as it stands. */
        boolean fightsNow;
        String fightsWhy;
        boolean auraOrEquip;
        boolean manaSource;
        int attachedTo;
        String keywords;
        String counters;
        /** Loyalty counters, and every other counter as {@link #counters} writes them: a minus ability's own cost is told
         *  apart from its effect by these. */
        int loyalty;
        String otherCounters;
        int abilities;
    }

    /** The board, as far as "does it matter" reads it. */
    static final class Snap {
        boolean over;
        /** Cast at an end step: what lasts "until end of turn" ends moments later at cleanup. */
        boolean endStep;
        int stack;
        int extraTurns;
        String hands = "";
        final List<Integer> lives = new ArrayList<>();
        final List<String> players = new ArrayList<>();
        final Map<String, Set<Integer>> zones = new HashMap<>();
        final Map<Integer, Perm> perms = new HashMap<>();
        /** Creature cards in hands (a creature spell's card before it is cast). */
        final Set<Integer> creatureCards = new HashSet<>();

        boolean isCreature(int id) {
            final Perm m = perms.get(id);
            return m != null && m.creature;
        }
    }

    static Snap snap(Game g) {
        final Snap s = new Snap();
        s.over = g.isGameOver();
        final forge.game.phase.PhaseType ph = g.getPhaseHandler() == null ? null : g.getPhaseHandler().getPhase();
        s.endStep = ph == forge.game.phase.PhaseType.END_OF_TURN || ph == forge.game.phase.PhaseType.CLEANUP;
        s.stack = g.getStack().size();
        s.extraTurns = extraTurns(g);
        final List<Player> ps = g.getRegisteredPlayers();
        for (int i = 0; i < ps.size(); i++) {
            final Player p = ps.get(i);
            s.lives.add(p.getLife());
            final List<Integer> top = new ArrayList<>();
            // ids only: an unbuilt library's slots carry them, so the fingerprint builds no card
            final forge.game.zone.Zone libZone = p.getZone(ZoneType.Library);
            final Iterable<Card> lib = LazyLibrary.idsAndNames(libZone);
            int k = 0;
            for (Card c : lib) {
                if (k++ >= 5) {
                    break;
                }
                top.add(c.getId());
            }
            s.hands += (s.hands.isEmpty() ? "" : "/") + p.getCardsIn(ZoneType.Hand).size();
            s.players.add(p.getPoisonCounters() + "/" + new TreeMap<>(counterNames(p.getCounters()))
                    + "/" + p.hasLost() + "/lib" + libZone.size() + top);
            for (Card c : p.getCardsIn(ZoneType.Hand)) {
                if (c.isCreature()) {
                    s.creatureCards.add(c.getId());
                }
            }
            for (ZoneType z : new ZoneType[]{ZoneType.Hand, ZoneType.Graveyard, ZoneType.Exile, ZoneType.Command,
                    ZoneType.Battlefield}) {
                final Set<Integer> ids = new HashSet<>();
                for (Card c : p.getCardsIn(z)) {
                    ids.add(c.getId());
                }
                s.zones.put(i + ":" + z, ids);
            }
            for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
                final Perm m = new Perm();
                m.controller = i;
                m.creature = c.isCreature();
                m.power = c.getNetPower();
                m.toughness = c.getNetToughness();
                m.damage = c.getDamage();
                m.tapped = c.isTapped();
                m.auraOrEquip = c.isAura() || c.isEquipment();
                m.manaSource = !c.getManaAbilities().isEmpty();
                m.attachedTo = c.isAttachedToEntity() && c.getEntityAttachedTo() instanceof Card
                        ? ((Card) c.getEntityAttachedTo()).getId() : -1;
                m.keywords = keywordText(c);
                final Map<String, Integer> cn = new TreeMap<>(counterNames(c.getCounters()));
                m.counters = cn.toString();
                final Integer loy = cn.remove(String.valueOf(forge.game.card.CounterEnumType.LOYALTY));
                m.loyalty = loy == null ? 0 : loy;
                m.otherCounters = cn.toString();
                m.fights = m.creature && fights(c);
                m.fightsNow = m.creature && fightsNow(c, g);
                if (TRACE > 0 && m.creature && !m.fights) {
                    m.fightsWhy = fightsWhy(c);
                }
                int n = 0;
                for (SpellAbility sa : c.getSpellAbilities()) {
                    n += sa.isActivatedAbility() && !sa.isManaAbility() ? 1 : 0;
                }
                m.abilities = n;
                s.perms.put(c.getId(), m);
            }
        }
        return s;
    }

    private static Map<String, Integer> counterNames(com.google.common.collect.Multiset<CounterType> m) {
        final Map<String, Integer> out = new HashMap<>();
        if (m != null) {
            for (com.google.common.collect.Multiset.Entry<CounterType> e : m.entrySet()) {
                if (e.getCount() != 0) {
                    out.put(String.valueOf(e.getElement()), e.getCount());
                }
            }
        }
        return out;
    }

    private static String keywordText(Card c) {
        final List<String> k = new ArrayList<>();
        for (forge.game.keyword.KeywordInterface ki : c.getKeywords()) {
            k.add(ki.getOriginal());
        }
        // Hidden keywords carry real effects no other state shows: Sleep's "doesn't untap during your next untap
        // step" on a creature that is already tapped is its whole effect.
        for (String h : c.getHiddenExtrinsicKeywords()) {
            k.add("hidden:" + h);
        }
        java.util.Collections.sort(k);
        return k.toString();
    }

    /** Diagnostic: which part of fights() said no. */
    private static String fightsWhy(Card c) {
        try {
            final StringBuilder sb = new StringBuilder();
            sb.append("cantBlockKw=").append(c.hasKeyword("CARDNAME can't block.") || c.hasKeyword("CARDNAME can't attack or block."));
            sb.append(" cantBlockStatic=").append(forge.game.staticability.StaticAbilityCantAttackBlock.cantBlock(c));
            final forge.game.card.CardCollection list = new forge.game.card.CardCollection(c);
            list.addAll(c.getGame().getCardsIn(ZoneType.STATIC_ABILITIES_SOURCE_ZONES));
            for (Card ca : list) {
                for (forge.game.staticability.StaticAbility st : ca.getStaticAbilities()) {
                    if (st.checkConditions(forge.game.staticability.StaticAbilityMode.CantBlock)
                            && forge.game.staticability.StaticAbilityCantAttackBlock.applyCantBlockAbility(st, c)) {
                        sb.append(" by=").append(ca.getName()).append('@').append(ca.getZone() == null ? "?" : ca.getZone().getZoneType())
                                .append(" attached=").append(ca.getEntityAttachedTo());
                    }
                }
            }
            sb.append(" opps=").append(c.getController().getOpponents().size());
            for (Player o : c.getController().getOpponents()) {
                sb.append(" cantAttack=").append(forge.game.staticability.StaticAbilityCantAttackBlock.cantAttack(c, o));
                sb.append(" goaded=").append(c.isGoaded());
            }
            return sb.toString();
        } catch (RuntimeException e) {
            Failures.fail("Fizzle.fightsWhy", e);
            return "threw " + e;
        }
    }

    /** Can this creature still fight this turn: in combat now, or able to attack or block before that step passes? */
    private static boolean fightsNow(Card c, Game g) {
        try {
            final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
            final forge.game.phase.PhaseType phase = ph.getPhase();
            final forge.game.combat.Combat combat = ph.getCombat();
            if (combat != null && (combat.isAttacking(c) || combat.isBlocking(c))
                    && phase != null && !phase.isAfter(forge.game.phase.PhaseType.COMBAT_DAMAGE)) {
                return true;
            }
            if (phase == null || phase.isAfter(forge.game.phase.PhaseType.COMBAT_DECLARE_BLOCKERS)) {
                return false;                              // this turn's combat is over
            }
            if (c.getController().equals(ph.getPlayerTurn())) {
                return !phase.isAfter(forge.game.phase.PhaseType.COMBAT_BEGIN) && CombatUtil.canAttack(c);
            }
            return CombatUtil.canBlock(c);
        } catch (RuntimeException e) {
            Failures.fail("Fizzle.fightsNow", e);
            return true;                                   // unknown: treat it as a fighter (no veto)
        }
    }

    /** Can this creature attack or block, now or once its summoning sickness wears off? */
    private static boolean fights(Card c) {
        try {
            if (CombatUtil.canBlock(c, true)) {
                return true;
            }
            for (Player o : c.getController().getOpponents()) {
                if (CombatUtil.canAttackNextTurn(c, o)) {
                    return true;
                }
            }
            return false;
        } catch (RuntimeException e) {
            Failures.fail("Fizzle.fights", e);
            return true;                                       // unknown: treat it as a fighter (no veto)
        }
    }

    /**
     * Did the cast change anything that matters ({@link Fizzle})? {@code host}: the cast card's id; {@code paid}: the
     * cards its mana plan taps. Returns the first change found, or null when nothing changed.
     */
    static String change(Snap before, Snap after, int host, Set<Integer> paid, boolean onCreature) {
        return change(before, after, host, paid, onCreature, Set.of());
    }

    /** {@link #change}, the cards of {@code ignore} left out of the comparison (PreCombat.combatOnly: what the effect
     *  killed, which is the board's, not the ability's). */
    static String change(Snap before, Snap after, int host, Set<Integer> paid, boolean onCreature, Set<Integer> ignore) {
        int caster = -1;
        for (Map.Entry<String, Set<Integer>> e : before.zones.entrySet()) {
            if (e.getValue().contains(host)) {
                caster = Integer.parseInt(e.getKey().substring(0, e.getKey().indexOf(':')));
            }
        }
        final Perm cast = after.perms.get(host);
        final Perm castWas = before.perms.get(host);
        if (cast != null && cast.auraOrEquip && cast.attachedTo >= 0
                && (castWas == null || castWas.attachedTo != cast.attachedTo)) {
            // *** AN AURA OR EQUIPMENT PUT ON A CREATURE THAT COULD NOT FIGHT IS WASTED, WHATEVER ELSE IT DID. ***
            // Cast onto it, or moved onto it by an equip.
            // Read as the creature was BEFORE the cast: Pacifism on a creature that could attack leaves it unable to,
            // which is the point of casting it. Its side effects (Divine Favor's life) do not buy the card back; only
            // an activated ability the creature can use despite not fighting does, or the cast FREEING it (targeting a
            // creature in Ice Cage destroys the Cage), so it must still be unable to fight after.
            final Perm was = before.perms.get(cast.attachedTo);
            final Perm on = after.perms.get(cast.attachedTo);
            if (was != null && was.creature && !was.fights
                    && (on == null || !on.fights && on.abilities <= was.abilities)) {
                return null;
            }
        }
        if (before.over != after.over) {
            return "game over";
        }
        if (before.extraTurns != after.extraTurns) {
            return "extra turns " + before.extraTurns + " -> " + after.extraTurns;
        }
        if (!onCreature) {
            for (int i = 0; i < Math.min(before.lives.size(), after.lives.size()); i++) {
                if (!before.lives.get(i).equals(after.lives.get(i))) {
                    return "player " + i + " life " + before.lives.get(i) + " -> " + after.lives.get(i);
                }
            }
        }
        for (int i = 0; i < Math.min(before.players.size(), after.players.size()); i++) {
            if (!before.players.get(i).equals(after.players.get(i))) {
                return "player " + i + " " + before.players.get(i) + " -> " + after.players.get(i);
            }
        }
        for (Map.Entry<String, Set<Integer>> e : before.zones.entrySet()) {
            final Set<Integer> b = e.getValue();
            final Set<Integer> a = after.zones.getOrDefault(e.getKey(), Set.of());
            final boolean battlefield = e.getKey().endsWith(":" + ZoneType.Battlefield);
            final boolean spentInto = e.getKey().endsWith(":" + ZoneType.Graveyard) || e.getKey().endsWith(":" + ZoneType.Exile);
            // a combat effect card that ends with the turn, made after this turn's combat (TEMP_COMMAND): nothing
            final boolean spentEffect = e.getKey().endsWith(":" + ZoneType.Command) && Boolean.TRUE.equals(TEMP_COMMAND.get());
            for (int id : a) {
                if (b.contains(id) || id == host && spentInto || ignore.contains(id) || spentEffect) {
                    continue;                                  // the cast card spent: cast, or paid as a cost
                }
                return "card " + id + " entered " + e.getKey();
            }
            for (int id : b) {
                if (!a.contains(id) && id != host && !ignore.contains(id)) {
                    return "card " + id + " left " + e.getKey();
                }
            }
        }
        for (Map.Entry<Integer, Perm> e : before.perms.entrySet()) {
            final int id = e.getKey();
            final Perm b = e.getValue();
            final Perm a = after.perms.get(id);
            if (a == null) {
                continue;                                      // left the battlefield: judged with the zones above
            }
            if (a.controller != b.controller) {
                return "card " + id + " changed controller";
            }
            if (a.attachedTo != b.attachedTo) {
                return "card " + id + " attached " + b.attachedTo + " -> " + a.attachedTo;
            }
            if (a.creature && a.abilities > b.abilities) {
                return "card " + id + " gained an activated ability";
            }
            // *** A MANA SOURCE THE CASTER TAPPED PAID FOR THE CAST. *** The paid set holds our mana plan's cards, but
            // with no plan Forge picks the sources itself, and a land tapped to pay is the cost, never the effect.
            final boolean spent = paid.contains(id) || b.manaSource && !b.tapped && a.tapped && a.controller == caster;
            if (!a.creature && a.tapped != b.tapped && id != host && !spent) {
                return "card " + id + (a.tapped ? " tapped" : " untapped");
            }
            // *** A MINUS ABILITY'S LOYALTY IS ITS COST, NOT ITS EFFECT. *** The host losing loyalty, nothing else about its
            // counters changing, is what activating it paid; counted as a change, every planeswalker minus that whiffs
            // would read as doing something and never be vetoed.
            final boolean paidLoyalty = id == host && a.loyalty < b.loyalty && a.otherCounters.equals(b.otherCounters);
            if (!a.counters.equals(b.counters) && !paidLoyalty && (!a.creature || a.fights || b.fights)) {
                return "card " + id + " counters " + b.counters + " -> " + a.counters;
            }
            if (a.creature && (a.fights || b.fights)) {
                // marked damage is not a change: it wears off at end of turn, and damage that kills shows as the
                // creature leaving the battlefield (the copy resolves with state-based actions)
                // *** NOT AT AN END STEP. *** A pump or a -X/-X that does not kill, cast there, wears off at cleanup
                // before anything can use it (Bile Blight on a 2/4 Courser): nothing changed. A kill shows as the
                // creature leaving the battlefield, and counters, tapping and attachments last, so those still count.
                final boolean shrinkOnly = a.power <= b.power && a.toughness <= b.toughness
                        && a.keywords.equals(b.keywords);
                final boolean policyShrink = shrinkOnly && Boolean.TRUE.equals(POLICY_PICK.get());
                // *** A STAT CHANGE COUNTS ONLY ON A CREATURE THAT CAN STILL FIGHT THIS TURN. *** What changes power,
                // toughness or keywords without a counter, an attachment or a zone change ends with the turn (a pump,
                // an effect), so on a creature that cannot attack or block before then -- tapped by the cast's own
                // convoke (Overwhelm), summoning sick on our turn, or after this turn's combat -- it bought nothing.
                // The end step is the same rule, nothing fights there.
                if (!before.endStep && !policyShrink && a.fightsNow
                        && (a.power != b.power || a.toughness != b.toughness || !a.keywords.equals(b.keywords))) {
                    return "card " + id + " " + b.power + "/" + b.toughness + " -> " + a.power + "/" + a.toughness;
                }
                if (a.tapped != b.tapped && id != host && !spent) {
                    return "card " + id + (a.tapped ? " tapped" : " untapped");
                }
            }
        }
        return null;
    }

    /**
     * Did anything change between the two snapshots, a stat or keyword on any permanent included whether or not it can
     * fight this turn? For a verdict that must not depend on the phase it is measured in (PreCombat.combatOnly): {@link
     * #change} counts a pump only on a creature that can still fight, which after combat is none.
     */
    static boolean changedAtAll(Snap before, Snap after, int host, Set<Integer> paid) {
        if (change(before, after, host, paid, false) != null) {
            return true;
        }
        for (Map.Entry<Integer, Perm> e : before.perms.entrySet()) {
            final Perm b = e.getValue();
            final Perm a = after.perms.get(e.getKey());
            if (a != null && (a.power != b.power || a.toughness != b.toughness || a.creature != b.creature
                    || !a.keywords.equals(b.keywords))) {
                return true;
            }
        }
        return false;
    }

    /** The permanents present before and gone after, either side's, {@code host} apart: what an effect killed (or
     *  otherwise took off the board) -- the board's, not the ability's (PreCombat.combatOnly). */
    static Set<Integer> gone(Snap before, Snap after, int host) {
        final Set<Integer> out = new java.util.HashSet<>();
        for (Integer id : before.perms.keySet()) {
            if (id != host && !after.perms.containsKey(id)) {
                out.add(id);
            }
        }
        return out;
    }

    static synchronized void fellTo(String what) {
        FELL_TO.merge(what, 1, Integer::sum);
    }

    static synchronized void vetoed(String card) {
        BY_CARD.merge(card, 1, Integer::sum);
    }

    static boolean trace() {
        return TRACE > 0 && TRACED.incrementAndGet() <= TRACE;
    }

    /** One line for the run's report. */
    static synchronized String report() {
        final StringBuilder sb = new StringBuilder();
        sb.append(String.format("FIZZLE VETO: %,d picks checked, %,d not judged "
                        + "(%,d left the stack unresolved, %,d mana/information/divided), %,d vetoed, %.2f ms each",
                CHECKED.get(), UNJUDGED.get(), UNRESOLVED.get(), KIND_SKIPPED.get(),
                VETOED.get(),
                CHECKED.get() == 0 ? 0.0 : NANOS.get() / 1e6 / CHECKED.get()));
        sb.append(String.format(" | loss veto: %,d picks that lost the game on the copy vetoed", LOSS_VETOED.get()));
        sb.append(" | a vetoed pick fell to ").append(FELL_TO);
        sb.append(String.format(" | masked resample: %,d sampled picks redrawn, %,d options masked (%,d by the sweep)",
                RESAMPLED.get(), RESAMPLE_MASKED.get(), RESAMPLE_SWEPT.get()));
        for (Map.Entry<String, Map<String, Integer>> e : UNJUDGED_BY.entrySet()) {
            final List<Map.Entry<String, Integer>> cs = new ArrayList<>(e.getValue().entrySet());
            cs.sort((x, y) -> y.getValue() - x.getValue());
            int n = 0;
            for (Map.Entry<String, Integer> c : cs) {
                n += c.getValue();
            }
            sb.append(System.lineSeparator()).append("  not judged ").append(e.getKey()).append(": ").append(n);
            for (int i = 0; i < Math.min(12, cs.size()); i++) {
                sb.append(i == 0 ? " -- " : ", ").append(cs.get(i).getKey()).append(' ').append(cs.get(i).getValue());
            }
            final String first = UNJUDGED_FIRST.get(e.getKey());
            if (first != null) {
                sb.append(" | first: ").append(first);
            }
        }
        final StringBuilder kinds = new StringBuilder();
        NetAgent.PROBE_FAIL_KINDS.appendTo(kinds, "  probe ");
        if (kinds.length() > 0) {
            sb.append(System.lineSeparator()).append(kinds.toString().stripTrailing());
        }
        final List<Map.Entry<String, Integer>> top = new ArrayList<>(BY_CARD.entrySet());
        top.sort((x, y) -> y.getValue() - x.getValue());
        for (int i = 0; i < Math.min(15, top.size()); i++) {
            sb.append(i == 0 ? " | " : ", ").append(top.get(i).getKey()).append(' ').append(top.get(i).getValue());
        }
        return sb.toString();
    }
}
