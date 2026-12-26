package forge.azbridge;

import forge.game.Game;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
import forge.game.spellability.SpellAbility;
import forge.game.combat.Combat;
import forge.game.phase.PhaseHandler;
import forge.game.phase.PhaseType;
import forge.game.player.Player;
import forge.game.zone.ZoneType;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * -Daz.ambush: *** A FLASH CREATURE IS A BLOCKER THE ATTACKER DID NOT SEE. *** Once their attackers are declared and we
 * have priority with the stack empty, every flash creature we can cast now is weighed as "cast it, then block with the
 * whole board" against "block with what is there": each line on an exact game copy (the creature cast and resolved on
 * its own copy), its blocks searched by the block solver (CombatSolver.dryBlockValue, the judge valuing the outcomes).
 * The best cast is played if it beats not casting by -Daz.ambushgap.
 *
 * <p>The block solver blocks only with creatures already in play and the after-blocks planner casts no creatures, so
 * without this an ambush was the policy's alone, which almost never flashed in a creature during combat.
 *
 * <p>A solver pick (NetAgent.Decision.solver "ambush"): never a rollout deviation point. Its copies draw from their own
 * seeded generator and the game's is put back, because a replay's fast prefix runs no solver and must leave the game's
 * generator where the base game's was.
 */
final class Ambush {
    private Ambush() {
    }

    static final double GAP = 0.02;
    /** Ambushes played, by the kind of the option played. */
    static final java.util.Map<String, AtomicLong> PLAYED_BY = new java.util.concurrent.ConcurrentHashMap<>();

    static final AtomicLong ASKED = new AtomicLong();
    static final AtomicLong SEARCHED = new AtomicLong();
    static final AtomicLong PLAYED = new AtomicLong();
    static final AtomicLong NANOS = new AtomicLong();
    private static final AtomicInteger LINES = new AtomicInteger();

    /**
     * The cards this thread's last {@link #pick} weighed (host card ids), whatever it played. *** A CARD THE SEARCH
     * WEIGHED IS NOT CAST BY A HOLD AT THE SAME PRIORITY. *** A hold chosen a turn earlier ("hold Aetherize until their
     * combat") fires at this window; where the search found blocking better than casting it, the hold firing anyway
     * undid the search's answer (HoldOptions.pick reads this through NetAgent).
     */
    static final ThreadLocal<java.util.Set<Integer>> WEIGHED = ThreadLocal.withInitial(java.util.HashSet::new);
    /** Held casts not fired because this window's search weighed the card and did not play it. */
    static final AtomicLong HOLD_OVERRULED = new AtomicLong();

    /** The option to play instead of {@code pick}, or -1. */
    static int pick(ExternalController ctl, NetAgent agent, Game g, List<ExternalDecisionOption> options, int pick) {
        WEIGHED.get().clear();
        final Player me = ctl.getPlayer();
        final PhaseHandler ph = g.getPhaseHandler();
        if (me == null || ph == null || me.equals(ph.getPlayerTurn()) || ph.getPhase() != PhaseType.COMBAT_DECLARE_ATTACKERS
                || !g.getStack().isEmpty()) {
            return -1;
        }
        final Combat live = ph.getCombat();
        if (live == null || live.getAttackers().isEmpty()) {
            return -1;
        }
        int nFlash = 0;
        for (ExternalDecisionOption o : options) {
            nFlash += candidate(o, g, me) ? 1 : 0;
        }
        if (nFlash == 0) {
            return -1;
        }
        agent.windowOpened("ambush");
        final long t0 = System.nanoTime();
        ASKED.incrementAndGet();
        final CopyProbe.Saved saved = CopyProbe.save();
        final long seed = (long) ph.getTurn() * 1_000_003L + g.getRegisteredPlayers().indexOf(me) * 7_919L + 17L;
        try {
            CopyProbe.simulate();
            CopyProbe.seed(seed);
            final float none = PreCombat.logit(blockValue(ctl, agent, g, me, null));
            int best = -1;
            float bestV = Float.NEGATIVE_INFINITY;
            for (int i = 0; i < options.size(); i++) {
                if (!candidate(options.get(i), g, me)) {
                    continue;
                }
                CopyProbe.seed(seed + (i + 1) * 104_729L);
                final float v = PreCombat.logit(blockValue(ctl, agent, g, me, options.get(i)));
                SEARCHED.incrementAndGet();
                if (!Float.isNaN(v) && !Float.isNaN(none) && options.get(i).sourceAbility != null
                        && options.get(i).sourceAbility.getHostCard() != null) {
                    WEIGHED.get().add(options.get(i).sourceAbility.getHostCard().getId());
                }
                if (!Float.isNaN(v) && v > bestV) {
                    bestV = v;
                    best = i;
                }
            }
            if (best < 0 || Float.isNaN(none) || bestV - none < GAP) {
                return -1;
            }
            PLAYED.incrementAndGet();
            PLAYED_BY.computeIfAbsent(String.valueOf(kind(options.get(best), g, me)), k -> new AtomicLong())
                    .incrementAndGet();
            PreCombat.fired(agent.gameId(), ctl.seatIndex(), ph.getTurn(), "ambush", options.get(best).description, bestV,
                    none);
            if (LINES.incrementAndGet() <= 40) {
                System.out.printf("AMBUSH game %d turn %d: %s into %d attackers (%+.3f) over blocking without it (%+.3f)%n",
                        agent.gameId(), ph.getTurn(), options.get(best).description, live.getAttackers().size(), bestV,
                        none);
            }
            // *** THE AMBUSH'S PICK IS ITS OWN, EVEN WHERE THE POLICY AGREES. *** Handed back as "keep the policy's pick"
            // (-1), it reached Bind, which passes every policy cast in their combat: an ambush the policy also wanted was
            // never cast
            return best;
        } catch (RuntimeException e) {
            Failures.fail("Ambush.pick", e);
            return -1;
        } finally {
            saved.restore();
            NANOS.addAndGet(System.nanoTime() - t0);
        }
    }

    /**
     * Can {@code o} change which of our creatures can block? A flash creature from hand; an ability that animates a land
     * of ours into a creature; or anything aimed at one of our creatures that cannot block now (tapped, Pacified, Ice
     * Caged) or at a permanent attached to one -- an untap, the aura's removal, a target that breaks an Ice Cage; under
     * -Daz.ambushwide also the kinds of {@link #wideKind}. Read from the option's effect and target, never a card name;
     * whether it helps is the block solver's to say.
     */
    static boolean candidate(ExternalDecisionOption o, Game g, Player me) {
        return kind(o, g, me) != null;
    }

    /** Which allowlisted kind {@code o} is (see {@link #candidate} and {@link #wideKind}), or null. */
    static String kind(ExternalDecisionOption o, Game g, Player me) {
        if (narrow(o, g, me)) {
            return "narrow";
        }
        return wideKind(o, g, me);
    }

    private static boolean narrow(ExternalDecisionOption o, Game g, Player me) {
        if (flashCreature(o)) {
            return true;
        }
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null) {
            return false;
        }
        final forge.game.spellability.SpellAbility sa = o.sourceAbility;
        final Card host = sa.getHostCard();
        // a land already animated this turn is a creature now: animating it again changes nothing
        if (sa.getApi() == forge.game.ability.ApiType.Animate && host != null && host.isLand() && !host.isCreature()
                && me.equals(host.getController()) && sa.hasParam("Types") && sa.getParam("Types").contains("Creature")) {
            return true;
        }
        if (o.secondaryIsPlayerEntity || o.secondaryEntityId < 0) {
            return false;
        }
        final Card t = g.findById(o.secondaryEntityId);
        if (t == null || !t.isInZone(ZoneType.Battlefield)) {
            return false;
        }
        final Card held = t.isCreature() && me.equals(t.getController()) ? t
                : t.isAttachedToEntity() && t.getEntityAttachedTo() instanceof Card c && c.isCreature()
                && me.equals(c.getController()) ? c : null;
        return held != null && !forge.game.combat.CombatUtil.canBlock(held);
    }

    /**
     * -Daz.ambushwide: the further kinds that can change our blocks, each read from a link of the option's chain, never a
     * card name:
     * <ul>
     *   <li>"token": creature tokens made for us (Krenko, Ant Queen, Jade Mage, Raise the Alarm);</li>
     *   <li>"battlefield": a creature card put onto the battlefield untapped (Elvish Piper, Chord of Calling, Grim
     *       Return); one put there tapped cannot block, so it is not a candidate;</li>
     *   <li>"animate": a non-creature permanent of ours other than a land made a creature (Haunted Plate Mail);</li>
     *   <li>"evasion": flying or reach for a creature of ours that can block and has neither, when one of the attackers
     *       flies (Jump, Zephyr Charge, Goblin Balloon Brigade).</li>
     * </ul>
     * A static test on the option, because each candidate costs a game copy. A modal ability (Skinshifter) is never one:
     * the copy does not cast a Charm (PreCombat.copyWith).
     */
    private static String wideKind(ExternalDecisionOption o, Game g, Player me) {
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.sourceAbility.isManaAbility()
                || o.sourceAbility.isLandAbility()) {
            return null;
        }
        final SpellAbility sa = o.sourceAbility;
        final Card host = sa.getHostCard();
        if (host == null) {
            return null;
        }
        final Card t = o.secondaryIsPlayerEntity || o.secondaryEntityId < 0 ? null : g.findById(o.secondaryEntityId);
        if (removesAttackers(sa) && attackerOfTheirs(g, me)) {
            return "attackers";
        }
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == null) {
                continue;
            }
            if (api == ApiType.Token && ours(x.getParam("TokenOwner")) && makesCreature(x.getParam("TokenScript"))) {
                return "token";
            }
            // the wide trick shapes: their creature taken for the turn and left untapped (Act of Aggression untaps it): a
            // blocker gained, and, when it is attacking, an attacker gone; the copy steals it and the block solver blocks
            if (api == ApiType.GainControl && x.usesTargeting() && t != null && t.isCreature()
                    && t.isInZone(ZoneType.Battlefield) && !me.equals(t.getController())
                    && (!t.isTapped() || "True".equalsIgnoreCase(x.getParam("Untap")))) {
                return "steal";
            }
            if ((api == ApiType.ChangeZone || api == ApiType.ChangeZoneAll)
                    && "Battlefield".equals(x.getParam("Destination")) && !"True".equalsIgnoreCase(x.getParam("Tapped"))
                    && (String.valueOf(x.getParam("ChangeType")).contains("Creature")
                    || String.valueOf(x.getParam("ValidTgts")).contains("Creature"))) {
                return "battlefield";
            }
            if (api == ApiType.Animate && String.valueOf(x.getParam("Types")).contains("Creature")) {
                final Card a = x.usesTargeting() ? t : "Self".equals(x.getParam("Defined")) ? host : null;
                if (a != null && !a.isCreature() && !a.isLand() && a.isInZone(ZoneType.Battlefield)
                        && me.equals(a.getController())) {
                    return "animate";
                }
            }
            if ((api == ApiType.Pump || api == ApiType.PumpAll) && grantsFlyingOrReach(x) && aFlyerAttacks(g)) {
                if (api == ApiType.PumpAll) {
                    if (String.valueOf(x.getParam("ValidCards")).contains("YouCtrl")) {
                        return "evasion";
                    }
                    continue;
                }
                final Card c = x.usesTargeting() ? t : "Self".equals(x.getParam("Defined")) ? host : null;
                if (c != null && c.isCreature() && c.isInZone(ZoneType.Battlefield) && me.equals(c.getController())
                        && !c.hasKeyword(Keyword.FLYING) && !c.hasKeyword(Keyword.REACH)
                        && forge.game.combat.CombatUtil.canBlock(c)) {
                    return "evasion";
                }
            }
        }
        return null;
    }

    /**
     * "attackers": a chain that takes attacking creatures off the battlefield (Aetherspouts: each attacking creature put
     * on top or bottom of its owner's library) -- it names the attacking creatures (a filter, a repeat or an imprint over
     * Creature.attacking) and somewhere in it, sub-abilities and option chains included, moves cards from the
     * battlefield. Cast on the copy, the attack it leaves is the block solver's.
     */
    private static boolean removesAttackers(SpellAbility sa) {
        final boolean[] names = {false};
        final boolean[] moves = {false};
        walk(sa, x -> {
            for (String k : new String[]{"ValidCards", "RepeatCards", "ImprintCards", "Defined", "ChangeType"}) {
                if (String.valueOf(x.getParam(k)).contains("attacking")) {
                    names[0] = true;
                }
            }
            if ((x.getApi() == ApiType.ChangeZone || x.getApi() == ApiType.ChangeZoneAll)
                    && String.valueOf(x.getParam("Origin")).contains("Battlefield")) {
                moves[0] = true;
            }
        }, new java.util.HashSet<>());
        return names[0] && moves[0];
    }

    /** Every link of {@code sa}'s chain, its sub-abilities and its option chains (a choice's, a coin's, a repeat's). */
    private static void walk(SpellAbility sa, java.util.function.Consumer<SpellAbility> visit,
                             java.util.Set<SpellAbility> seen) {
        for (SpellAbility x = sa; x != null && seen.add(x); x = x.getSubAbility()) {
            visit.accept(x);
            for (SpellAbility o : x.getAdditionalAbilities().values()) {
                walk(o, visit, seen);
            }
            for (List<forge.game.spellability.AbilitySub> l : x.getAdditionalAbilityLists().values()) {
                for (SpellAbility o : l) {
                    walk(o, visit, seen);
                }
            }
        }
    }

    /** Is a creature of an opponent's attacking now? */
    private static boolean attackerOfTheirs(Game g, Player me) {
        final forge.game.combat.Combat c = g.getCombat();
        if (c == null) {
            return false;
        }
        for (Card a : c.getAttackers()) {
            if (!me.equals(a.getController())) {
                return true;
            }
        }
        return false;
    }

    /** A token owner param that means us: absent (the activator) or "You". */
    private static boolean ours(String owner) {
        return owner == null || "You".equals(owner);
    }

    /** Whether any of the comma-separated token scripts makes a creature, read off Forge's token rules (no card made). */
    private static boolean makesCreature(String scripts) {
        if (scripts == null) {
            return false;
        }
        for (String s : scripts.split(",")) {
            final String k = s.trim();
            if (!k.isEmpty() && CREATURE_TOKEN.computeIfAbsent(k, Ambush::tokenIsCreature)) {
                return true;
            }
        }
        return false;
    }

    private static final java.util.Map<String, Boolean> CREATURE_TOKEN = new java.util.concurrent.ConcurrentHashMap<>();

    private static boolean tokenIsCreature(String script) {
        try {
            final forge.item.PaperToken p = forge.StaticData.instance().getAllTokens().getToken(script);
            return p != null && p.getRules() != null && p.getRules().getType().isCreature();
        } catch (RuntimeException e) {
            Failures.fail("Ambush.tokenIsCreature", e);
            return false;
        }
    }

    private static boolean grantsFlyingOrReach(SpellAbility x) {
        for (String k : PreCombat.keywords(x.getParam("KW"))) {
            if (k.equalsIgnoreCase("Flying") || k.equalsIgnoreCase("Reach")) {
                return true;
            }
        }
        return false;
    }

    private static boolean aFlyerAttacks(Game g) {
        final Combat c = g.getPhaseHandler().getCombat();
        if (c == null) {
            return false;
        }
        for (Card a : c.getAttackers()) {
            if (a.hasKeyword(Keyword.FLYING)) {
                return true;
            }
        }
        return false;
    }

    /** A cast of a creature spell from our hand (castable now during their combat: it has flash). */
    private static boolean flashCreature(ExternalDecisionOption o) {
        if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || !o.sourceAbility.isSpell()) {
            return false;
        }
        final Card c = o.sourceAbility.getHostCard();
        return c != null && c.isCreature() && c.isInZone(ZoneType.Hand);
    }

    /** Our best block's value on an exact copy, with {@code cast} cast and resolved on it first (null = nothing). */
    private static float blockValue(ExternalController ctl, NetAgent agent, Game g, Player me,
                                    ExternalDecisionOption cast) {
        final Object[] c = PreCombat.copyWith(ctl, g, me, cast);
        if (c == null) {
            return Float.NaN;
        }
        final Game copy = (Game) c[0];
        final Combat combat = copy.getPhaseHandler().getCombat();
        if (combat == null) {
            return Float.NaN;
        }
        return new CombatSolver(ctl, agent, (Player) c[1]).dryBlockValue(combat);
    }

    static String report() {
        return String.format("  AMBUSH: %,d declared attacks with a candidate castable, %,d weighed,"
                + " %,d ambushes played %s, %,d held casts not fired (weighed here and passed), %.1f s%n", ASKED.get(),
                SEARCHED.get(), PLAYED.get(), new java.util.TreeMap<>(PLAYED_BY), HOLD_OVERRULED.get(), NANOS.get() / 1e9);
    }
}
