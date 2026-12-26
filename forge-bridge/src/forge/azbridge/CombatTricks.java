package forge.azbridge;

import forge.card.mana.ManaCost;
import forge.card.mana.ManaCostShard;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.keyword.Keyword;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * *** WHAT EACH SIDE CAN DO IN A COMBAT ONCE BLOCKS ARE DECLARED (CombatSolver's trick game). *** Valued as declared, a
 * combat would count our pumps only when they made an attack lethal, and send the opponent's pumps to an engine
 * roll-forward. This catalogues the actions that change a combat's arithmetic, for one player:
 *
 * <ul>
 *   <li>their BOARD's abilities that change a combat -- public, so both sides': pumps, -X/-X, destroy, damage and
 *       fogs, paid with mana, its host's tap and its host's sacrifice (board tricks, below);</li>
 *   <li>instant-speed spells in HAND that pump a creature, destroy one, deal it damage, or prevent all combat damage
 *       (a fog) -- ours only: the opponent's hand is hidden, and is assumed to hold nothing until a learned belief.</li>
 * </ul>
 *
 * Each is a {@link Tpl}: one ability or spell aimed at one creature in this combat, repeatable up to a count. A
 * {@link Sel} is a set of them with counts, payable TOGETHER from the player's untapped mana sources (each colored
 * pip on a source that makes that color, the rest on whatever is left). Enumeration is exhaustive up to a cap; the
 * solver dedupes by the combat each set produces and values what is left.
 */
final class CombatTricks {

    static final int PUMP = 0;
    static final int DESTROY = 1;
    static final int DAMAGE = 2;
    static final int FOG = 3;
    /** A counterspell: aimed only at the opponent's action on the stack (CombatSolver.trickPlan with a committed one). */
    static final int COUNTER = 4;
    /** A regeneration: theirs on the stack (a shield on the target once it resolves), or a board one whose cost is not
     *  mana alone (catalogue: a shield on its host, paid by the trick search). CombatSolver.leaf applies both. */
    static final int REGEN = 5;
    /**
     * An instant from hand with no combat effect of its own, cast for what casting it TRIGGERS on our board
     * ({@link #castPayoff}); catalogued only when something triggers.
     */
    static final int CAST = 6;
    /**
     * A creature exiling ITSELF and returning at the next end step (Aetherling's {U}): after blocks it leaves combat,
     * dealt no damage and dealing none, out of reach of destroy and damage, and comes back untapped. Read from the
     * ability's effect -- a mana-only ChangeZone of itself from the battlefield to exile with a delayed return.
     */
    static final int BLINK = 7;
    /**
     * A creature put out of play for good by a spell that targets it -- exiled (Devouring Light) or put into its owner's
     * library (Condemn): out of combat, and neither indestructible nor regeneration saves it, which is why it is not a
     * DESTROY. {@code p} is the destination (0 exile, 1 library); a life gain the spell gives the creature's controller
     * (Condemn: its toughness) is read at the leaf ({@link #controllerLife}).
     */
    static final int EXILE = 8;
    /**
     * "Target player sacrifices a creature" (Celestial Flare: an attacking or blocking one). The player chooses, so the
     * target is the creature FORGE'S AI would give up among those the spell allows ({@link #edictChoice}); a sacrifice is
     * neither stopped by indestructible nor regenerated. The spell itself targets the player.
     */
    static final int EDICT = 9;
    /**
     * A spell that changes many creatures at once and aims at none: a mass pump (Inspired Charge, Guardians' Pledge's
     * white creatures, Sanctified Charge's first strike), a prevention on a class of creatures (Hunter's Ambush: no combat
     * damage from nongreen ones), one mode of a modal spell (Fortify's +2/+0 or +0/+2, {@link Tpl#mode}). Its effect is
     * its {@link Payoff}: each creature of this combat it touches, with the P/T it adds and the keywords it grants.
     */
    static final int MASS = 10;
    /**
     * Before attackers only ({@link #preCombat}): the target is tapped, so it neither attacks nor blocks this combat. After
     * blocks a tap changes nothing, which is why the catalogue never offers one.
     */
    static final int TAP = 10;
    /**
     * The target returns to its owner's hand: before attackers ({@link #preCombat}), so it neither attacks nor blocks; or
     * after blocks, as a trick of the opponent's hand being READ ({@link #hiddenCandidates}), where it takes one blocker
     * out of a double block. After blocks it leaves combat before damage, dealt none and dealing none, and the card is
     * back in its owner's hand (CombatSolver.leaf). Our own hand's catalogue does not offer it after blocks.
     */
    static final int BOUNCE = 11;
    /**
     * Before attackers only ({@link #preCombat}): an aura forbids the target to attack or block (Pacifism), so it is out of
     * this combat and out of the swing back, and stays on the board. The aura's later turns are left to the judge: they
     * are the same whether it is cast before the attack or after, so a pre-combat score, which takes the cast's own
     * value off, does not need them.
     */
    static final int PIN = 12;
    /**
     * A further target of a pre-combat spell that is a PLAYER (Fireball's "2 to the Piker and 2 to their face"): its
     * share of the spell's damage off that player's life. Not a cast of its own: the same cast as the set's first
     * template, which the copy and the live cast aim at it too ({@link Tpl#face}); it costs nothing past that cast's
     * own per-target raise, read with every target set ({@link #usesOf}).
     */
    static final int FACE = 13;
    /**
     * "The next N damage a source of your choice would deal to you and/or permanents you control this turn is dealt to
     * any target instead" (Harm's Way). {@link Tpl#source} is the opposing creature whose damage it takes (chosen as it
     * resolves), the target the creature ({@code target}) or player ({@link Tpl#face}) that damage goes to, {@code t}
     * the N: the source deals up to N less to our side and the target takes that much, both with the combat damage.
     */
    static final int REDIRECT = 14;
    /**
     * The defender's board ability that makes creature tokens (Jade Mage, Krenko), played after our attackers are declared
     * and before blocks (DefenderTokens): never a trick of the trick game. It is a set only so a roll-forward's copy plays
     * it as it plays any set (CombatRollout.playTricks), paid by the plan the search priced.
     */
    static final int TOKEN = 15;
    /**
     * A creature of this combat that dies in it anyway sacrificing itself for an effect that outlives the combat
     * (-Daz.sacincombat, {@link #sacValue}: Brindle Boar's 4 life, a token, a fixed loss of the opponent's life): it
     * leaves combat before damage, its attacker staying blocked, and the effect lands on the outcome's board.
     */
    static final int SACVALUE = 16;

    /**
     * A board ability that removes counters from its target (Vampire Hexmage: all of them; Thrull Parasite: one), -Daz.
     * widetricks. Its worth depends on the creature it is aimed at: {@link #aim} turns it into a shrink of that creature
     * by the +1/+1 counters it would lose (p = how many it removes, 99 for all), and leaves out a creature with none.
     */
    static final int SHED = 17;

    /**
     * A fight or bite, read by FightSearch's shape (Prey Upon, Pit Fight, Ulvenwald Tracker, Temur
     * Charm's mode): a trick per (fighter, victim) FightSearch says eats or trades ({@link #aim}; the fighter is the
     * template's {@code source}). Its victim dies; its fighter takes the buff and the damage dealt back, and dies too in
     * a trade (CombatSolver.leaf, boosts). p/t: the buff.
     */
    static final int FIGHT = 18;

    /**
     * Twisted Image: its target's power and toughness switched until end of turn. Switching is the
     * last power/toughness layer, after every pump, whatever the order cast: the combat model switches the creature's
     * final values, its pumps from both sets included (CombatSolver.leaf), never a fixed delta.
     */
    static final int SWITCH = 19;

    /**
     * Retraction Helix: a spell that gives one of our creatures "{T}: return target nonland permanent
     * to its owner's hand" until end of turn, the cast and the activation one action. A catalogue entry only: {@link #aim}
     * turns it into a {@link #BOUNCE} of their creature with the creature granted it as the template's {@code helper},
     * which the bounce taps. Live, the spell is cast at the helper; the granted ability is then a board bounce of the
     * helper's (catalogue), which the next priority's plan plays.
     */
    static final int GRANT_BOUNCE = 20;

    /**
     * Arcbond (the wide trick shapes, {@link #arcShape}): its target creature, whenever it is dealt damage this turn, deals that
     * much damage to each other creature and each player. Aimed at any creature of this combat; the leaf deals the combat
     * damage that creature is dealt to every other creature and each player after combat damage, from that creature
     * (CombatSolver.arcs). Not offered in a combat with a first or double striker: there each damage step triggers it
     * apart, with deaths between, which the folded leaf cannot express.
     */
    static final int ARC = 21;
    /**
     * Every attacking creature returns to its owner's hand (Aetherize): after blocks, each attacker leaves combat before
     * damage, dealt none and dealing none, and is back in its owner's hand. Untargeted. Read only as a trick of the hand
     * we cannot see ({@link #handEntriesInto} with {@code bounce}): our own catalogue never offers it, as with
     * {@link #BOUNCE}.
     */
    static final int RECALL = 22;
    /** Arcbonds left unoffered because a creature of the combat strikes first ({@link #ARC}). */
    static final java.util.concurrent.atomic.AtomicLong ARC_FIRST_STRIKE = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A SPELL CAST IN COMBAT ALSO PAYS ITS TRIGGERS. *** Casting a noncreature spell pumps
     * a prowess creature, and a "whenever you cast" engine pumps (and may untap) the whole team; a plan that counted only
     * the spell's own effect saw 1/1 tokens blocked as tokens thrown away, and the attack the pumps win was never made.
     * Read from the triggers' kind -- SpellCast, a fixed P/T pump on itself or on our creatures, an untap of our
     * creatures -- never from a card name.
     */

    /**
     * *** A BOARD ABILITY THAT PUMPS A GROUP IS A TRICK. *** Steel Overseer's {T}: a +1/+1
     * counter on each artifact creature, or "{T}: creatures you control get +1/+1", was read by no part of the catalogue,
     * so after blocks the search never tapped a blocking Overseer, though a blocker taps for free (it still deals and is
     * dealt its damage). Read as the hand's mass pumps are ({@link #massEffect}: a fixed PumpAll, a fixed +1/+1
     * PutCounterAll), offered once per combat with the ability's own costs; the counters it leaves stay on the board after.
     */

    /**
     * -Daz.sacincombat (default off): *** A CREATURE OF THIS COMBAT MAY BE SPENT AFTER BLOCKS. *** An outlet whose payoff is
     * in this combat (a pump, damage at a creature, a destroy) may be fed any creature of ours, one in the combat
     * included ({@link #fodder}: Siege-Gang sacrificing its blocking Goblin, an unblocked 1/1 into Vampire Aristocrat);
     * the leaf's outcome shows the creature gone, so the trade is priced. What outlives the combat is spent only from a chump -- a
     * creature dying here whose own damage kills nothing ({@link #chumpNow}) -- so nothing that still does something is
     * traded for a myopic gain: a chump sacrifices itself for a lasting effect ({@link #SACVALUE}), and damage after blocks
     * goes to a player only when it is lethal or paid with a chump -- a burn spell, a pinger or an outlet fed a survivor keeps its damage for creatures. Who
     * dies is read from the outcome before tricks ({@link #COMBAT_CTX}).
     */
    static final boolean SAC_IN_COMBAT = Pilot.flag("sacincombat");

    static final java.util.concurrent.atomic.AtomicLong FIZZLED = new java.util.concurrent.atomic.AtomicLong();
    /** Their tricks left without a target by our answer resolving first, on a hold line. */
    static final java.util.concurrent.atomic.AtomicLong THEIRS_FIZZLED = new java.util.concurrent.atomic.AtomicLong();
    /** Hold rows: answers of ours weighed against one of their sets acting first; hold lines an outcome took. */
    static final java.util.concurrent.atomic.AtomicLong HOLD_ROWS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong HOLD_LINES = new java.util.concurrent.atomic.AtomicLong();
    /** Hold cells where our answer beat leaving their action unanswered. */
    static final java.util.concurrent.atomic.AtomicLong HOLD_RAISED = new java.util.concurrent.atomic.AtomicLong();

    static String stackReadout() {
        return String.format("  STACKWISE: %,d of our tricks fizzled against their answer, %,d of theirs against "
                + "ours on a hold line; %,d hold rows weighed, %,d cells where answering beat not, %,d outcomes valued as a hold; rollouts "
                + "paid %,d fizzled tricks%n", FIZZLED.get(), THEIRS_FIZZLED.get(), HOLD_ROWS.get(), HOLD_RAISED.get(),
                HOLD_LINES.get(), CombatRollout.FIZZLE_PAID.get())
                + String.format("  TRICK CHARGE (gap %.2f): %,d charged sets weighed, %,d picks "
                + "changed by the charge, %,d games left uncharged (no no-trick leaf); "
                + "%,d targets made illegal by a set resolving first%n", CombatSolver.TRICK_GAP,
                CombatSolver.CHARGED_SETS.get(), CombatSolver.CHARGE_CHANGED_PICK.get(),
                CombatSolver.CHARGE_FS_SKIPPED.get(), ILLEGAL_TARGET_FIZZLED.get())
                + (TrickSpots.active() ? String.format("  TRICK SPOTS: %,d gains valued, %,d passed spots not valued "
                + "(no trick game there)%n", TrickSpots.GAINS.get(), TrickSpots.NO_GAIN.get()) : "")
                + (CombatSolver.BLUFF.isEmpty() ? "" : CombatSolver.readReport());
    }

    /**
     * {@code ours} as it resolves after {@code theirs} (the stack order; either side's set: on a hold line ours resolves
     * first and theirs is the one checked), counted in {@code counter} (null: not counted): without the templates aimed
     * at a creature the set resolving first removes -- destroyed (unless indestructible or shielded), edicted, exiled, bounced, sacrificed to
     * pay for it, or taken to no toughness by its damage and shrinks. The set's payment is the same object: what was paid
     * stays paid. {@code ours} itself when nothing of it fizzles.
     */
    /** Tricks that fizzled because an earlier-resolving trick made their target illegal. */
    static final java.util.concurrent.atomic.AtomicLong ILLEGAL_TARGET_FIZZLED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Who the "can't be the target" clause of {@code sa}'s chain shields its target from: 0 nobody, 1 the caster's
     * opponents (Vines of Vastwood: an Effect remembering the target, one CantTarget static over it with Activator
     * Player.Opponent), 2 everyone (no Activator). Memoised by card name and description: plain data.
     */
    static int targetShield(SpellAbility sa) {
        if (sa == null || sa.getHostCard() == null) {
            return 0;
        }
        return SHIELD_SHAPE.computeIfAbsent(sa.getHostCard().getName() + "|" + sa.getDescription(), k -> {
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.getApi() != ApiType.Effect || !x.hasParam("StaticAbilities")
                        || !"Targeted".equals(x.getParam("RememberObjects"))
                        || x.getParam("StaticAbilities").contains(",")) {
                    continue;
                }
                final Map<String, String> m = forge.util.FileSection.parseToMap(
                        x.getSVar(x.getParam("StaticAbilities").trim()), forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
                if (m == null || !"CantTarget".equals(m.get("Mode")) || !"Card.IsRemembered".equals(m.get("ValidTarget"))
                        || !SHIELD_PARAMS.containsAll(m.keySet())) {
                    continue;
                }
                final String act = m.get("Activator");
                return act == null ? 2 : "Player.Opponent".equals(act) ? 1 : 0;
            }
            return 0;
        });
    }

    private static final java.util.concurrent.ConcurrentHashMap<String, Integer> SHIELD_SHAPE =
            new java.util.concurrent.ConcurrentHashMap<>();
    private static final Set<String> SHIELD_PARAMS = Set.of("Mode", "ValidTarget", "Activator", "Description");

    /** Keywords that change who may target a creature. */
    private static boolean targetingKw(List<String> kws) {
        for (String k : kws) {
            if (k.startsWith("Hexproof") || k.startsWith("Shroud") || k.startsWith("Protection")) {
                return true;
            }
        }
        return false;
    }

    /** Does any action of {@code s} shield its target from being targeted ({@link #shieldsAgainst})? */
    static boolean anyShield(Sel s) {
        for (Tpl t : s.tpls) {
            if (t.target != null && (targetShield(t.mode != null ? t.mode : t.sa) > 0 || targetingKw(t.kws))) {
                return true;
            }
        }
        return false;
    }

    /** The link of {@code t} that targets {@code t.target}, or null when its target is not targeted (an edict's, a self
     *  ability's). */
    static SpellAbility aimLink(Tpl t) {
        if (t.target == null || t.kind == EDICT || t.kind == FACE || t.kind == REDIRECT) {
            return null;
        }
        SpellAbility l = t.helper != null ? t.granted : t.mode != null ? t.mode : targetingLink(t.sa);
        if (t.kind == FIGHT && l != null) {
            final FightSearch.Shape sh = FightSearch.shape(l);
            l = sh == null ? null : sh.victimLink();
        }
        return l != null && l.usesTargeting() ? l : null;
    }

    /** Is {@code t}'s target made illegal for it by an action of {@code shields}, resolved before it? */
    static boolean shieldedFrom(Sel shields, Tpl t) {
        final SpellAbility link = aimLink(t);
        if (link == null) {
            return false;
        }
        for (Tpl s : shields.tpls) {
            if (shieldsAgainst(s, t, link)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Does resolving {@code shield} make {@code t}'s target illegal for {@code link}? Its clause ({@link #targetShield})
     * against {@code t}'s caster; or the keywords it grants (hexproof, shroud, protection), granted on the card for the
     * moment of Forge's own target check.
     */
    static boolean shieldsAgainst(Tpl shield, Tpl t, SpellAbility link) {
        final Card c = t.target;
        if (shield.target != c || c == null) {
            return false;
        }
        final Player sc = shield.host.getController();
        final Player tc = t.host.getController();
        final int sh = targetShield(shield.mode != null ? shield.mode : shield.sa);
        if (sh == 2 || (sh == 1 && sc != null && tc != null && sc.isOpponentOf(tc))) {
            return true;
        }
        if (!targetingKw(shield.kws) || tc == null) {
            return false;
        }
        final long ts = SHIELD_TS.incrementAndGet();
        c.addChangedCardKeywords(new ArrayList<>(shield.kws), null, false, ts, null, false);
        c.updateKeywordsCache();
        try {
            return !canTarget(link, c, tc);
        } finally {
            c.removeChangedCardKeywords(ts, 0L, false);
            c.updateKeywordsCache();
        }
    }

    /** Timestamps of the keywords {@link #shieldsAgainst} grants for one check, apart from every other range. */
    private static final java.util.concurrent.atomic.AtomicLong SHIELD_TS = new java.util.concurrent.atomic.AtomicLong(
            Long.MIN_VALUE / 4);

    static Sel fizzleAgainst(Sel ours, Sel theirs, java.util.concurrent.atomic.AtomicLong counter) {
        if (ours.tpls.isEmpty() || theirs.tpls.isEmpty()) {
            return ours;
        }
        final Set<Card> gone = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        final Set<Card> shielded = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (Tpl t : theirs.tpls) {
            if (t.kind == REGEN && t.target != null) {
                shielded.add(t.target);
            }
        }
        for (Tpl t : theirs.tpls) {
            if (t.target == null) {
                continue;
            }
            if (t.kind == DESTROY && !t.target.hasKeyword(Keyword.INDESTRUCTIBLE) && t.target.getShieldCount() == 0
                    && !shielded.contains(t.target)) {
                gone.add(t.target);
            }
            if (t.kind == EDICT || t.kind == EXILE || t.kind == BOUNCE) {
                gone.add(t.target);
            }
            if (t.sacsHost) {
                gone.add(t.host);
            }
        }
        gone.addAll(sacrificed(theirs));
        for (Map.Entry<Card, int[]> e : boosts(theirs).entrySet()) {
            final Card c = e.getKey();
            if (c != null && c.getNetToughness() + e.getValue()[1] - c.getDamage() <= 0
                    && !c.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                gone.add(c);
            }
        }
        // a target their set made illegal for ours: hexproof, shroud or protection granted, or "can't be
        // the target of spells or abilities your opponents control" (Vines of Vastwood)
        final boolean shields = anyShield(theirs);
        if (gone.isEmpty() && !shields) {
            return ours;
        }
        final Sel out = new Sel();
        for (int i = 0; i < ours.tpls.size(); i++) {
            final Tpl t = ours.tpls.get(i);
            // an ability whose host was sacrificed to cast it resolves on its own: its host is gone before they answer
            if (t.target != null && gone.contains(t.target) && t.kind != SACVALUE && !t.sacsHost) {
                if (counter != null) {
                    counter.incrementAndGet();
                }
                continue;
            }
            if (shields && shieldedFrom(theirs, t)) {
                ILLEGAL_TARGET_FIZZLED.incrementAndGet();
                if (counter != null) {
                    counter.incrementAndGet();
                }
                continue;
            }
            out.tpls.add(t);
            out.counts.add(ours.counts.get(i));
        }
        if (out.tpls.size() == ours.tpls.size()) {
            return ours;
        }
        out.paidBy = ours.paidBy;
        out.plans = ours.plans;
        out.extraTargets = ours.extraTargets;
        return out;
    }
    static final java.util.concurrent.atomic.AtomicLong SAC_IN_COMBAT_FACE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong SAC_IN_COMBAT_VALUE = new java.util.concurrent.atomic.AtomicLong();

    /** The combat a trick game is built for: the ids that die in it before any trick, each player's life after it, and
     *  the ids whose combat damage kills a creature in it (a blocker its attacker kills, an attacker its blockers kill). */
    record CombatCtx(Set<Integer> dying, Map<Player, Integer> lifeAfter, Set<Integer> killers, Set<Integer> blockers) {
    }

    /** Set by the trick game's builder while it aims (CombatSolver.buildTricks); null elsewhere. */
    static final ThreadLocal<CombatCtx> COMBAT_CTX = new ThreadLocal<>();

    static boolean dyingNow(Card c) {
        final CombatCtx x = COMBAT_CTX.get();
        return SAC_IN_COMBAT && x != null && c != null && x.dying().contains(c.getId());
    }

    /**
     * A chump BLOCKER: it blocks, dies in this combat, and its own damage kills nothing there -- the only creature spent on a
     * payoff that outlives the combat ({@link #SACVALUE}, a face shot). One that trades is not spent for nothing (the kill
     * is its payoff). An attacker never is: its self-sacrifice or its shot is there whether or not it attacks, so a
     * blocked attacker cashing it in gains nothing the combat made, and counting it would make a chump attack look free.
     * A blocker's attacker stays blocked: that is what the combat adds.
     */
    static boolean chumpNow(Card c) {
        final CombatCtx x = COMBAT_CTX.get();
        return dyingNow(c) && !x.killers().contains(c.getId()) && x.blockers().contains(c.getId());
    }

    /** What a self-sacrifice ability gives that outlives the combat ({@link #SACVALUE}); null when it is none of these. */
    record SacValue(int gain, int oppLoss, int tokens, String script) {
    }

    static SacValue sacValue(SpellAbility sa) {
        if (sa == null || sa.getSubAbility() != null || sa.usesTargeting()) {
            return null;
        }
        final String d = sa.getParam("Defined");
        final ApiType api = sa.getApi();
        if (api == ApiType.GainLife && (d == null || "You".equals(d))) {
            final int n = sa.hasParam("LifeAmount") ? fixed(sa.getParam("LifeAmount")) : Integer.MIN_VALUE;
            return n > 0 ? new SacValue(n, 0, 0, null) : null;
        }
        if ((api == ApiType.LoseLife || api == ApiType.DealDamage)
                && ("Opponent".equals(d) || "Player.Opponent".equals(d))) {
            final String k = api == ApiType.LoseLife ? "LifeAmount" : "NumDmg";
            final int n = sa.hasParam(k) ? fixed(sa.getParam(k)) : Integer.MIN_VALUE;
            return n > 0 ? new SacValue(0, n, 0, null) : null;
        }
        if (api == ApiType.Token) {
            final String script = sa.getParam("TokenScript");
            final String owner = sa.getParam("TokenOwner");
            final int n = sa.hasParam("TokenAmount") ? fixed(sa.getParam("TokenAmount")) : 1;
            if (script != null && !script.contains(",") && n > 0 && (owner == null || "You".equals(owner))) {
                return new SacValue(0, 0, n, script);
            }
        }
        return null;
    }

    /**
     * *** POWER BOUGHT WITH TOUGHNESS IS A PUMP TOO. *** A board pump of its own creature that
     * costs toughness (Water Servant's {U}: +1/-1) was left out as one that "only kills its own creature"; but a 3/4 pumped
     * to 4/3 after blocks kills a 2/4 blocker and still lives through 2 damage. Offered as a pump, at most as many times as
     * leaves the creature alive; the leaf's prediction (with the pumped stats) decides whether it is worth it.
     */
    static final java.util.concurrent.atomic.AtomicLong TOUGH_PUMP_ENTRIES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong MASS_BOARD_ENTRIES = new java.util.concurrent.atomic.AtomicLong();

    /*
     * *** EVERY BOARD ABILITY THAT CHANGES A COMBAT IS A TRICK, BOTH SIDES' (BOARD TRICKS). *** With only mana-paid
     * pumps in the board's part of the catalogue, Royal Assassin ({T}: destroy target tapped creature), a pinger and a
     * {B}: -1/-1 would be invisible to the trick game, and an attack into an untapped Assassin valued as if every
     * attacker lived. So a board ability whose costs are mana, a tap of its own host and a
     * sacrifice of its own host (nothing else: life, discard, counters and other permanents are not modelled) is
     * catalogued when it pumps, shrinks (-X/-X, -X/-0: aimed at the other side), destroys, deals damage or prevents
     * combat damage. A host that taps or is sacrificed for its ability pays no mana in the same set, is used once, and
     * is tapped (or gone) in the leaf; a summoning-sick or tapped host, or one this combat taps, cannot act. A "target
     * tapped creature" ability sees the attackers this combat taps ({@link #canTargetInCombat}).
     *
     * <p>*** A SACRIFICE OUTLET IS A TRICK (SACRIFICE TRICKS). *** Were a board ability that sacrifices ANOTHER creature
     * as its cost (Nantuko Husk's +2/+2, Bloodthrone Vampire's) refused, a Husk with three creatures behind it would be a
     * 2/2 to both sides. So the cost "sacrifice one
     * creature [of a type]" is paid from the player's creatures outside this combat that match it, other than the
     * ability's own, weakest first; an ability is used at most once per such creature, and several outlets in one set
     * share them (a creature is sacrificed once). In the leaf the sacrificed creatures are gone. Sacrificing a creature
     * that is in the combat (a chump about to die) is not modelled.
     */

    /** What casting one spell triggers on its caster's board: P/T per creature, and whether our creatures untap. */
    /**
     * {@code shields}: the players all damage to whom is prevented this turn (Safe Passage's "you"): no combat damage
     * reaches them, and an attacker's lifelink gains nothing from damage that never lands (CombatSolver.outcomeOf).
     */
    record Payoff(Map<Card, int[]> pump, boolean untap, Map<Card, List<String>> kws, Set<Player> shields,
                  Map<Card, Integer> counters) {
        static final Payoff NONE = new Payoff(Map.of(), false);

        /** {@code counters}: the +1/+1 counters each creature keeps after the turn (a PutCounterAll), every creature the
         *  effect touches, in combat or not; the pump map holds the same counters as this combat's P/T. */
        Payoff(Map<Card, int[]> pump, boolean untap, Map<Card, List<String>> kws, Set<Player> shields) {
            this(pump, untap, kws, shields, Map.of());
        }

        Payoff(Map<Card, int[]> pump, boolean untap) {
            this(pump, untap, Map.of(), Set.of());
        }

        Payoff(Map<Card, int[]> pump, boolean untap, Map<Card, List<String>> kws) {
            this(pump, untap, kws, Set.of());
        }

        boolean isEmpty() {
            return pump.isEmpty() && !untap && kws.isEmpty() && shields.isEmpty();
        }
    }

    /** Forge's keyword for "prevent all damage that would be dealt to this creature" (its replacement effect). */
    static final String PREVENT_TO = "Prevent all damage that would be dealt to CARDNAME.";

    /** The players the set's actions shield from all damage this turn ({@link Payoff#shields}). */
    static Set<Player> shielded(Sel s) {
        Set<Player> out = Set.of();
        for (Tpl t : s.tpls) {
            if (!t.payoff.shields().isEmpty()) {
                out = new java.util.HashSet<>(out);
                out.addAll(t.payoff.shields());
            }
        }
        return out;
    }

    /** The keywords a pump can grant that change combat arithmetic after blocks; others are ignored. */
    static final List<String> COMBAT_KW = List.of("First Strike", "Double Strike", "Trample", "Deathtouch", "Lifelink",
            "Indestructible");

    /**
     * *** A TRICK THAT GRANTS HEXPROOF OR SHROUD IS A SHIELD. *** Read with the combat keywords ({@link #combatKws}) so
     * the counter-trick search sees it: their answer aimed at the creature resolves after it and fizzles
     * ({@link #shieldsAgainst} grants the keyword for Forge's own target check). Dropped, a hexproof pump (Ranger's
     * Guile, Celestial Armor's enters trigger) never stopped the removal it exists to stop.
     */
    static final List<String> TARGETING_KW = List.of("Hexproof", "Shroud");

    /** The combat keywords {@code sa} grants ("KW$ First Strike & Trample"), in {@link #COMBAT_KW} spelling, and the
     *  targeting ones ({@link #TARGETING_KW}). */
    /**
     * Is {@code sa} a Debuff of its own host (no target) whose chain after it is only pumps of that host (Xathrid
     * Slyblade: loses hexproof, gains first strike and deathtouch)? Its pumps are a self-pump trick; what the Debuff
     * takes away is not modelled.
     */
    static boolean selfDebuffPumps(SpellAbility sa) {
        if (sa.usesTargeting() || !(sa.getParam("Defined") == null || "Self".equals(sa.getParam("Defined")))
                || sa.getSubAbility() == null) {
            return false;
        }
        for (SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() != ApiType.Pump || x.usesTargeting()
                    || !(x.getParam("Defined") == null || "Self".equals(x.getParam("Defined")))) {
                return false;
            }
        }
        return true;
    }

    /** {power, toughness} the pumps after {@code sa}'s root give its host ({@link #selfDebuffPumps}), at X {@code x}. */
    private static int[] chainSelfPump(SpellAbility sa, int x) {
        int p = 0;
        int t = 0;
        for (SpellAbility s = sa.getSubAbility(); s != null; s = s.getSubAbility()) {
            final int a = num(s, "NumAtt", x);
            final int b = num(s, "NumDef", x);
            if (a == Integer.MIN_VALUE || b == Integer.MIN_VALUE) {
                return new int[]{Integer.MIN_VALUE, Integer.MIN_VALUE};
            }
            p += a;
            t += b;
        }
        return new int[]{p, t};
    }

    /** The combat keywords the pumps after {@code sa}'s root grant ({@link #selfDebuffPumps}). */
    private static List<String> chainSelfKws(SpellAbility sa) {
        final List<String> out = new ArrayList<>();
        for (SpellAbility s = sa.getSubAbility(); s != null; s = s.getSubAbility()) {
            for (String k : combatKws(s)) {
                if (!out.contains(k)) {
                    out.add(k);
                }
            }
        }
        return out;
    }

    static List<String> combatKws(SpellAbility sa) {
        final String kw = sa.getParam("KW");
        if (kw == null) {
            return List.of();
        }
        final List<String> out = new ArrayList<>();
        for (String k : kw.split("&")) {
            final String t = k.trim();
            for (String c : COMBAT_KW) {
                if (t.equalsIgnoreCase(c)) {
                    out.add(c);
                }
            }
            for (String c : TARGETING_KW) {
                if (t.equalsIgnoreCase(c)) {
                    out.add(c);
                }
            }
        }
        return out;
    }

    /** The combat keywords an Animate gives its creature ("Keywords$ Double Strike"), as {@link #combatKws} reads a
     *  pump's. A creature that loses its keywords (RemoveAllAbilities) is not read this way. */
    static List<String> animateKws(SpellAbility sa) {
        final String kw = sa.getParam("Keywords");
        if (kw == null) {
            return List.of();
        }
        final List<String> out = new ArrayList<>();
        for (String k : kw.split("&")) {
            final String t = k.trim();
            for (String c : COMBAT_KW) {
                if (t.equalsIgnoreCase(c)) {
                    out.add(c);
                }
            }
            for (String c : TARGETING_KW) {
                if (t.equalsIgnoreCase(c)) {
                    out.add(c);
                }
            }
        }
        return out;
    }

    /** {@code v} as an integer less {@code base}, or Integer.MIN_VALUE when it is not a plain integer (a variable
     *  power: not read). */
    private static int intLess(String v, int base) {
        try {
            return Integer.parseInt(v.trim()) - base;
        } catch (RuntimeException e) {
            return Integer.MIN_VALUE;
        }
    }

    private static final String[] COLOUR_NAMES = {"white", "blue", "black", "red", "green"};

    /**
     * *** PROTECTION IS A KEYWORD THE TRICK GRANTS. *** What a Protection ability gives its target, as keyword sets the
     * leaf grants like a pump's (Forge's combat prediction then prevents the damage that keyword prevents): a fixed
     * grant (Gains$ red) is one set; a colour of the caster's choice (Gains$ Choice, Stave Off) is one set per colour
     * among those offered that some opposing creature has -- protection from a colour no opposing creature has changes
     * nothing in this combat. Empty when it grants nothing this models (protection from a card type, from everything).
     */
    static List<List<String>> protectionKws(SpellAbility sa, Player who) {
        final String gains = sa.getParam("Gains");
        if (gains == null) {
            return List.of();
        }
        if ("Choice".equals(gains)) {
            final String ch = sa.getParam("Choices");
            final java.util.Set<String> offered = new java.util.HashSet<>();
            if (ch == null || "AnyColor".equals(ch)) {
                offered.addAll(List.of(COLOUR_NAMES));
            } else {
                for (String c : ch.split(",")) {
                    if ("anycolor".equals(c.trim().toLowerCase())) {
                        offered.addAll(List.of(COLOUR_NAMES));     // "AnyColor,Artifact" (Apostle's Blessing)
                    }
                    offered.add(c.trim().toLowerCase());
                }
            }
            byte theirs = 0;
            for (Player o : who.getOpponents()) {
                for (Card c : o.getCreaturesInPlay()) {
                    theirs |= c.getColor().getColor();
                }
            }
            final List<List<String>> out = new ArrayList<>();
            for (int i = 0; i < COLOUR_NAMES.length; i++) {
                if (offered.contains(COLOUR_NAMES[i]) && (theirs & forge.card.MagicColor.WHITE << i) != 0) {
                    out.add(List.of("Protection from " + COLOUR_NAMES[i]));
                }
            }
            return out;
        }
        final List<String> fixed = new ArrayList<>();
        for (String c : gains.split(",")) {
            final String n = c.trim().toLowerCase();
            if (!List.of(COLOUR_NAMES).contains(n)) {
                return List.of();                          // not a colour (a card type, "ChosenColor"): not modelled
            }
            fixed.add("Protection from " + n);
        }
        return fixed.isEmpty() ? List.of() : List.of(fixed);
    }

    /** The colour a trick's protection keyword names, as a colour mask, when its ability lets the caster choose it;
     *  0 when it grants none or its colour is fixed. The live cast and the copy's are answered with it. */
    static byte chosenProtection(Tpl t) {
        if (t == null || t.sa == null || !"Choice".equals(t.sa.getParam("Gains")) || t.kws.size() != 1) {
            return 0;
        }
        final String k = t.kws.get(0);
        return k.startsWith("Protection from ") ? forge.card.MagicColor.fromName(k.substring(16)) : 0;
    }

    /** The creature an aura or equipment {@code host} is on, for "Defined$ Enchanted / Equipped". */
    static Card attachedTo(Card host) {
        try {
            return host.getAttachedTo();
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.attachedTo", e);
            return null;
        }
    }

    private static final ManaCostShard[] COLORS = {ManaCostShard.WHITE, ManaCostShard.BLUE, ManaCostShard.BLACK,
            ManaCostShard.RED, ManaCostShard.GREEN};

    private CombatTricks() {
    }

    /** One action aimed at one creature (null for a fog): {@code p}/{@code t} per use, its cost, at most {@code max}. */
    static final class Tpl {
        final SpellAbility sa;
        final Card host;
        final Card target;
        final int kind;
        final int p;
        final int t;
        /** [generic, W, U, B, R, G] per use. */
        final int[] cost;
        final int max;
        final boolean fromHand;
        /** Combat keywords the action grants its target until end of turn. */
        final List<String> kws;
        /** What casting it triggers on our board, limited to this combat's creatures ({@link #castPayoff}). */
        Payoff payoff = Payoff.NONE;
        /** The mode of a modal spell this action is ({@link #MASS}: Fortify's +2/+0); null otherwise. Cast with it. */
        SpellAbility mode;
        /**
         * The permanent's enters trigger's targeting ability when the trick is cast for that trigger ({@link #etbEntry}),
         * or a spell's "when you do" trigger's ({@link #reflexiveLink}): the cast takes no target, so the trigger's is
         * staged for its target (live: ExternalController.stageCastTargets; on a copy: RolloutController.ETB_TARGETS).
         * Null otherwise.
         */
        SpellAbility etb;
        /** Its cost taps its host, or sacrifices it (board tricks): the host makes no mana in the same set. */
        boolean tapsHost;
        boolean sacsHost;
        /** {@link #preCombat}: the target is held out of the swing back too (a {@link #PIN}, or a tap that keeps it from
         *  untapping: Claustrophobia). */
        boolean pins;
        /** Sacrifice tricks: the creatures its "sacrifice another creature" cost may take, weakest first; null without one. */
        List<Card> fodder;
        /** The X its cost and amounts were read at, which its cast on a copy pays ({@link #trickX}); -1 when it has none. */
        int x = -1;
        /** A {@link #FACE} template's player; a {@link #REDIRECT}'s player target. */
        Player face;
        /** A {@link #REDIRECT}'s source: the creature whose damage to our side it redirects. */
        Card source;
        /**
         * A {@link #GRANT_BOUNCE}'s creature: the spell is cast at it, and the ability it gains taps it. Null otherwise.
         */
        Card helper;
        /** The ability granted to {@link #helper}, as it reads on that creature (its targets: {@link #aim}). */
        SpellAbility granted;

        /** The target tax this action's aim pays ({@link #targetTax}), read once per template; null until read. */
        private Tax tax;

        /**
         * What aiming this action costs on top of its own cost ({@link #targetTax}): the ability that takes the target
         * (a granted bounce's granted ability, a charm's mode, the targeting link) aimed at {@link #target} by the action's
         * caster. An edict aims at a player and is never taxed.
         */
        Tax tax() {
            if (tax == null) {
                Tax t = NO_TAX;
                if (target != null && kind != EDICT) {
                    final SpellAbility aim = granted != null ? granted : mode != null ? mode
                            : sa.usesTargeting() ? sa : targetingLink(sa);
                    if (aim != null && aim.usesTargeting()) {
                        t = targetTax(target, aim, caster());
                    }
                }
                tax = t;
            }
            return tax;
        }

        /**
         * The tax settled now by a caller that knows whether the target is an attacker this combat taps
         * ({@code tappedNow}: a target reduction for a tapped creature is earned), as {@link #tax} reads it otherwise.
         */
        void settleTax(boolean tappedNow) {
            Tax t = NO_TAX;
            if (target != null && kind != EDICT) {
                final SpellAbility aim = granted != null ? granted : mode != null ? mode
                        : sa.usesTargeting() ? sa : targetingLink(sa);
                if (aim != null && aim.usesTargeting()) {
                    t = targetTax(target, aim, caster(), tappedNow);
                }
            }
            tax = t;
        }

        /** The player who casts or activates this action. */
        Player caster() {
            return sa.getActivatingPlayer() != null ? sa.getActivatingPlayer() : host.getController();
        }

        /**
         * *** THE TAX IS ITS OWN PAYMENT, AS A COMBAT TAX IS. *** The mana {@code times} casts of this action owe its
         * target's tax, as one payment the judge plans beside the action's own ({@link #paySet}); null when the aim is
         * free of mana. Forge asks it after the cast, from what is left, so it is planned after the cast's own payment.
         */
        Use taxUse(int times) {
            final Tax t = tax();
            if (t.mana() == null || t.mana().isNoCost() || times <= 0) {
                return null;
            }
            ManaCost due = t.mana();
            for (int k = 1; k < times; k++) {
                due = ManaCost.combine(due, t.mana());
            }
            final Player payer = caster();
            final SpellAbility fake = new SpellAbility.EmptySa(host, payer);
            fake.setActivatingPlayer(payer);
            return new Use(fake, due, 1);
        }

        /** {@link #use} and its {@link #taxUse}: what {@code times} casts at this template's target pay. */
        List<Use> uses(int times) {
            final Use tu = taxUse(times);
            return tu == null ? List.of(use(times)) : List.of(use(times), tu);
        }

        /** The creature this action taps besides its mana: its host, for a tap ability; its {@link #helper}. */
        Card tapCard() {
            return tapsHost ? host : helper;
        }

        /** This action paid {@code times} times, as a payment the judge plans: an X trick at its X ({@link #dueAtX}). */
        Use use(int times) {
            return use(times, null);
        }

        /**
         * {@link #use} cast at {@code targets} (null: the ability as it stands): its cost is read with those targets set,
         * so a per-target raise (Fireball's {1} for each target past the first) is part of what the judge plans.
         */
        Use use(int times, List<forge.game.GameEntity> targets) {
            if (x < 0 && sa.isSpell() && targetReduction(sa.getHostCard()) != null) {
                // its reduced cost: a target that does not earn the reduction pays it back as its tax (taxUse)
                return new Use(sa, reducedForTarget(sa, ManaPlans.manaDue(sa, caster())), times, targets);
            }
            return new Use(sa, x >= 0 ? withTargets(sa, targets, () -> dueAtX(sa, x)) : null, times, targets);
        }

        Tpl(SpellAbility sa, Card host, Card target, int kind, int p, int t, int[] cost, int max, boolean fromHand) {
            this(sa, host, target, kind, p, t, cost, max, fromHand, List.of());
        }

        Tpl(SpellAbility sa, Card host, Card target, int kind, int p, int t, int[] cost, int max, boolean fromHand,
            List<String> kws) {
            this.sa = sa;
            this.host = host;
            this.target = target;
            this.kind = kind;
            this.p = p;
            this.t = t;
            this.cost = cost;
            this.max = max;
            this.fromHand = fromHand;
            this.kws = kws;
        }

        int total() {
            int s = cost[0];
            for (int k = 1; k < 6; k++) {
                s += cost[k];
            }
            return s;
        }

        String describe() {
            final String what = (kind == PUMP ? (p < 0 ? "" : "+") + p + "/" + (t < 0 ? "" : "+") + t
                    + (kws.isEmpty() ? "" : " " + kws) : kind == DESTROY
                    ? "destroy" : kind == DAMAGE ? t + " damage" : kind == COUNTER ? "counter" : kind == REGEN ? "regenerate"
                    : kind == BLINK ? "blink" : kind == EXILE ? (p == 1 ? "to library" : "exile")
                    : kind == EDICT ? "edict" : kind == TAP ? (pins ? "tap, no untap" : "tap") : kind == BOUNCE ? "bounce" : kind == RECALL ? "every attacker to hand" : kind == ARC ? "arcbond"
                    : kind == PIN ? "can't attack or block" : kind == FACE ? t + " damage"
                    : kind == CAST ? "cast" : kind == SACVALUE ? "sacrificed for its effect" : kind == TOKEN ? "make " + max + "x tokens" : kind == REDIRECT ? t + " of " + (source == null ? "?" : source.getName())
                    + "'s damage redirected" : "fog") + (payoff.isEmpty() ? "" : " (triggers " + payoff.pump().size()
                    + " pumps" + (payoff.untap() ? ", untap" : "") + ")");
            return host.getName() + (fromHand ? " (hand)" : "") + " " + what + (tapsHost ? " (tap)" : "")
                    + (helper == null ? "" : " (via " + helper.getName() + "'s tap)")
                    + (sacsHost ? " (sacrifice)" : "") + (fodder != null ? " (sacrifice another)" : "")
                    + (target == null ? "" : " -> " + target.getName()) + (face == null ? "" : " -> " + face.getName());
        }
    }

    /** A set of actions: each template with how many times it is used, and the sources that pay for all of it. */
    static final class Sel {
        final List<Tpl> tpls = new ArrayList<>();
        final List<Integer> counts = new ArrayList<>();
        List<Card> paidBy = List.of();
        /**
         * *** THE PAYMENT THE SEARCH PRICED, KEPT. *** Per action of the set (the first template of each cast), the
         * judge's plan for each of its activations in order ({@link #paySet}); a null plan pays nothing. A copy that
         * plays the set floats exactly these: ranking again there, one activation at a time, can take the sources a
         * later activation was planned on (two Swamps for the first Nightwing Shade pump, Islands left for the third).
         */
        Map<Tpl, List<ManaPlans.Commitment>> plans = Map.of();
        /**
         * Per action of the set whose targets are taxed ({@link Tpl#taxUse}), the judge's plan for the tax, under the
         * action's first template as {@link #plans} is: its sources are spent by the set as its casts' are, and a copy
         * pays the tax from them when Forge asks for it.
         */
        Map<Tpl, ManaPlans.Commitment> taxPlans = Map.of();
        /** A pre-combat set: its spell's targets past the bundled one, by target key, carried to the live cast. */
        List<Integer> extraTargets = List.of();

        boolean isEmpty() {
            return tpls.isEmpty();
        }

        int manaSpent() {
            return paidBy.size();
        }

        int cardsSpent() {
            int n = 0;
            for (Tpl t : tpls) {
                n += t.fromHand ? 1 : 0;
            }
            return n;
        }

        String describe() {
            if (tpls.isEmpty()) {
                return "nothing";
            }
            final StringBuilder sb = new StringBuilder();
            for (int i = 0; i < tpls.size(); i++) {
                sb.append(i == 0 ? "" : ", ").append(tpls.get(i).describe())
                        .append(counts.get(i) > 1 ? " x" + counts.get(i) : "");
            }
            return sb.toString();
        }
    }

    /**
     * One card a payment may use ({@link #sources}): a mana source of the planner's, or ({@code tapOnly}) an untapped
     * creature or artifact that can only tap to pay a convoke or improvise cost -- never counted as mana.
     */
    record Source(Card card, boolean tapOnly) {
        Source(Card card) {
            this(card, false);
        }
    }

    /** How many of {@code avail} make mana (its tap-only cards do not). */
    static int manaCount(List<Source> avail) {
        int n = 0;
        for (Source s : avail) {
            n += s.tapOnly() ? 0 : 1;
        }
        return n;
    }

    /**
     * One payment the search makes or estimates: an ability's own cost (due null) or a cost it demands, so many times,
     * cast at {@code targets} (null: as the ability stands).
     */
    record Use(SpellAbility sa, forge.card.mana.ManaCost due, int times, List<forge.game.GameEntity> targets) {
        Use(SpellAbility sa, forge.card.mana.ManaCost due, int times) {
            this(sa, due, times, null);
        }
    }

    /** {@code body} with {@code sa}'s targets set to {@code targets} and put back after (null or empty: as it stands). */
    static <T> T withTargets(SpellAbility sa, List<? extends forge.game.GameEntity> targets,
                             java.util.function.Supplier<T> body) {
        if (sa == null || targets == null || targets.isEmpty() || !sa.usesTargeting()) {
            return body.get();
        }
        final forge.game.spellability.TargetChoices old = sa.getTargets() == null ? null : sa.getTargets().clone();
        try {
            sa.resetTargets();
            for (forge.game.GameEntity c : targets) {
                sa.getTargets().add(c);
            }
            return body.get();
        } finally {
            sa.setTargets(old);
        }
    }

    /** The judge ranking payments for the search running on this thread (CombatSolver.isolated sets it). */
    static final ThreadLocal<ExternalController> JUDGE = new ThreadLocal<>();
    static final java.util.concurrent.atomic.AtomicLong NO_JUDGE = new java.util.concurrent.atomic.AtomicLong();

    /** The judge for a payment on {@code who}'s game: the search's, else a seat of ours in that game. */
    static ExternalController judge(Player who) {
        final ExternalController j = JUDGE.get();
        if (j != null) {
            return j;
        }
        for (Player p : who.getGame().getRegisteredPlayers()) {
            if (p.getController() instanceof ExternalController ec && ec.canJudge()) {
                return ec;
            }
        }
        return null;
    }

    /**
     * *** ONE PAYMENT MODEL: THE MANA JUDGE. *** The sources that pay {@code uses}, in order, from {@code avail}, or null
     * when one of them cannot be paid: each use is paid by the judge's ranked plan for that spell or ability on the
     * sources still free (ExternalController.rankFor: the best for us, the worst for us when it is the opponent's), the
     * plan kept for that set of sources, so the live cast pays with the plan the search valued. {@code colours}, when
     * given, receives the colour each source pays in (WUBRG 0..4, -1 colourless or a bundle).
     */
    static List<Card> paySet(List<Use> uses, List<Source> avail, List<Integer> colours) {
        return paySet(uses, avail, colours, null);
    }

    /**
     * {@link #paySet}, the plans recorded: {@code plansOut}, when given, receives per use the judge's plan for each of
     * its activations in order (null where nothing is paid). A use cast at targets is ranked with them set on it.
     */
    static List<Card> paySet(List<Use> uses, List<Source> avail, List<Integer> colours,
                             List<List<ManaPlans.Commitment>> plansOut) {
        final PayState st = PayState.start(uses, avail, colours);
        if (st == null) {
            return uses.isEmpty() ? new ArrayList<>() : null;
        }
        for (Use u : uses) {
            if (!st.pay(u, null, null)) {
                if (plansOut != null) {
                    plansOut.addAll(st.plans);
                }
                return null;
            }
        }
        if (plansOut != null) {
            plansOut.addAll(st.plans);
        }
        return st.out;
    }

    /**
     * *** A PAYMENT BUILT ONE USE AT A TIME. *** Paying a list of uses in order from a free set: what is still free, the
     * cards paid so far, and each use's plans. {@link #paySet} pays a whole list with one; the combination search
     * carries one down its recursion ({@link #combo}), so a set that extends its prefix by one action pays only that
     * action, from what the prefix left, with the same answers paying the whole set again would give: each use is paid
     * from the sources the uses before it left, which is what extending a prefix is.
     */
    static final class PayState {
        Player who;
        ExternalController j;
        /** The cards of the free set by id: fixed at the start, shared by copies. */
        final Map<Integer, Card> byId;
        final Set<Integer> free;
        final List<Card> out;
        final List<Integer> colours;
        /** Per use paid, the judge's plan for each of its activations (null where nothing is paid). */
        final List<List<ManaPlans.Commitment>> plans;
        /** Per use paid, the template whose cast it is (null for a tax), and the template a tax belongs to. */
        final List<Tpl> firsts;
        final List<Tpl> taxOf;

        private PayState(Player who, ExternalController j, Map<Integer, Card> byId, Set<Integer> free, List<Card> out,
                         List<Integer> colours, List<List<ManaPlans.Commitment>> plans, List<Tpl> firsts,
                         List<Tpl> taxOf) {
            this.who = who;
            this.j = j;
            this.byId = byId;
            this.free = free;
            this.out = out;
            this.colours = colours;
            this.plans = plans;
            this.firsts = firsts;
            this.taxOf = taxOf;
        }

        /**
         * A payment of {@code uses} about to start from {@code avail}: the payer is the free set's controller, else the
         * first use's activating player; null when there is neither.
         */
        static PayState start(List<Use> uses, List<Source> avail, List<Integer> colours) {
            Player who = null;
            for (Use u : uses) {
                if (u.sa() != null && u.sa().getActivatingPlayer() != null) {
                    who = u.sa().getActivatingPlayer();
                    break;
                }
            }
            if (!avail.isEmpty()) {
                who = avail.get(0).card().getController();
            }
            if (who == null) {
                return null;
            }
            final Map<Integer, Card> byId = new HashMap<>();
            final Set<Integer> free = new HashSet<>();
            for (Source x : avail) {
                byId.put(x.card().getId(), x.card());
                free.add(x.card().getId());
            }
            return new PayState(who, null, byId, free, new ArrayList<>(), colours, new ArrayList<>(), new ArrayList<>(),
                    new ArrayList<>());
        }

        /** Nothing to pay and no one paying: the payment of an empty set from no sources. */
        static PayState empty() {
            return new PayState(null, null, Map.of(), new HashSet<>(), new ArrayList<>(), null, new ArrayList<>(),
                    new ArrayList<>(), new ArrayList<>());
        }

        PayState copy() {
            return new PayState(who, j, byId, new HashSet<>(free), new ArrayList<>(out),
                    colours == null ? null : new ArrayList<>(colours), new ArrayList<>(plans), new ArrayList<>(firsts),
                    new ArrayList<>(taxOf));
        }

        /** The plans recorded under each cast's first template, and each taxed cast's tax plan ({@link Sel#plans}). */
        void fillPlans(Map<Tpl, List<ManaPlans.Commitment>> plansOut, Map<Tpl, ManaPlans.Commitment> taxOut) {
            for (int k = 0; k < plans.size(); k++) {
                if (firsts.get(k) != null) {
                    plansOut.put(firsts.get(k), plans.get(k));
                } else if (taxOut != null && taxOf.get(k) != null && !plans.get(k).isEmpty() && plans.get(k).get(0) != null) {
                    taxOut.put(taxOf.get(k), plans.get(k).get(0));
                }
            }
        }

        /** Pays {@code u} from what is still free: false when it cannot be paid. */
        boolean pay(Use u, Tpl first, Tpl taxOfTpl) {
            final List<ManaPlans.Commitment> mine = new ArrayList<>();
            plans.add(mine);
            firsts.add(first);
            taxOf.add(taxOfTpl);
            final Player payer = who;
            // *** REPEATS ARE PAID TOGETHER. *** k activations of one ability are one joint plan, ranked by the board
            // all k leave and divided into one plan per cast (ManaPlans.splitRepeat): paid one at a time, the first
            // activation's best plan can take the colour a later one needs, and a payable count is judged unpayable
            if (u.times() > 1 && u.sa() != null) {
                if (j == null) {
                    j = judge(who);
                }
                if (j != null) {
                    final ExternalController jj = j;
                    final Object r = withTargets(u.sa(), u.targets(), () -> jj.needsPayment(u.sa(), payer, u.due())
                            ? (Object) java.util.Optional.ofNullable(jj.rankFor(u.sa(), payer, free, u.due(), u.times()))
                            : Boolean.FALSE);
                    if (r != Boolean.FALSE) {
                        @SuppressWarnings("unchecked")
                        final ManaPlans.Commitment joint = ((java.util.Optional<ManaPlans.Commitment>) r).orElse(null);
                        if (joint == null || joint.perActivation == null) {
                            return false;
                        }
                        for (ManaPlans.Commitment part : joint.perActivation) {
                            mine.add(part);
                            for (int i = 0; i < part.cardIds.length; i++) {
                                take(part.cardIds[i], part.colors[i], free, byId, who, out, colours);
                            }
                            for (int i = 0; i < part.convokeIds.length; i++) {
                                take(part.convokeIds[i], part.convokeColors[i], free, byId, who, out, colours);
                            }
                        }
                        return true;
                    }
                    // nothing to pay: each activation is recorded as such below
                }
            }
            for (int n = 0; n < u.times(); n++) {
                if (j == null) {
                    j = judge(who);
                }
                if (j == null) {
                    if (u.due() == null && (u.sa() == null || withTargets(u.sa(), u.targets(),
                            () -> ManaPlans.requirementDue(u.sa(), payer)) == null)) {
                        mine.add(null);
                        continue;                          // nothing to pay
                    }
                    NO_JUDGE.incrementAndGet();
                    return false;
                }
                final ExternalController jj = j;
                final Object r = withTargets(u.sa(), u.targets(), () -> jj.needsPayment(u.sa(), payer, u.due())
                        ? (Object) java.util.Optional.ofNullable(jj.rankFor(u.sa(), payer, free, u.due()))
                        : Boolean.FALSE);
                if (r == Boolean.FALSE) {
                    mine.add(null);
                    continue;                              // nothing to pay
                }
                @SuppressWarnings("unchecked")
                final ManaPlans.Commitment plan = ((java.util.Optional<ManaPlans.Commitment>) r).orElse(null);
                if (plan == null) {
                    return false;
                }
                mine.add(plan);
                for (int i = 0; i < plan.cardIds.length; i++) {
                    take(plan.cardIds[i], plan.colors[i], free, byId, who, out, colours);
                }
                for (int i = 0; i < plan.convokeIds.length; i++) {
                    take(plan.convokeIds[i], plan.convokeColors[i], free, byId, who, out, colours);
                }
            }
            return true;
        }
    }

    private static void take(int id, int colour, Set<Integer> free, Map<Integer, Card> byId, Player who, List<Card> out,
                             List<Integer> colours) {
        free.remove(id);
        final Card c = byId.containsKey(id) ? byId.get(id) : who.getGame().findById(id);
        if (c == null || out.contains(c)) {
            return;
        }
        out.add(c);
        if (colours != null) {
            colours.add(colour >= 0 && colour < 5 ? colour : -1);
        }
    }

    /**
     * How many times {@code t} can be paid together from {@code avail}, up to {@code cap}: the planner's count on the
     * sources the question leaves free (ManaPlans.maxRepeatsOn), read from the same requirement the joint payment ranks
     * ({@link #paySet}), so every count up to it is one the judge pays. 0 when one is not payable or the cost is outside
     * what we plan.
     */
    static int repeats(Tpl t, List<Source> avail, int cap) {
        Player p = avail.isEmpty() ? t.sa.getActivatingPlayer() : avail.get(0).card().getController();
        if (p == null) {
            p = t.host.getController();
        }
        final Set<Integer> ids = new HashSet<>();
        for (Source x : avail) {
            ids.add(x.card().getId());
        }
        final List<ManaPlans.Source> base = new ArrayList<>();
        for (ManaPlans.Source x : ManaPlans.payableSourcesNow(p)) {
            if (x.card != null && ids.contains(x.card.getId())) {
                base.add(x);
            }
        }
        final forge.card.mana.ManaCost due = t.x >= 0 ? dueAtX(t.sa, t.x) : null;
        return Math.max(0, ManaPlans.maxRepeatsOn(t.sa, due, p, cap, base, ids));
    }

    /**
     * The tax the cast that {@code tpls[i]} makes owes for every target the set aims it at ({@link Tpl#taxUse}): each
     * target's tax, once per time it is aimed at, as one payment; null when every target is free of mana.
     */
    static Use taxUseOf(List<Tpl> tpls, int[] counts, int i, int upto) {
        final Tpl first = tpls.get(i);
        ManaCost due = null;
        for (int j = i; j < upto; j++) {
            final Tpl tj = tpls.get(j);
            if (counts[j] <= 0 || tj.sa != first.sa) {
                continue;
            }
            final Use u = tj.taxUse(counts[j]);
            if (u != null) {
                due = due == null ? u.due() : ManaCost.combine(due, u.due());
            }
        }
        if (due == null) {
            return null;
        }
        final Player payer = first.caster();
        final SpellAbility fake = new SpellAbility.EmptySa(first.host, payer);
        fake.setActivatingPlayer(payer);
        return new Use(fake, due, 1);
    }

    /** {@code tpls[0..upto)} at {@code counts}, as payments in order: one per ability (a further target is the same cast). */
    static List<Use> usesOf(List<Tpl> tpls, int[] counts, int upto) {
        return usesOf(tpls, counts, upto, null);
    }

    /**
     * {@link #usesOf}, each cast at every target the set aims it at (its own and its further tricks'), and {@code firsts},
     * when given, receiving the template that makes each use.
     */
    static List<Use> usesOf(List<Tpl> tpls, int[] counts, int upto, List<Tpl> firsts) {
        return usesOf(tpls, counts, upto, firsts, null);
    }

    /**
     * {@link #usesOf}, each cast followed by the tax its targets owe ({@link #taxUseOf}) when they owe one;
     * {@code taxOf}, when given, receiving per use the template whose cast a tax belongs to (null for a cast's own use),
     * and {@code firsts} null for a tax.
     */
    static List<Use> usesOf(List<Tpl> tpls, int[] counts, int upto, List<Tpl> firsts, List<Tpl> taxOf) {
        final List<Use> u = new ArrayList<>();
        final Set<SpellAbility> seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (int i = 0; i < upto; i++) {
            if (counts[i] > 0 && seen.add(tpls.get(i).sa)) {
                List<forge.game.GameEntity> targets = null;
                for (int j = i; j < upto; j++) {
                    final Tpl tj = tpls.get(j);
                    final forge.game.GameEntity at = tj.target != null ? tj.target : tj.face;
                    if (counts[j] > 0 && tj.sa == tpls.get(i).sa && at != null) {
                        if (targets == null) {
                            targets = new ArrayList<>();
                        }
                        targets.add(at);
                    }
                }
                u.add(tpls.get(i).use(counts[i], targets));
                if (firsts != null) {
                    firsts.add(tpls.get(i));
                }
                if (taxOf != null) {
                    taxOf.add(null);
                }
                final Use tax = taxUseOf(tpls, counts, i, upto);
                if (tax != null) {
                    u.add(tax);
                    if (firsts != null) {
                        firsts.add(null);
                    }
                    if (taxOf != null) {
                        taxOf.add(tpls.get(i));
                    }
                }
            }
        }
        return u;
    }

    /**
     * *** A SET PAID ONCE, ITS PLANS KEPT. *** {@code s}'s actions paid together from {@code avail} (its hosts that tap or
     * are sacrificed for their abilities making no mana, {@link #payHosts}): sets {@code s.paidBy} and {@code s.plans} and
     * returns true, or false when the set cannot be paid.
     */
    static boolean payInto(Sel s, List<Source> avail) {
        final int[] counts = new int[s.tpls.size()];
        for (int i = 0; i < counts.length; i++) {
            counts[i] = s.counts.get(i);
        }
        final Map<Tpl, List<ManaPlans.Commitment>> plans = new java.util.IdentityHashMap<>();
        final Map<Tpl, ManaPlans.Commitment> taxPlans = new java.util.IdentityHashMap<>();
        final List<Card> paid = payHosts(s.tpls, counts, counts.length, null, avail, plans, taxPlans);
        if (paid == null) {
            return false;
        }
        s.paidBy = paid;
        s.plans = plans;
        s.taxPlans = taxPlans;
        return true;
    }

    /**
     * Is trick {@code i} of {@code s} a further target of a cast an earlier trick of the set makes? One spell aimed at
     * several targets (PreCombat.trickSets: "tap up to two target creatures") is one trick per target, all of one ability:
     * cast and paid once, with every target.
     */
    static boolean sameCast(Sel s, int i) {
        final SpellAbility sa = s.tpls.get(i).sa;
        for (int j = 0; j < i; j++) {
            if (s.tpls.get(j).sa == sa) {
                return true;
            }
        }
        return false;
    }

    /**
     * {@code p}'s mana sources now, as the planner sees them ({@link ManaPlans#payableSourcesNow}: the maintained table
     * at rest, the walk inside a payment; one entry per card), less
     * those {@code tappedNow} (attackers this combat taps): the free set a payment may use ({@link #paySet}). Which of
     * them pays a given spell, and what its mana may be spent on, is the judge's plan's, so there is no second reading
     * of mana abilities here.
     */
    static List<Source> sources(Player p, Set<Integer> tappedNow) {
        final List<Source> out = new ArrayList<>();
        final Set<Card> seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
        for (ManaPlans.Source x : ManaPlans.payableSourcesNow(p)) {
            if (x.card != null && !tappedNow.contains(x.card.getId()) && seen.add(x.card)) {
                out.add(new Source(x.card));
            }
        }
        // what may tap to pay a convoke or improvise cost: an untapped creature or artifact this combat does not tap.
        // The judge takes its candidates only from the free set (ManaPlans.withTapPay), so an attacker the copy has
        // tapped is never planned to convoke.
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isTapped() && (c.isCreature() || c.isArtifact()) && !tappedNow.contains(c.getId()) && seen.add(c)) {
                out.add(new Source(c, true));
            }
        }
        return out;
    }

    /**
     * *** THE ACTIVATIONS LEFT, AS FORGE'S RESTRICTION COUNTS THEM. *** SpellAbilityRestriction refuses an ability once
     * this turn's activations reach its ActivationLimit or this game's reach its GameActivationLimit; reading the limit
     * alone planned a once-a-turn pump already used this turn again, which the copy could not activate.
     * Integer.MAX_VALUE without a limit; 0 or less when none is left.
     */
    static int activationsLeft(SpellAbility sa) {
        int left = Integer.MAX_VALUE;
        try {
            final Card host = sa.getHostCard();
            if (sa.hasParam("ActivationLimit")) {
                left = forge.game.ability.AbilityUtils.calculateAmount(host, sa.getParam("ActivationLimit"), sa)
                        - sa.getActivationsThisTurn();
            }
            if (sa.hasParam("GameActivationLimit")) {
                left = Math.min(left, forge.game.ability.AbilityUtils.calculateAmount(host,
                        sa.getParam("GameActivationLimit"), sa) - sa.getActivationsThisGame());
            }
            // MONSTROSITY and ADAPT put their counters only once: on a monstrous creature, or one that already has
            // +1/+1 counters, the ability does nothing, so a second activation pumps nothing (and the copy refuses it).
            // Planned as a repeatable +1/+1, Fleecemane Lion's {3}{G}{W} was counted twice.
            if (sa.hasParam("Monstrosity")) {
                left = Math.min(left, host.isMonstrous() ? 0 : 1);
            }
            if (sa.hasParam("Adapt")) {
                left = Math.min(left, host.getCounters(forge.game.card.CounterEnumType.P1P1) > 0 ? 0 : 1);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatTricks.activationsLeft", ignored);
            // an unreadable limit leaves the count as the costs allow
        }
        return left;
    }

    /**
     * *** A TRICK COSTS WHAT ITS PLAYER PAYS NOW, NOT ITS PRINTED COST. *** Under Thalia, Guardian of Thraben a Searing
     * Spear costs {2}{R}: priced at {1}{R} it was planned on two lands, and the copy could not cast it. The cost due is
     * the mana planner's (ManaPlans.manaDue: Forge's own calculation, raises and reductions applied); null when it
     * cannot be read or is not a plain cost.
     */
    static int[] dueCost(SpellAbility sa, Player who) {
        return dueCost(sa, who, -1);
    }

    /**
     * *** A SPELL CHEAPER AT SOME TARGETS COSTS ITS CHEAP PRICE, AND THE OTHER TARGETS ARE TAXED. *** (Luminous Rebuke:
     * {4}{W}, {3} less if it targets a tapped creature.) Its own static that reduces it by a fixed amount when its target
     * is valid for a property ({@code ReduceCost}, {@code ValidCard$ Card.Self}, {@code ValidTarget}); null for any
     * other card. Forge reads the reduction only once a target is chosen, so the cost a trick is catalogued at is the
     * reduced one ({@link #dueCost}) and a target that does not earn it pays the amount back as its target tax
     * ({@link #targetTax}).
     */
    record TargetReduction(int amount, String valid) {}

    /** {@code due} less {@code sa}'s target reduction ({@link #targetReduction}), from its generic part; as is otherwise. */
    static ManaCost reducedForTarget(SpellAbility sa, ManaCost due) {
        final TargetReduction r = due == null || !sa.isSpell() ? null : targetReduction(sa.getHostCard());
        if (r == null) {
            return due;
        }
        final forge.game.mana.ManaCostBeingPaid b = new forge.game.mana.ManaCostBeingPaid(due);
        b.decreaseGenericMana(r.amount());
        return b.toManaCost();
    }

    static TargetReduction targetReduction(Card host) {
        if (host == null) {
            return null;
        }
        try {
            for (forge.game.staticability.StaticAbility st : host.getStaticAbilities()) {
                if (!"ReduceCost".equals(st.getParam("Mode")) || !"Card.Self".equals(st.getParam("ValidCard"))
                        || st.getParam("ValidTarget") == null) {
                    continue;
                }
                final String amt = String.valueOf(st.getParam("Amount")).trim();
                if (amt.matches("\\d+")) {
                    return new TargetReduction(Integer.parseInt(amt), st.getParam("ValidTarget"));
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.targetReduction", e);
        }
        return null;
    }

    /**
     * Whether {@code target} earns {@code r}: valid for its property as it stands, or, when the property is "tapped" and
     * {@code tappedNow} (an attacker this combat taps: the search declares on a combat of its own -- a pre-combat root's
     * is not the game's -- and taps nothing, so only the search knows), valid with "tapped" taken as true.
     */
    static boolean earnsReduction(TargetReduction r, Card target, Player caster, Card host, boolean tappedNow) {
        final String[] valid = r.valid().split(",");
        if (target.isValid(valid, caster, host, null)) {
            return true;
        }
        if (!tappedNow || target.isTapped()) {
            return false;
        }
        final String[] stripped = new String[valid.length];
        boolean any = false;
        for (int i = 0; i < valid.length; i++) {
            stripped[i] = valid[i].replace(".tapped", "").replace("+tapped", "");
            any |= !stripped[i].equals(valid[i]);
        }
        return any && target.isValid(stripped, caster, host, null);
    }

    /** {@link #dueCost} with the ability's X at {@code x} (its X pips folded in), put back after; -1 reads it as it is. */
    static int[] dueCost(SpellAbility sa, Player who, int x) {
        if (sa.getPayCosts() == null) {
            return costOf(null);
        }
        sa.setActivatingPlayer(who);
        final SpellAbility root = sa.getRootAbility();
        final Integer xWas = root.getXManaCostPaid();
        if (x >= 0) {
            root.setXManaCostPaid(x);
        }
        try {
            final ManaCost due = reducedForTarget(sa, ManaPlans.manaDue(sa, who));
            return due == null ? null : costOf(due);
        } finally {
            if (x >= 0) {
                root.setXManaCostPaid(xWas);
            }
        }
    }

    /**
     * The X an X-cost trick is modelled at: the most its player can pay now, the planner's bound
     * (ManaPlans.maxPayableX), so its cost, its amounts and its cast on a copy all read one X; 0 when no X >= 1 is
     * payable or the planner cannot say (its amounts then read 0 and it is not modelled); -1 when it pays no mana X. The
     * live cast decides its own X (XDecision): this one is the combat model's.
     */
    static int trickX(SpellAbility sa, Player who) {
        final SpellAbility root = sa.getRootAbility();
        if (!XDecision.hasXCost(root)) {
            return -1;
        }
        root.setActivatingPlayer(who);
        return Math.max(0, ManaPlans.maxPayableX(root, who));
    }

    /**
     * *** NEVER SPEND EXTRA. *** The X a damage trick aimed at {@code creatures} is modelled and cast at: the least X
     * from 1 to {@code most} whose damage -- each target's share of {@code shares}, divided evenly when the spell says so
     * -- kills every one of them; {@code most} when none does (the caller's own lethality test then drops the trick).
     * More X only spends mana the kill does not need: the model charged it, and a line staged it for the live cast.
     */
    static int leastKillingX(SpellAbility sa, List<Card> creatures, int shares, int most) {
        if (most <= 1 || creatures.isEmpty() || sa.getApi() != ApiType.DealDamage) {
            return most;
        }
        int need = 0;
        for (Card c : creatures) {
            need = Math.max(need, c.getNetToughness() - c.getDamage());
        }
        for (int x = 1; x < most; x++) {
            int t = num(sa, "NumDmg", x);
            if (t == Integer.MIN_VALUE) {
                return most;
            }
            if (shares > 1 && sa.hasParam("DivideEvenly")) {
                t = t / shares;
            }
            if (t >= need) {
                return x;
            }
        }
        return most;
    }

    /**
     * The cost due of X trick {@code sa} at {@code x} (its X pips folded in, raises and reductions applied), read with the
     * ability's X set and put back: what the judge plans when the trick is paid, on the live board and on a copy alike.
     */
    static forge.card.mana.ManaCost dueAtX(SpellAbility sa, int x) {
        final SpellAbility root = sa.getRootAbility();
        final Integer xWas = root.getXManaCostPaid();
        root.setXManaCostPaid(x);
        try {
            return ManaPlans.manaDue(sa, sa.getActivatingPlayer());
        } finally {
            root.setXManaCostPaid(xWas);
        }
    }

    /** {@code e} at the X its cost and amounts were read at (a no-op for -1). */
    private static Entry withX(int x, Entry e) {
        return x < 0 ? e : new Entry(e.sa(), e.host(), e.kind(), e.p(), e.t(), e.cost(), e.max(), e.fromHand(),
                e.self(), e.kws(), e.attach(), e.payoff(), e.tapsHost(), e.sacsHost(), e.sacType(), x);
    }

    /** [generic, W, U, B, R, G] of a plain mana cost; null when it has X, hybrid or Phyrexian shards. */
    static int[] costOf(ManaCost mc) {
        if (mc == null) {
            return new int[6];
        }
        if (mc.countX() == 0 && (mc.hasPhyrexian() || mc.toString().contains("/"))) {
            return manaFloor(mc);
        }
        final String s = mc.toString();
        if (mc.countX() > 0 || mc.hasPhyrexian() || s.contains("/")) {
            return null;
        }
        final int[] c = new int[6];
        c[0] = mc.getGenericCost();
        for (int k = 0; k < 5; k++) {
            c[k + 1] = mc.getShardCount(COLORS[k]);
        }
        return c;
    }

    /**
     * Every [generic, W, U, B, R, G] a mana cost can be paid as, distinct: one per way of paying its hybrid pips ({W/B}
     * as W or B, {2/W} as two generic or W); a plain cost has one. Null when it has X or Phyrexian shards. Alesha's
     * {W/B}{W/B} read as null through {@link #costOf}, so her paid attack was never an option.
     */
    static List<int[]> costChoices(ManaCost mc) {
        if (mc == null) {
            return List.of(new int[6]);
        }
        if (mc.countX() > 0 || mc.hasPhyrexian()) {
            return null;
        }
        List<int[]> out = new ArrayList<>();
        final int[] base = new int[6];
        base[0] = mc.getGenericCost();
        out.add(base);
        for (ManaCostShard sh : mc) {
            if (sh == ManaCostShard.GENERIC || sh.isPhyrexian()) {
                continue;
            }
            final List<int[]> ways = new ArrayList<>();      // each way: slot and amount
            for (int k = 0; k < 5; k++) {
                if ((sh.getColorMask() & COLORS[k].getColorMask()) != 0) {
                    ways.add(new int[]{k + 1, 1});
                }
            }
            if (sh.isOr2Generic()) {
                ways.add(new int[]{0, 2});
            }
            if (ways.isEmpty()) {
                ways.add(new int[]{0, 1});                   // {C} and snow: as generic, as costOf counts them
            }
            final List<int[]> next = new ArrayList<>();
            final Set<String> seen = new HashSet<>();
            for (int[] c : out) {
                for (int[] w : ways) {
                    final int[] d = c.clone();
                    d[w[0]] += w[1];
                    if (seen.add(java.util.Arrays.toString(d))) {
                        next.add(d);
                    }
                }
            }
            out = next;
        }
        return out;
    }

    /** {@link #num(SpellAbility, String, int)} at the ability's X as it is: the one reader of a trick's or pump's amount,
     *  Lethal's included. */
    static int num(SpellAbility sa, String param) {
        return num(sa, param, -1);
    }

    /**
     * The amount {@code param} names on {@code sa}: a number as written; else the card's own count, read by Forge's rules
     * arithmetic on the board as it is (AbilityUtils.calculateAmount: "X = the number of Swamps you control"), an X
     * paid in mana read at {@code x} (the trick's X, {@link #trickX}; -1 reads the ability's X as it is). MIN_VALUE when
     * the amount reads something only a cast or a trigger supplies (a target's power, a triggering card, a remembered
     * or sacrificed card): not modelled, counted by what it reads.
     */
    private static int num(SpellAbility sa, String param, int x) {
        final String v = sa.getParam(param);
        if (v == null) {
            return 0;
        }
        final String s = v.trim();
        try {
            return Integer.parseInt(s.replace("+", ""));
        } catch (NumberFormatException e) {
            // a variable amount: read below
        }
        final boolean neg = s.startsWith("-");
        final String name = s.replaceFirst("^[+-]", "");
        final String svar = sa.getSVar(name);
        final String kind = svar == null || svar.isEmpty() ? "no SVar" : svar.split("\\$", 2)[0].trim();
        if (!"Count".equals(kind) && !"Number".equals(kind)) {
            Failures.fail("CombatTricks.num." + kind, "an amount that reads " + kind + " (" + param + "$ " + s
                    + "): not modelled");
            return Integer.MIN_VALUE;
        }
        final SpellAbility root = sa.getRootAbility();
        final Integer xWas = root.getXManaCostPaid();
        if (svar.contains("xPaid") && x < 0 && xWas == null) {
            Failures.fail("CombatTricks.num.xUnset", "an amount that reads X with no X to read (" + param + "$ " + s
                    + "): not modelled");
            return Integer.MIN_VALUE;
        }
        if (x >= 0) {
            root.setXManaCostPaid(x);
        }
        try {
            final int n = forge.game.ability.AbilityUtils.calculateAmount(sa.getHostCard(), name, sa);
            if (CombatRollout.TRICK_TRACE) {
                System.out.println("  [trick-amount] " + sa.getHostCard() + " " + param + "$ " + s + " = " + (neg ? -n : n)
                        + (x >= 0 ? " at X " + x : ""));
            }
            return neg ? -n : n;
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.num", e);
            return Integer.MIN_VALUE;
        } finally {
            if (x >= 0) {
                root.setXManaCostPaid(xWas);
            }
        }
    }

    /**
     * Can {@code e}, cast by {@code who}, aim at any card of {@code fight}? True when no link of its chain targets (its
     * effect is the trick game's to read); otherwise some targeting link must accept one of the cards.
     */
    static boolean canTouch(Entry e, Player who, java.util.Collection<Card> fight) {
        boolean targets = false;
        for (SpellAbility link = e.sa(); link != null; link = link.getSubAbility()) {
            if (!link.usesTargeting()) {
                continue;
            }
            targets = true;
            for (Card c : fight) {
                if (canTarget(link, c, who)) {
                    return true;
                }
            }
        }
        return !targets;
    }

    /** Can {@code sa} aim at {@code c}? Forge's own targeting check, with the activator set; false on any doubt. */
    private static boolean canTarget(SpellAbility sa, Card c, Player who) {
        try {
            if (sa.getActivatingPlayer() == null) {
                sa.setActivatingPlayer(who);
            }
            return sa.canTarget(c);
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.canTarget", e);
            return false;
        }
    }

    /** Is {@code sa} its own creature exiling itself, to return at the next end step (a delayed return)? */
    static boolean selfBlink(SpellAbility sa) {
        try {
            if (sa.getApi() != ApiType.ChangeZone || sa.usesTargeting()) {
                return false;
            }
            final String d = sa.getParam("Defined");
            if (!(d == null || "Self".equals(d)) || !String.valueOf(sa.getParam("Origin")).contains("Battlefield")
                    || !"Exile".equals(sa.getParam("Destination"))) {
                return false;
            }
            final SpellAbility sub = sa.getSubAbility();
            return sub != null && sub.getApi() == ApiType.DelayedTrigger;
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.selfBlink", e);
            return false;
        }
    }

    /**
     * A PRE-COMBAT action as a template: {@code sa}, cast or activated by {@code who}, aimed at {@code target}, when what
     * it does is take that creature out of the coming combat -- kill it ({@link #DESTROY}, lethal {@link #DAMAGE}, a
     * lethal -X/-X {@link #PUMP}, {@link #EXILE}), {@link #TAP} it, {@link #BOUNCE} it or {@link #BLINK} it. Anything else
     * a spell can do to a combat is as good done after blocks, where the trick game plays it. Null for anything else, and
     * where the overlay cannot show the creature's leaving (a leaves-the-battlefield trigger, a regeneration shield or
     * ability, indestructible against destroy or damage, an attachment that falls off a bounced or blinked creature, a
     * trigger on becoming tapped), or casting it triggers something on its caster's board.
     */
    static Tpl preCombat(SpellAbility sa, Card target, Player who) {
        return preCombat(sa, target, who, -2, 1);
    }

    /**
     * {@link #preCombat} as one of {@code targets} targets of the same cast at X {@code xAt} (-2: the most it can pay
     * alone, {@link #trickX}): a damage spell divided evenly (Fireball) deals each target its share, X / targets, and
     * the X is the caller's, read with every target set, so a per-target raise lowers it.
     */
    /**
     * The {@link #FACE} template of {@code p} as a further target of {@code first}'s spell cast at {@code targets}
     * targets at X {@code xAt}: its share of the damage (divided evenly when the spell says so); null when the spell is no
     * damage spell, divides as its caster chooses (an allocation this does not search), or gives the player nothing.
     */
    static Tpl faceShare(SpellAbility sa, Tpl first, Player p, int xAt, int targets) {
        if (sa == null || first == null || p == null || sa.getApi() != ApiType.DealDamage || sa.isDividedAsYouChoose()) {
            return null;
        }
        final int t = damageShare(sa, xAt, targets);
        if (t <= 0) {
            return null;
        }
        final Tpl f = new Tpl(sa, first.host, null, FACE, 0, t, new int[6], 1, false);
        f.face = p;
        f.x = first.x;
        return f;
    }

    /** A {@link #FACE} template for {@code host}'s damage ability {@code sa} aimed at player {@code p} at X {@code x}
     *  (-1: no X), or null when it deals no damage there (an attack trigger's face damage, Flameblast Dragon's). */
    static Tpl faceAt(SpellAbility sa, Card host, Player p, int x) {
        if (sa == null || host == null || p == null || sa.getApi() != ApiType.DealDamage) {
            return null;
        }
        final int t = damageShare(sa, x, 1);
        if (t <= 0) {
            return null;
        }
        final Tpl f = new Tpl(sa, host, null, FACE, 0, t, new int[6], 1, false);
        f.face = p;
        f.x = x;
        return f;
    }

    /** Each target's share of a damage spell's damage at X {@code x} over {@code targets} (divided evenly when the
     *  spell says so); 0 when it is no damage spell or the amount cannot be read. */
    static int damageShare(SpellAbility sa, int x, int targets) {
        if (sa.getApi() != ApiType.DealDamage) {
            return 0;
        }
        final int t = num(sa, "NumDmg", x);
        if (t == Integer.MIN_VALUE) {
            return 0;
        }
        return targets > 1 && sa.hasParam("DivideEvenly") ? t / targets : t;
    }

    static Tpl preCombat(SpellAbility sa, Card target, Player who, int xAt, int targets) {
        return preCombat(sa, target, who, xAt, targets, false);
    }

    /**
     * Does {@code sa} take {@code target} out of the coming combat, even where the overlay cannot show its leaving (an
     * attachment that falls off a bounced or blinked creature, its leave trigger, cards it holds until it leaves)? Those
     * are limits of the in-place overlay, not of the action: a search that values such an option on a game copy must
     * still see it (a bounce of their attacker wearing Goblin War Paint).
     */
    static boolean takesOutOnCopy(SpellAbility sa, Card target, Player who) {
        return preCombat(sa, target, who, -2, 1, true) != null;
    }

    private static Tpl preCombat(SpellAbility sa, Card target, Player who, int xAt, int targets, boolean onCopy) {
        try {
            // the effect is read at the link that takes the target (Wild Slash: an effect first, then
            // the damage), as the trick game reads it; without the flag, only an ability that targets on its first link
            SpellAbility link = sa != null && !sa.usesTargeting() ? targetingLink(sa) : sa;
            // a "when you do" trigger's target is the one the spell aims at, chosen as it resolves (reflexiveLink)
            final SpellAbility reflexive = link != null && !link.usesTargeting() ? reflexiveLink(sa) : null;
            if (reflexive != null) {
                reflexive.setActivatingPlayer(who);
                link = reflexive;
            }
            if (sa == null || target == null || !target.isCreature() || !target.isInZone(ZoneType.Battlefield)
                    || !link.usesTargeting() || (reflexive != null && !reflexive.canTarget(target))) {
                return null;
            }
            final Card host = sa.getHostCard();
            if (host == null) {
                return null;
            }
            final boolean fromHand = host.isInZone(ZoneType.Hand);
            boolean taps = false;
            if (sa.getPayCosts() != null && !sa.getPayCosts().isOnlyManaCost()) {
                // a tapper: mana and its host's tap, nothing else
                if (fromHand || !sa.isActivatedAbility() || boardCost(sa) != TAPS) {
                    return null;
                }
                taps = true;
            }
            final int x = xAt == -2 ? leastKillingX(sa, List.of(target), 1, trickX(sa, who)) : xAt;
            final int[] cost = dueCost(sa, who, x);
            if (cost == null || (fromHand && !castPayoff(who, host).isEmpty())) {
                return null;
            }
            final ApiType api = link.getApi();
            final SpellAbility sub = link.getSubAbility();
            final String origin = String.valueOf(link.getParam("Origin"));
            final String dest = String.valueOf(link.getParam("Destination"));
            final int left = target.getNetToughness() - target.getDamage();
            int kind;
            int p = 0;
            int t = 0;
            boolean pins = false;
            // their illusion dies to being targeted, whatever the effect (diesWhenTargetedBy): a sacrifice, which
            // neither indestructible nor regeneration stops
            final boolean illusion = !target.getController().equals(who) && diesWhenTargetedBy(target, link);
            if (illusion) {
                kind = DESTROY;
            } else if (sa.isSpell() && host.isAura()) {
                // an aura is a trick only when it holds THEIR creature out of combat; any other aura shapes our attack
                kind = target.getController().equals(who) ? -1 : auraPin(host);
                if (kind < 0) {
                    return null;
                }
                pins = true;
            } else if (api == ApiType.ChangeZone && origin.contains("Battlefield") && "Exile".equals(dest) && sub != null
                    && sub.getApi() == ApiType.DelayedTrigger) {
                kind = BLINK;
            } else if (exilesTargeted(sa)) {
                kind = EXILE;                                  // its targets marked, then exiled by its next link
            } else if (sub != null && !(api == ApiType.Tap && noUntap(sub)) && !(harmlessBefore(sub))) {
                // a chained effect is more than taking a creature out; one that changes nothing in
                // the coming combat (life, cards, scry) is not
                return null;
            } else if (api == ApiType.Tap) {
                kind = TAP;
                pins = sub != null;                            // and it does not untap next turn (Frost Titan)
            } else if (api == ApiType.ChangeZone && origin.contains("Battlefield") && "Hand".equals(dest)) {
                kind = BOUNCE;
            } else if (api == ApiType.ChangeZone && leavesPlay(sa) >= 0) {
                kind = EXILE;
                p = leavesPlay(sa);
            } else if (api == ApiType.Destroy) {
                kind = DESTROY;
            } else if (api == ApiType.DealDamage) {
                t = num(link, "NumDmg", x);
                if (targets > 1 && link.hasParam("DivideEvenly") && t > 0) {
                    t = t / targets;                           // Fireball's X divided evenly, rounded down
                }
                if (t <= 0 || t < left) {
                    return null;                               // not lethal: as good after blocks
                }
                kind = DAMAGE;
            } else if (api == ApiType.Pump) {
                p = num(link, "NumAtt", x);
                t = num(link, "NumDef", x);
                if (p == Integer.MIN_VALUE || t == Integer.MIN_VALUE || t >= 0 || left + t > 0) {
                    return null;                               // not a lethal -X/-X
                }
                kind = PUMP;
            } else {
                return null;
            }
            if (kind == TAP && (target.isTapped() || hasTrigger(target, "Taps"))) {
                return null;
            }
            // a target whose leaving does more than leave: its own leave triggers, or cards it holds exiled until it leaves
            // (Banisher Priest), which come back with it gone -- the overlay would only remove it
            if (!onCopy && kind != TAP && kind != PIN
                    && (leavesTrigger(target) || !target.getUntilLeavesBattlefield().isEmpty())) {
                return null;
            }
            if (!illusion && (kind == DESTROY || kind == DAMAGE) && (target.hasKeyword(Keyword.INDESTRUCTIBLE)
                    || target.getShieldCount() > 0
                    || forge.ai.ComputerUtil.canRegenerate(target.getController(), target))) {
                return null;
            }
            if (!onCopy && (kind == BOUNCE || kind == BLINK) && !target.getAttachedCards().isEmpty()) {
                return null;
            }
            final Tpl tp = new Tpl(sa, host, target, kind, p, t, cost, 1, fromHand);
            tp.x = x;
            tp.tapsHost = taps;
            tp.pins = pins;
            tp.etb = reflexive;                            // the cast takes no target: its trigger's is staged
            return tp;
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.preCombat", e);
            return null;
        }
    }

    /**
     * An aura that holds the creature it enchants out of combat, read off its script: {@link #PIN} when a static forbids
     * it both to attack and to block (Pacifism, Ice Cage); {@link #TAP} when it taps it as it enters and a replacement
     * keeps it from untapping (Claustrophobia); -1 for any other aura (a control change, a tax, a shrink), which keeps its
     * game copies.
     */
    private static int auraPin(Card aura) {
        for (forge.game.staticability.StaticAbility st : aura.getStaticAbilities()) {
            final String mode = String.valueOf(st.getParam("Mode"));
            final String valid = String.valueOf(st.getParam("ValidCard"));
            if (mode.contains("CantAttack") && mode.contains("CantBlock")
                    && (valid.contains("EnchantedBy") || valid.contains("AttachedBy"))) {
                return PIN;
            }
        }
        boolean tapsOnEntry = false;
        for (forge.game.trigger.Trigger tr : aura.getTriggers()) {
            if (tr.getMode() == forge.game.trigger.TriggerType.ChangesZone
                    && "Battlefield".equals(tr.getParam("Destination"))
                    && String.valueOf(tr.getParam("ValidCard")).contains("Self") && tr.hasParam("Execute")) {
                final String ex = aura.getSVar(tr.getParam("Execute"));
                tapsOnEntry |= ex.contains("DB$ Tap") && ex.contains("Defined$ Enchanted") && !ex.contains("SubAbility$");
            }
        }
        boolean noUntap = false;
        for (forge.game.replacement.ReplacementEffect re : aura.getReplacementEffects()) {
            noUntap |= re.getMode() == forge.game.replacement.ReplacementType.Untap
                    && String.valueOf(re.getParam("ValidCard")).contains("AttachedBy");
        }
        return tapsOnEntry && noUntap ? TAP : -1;
    }

    /** "It doesn't untap during its controller's next untap step": the tapped target's lasting part, and nothing else. */
    private static boolean noUntap(SpellAbility sub) {
        return sub.getApi() == ApiType.Pump && sub.getSubAbility() == null && "Targeted".equals(sub.getParam("Defined"))
                && String.valueOf(sub.getParam("KW")).contains("doesn't untap");
    }

    /** A trigger of {@code c} that fires as it leaves the battlefield (dies, is exiled or bounced). */
    private static boolean leavesTrigger(Card c) {
        for (forge.game.trigger.Trigger tr : c.getTriggers()) {
            final String m = tr.getMode() == null ? "" : tr.getMode().name();
            if (("ChangesZone".equals(m) || "ChangesZoneAll".equals(m))
                    && (tr.getParam("Origin") == null || tr.getParam("Origin").contains("Battlefield"))) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasTrigger(Card c, String mode) {
        for (forge.game.trigger.Trigger tr : c.getTriggers()) {
            if (tr.getMode() != null && mode.equals(tr.getMode().name())) {
                return true;
            }
        }
        return false;
    }

    /** One catalogued action of a player before it is aimed: what it does per use, its cost and limit. */
    record Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
                 List<String> kws, boolean attach, Payoff payoff, boolean tapsHost, boolean sacsHost, String sacType,
                 int x, SpellAbility mode, SpellAbility etb) {
        /** {@code etb}: the permanent's enters trigger's targeting ability, which aims the trick ({@link #etbEntry}); null
         *  for every other entry. */
        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach, Payoff payoff, boolean tapsHost, boolean sacsHost, String sacType,
              int x, SpellAbility mode) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, payoff, tapsHost, sacsHost, sacType, x, mode,
                    null);
        }

        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach, Payoff payoff, boolean tapsHost, boolean sacsHost, String sacType, int x) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, payoff, tapsHost, sacsHost, sacType, x, null);
        }

        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach, Payoff payoff, boolean tapsHost, boolean sacsHost, String sacType) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, payoff, tapsHost, sacsHost, sacType, -1);
        }

        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach, Payoff payoff, boolean tapsHost, boolean sacsHost) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, payoff, tapsHost, sacsHost, null);
        }

        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, Payoff.NONE, false, false);
        }

        Entry(SpellAbility sa, Card host, int kind, int p, int t, int[] cost, int max, boolean fromHand, boolean self,
              List<String> kws, boolean attach, Payoff payoff) {
            this(sa, host, kind, p, t, cost, max, fromHand, self, kws, attach, payoff, false, false);
        }

        /** Does it act on the OTHER side's creatures: removal, damage, or a pump that only takes away? */
        boolean hostile() {
            return CombatTricks.hostile(kind, p, t);
        }
    }

    /** Removal, damage, or a pump that takes toughness away or only takes power away: aimed at the other side. */
    static boolean hostile(int kind, int p, int t) {
        return kind == DESTROY || kind == DAMAGE || kind == EXILE || kind == EDICT
                || (kind == PUMP && (t < 0 || (p < 0 && t <= 0)));
    }

    /** Cost bits of a board ability the board tricks model: its host tapped, its host sacrificed, another creature
     *  sacrificed (sacrifice tricks). */
    static final int TAPS = 1;
    static final int SACS = 2;
    static final int SACO = 4;

    /** The type of the ONE other creature {@code sa}'s cost sacrifices ("Creature", "Creature.Other", "Goblin"), or null. */
    static String sacOtherType(SpellAbility sa) {
        if (sa.getPayCosts() == null) {
            return null;
        }
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostSacrifice && !part.payCostFromSource()) {
                return "1".equals(part.getAmount()) ? part.getType() : null;
            }
        }
        return null;
    }

    /**
     * The host-use bits of {@code sa}'s cost when every part is one the board tricks model -- mana, a tap of its host
     * ({T}), a sacrifice of its host -- else -1.
     */
    static int boardCost(SpellAbility sa) {
        int how = 0;
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostPartMana) {
                continue;
            }
            if (part instanceof forge.game.cost.CostTap) {
                how |= TAPS;
            } else if (part instanceof forge.game.cost.CostSacrifice && part.payCostFromSource()) {
                how |= SACS;
            } else if (part instanceof forge.game.cost.CostExile && part.payCostFromSource()) {
                how |= SACS;                                   // its host exiled to pay (Brittle Effigy): it leaves as a sacrifice does
            } else if (part instanceof forge.game.cost.CostRemoveCounter && part.payCostFromSource()) {
                // its host's own counters (Lux Cannon's charge counters): payable while it holds enough
                final forge.game.card.CounterType ct = ((forge.game.cost.CostRemoveCounter) part).counter;
                final Integer n = part.convertAmount();
                if (ct == null || n == null || sa.getHostCard() == null || sa.getHostCard().getCounters(ct) < n) {
                    return -1;
                }
            } else if (part instanceof forge.game.cost.CostPayLife) {
                continue;                                      // life (Thrull Parasite): taken off the caster in the model (lifeCost)
            } else if (part instanceof forge.game.cost.CostSacrifice && "1".equals(part.getAmount())
                    && (how & SACO) == 0) {
                how |= SACO;
            } else {
                return -1;
            }
        }
        return how;
    }

    /** "Key$ Value | ..." of a card's SVar text, read without building (or attaching) any ability. */
    private static Map<String, String> params(String text) {
        final Map<String, String> m = new HashMap<>();
        if (text == null) {
            return m;
        }
        for (String part : text.split("\\|")) {
            final int d = part.indexOf('$');
            if (d > 0) {
                m.put(part.substring(0, d).trim(), part.substring(d + 1).trim());
            }
        }
        return m;
    }

    private static int fixed(String v) {
        if (v == null) {
            return 0;
        }
        try {
            return Integer.parseInt(v.trim().replace("+", ""));
        } catch (NumberFormatException e) {
            Failures.fail("CombatTricks.fixed", e);
            return Integer.MIN_VALUE;
        }
    }

    /** The trigger parameters a payoff may carry; any other (a condition, a count of spells this turn) is not modelled. */
    private static final Set<String> PAYOFF_TRIGGER_PARAMS = Set.of("Mode", "ValidCard", "ValidActivatingPlayer",
            "TriggerZones", "Execute", "TriggerDescription", "Secondary");
    /** The same for a DamageDone payoff (Chandra's Spitfire: an opponent dealt noncombat damage). */
    private static final Set<String> DAMAGE_PAYOFF_TRIGGER_PARAMS = Set.of("Mode", "ValidSource", "ValidTarget",
            "CombatDamage", "TriggerZones", "Execute", "TriggerDescription", "Secondary");

    /**
     * What {@code who} casting {@code spell} triggers on its battlefield (the trick payoff): each SpellCast trigger of a
     * permanent it controls, by this player, whose card filter takes the spell and whose effect chain is a fixed P/T pump
     * of its own host (prowess) or of creatures matching a filter (an engine), and an untap of our creatures. A trigger
     * with any condition, or an effect it cannot read, contributes nothing past that effect.
     */
    /**
     * What {@code sa}'s chain does to many creatures at once, as a {@link #MASS} payoff over every creature on the
     * battlefield it touches (aim narrows it to this combat's): a PumpAll's fixed P/T and combat keywords, an Effect's
     * continuous static granting them or a combat-damage prevention (Hunter's Ambush). {@link Payoff#NONE} when any link
     * does something else, so an action is never modelled by part of what it does.
     */
    static Payoff massEffect(SpellAbility sa, Player who) {
        final Map<Card, int[]> pump = new HashMap<>();
        final Map<Card, List<String>> kws = new HashMap<>();
        final Set<Player> shields = new java.util.HashSet<>();
        final Map<Card, int[]> counters = new HashMap<>();
        final Card host = sa.getHostCard();
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == ApiType.Effect && x.hasParam("ReplacementEffects") && !x.hasParam("StaticAbilities")) {
                // *** A DAMAGE PREVENTION ON A CLASS OF TARGETS. *** (Safe Passage: "you and creatures you control".)
                // Each replacement must prevent ALL damage (Prevent$ True on DamageDone) from ANY source to the targets
                // it names: "You" / "Player" shield players, a card filter gives each creature it matches Forge's own
                // prevention keyword, so the solver's damage prediction reads it. Anything else (a source filter, a
                // redirect, a shield amount) is not modelled.
                for (String n : x.getParam("ReplacementEffects").split(",")) {
                    final Map<String, String> re = forge.util.FileSection.parseToMap(x.getSVar(n.trim()),
                            forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
                    if (re == null || !"DamageDone".equals(re.get("Event")) || !"True".equals(re.get("Prevent"))
                            || re.containsKey("ValidSource") || re.containsKey("IsCombat") || re.get("ValidTarget") == null) {
                        return Payoff.NONE;
                    }
                    for (String v : re.get("ValidTarget").split(",")) {
                        final String tv = v.trim();
                        if (tv.equals("You")) {
                            shields.add(who);
                        } else if (tv.equals("Player")) {
                            shields.addAll(who.getGame().getPlayers());
                        } else {
                            touch(who, host, x, tv, 0, 0, List.of(PREVENT_TO), pump, kws);
                        }
                    }
                }
            } else if (api == ApiType.PutCounterAll && "P1P1".equals(x.getParam("CounterType"))) {
                // +1/+1 counters on a group (Steel Overseer): this combat's pump, and counters kept after it
                final String valid = x.getParam("ValidCards");
                final int n = x.hasParam("CounterNum") ? fixed(x.getParam("CounterNum")) : 1;
                if (valid == null || n == Integer.MIN_VALUE || n <= 0) {
                    return Payoff.NONE;
                }
                touch(who, host, x, valid, n, n, List.of(), pump, kws);
                touch(who, host, x, valid, n, 0, List.of(), counters, new HashMap<>());
            } else if (api == ApiType.PumpAll) {
                final String valid = x.getParam("ValidCards");
                final int p = x.hasParam("NumAtt") ? fixed(x.getParam("NumAtt")) : 0;
                final int t = x.hasParam("NumDef") ? fixed(x.getParam("NumDef")) : 0;
                final List<String> k = combatKws(x);
                if (valid == null || p == Integer.MIN_VALUE || t == Integer.MIN_VALUE
                        || (x.hasParam("KW") && k.isEmpty())) {
                    return Payoff.NONE;
                }
                touch(who, host, x, valid, p, t, k, pump, kws);
            } else if (api == ApiType.Effect && x.hasParam("StaticAbilities")) {
                for (String n : x.getParam("StaticAbilities").split(",")) {
                    final Map<String, String> st = forge.util.FileSection.parseToMap(x.getSVar(n.trim()), forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
                    if (st == null || !"Continuous".equals(st.get("Mode")) || st.get("Affected") == null) {
                        return Payoff.NONE;
                    }
                    final String add = st.getOrDefault("AddKeyword", "");
                    final List<String> k = new ArrayList<>();
                    if (add.contains("Prevent all combat damage that would be dealt by CARDNAME.")) {
                        k.add("Prevent all combat damage that would be dealt by CARDNAME.");
                    }
                    for (String c : COMBAT_KW) {
                        if (add.toLowerCase().contains(c.toLowerCase())) {
                            k.add(c);
                        }
                    }
                    final int p = st.containsKey("AddPower") ? fixed(st.get("AddPower")) : 0;
                    final int t = st.containsKey("AddToughness") ? fixed(st.get("AddToughness")) : 0;
                    if (p == Integer.MIN_VALUE || t == Integer.MIN_VALUE || (k.isEmpty() && p == 0 && t == 0)) {
                        return Payoff.NONE;
                    }
                    touch(who, host, x, st.get("Affected"), p, t, k, pump, kws);
                }
            } else {
                return Payoff.NONE;
            }
        }
        if (pump.isEmpty() && kws.isEmpty() && shields.isEmpty()) {
            return Payoff.NONE;
        }
        final Map<Card, Integer> kept = new HashMap<>();
        counters.forEach((c, a) -> kept.put(c, a[0]));
        return new Payoff(pump, false, kws, shields, kept);
    }

    /** Every creature on the battlefield valid for {@code valid} (as {@code who}'s spell sees it) gets p/t and keywords. */
    private static void touch(Player who, Card host, SpellAbility x, String valid, int p, int t, List<String> k,
                              Map<Card, int[]> pump, Map<Card, List<String>> kws) {
        for (Player pl : who.getGame().getPlayers()) {
            for (Card c : pl.getCreaturesInPlay()) {
                if (!c.isValid(valid.split(","), who, host, x)) {
                    continue;
                }
                if (p != 0 || t != 0) {
                    final int[] a = pump.computeIfAbsent(c, z -> new int[2]);
                    a[0] += p;
                    a[1] += t;
                }
                if (!k.isEmpty()) {
                    kws.computeIfAbsent(c, z -> new ArrayList<>()).addAll(k);
                }
            }
        }
    }

    static Payoff castPayoff(Player who, Card spell) {
        if (who == null || spell == null || spell.isCreature()) {
            return Payoff.NONE;
        }
        final Map<Card, int[]> pump = new HashMap<>();
        boolean untap = false;
        // a spell that deals the opponent noncombat damage also pays "whenever an opponent is dealt noncombat damage"
        final boolean facing = damagesTargetController(spell);
        for (Card host : who.getCardsIn(ZoneType.Battlefield)) {
            for (forge.game.trigger.Trigger t : host.getTriggers()) {
                try {
                    if (facing && t.getMode() == forge.game.trigger.TriggerType.DamageDone) {
                        damagePayoff(who, spell, host, t, pump);
                        continue;
                    }
                    if (t.getMode() != forge.game.trigger.TriggerType.SpellCast) {
                        continue;
                    }
                    if (!PAYOFF_TRIGGER_PARAMS.containsAll(t.getMapParams().keySet())) {
                        if (PAYOFF_REJECTED.size() < 12) {
                            for (String k : t.getMapParams().keySet()) {
                                if (!PAYOFF_TRIGGER_PARAMS.contains(k)) {
                                    PAYOFF_REJECTED.add(host.getName() + ":" + k);
                                }
                            }
                        }
                        continue;
                    }
                    final String vap = t.getParam("ValidActivatingPlayer");
                    final String vc = t.getParam("ValidCard");
                    if ((vap != null && !"You".equals(vap))
                            || (vc != null && !spell.isValid(vc.split(","), who, host, null))) {
                        continue;
                    }
                    for (Map<String, String> sv : effectChain(host, t)) {
                        final String api = sv.get("API");
                        final int pa = fixed(sv.get("NumAtt"));
                        final int pd = fixed(sv.get("NumDef"));
                        final boolean fixedPump = pa != Integer.MIN_VALUE && pd != Integer.MIN_VALUE && (pa != 0 || pd != 0)
                                && !sv.containsKey("KW");
                        if ("Pump".equals(api) && "Self".equals(sv.getOrDefault("Defined", "Self")) && fixedPump) {
                            final int[] x = pump.computeIfAbsent(host, k -> new int[2]);
                            x[0] += pa;
                            x[1] += pd;
                        } else if ("PumpAll".equals(api) && sv.containsKey("ValidCards") && fixedPump) {
                            for (Card c : who.getCreaturesInPlay()) {
                                if (c.isValid(sv.get("ValidCards").split(","), who, host, null)) {
                                    final int[] x = pump.computeIfAbsent(c, k -> new int[2]);
                                    x[0] += pa;
                                    x[1] += pd;
                                }
                            }
                        } else if ("UntapAll".equals(api) && "Creature.YouCtrl".equals(sv.get("ValidCards"))) {
                            untap = true;
                        } else {
                            break;                             // an effect not modelled ends the chain's reading
                        }
                    }
                } catch (RuntimeException ignored) {
                    Failures.fail("CombatTricks.castPayoff", ignored);
                    // a trigger this cannot read pays nothing here
                }
            }
        }
        PAYOFF_CALLS.incrementAndGet();
        if (pump.isEmpty() && !untap) {
            return Payoff.NONE;
        }
        PAYOFF_HITS.incrementAndGet();
        return new Payoff(pump, untap);
    }

    /**
     * A DamageDone trigger of {@code host} that the spell's damage to the opponent fires: an opponent as its target, not
     * combat damage only, a source filter the spell passes; its chain read as a SpellCast payoff's (a fixed pump of
     * itself), into {@code pump}.
     */
    private static void damagePayoff(Player who, Card spell, Card host, forge.game.trigger.Trigger t, Map<Card, int[]> pump) {
        if (!DAMAGE_PAYOFF_TRIGGER_PARAMS.containsAll(t.getMapParams().keySet())
                || !"Opponent".equals(t.getParam("ValidTarget")) || "True".equals(t.getParam("CombatDamage"))) {
            return;
        }
        final String vs = t.getParam("ValidSource");
        if (vs != null && !spell.isValid(vs.split(","), who, host, null)) {
            return;
        }
        for (Map<String, String> sv : effectChain(host, t)) {
            final int pa = fixed(sv.get("NumAtt"));
            final int pd = fixed(sv.get("NumDef"));
            if (!"Pump".equals(sv.get("API")) || !"Self".equals(sv.getOrDefault("Defined", "Self")) || sv.containsKey("KW")
                    || pa == Integer.MIN_VALUE || pd == Integer.MIN_VALUE || (pa == 0 && pd == 0)) {
                break;                                     // an effect not modelled ends the chain's reading
            }
            final int[] x = pump.computeIfAbsent(host, k -> new int[2]);
            x[0] += pa;
            x[1] += pd;
        }
    }

    /**
     * *** A LAND PUT ONTO OUR BATTLEFIELD IS A TRICK BY ITS LANDFALL. *** (Evolving Wilds cracked after blocks, Adventuring
     * Gear's +2/+2 on the blocked attacker.) The lands {@code sa} puts onto the battlefield, untargeted, from our library
     * or hand: its ChangeZone's count (ChangeNum, one by default), no more than that zone holds of the type. 0 for any
     * other ability, and for a count that is not a number (counted in {@link #LANDFALL_REJECTED}).
     */
    static int landsEntered(SpellAbility sa, Player who) {
        if (sa == null || who == null || sa.getApi() != ApiType.ChangeZone || sa.usesTargeting() || sa.getSubAbility() != null) {
            return 0;
        }
        final String from = sa.getParam("Origin");
        final String type = sa.getParam("ChangeType");
        if (!"Battlefield".equals(sa.getParam("Destination")) || type == null || !type.startsWith("Land")
                || !("Library".equals(from) || "Hand".equals(from))) {
            return 0;
        }
        final String num = sa.getParamOrDefault("ChangeNum", "1").trim();
        if (!num.matches("\\d+")) {
            LANDFALL_REJECTED.add(sa.getHostCard().getName() + ":ChangeNum " + num);
            return 0;
        }
        int have = 0;
        for (Card c : who.getCardsIn(ZoneType.valueOf(from))) {
            if (c.isValid(type.split(","), who, sa.getHostCard(), sa)) {
                have++;
            }
        }
        return Math.min(Integer.parseInt(num), have);
    }

    /** A landfall trigger's parameters the payoff reads; a trigger with any other (a condition) is passed over. */
    private static final Set<String> LANDFALL_TRIGGER_PARAMS = Set.of("Mode", "Origin", "Destination", "ValidCard",
            "TriggerZones", "Execute", "TriggerDescription");

    /**
     * What {@code lands} lands entering under {@code who}'s control now do to the creatures of a combat: each landfall
     * trigger of {@code who}'s permanents ("whenever a land you control enters"), once per land, read as a pump of the
     * creature it names (itself, or the one its equipment or aura is on: Adventuring Gear), +1/+1 counters put on itself,
     * or its +1/+1 counters doubled (Mossborn Hydra: twice for two lands). Counters stay after the turn
     * ({@link Payoff#counters}). A trigger whose effect changes no creature's P/T (a token, which enters outside this
     * combat; life, cards, damage to a player) adds nothing here, and its reading stops at the first effect not modelled.
     */
    static Payoff landfallPayoff(Player who, int lands) {
        if (who == null || lands <= 0) {
            return Payoff.NONE;
        }
        final Map<Card, int[]> pump = new HashMap<>();
        final Map<Card, Integer> counters = new HashMap<>();
        for (Card host : who.getCardsIn(ZoneType.Battlefield)) {
            for (forge.game.trigger.Trigger t : host.getTriggers()) {
                try {
                    if (t.getMode() != forge.game.trigger.TriggerType.ChangesZone
                            || !"Battlefield".equals(t.getParam("Destination"))
                            || !"Land.YouCtrl".equals(t.getParam("ValidCard"))) {
                        continue;
                    }
                    if (!LANDFALL_TRIGGER_PARAMS.containsAll(t.getMapParams().keySet())) {
                        for (String k : t.getMapParams().keySet()) {
                            if (!LANDFALL_TRIGGER_PARAMS.contains(k)) {
                                LANDFALL_REJECTED.add(host.getName() + ":" + k);
                            }
                        }
                        continue;
                    }
                    for (Map<String, String> sv : effectChain(host, t)) {
                        final String api = sv.get("API");
                        final String d = sv.getOrDefault("Defined", "Self");
                        if ("Pump".equals(api) && !sv.containsKey("KW")) {
                            final Card on = "Self".equals(d) ? host
                                    : "Equipped".equals(d) || "Enchanted".equals(d) ? attachedTo(host) : null;
                            final int pa = fixed(sv.get("NumAtt"));
                            final int pd = fixed(sv.get("NumDef"));
                            if (on == null || !on.isCreature() || !on.isInPlay() || pa == Integer.MIN_VALUE
                                    || pd == Integer.MIN_VALUE || (pa == 0 && pd == 0)) {
                                break;
                            }
                            final int[] x = pump.computeIfAbsent(on, k -> new int[2]);
                            x[0] += pa * lands;
                            x[1] += pd * lands;
                        } else if (("PutCounter".equals(api) || "MultiplyCounter".equals(api)) && "Self".equals(d)
                                && "P1P1".equals(sv.get("CounterType")) && host.isCreature() && !sv.containsKey("Multiplier")) {
                            final int n;
                            if ("PutCounter".equals(api)) {
                                final int k = sv.containsKey("CounterNum") ? fixed(sv.get("CounterNum")) : 1;
                                if (k == Integer.MIN_VALUE || k <= 0) {
                                    break;
                                }
                                n = k * lands;
                            } else {
                                // doubled once per land: c counters become c * 2^lands
                                final int c = host.getCounters(forge.game.card.CounterEnumType.P1P1)
                                        + counters.getOrDefault(host, 0);
                                n = c * ((1 << Math.min(lands, 8)) - 1);
                            }
                            if (n <= 0) {
                                break;
                            }
                            final int[] x = pump.computeIfAbsent(host, k -> new int[2]);
                            x[0] += n;
                            x[1] += n;
                            counters.merge(host, n, Integer::sum);
                        } else {
                            break;                             // an effect not modelled ends the chain's reading
                        }
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatTricks.landfallPayoff", e);
                }
            }
        }
        return pump.isEmpty() ? Payoff.NONE : new Payoff(pump, false, Map.of(), Set.of(), counters);
    }

    /**
     * Whether {@code sa} returns every attacking creature to its owner's hand and does nothing else (Aetherize): an
     * untargeted ChangeZoneAll of attacking creatures from the battlefield to hand, with no further link.
     */
    static boolean recallsAttackers(SpellAbility sa) {
        return sa != null && sa.getApi() == ApiType.ChangeZoneAll && !sa.usesTargeting() && sa.getSubAbility() == null
                && "Battlefield".equals(sa.getParam("Origin")) && "Hand".equals(sa.getParam("Destination"))
                && "Creature.attacking".equals(sa.getParam("ChangeType"));
    }

    /** Board abilities catalogued as a landfall trick ({@link #landsEntered}, {@link #landfallPayoff}). */
    static final java.util.concurrent.atomic.AtomicLong LANDFALL_ENTRIES = new java.util.concurrent.atomic.AtomicLong();
    /** Landfall triggers and land counts passed over for what the payoff does not model: host and parameter. */
    static final java.util.Set<String> LANDFALL_REJECTED = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /**
     * Whether {@code t} is a board ability cast for the landfall of the lands it puts onto the battlefield: its host
     * (Evolving Wilds) is sacrificed as a cost, but a land takes its place, so the outcome keeps the host in play, tapped
     * as the fetched land enters, rather than a land fewer.
     */
    static boolean fetchesLand(Tpl t) {
        // the catalogue's only CAST entry hosted by a land on the battlefield is a fetch (landsEntered)
        return t.kind == CAST && !t.fromHand && t.host != null && t.host.isLand();
    }

    static final java.util.concurrent.atomic.AtomicLong PAYOFF_CALLS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PAYOFF_HITS = new java.util.concurrent.atomic.AtomicLong();
    /** SpellCast triggers passed over for a condition the payoff does not model: host and parameter, for the readout. */
    static final java.util.Set<String> PAYOFF_REJECTED = java.util.concurrent.ConcurrentHashMap.newKeySet();

    static String payoffReport() {
        return String.format("TRICK PAYOFF: %,d hand spells read, %,d trigger a pump or untap on our "
                + "board; %,d land fetches catalogued for their landfall%s%s%s%n", PAYOFF_CALLS.get(), PAYOFF_HITS.get(),
                LANDFALL_ENTRIES.get(),
                LANDFALL_REJECTED.isEmpty() ? "" : " | landfall passed over for " + LANDFALL_REJECTED,
                PAYOFF_REJECTED.isEmpty() ? "" : " | triggers passed over for " + PAYOFF_REJECTED,
                CAST_EFFECT_UNREAD.isEmpty() ? "" : " | not cast for their triggers (an effect on the battlefield the "
                        + "catalogue does not read): " + CAST_EFFECT_UNREAD);
    }

    /** Spells left out of the {@link #CAST} entries because an effect of theirs is not known to stay off the battlefield. */
    static final java.util.Set<String> CAST_EFFECT_UNREAD = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /**
     * *** A SPELL IS CAST FOR ITS TRIGGERS ONLY WHEN NOTHING IT DOES TOUCHES THE BATTLEFIELD. *** A {@link #CAST} entry
     * prices the pumps the cast triggers and nothing else, so the leaf shows the spell's own effect as none; but on the
     * live game Forge resolves it. "No entry of the catalogue matched" is not "no combat effect": Aetherize matched none
     * and was cast after blocks for a prowess pump, returning our own attackers to hand. So every link of the chain must
     * be an effect known to stay off the battlefield (cards drawn, looked at, milled or moved between hidden zones, life
     * gained, a token made, which enters outside this combat); any other effect leaves the spell out.
     */
    static boolean offBoard(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final ApiType api = x.getApi();
            if (api == null) {
                return false;
            }
            switch (api) {
                case Draw, Scry, Surveil, Mill, GainLife, Dig, DigUntil, Token, Discard, RevealHand, PeekAndReveal,
                     LookAt -> {
                }
                case ChangeZone, ChangeZoneAll -> {
                    final String from = x.getParam("Origin"), to = x.getParam("Destination");
                    if (from == null || from.contains("Battlefield") || to == null || to.contains("Battlefield")) {
                        return false;
                    }
                }
                default -> {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * The trigger's effects in order, each as its parameters with "API" set: from the ability Forge has attached (a
     * keyword's trigger, prowess among them, has no Execute SVar), else from the Execute SVar's text. The text is read
     * rather than the ability built, because building it attaches it to the live trigger.
     */
    private static List<Map<String, String>> effectChain(Card host, forge.game.trigger.Trigger t) {
        final List<Map<String, String>> out = new ArrayList<>();
        final SpellAbility over = t.getOverridingAbility();
        if (over != null) {
            for (SpellAbility x = over; x != null && out.size() < 4; x = x.getSubAbility()) {
                final Map<String, String> m = new HashMap<>(x.getMapParams());
                m.put("API", x.getApi() == null ? "" : x.getApi().name());
                out.add(m);
            }
            return out;
        }
        String name = t.getParam("Execute");
        while (name != null && out.size() < 4) {
            final Map<String, String> sv = params(host.getSVar(name));
            sv.put("API", sv.containsKey("DB") ? sv.get("DB") : sv.getOrDefault("AB", ""));
            out.add(sv);
            name = sv.get("SubAbility");
        }
        return out;
    }

    /**
     * {@code who}'s combat actions, unaimed: its board's abilities that change a combat (board tricks), and with
     * {@code hand}, its instant-speed pump, destroy, damage and fog spells. Built once per declaration.
     */
    static List<Entry> catalogue(Player who, boolean hand) {
        return catalogue(who, hand, true);
    }

    /**
     * {@link #catalogue}, and, with {@code now}, a tap ability whose host cannot act now (tapped, or summoning-sick)
     * left out; the race reads later turns, when it can.
     */
    static List<Entry> catalogue(Player who, boolean hand, boolean now) {
        final List<Entry> out = new ArrayList<>();
        for (Card host : who.getCardsIn(ZoneType.Battlefield)) {
            for (SpellAbility sa : host.getSpellAbilities()) {
                try {
                    if (!sa.isActivatedAbility() || sa.isManaAbility() || sa.isPwAbility() || sa.hasParam("SorcerySpeed")
                            || sa.hasParam("ActivationPhases") || sa.getPayCosts() == null) {
                        continue;
                    }
                    final int how = boardCost(sa);
                    if (how < 0) {
                        continue;
                    }
                    final boolean taps = (how & TAPS) != 0;
                    final boolean sacs = (how & SACS) != 0;
                    final String sacType = (how & SACO) != 0 ? sacOtherType(sa) : null;
                    if ((how & SACO) != 0 && sacType == null) {
                        continue;
                    }
                    if (taps && now && (host.isTapped() || host.isSick())) {
                        continue;
                    }
                    final int x = trickX(sa, who);
                    final int[] cost = dueCost(sa, who, x);
                    if (cost == null || (sum(cost) == 0 && how == 0)) {
                        continue;
                    }
                    final int lands = landsEntered(sa, who);
                    if (lands > 0) {
                        // played for its landfall alone: what the lands it puts onto the battlefield trigger now
                        final Payoff lf = landfallPayoff(who, lands);
                        if (!lf.isEmpty()) {
                            out.add(new Entry(sa, host, CAST, 0, 0, cost, 1, false, false, List.of(), false, lf, taps,
                                    sacs, sacType));
                            LANDFALL_ENTRIES.incrementAndGet();
                        }
                        continue;
                    }
                    int p;
                    int t;
                    final ApiType api = sa.getApi();
                    if (SAC_IN_COMBAT && sacs && sacValue(sa) != null) {
                        // aimed only while its host dies in the combat (aim): a lasting effect for a creature lost anyway
                        out.add(new Entry(sa, host, SACVALUE, 0, 0, cost, 1, false, true, List.of(), false, Payoff.NONE,
                                taps, sacs, sacType));
                        continue;
                    }
                    // *** A REGENERATION WHOSE COST IS NOT MANA ALONE IS A TRICK. *** (Vampire Warlord: sacrifice another
                    // creature.) One paid in mana is the overlay's (regenFor) and the live rule's, never a choice; this one
                    // spends a card, so the search weighs it like any sacrifice trick: a shield on its host, its fodder
                    // from outside the combat, because the shield must be up before damage and a sacrificed combatant
                    // would deal none
                    if (api == ApiType.Regenerate) {
                        final String d = sa.getParam("Defined");
                        if (!ExternalController.paidInManaOnly(sa) && !sa.usesTargeting() && (d == null || "Self".equals(d))) {
                            out.add(new Entry(sa, host, REGEN, 0, 0, cost, 1, false, true, List.of(), false, Payoff.NONE,
                                    taps, sacs, sacType));
                        }
                        continue;
                    }
                    if (selfBlink(sa)) {
                        if (!sacs) {
                            out.add(new Entry(sa, host, BLINK, 0, 0, cost, 1, false, true, List.of(), false, Payoff.NONE,
                                    taps, false));
                        }
                        continue;
                    }
                    if (sa.usesTargeting() && (api == ApiType.Destroy || api == ApiType.DealDamage)) {
                        // *** A HOST THAT SACRIFICES ITSELF DEALS ITS OWN POWER. *** (Heartfire Immolator: {R}, sacrifice
                        // it, damage equal to its power.) The sacrificed card is the host, so the amount is the host's
                        // power on the board as it is; a pump later in the same set is not counted
                        final Integer selfSac = api == ApiType.DealDamage ? selfSacrificePower(sa) : null;
                        final int n = api == ApiType.Destroy ? 0 : selfSac != null ? selfSac : num(sa, "NumDmg", x);
                        if (api == ApiType.DealDamage && n <= 0) {
                            continue;                              // a variable amount: not modelled
                        }
                        final int limit = taps || sacs || api == ApiType.Destroy ? 1 : Math.min(99, activationsLeft(sa));
                        if (limit > 0) {
                            out.add(withX(x, new Entry(sa, host, api == ApiType.Destroy ? DESTROY : DAMAGE, 0, n, cost, limit,
                                    false, false, List.of(), false, Payoff.NONE, taps, sacs, sacType)));
                        }
                        continue;
                    }
                    if (api == ApiType.ChangeZone && sa.usesTargeting() && !selfBlink(sa)) {
                        // a board ability that takes their creature out: exiled (Brittle Effigy), or exiled until the end
                        // step (Mystifying Maze): a blink of their creature -- out of this combat, back at the end step,
                        // tapped where its return says so (blinkReturnsTapped)
                        final SpellAbility sub0 = sa.getSubAbility();
                        final boolean returns = sub0 != null && sub0.getApi() == ApiType.DelayedTrigger;
                        final int lp = leavesPlay(sa) >= 0 ? leavesPlay(sa) : leavesPlayWide(sa);
                        final int k = returns && lp == 0 ? BLINK : lp >= 0 && (sub0 == null || harmlessAfter(sub0)) ? EXILE
                                : bouncesWide(sa) && (sub0 == null || harmlessAfter(sub0)) ? BOUNCE : -1;
                        if (k >= 0) {
                            out.add(new Entry(sa, host, k, k == EXILE ? lp : 0, 0, cost, 1, false, false, List.of(), false,
                                    Payoff.NONE, taps, sacs, sacType));
                            WIDE_ENTRIES.incrementAndGet();
                        }
                        continue;
                    }
                    if (api == ApiType.Fog) {
                        out.add(new Entry(sa, host, FOG, 0, 0, cost, 1, false, false, List.of(), false, Payoff.NONE,
                                taps, sacs, sacType));
                        continue;
                    }
                    if (api == ApiType.Protection) {
                        final String d = sa.getParam("Defined");
                        final boolean self = !sa.usesTargeting() && (d == null || "Self".equals(d));
                        final boolean attach = !sa.usesTargeting() && ("Enchanted".equals(d) || "Equipped".equals(d));
                        if (!self && !attach && !sa.usesTargeting()) {
                            continue;                              // protects some other defined set: not modelled
                        }
                        for (List<String> pk : protectionKws(sa, who)) {
                            out.add(withX(x, new Entry(sa, host, PUMP, 0, 0, cost, 1, false, self, pk, attach,
                                    Payoff.NONE, taps, sacs, sacType)));
                        }
                        continue;
                    }
                    if (api == ApiType.PutCounterAll || api == ApiType.PumpAll) {
                        // a group pump of the board (Steel Overseer's counters): a MASS trick with its own costs, once
                        final Payoff m = massEffect(sa, who);
                        if (!m.isEmpty()) {
                            out.add(withX(x, new Entry(sa, host, MASS, 0, 0, cost, 1, false, false, List.of(), false, m,
                                    taps, sacs, sacType)));
                            MASS_BOARD_ENTRIES.incrementAndGet();
                        }
                        continue;
                    }
                    if (FightSearch.shape(sa) != null) {
                        // a fight from a permanent (Ulvenwald Tracker): a FIGHT trick, its host tapped as its cost says
                        wideLinkInto(who, host, sa, sa, null, cost, x, false, taps, sacs, sacType, out);
                        continue;
                    }
                    if (api == ApiType.Charm) {
                        // a charm on a permanent (Bow of Nylea): each targeted mode, read as a hand charm's is
                        for (forge.game.spellability.AbilitySub mode
                                : forge.game.ability.effects.CharmEffect.makePossibleOptions(sa)) {
                            if (mode.usesTargeting()) {
                                wideLinkInto(who, host, sa, mode, mode, cost, x, false, taps, sacs, sacType, out);
                            }
                        }
                        continue;
                    }
                    if (api == ApiType.RemoveCounter && sa.usesTargeting()
                            && ("All".equals(sa.getParam("CounterType")) || "P1P1".equals(sa.getParam("CounterType"))
                            || "Any".equals(sa.getParam("CounterType")))) {   // Any: the remover picks a +1/+1 one
                        // their creature's +1/+1 counters taken away: how many depends on the target (aim)
                        final String cn = String.valueOf(sa.getParam("CounterNum"));
                        final int n = "All".equals(cn) ? 99 : num(sa, "CounterNum", x);
                        if (n > 0 && n != Integer.MIN_VALUE) {
                            out.add(withX(x, new Entry(sa, host, SHED, n, n, cost, 1, false, false, List.of(), false,
                                    Payoff.NONE, taps, sacs, sacType)));     // its X kept: aim pays the X it uses
                            WIDE_ENTRIES.incrementAndGet();
                        }
                        continue;
                    }
                    final boolean minus = api == ApiType.PutCounter && "M1M1".equals(sa.getParam("CounterType"))
                            && sa.usesTargeting();
                    if (api == ApiType.Pump) {
                        p = num(sa, "NumAtt", x);
                        t = num(sa, "NumDef", x);
                    } else if (api == ApiType.PutCounter && "P1P1".equals(sa.getParam("CounterType"))) {
                        p = num(sa, "CounterNum", x);
                        if (p == 0 && !sa.hasParam("CounterNum")) {
                            p = 1;
                        }
                        t = p;
                    } else if (api == ApiType.Debuff && selfDebuffPumps(sa)) {
                        // a creature that loses a keyword to gain others (Xathrid Slyblade: hexproof for first strike and
                        // deathtouch): what its pumps give it, read across the chain; the keyword it loses is not
                        final int[] pt = chainSelfPump(sa, x);
                        p = pt[0];
                        t = pt[1];
                    } else if (api == ApiType.Animate && !sa.usesTargeting() && sa.getSubAbility() == null
                            && "Self".equals(sa.getParamOrDefault("Defined", "Self")) && host.isCreature()) {
                        // *** A CREATURE THAT BECOMES A BIGGER ONE IS A PUMP OF ITSELF. *** (Kellan, Planar Trailblazer's
                        // {2}{R}: a 3/2 with double strike.) Its new base power and toughness over its base now, and the
                        // combat keywords it gains; read only while its condition holds (the level it needs), and once:
                        // a second activation finds the condition gone
                        if (sa.getActivatingPlayer() == null) {
                            sa.setActivatingPlayer(who);
                        }
                        if (!sa.metConditions()) {
                            continue;
                        }
                        if (sa.hasParam("RemoveAllAbilities")) {
                            continue;                              // it loses what it has: more than a pump
                        }
                        p = sa.hasParam("Power") ? intLess(sa.getParam("Power"), host.getBasePower()) : 0;
                        t = sa.hasParam("Toughness") ? intLess(sa.getParam("Toughness"), host.getBaseToughness()) : 0;
                    } else if (minus) {
                        // -1/-1 counters on their creature (Fume Spitter): a shrink that lasts
                        p = num(sa, "CounterNum", x);
                        if (p == 0 && !sa.hasParam("CounterNum")) {
                            p = 1;
                        }
                        p = p == Integer.MIN_VALUE ? p : -p;
                        t = p;
                    } else {
                        continue;
                    }
                    final List<String> kws = api == ApiType.Pump ? combatKws(sa)
                            : api == ApiType.Debuff ? chainSelfKws(sa) : api == ApiType.Animate ? animateKws(sa)
                            : List.of();
                    // a pump that gives up power for toughness (Aetherling's -1/+1) is a defence: it is how the
                    // creature survives a block. One that costs toughness stays out as a pump of our own -- it only
                    // ever kills its own creature -- and is a targeted shrink of THEIR creatures
                    final boolean shrink = (api == ApiType.Pump || minus) && sa.usesTargeting() && kws.isEmpty()
                            && p != Integer.MIN_VALUE && t != Integer.MIN_VALUE && hostile(PUMP, p, t);
                    // power bought with its own toughness (Water Servant's +1/-1): a pump while the creature lives
                    final String d0 = sa.getParam("Defined");
                    final boolean toughPump = api == ApiType.Pump && !sa.usesTargeting()
                            && (d0 == null || "Self".equals(d0)) && kws.isEmpty() && p != Integer.MIN_VALUE
                            && t != Integer.MIN_VALUE && p > 0 && t < 0;
                    if (p == Integer.MIN_VALUE || t == Integer.MIN_VALUE
                            || ((t < 0 || (p < 0 && t <= 0)) && !shrink && !toughPump)
                            || (p == 0 && t == 0 && kws.isEmpty())) {
                        continue;
                    }
                    int limit = Math.min(99, activationsLeft(sa));
                    if (toughPump) {
                        // never so many that it dies of its own pumps: the toughness left after them stays above 0
                        limit = Math.min(limit, (host.getNetToughness() - host.getDamage() - 1) / -t);
                        TOUGH_PUMP_ENTRIES.incrementAndGet();
                    }
                    if (taps || sacs || api == ApiType.Animate) {
                        limit = Math.min(limit, 1);                // an animation sets the creature once
                    }
                    if (limit <= 0) {
                        continue;
                    }
                    if (p == 0 && t == 0) {
                        limit = 1;                                 // a keyword granted twice is granted once
                    }
                    final String d = sa.getParam("Defined");
                    final boolean self = !sa.usesTargeting() && (d == null || "Self".equals(d));
                    final boolean attach = !sa.usesTargeting() && ("Enchanted".equals(d) || "Equipped".equals(d));
                    if (!self && !attach && !sa.usesTargeting()) {
                        continue;                                  // pumps some other defined set: not modelled
                    }
                    out.add(withX(x, new Entry(sa, host, PUMP, p, t, cost, limit, false, self, kws, attach, Payoff.NONE, taps,
                            sacs, sacType)));
                } catch (RuntimeException ignored) {
                    Failures.fail("CombatTricks.catalogue.ability", ignored);
                    // an ability this cannot read is not modelled
                }
            }
        }
        for (Card c : who.getCardsIn(ZoneType.Graveyard)) {
            graveEntriesInto(who, c, out);                 // a graveyard is public: read for either seat
        }
        if (!hand) {
            return out;
        }
        for (Card c : who.getCardsIn(ZoneType.Hand)) {
            handEntriesInto(who, c, out);
        }
        return out;
    }

    /**
     * The catalogue entries of one card held in {@code who}'s hand: an instant or flash spell that pumps, shrinks,
     * destroys, damages, exiles, edicts, fogs, regenerates, protects, redirects, counters, or is cast for what it
     * triggers. The per-card half of {@link #catalogue}'s hand loop, also run on a template of a card the opponent may
     * hold ({@link #hiddenCandidates}), so a hidden trick is read exactly as one in hand.
     */
    static void handEntriesInto(Player who, Card c, List<Entry> out) {
        handEntriesInto(who, c, out, false);
    }

    /**
     * {@link #handEntriesInto}; with {@code bounce}, also a spell returning one target creature to its owner's hand
     * ({@link #BOUNCE}, after blocks). *** ONLY THE HIDDEN READ ASKS FOR IT. *** Our own catalogue never has, so turning
     * it on there changes how our pilot plays its hand, which is a decision of its own.
     */
    static void handEntriesInto(Player who, Card c, List<Entry> out, boolean bounce) {
        bloodrushInto(who, c, out);                        // a pump played from hand, on a card that is no instant
        spellEntriesInto(who, c, out, bounce, c.getSpells(), bounce && flashNow(c, who));
    }

    /**
     * Whether {@code who} may cast {@code c} as though it had flash now (spell mastery: Swift Reckoning with two instants
     * or sorceries in their graveyard), by Forge's own CastWithFlash statics, its own included.
     */
    static boolean flashNow(Card c, Player who) {
        try {
            for (SpellAbility sa : c.getSpells()) {
                if (sa.getActivatingPlayer() == null) {
                    sa.setActivatingPlayer(who);
                }
                if (forge.game.staticability.StaticAbilityCastWithFlash.anyWithFlash(sa, c, who)) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.flashNow", e);
        }
        return false;
    }

    /**
     * *** A FLASHBACK CAST IS A TRICK FROM THE GRAVEYARD. *** {@code who}'s instant in its graveyard, read as
     * {@link #handEntriesInto} reads one in hand, through the cast Forge itself would offer
     * (GameActionUtil.getAlternativeCosts: the flashback cost, the card exiled after). It spends no card from hand
     * ({@link #notFromHand}): the trick charge and the hand count leave it alone. A graveyard is public, so both seats'
     * are read.
     */
    static void graveEntriesInto(Player who, Card c, List<Entry> out) {
        if (!c.isInZone(ZoneType.Graveyard)) {
            return;
        }
        final List<SpellAbility> fb = new ArrayList<>();
        try {
            for (SpellAbility sa : c.getSpells()) {
                for (SpellAbility alt : forge.game.GameActionUtil.getAlternativeCosts(sa, who, false)) {
                    if (alt.isFlashback()) {
                        alt.setActivatingPlayer(who);
                        fb.add(alt);
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.graveEntries", e);
            return;
        }
        if (fb.isEmpty()) {
            return;
        }
        final int before = out.size();
        spellEntriesInto(who, c, out, false, fb);
        for (int i = before; i < out.size(); i++) {
            out.set(i, notFromHand(out.get(i)));
        }
    }

    /** {@code e}, spending no card from hand (a flashback cast). */
    private static Entry notFromHand(Entry e) {
        return new Entry(e.sa(), e.host(), e.kind(), e.p(), e.t(), e.cost(), e.max(), false, e.self(), e.kws(),
                e.attach(), e.payoff(), e.tapsHost(), e.sacsHost(), e.sacType(), e.x(), e.mode(), e.etb());
    }

    static final java.util.concurrent.atomic.AtomicLong ETB_TRICKS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** A HOST THAT SACRIFICES ITSELF DEALS ITS OWN POWER. *** (Heartfire Immolator: {R}, sacrifice it, damage equal to
     * its power.) The damage of {@code sa} when its NumDmg is the sacrificed card's power and its cost sacrifices its
     * own host: the host's power on the board as it is. Before the cast nothing has been sacrificed, so Forge's own
     * amount reads 0 there. Null for any other ability. ONE reading, for the trick catalogue and the candidate features.
     */
    static Integer selfSacrificePower(SpellAbility sa) {
        if (sa == null || sa.getHostCard() == null || sa.getPayCosts() == null
                || !"Sacrificed$CardPower".equals(sa.getSVar(String.valueOf(sa.getParam("NumDmg"))))) {
            return null;
        }
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostSacrifice && part.payCostFromSource()) {
                return Math.max(0, sa.getHostCard().getNetPower());
            }
        }
        return null;
    }

    /**
     * *** A FLASH PERMANENT IS A TRICK BY WHAT IT DOES AS IT ENTERS. *** (Celestial Armor: when it enters, attach it to
     * target creature you control, which gains hexproof and indestructible until end of turn; equipped, it gets +2/+0
     * and flying.) Its spell does nothing a combat reads, so the spell reader leaves it out; read here instead as a pump
     * of one creature of ours: the enters trigger's targeting link (an Attach or a Pump at a creature its caster
     * controls), the pumps of that link and the links after it that name the same target, and, when the link attaches
     * the card, the static the card gives what it is attached to. Aimed through that link ({@link Entry#etb}); the
     * cast's own cost. Null when the trigger is anything else, so the card stays as it was.
     */
    static Entry etbEntry(Player who, Card c, Iterable<SpellAbility> spells) {
        if (c.isInstant() || c.isSorcery()) {
            return null;
        }
        try {
            SpellAbility cast = null;
            for (SpellAbility sa : spells) {
                if (sa.isSpell() && !sa.usesTargeting() && (sa.getPayCosts() == null || sa.getPayCosts().isOnlyManaCost())) {
                    cast = sa;
                    break;
                }
            }
            if (cast == null) {
                return null;
            }
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                if (t.getMode() != forge.game.trigger.TriggerType.ChangesZone
                        || !"Battlefield".equals(t.getParam("Destination")) || !"Card.Self".equals(t.getParam("ValidCard"))
                        || t.hasParam("OptionalDecider") || t.hasParam("CheckSVar") || t.hasParam("IsPresent")) {
                    continue;
                }
                final SpellAbility ex = t.ensureAbility();
                if (ex == null || !ex.usesTargeting()) {
                    continue;
                }
                final String vt = String.valueOf(ex.getParam("ValidTgts"));
                if (!vt.startsWith("Creature") || !vt.contains("YouCtrl")
                        || (ex.getApi() != ApiType.Attach && ex.getApi() != ApiType.Pump)) {
                    continue;
                }
                int p = 0;
                int tt = 0;
                final List<String> kws = new ArrayList<>();
                boolean readable = true;
                for (SpellAbility x = ex; x != null; x = x.getSubAbility()) {
                    if (x == ex && x.getApi() == ApiType.Attach) {
                        continue;
                    }
                    final String def = x.getParam("Defined");
                    final boolean same = x == ex || "Targeted".equals(def) || "ParentTarget".equals(def);
                    if (x.getApi() != ApiType.Pump || !same || x.usesTargeting()) {
                        readable = false;                      // a later link this does not read: the card stays out
                        break;
                    }
                    final int a = num(x, "NumAtt", -1);
                    final int d = num(x, "NumDef", -1);
                    if (a == Integer.MIN_VALUE || d == Integer.MIN_VALUE) {
                        readable = false;
                        break;
                    }
                    p += a;
                    tt += d;
                    for (String k : combatKws(x)) {
                        if (!kws.contains(k)) {
                            kws.add(k);
                        }
                    }
                }
                if (!readable) {
                    continue;
                }
                if (ex.getApi() == ApiType.Attach) {
                    for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
                        final String aff = String.valueOf(st.getParam("Affected"));
                        if (!st.checkMode(forge.game.staticability.StaticAbilityMode.Continuous)
                                || !(aff.contains("EquippedBy") || aff.contains("EnchantedBy"))) {
                            continue;
                        }
                        try {
                            p += st.hasParam("AddPower") ? Integer.parseInt(st.getParam("AddPower").replace("+", "").trim()) : 0;
                            tt += st.hasParam("AddToughness")
                                    ? Integer.parseInt(st.getParam("AddToughness").replace("+", "").trim()) : 0;
                        } catch (NumberFormatException e) {
                            readable = false;                  // a variable bonus: not read
                            break;
                        }
                        for (String k : String.valueOf(st.getParam("AddKeyword")).split("&")) {
                            for (String ck : java.util.stream.Stream.concat(COMBAT_KW.stream(), TARGETING_KW.stream())
                                    .toList()) {
                                if (k.trim().equalsIgnoreCase(ck) && !kws.contains(ck)) {
                                    kws.add(ck);
                                }
                            }
                        }
                    }
                }
                if (!readable || p < 0 || tt < 0 || (p == 0 && tt == 0 && kws.isEmpty())) {
                    continue;
                }
                final int[] cost = dueCost(cast, who);
                if (cost == null) {
                    return null;
                }
                ex.setActivatingPlayer(who);
                return new Entry(cast, c, PUMP, p, tt, cost, 1, true, false, kws, false, Payoff.NONE, false, false, null, -1,
                        null, ex);
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.etbEntry", e);
        }
        return null;
    }

    /**
     * *** A PUMP THAT DOUBLES IS READ PER TARGET. *** "Double target creature's power" (Bulk Up: NumAtt$ Double) adds
     * the target's power, as Forge's PumpEffect reads it at resolution (Triple adds twice that); its entry carries 0, and
     * {@link #multiplied} sets each target's amount when it is aimed. Read on the board as it is: a pump earlier in the
     * same set on the same creature is not doubled.
     */
    static boolean multiplies(SpellAbility sa, String param) {
        final String v = sa == null ? null : sa.getParam(param);
        return "Double".equals(v) || "Triple".equals(v);
    }

    /** {@code base} plus what a doubling {@code param} ({@link #multiplies}) of {@code link} adds to {@code c}. */
    static int multiplied(SpellAbility link, String param, Card c, int base) {
        if (!multiplies(link, param)) {
            return base;
        }
        final int stat = "NumAtt".equals(param) ? c.getNetPower() : c.getNetToughness();
        return base + Math.max(0, stat) * ("Triple".equals(link.getParam(param)) ? 2 : 1);
    }

    /** The entries of {@code c}'s instant-speed {@code spells} as cast by {@code who} ({@link #handEntriesInto}). */
    private static void spellEntriesInto(Player who, Card c, List<Entry> out, boolean bounce,
                                         Iterable<SpellAbility> spells) {
        spellEntriesInto(who, c, out, bounce, spells, false);
    }

    /** {@link #spellEntriesInto}; with {@code flashed}, a card castable as though it had flash now ({@link #flashNow}). */
    private static void spellEntriesInto(Player who, Card c, List<Entry> out, boolean bounce,
                                         Iterable<SpellAbility> spells, boolean flashed) {
        if (!c.isInstant() && !c.hasKeyword(Keyword.FLASH) && !(c.isSplitCard()) && !flashed) {
            return;
        }
        final Payoff pay = castPayoff(who, c);
        final int before = out.size();
        for (SpellAbility sa : withKickers(spells)) {
            final int atSpell = out.size();
            try {
                if (c.isSplitCard() && !instantHalf(c, sa)) {
                    continue;                                  // a sorcery half of a split card
                }
                // an extra cost that sacrifices one other permanent (Collateral Damage): its fodder is
                // chosen as a board ability's is (fodder); anything else past mana leaves the spell out
                final String sacFor = sa.getPayCosts() != null && !sa.getPayCosts().isOnlyManaCost()
                        && boardCost(sa) == SACO ? sacOtherType(sa) : null;
                if (sa.getPayCosts() != null && !sa.getPayCosts().isOnlyManaCost() && sacFor == null) {
                    continue;
                }
                final int x = trickX(sa, who);
                final int[] cost = dueCost(sa, who, x);
                if (cost == null) {
                    continue;
                }
                final ApiType api = sa.getApi();
                if (bounce && recallsAttackers(sa)) {
                    out.add(new Entry(sa, c, RECALL, 0, 0, cost, 1, true, false, List.of(), false));
                    continue;
                }
                if (exilesTargeted(sa)) {
                    out.add(withX(x, new Entry(sa, c, EXILE, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.Pump && sa.usesTargeting()) {
                    final boolean dbl = multiplies(sa, "NumAtt") || multiplies(sa, "NumDef");
                    final int p = multiplies(sa, "NumAtt") ? 0 : num(sa, "NumAtt", x);
                    final int t = multiplies(sa, "NumDef") ? 0 : num(sa, "NumDef", x);
                    final List<String> kws = combatKws(sa);
                    if (p != Integer.MIN_VALUE && t != Integer.MIN_VALUE && p >= 0 && t >= 0
                            && (p > 0 || t > 0 || dbl || !kws.isEmpty() || (targetShield(sa) > 0))) {
                        out.add(withX(x, new Entry(sa, c, PUMP, p, t, cost, 1, true, false, kws, false)));
                    } else if (p != Integer.MIN_VALUE && t != Integer.MIN_VALUE && kws.isEmpty() && hostile(PUMP, p, t)
                            && sa.getSubAbility() == null) {
                        // a shrink of THEIR creature (Hydrosurge's -5/-0, Disorient's -7/-0): aimed at the other side
                        out.add(withX(x, new Entry(sa, c, PUMP, p, t, cost, 1, true, false, kws, false)));
                    }
                } else if (api == ApiType.Regenerate && sa.usesTargeting() && sa.getSubAbility() == null) {
                    out.add(withX(x, new Entry(sa, c, REGEN, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.PumpAll || (api == ApiType.Effect && !sa.usesTargeting())) {
                    final Payoff m = massEffect(sa, who);
                    if (!m.isEmpty()) {
                        out.add(withX(x, new Entry(sa, c, MASS, 0, 0, cost, 1, true, false, List.of(), false, m)));
                    }
                } else if (api == ApiType.Charm) {
                    for (forge.game.spellability.AbilitySub mode
                            : forge.game.ability.effects.CharmEffect.makePossibleOptions(sa)) {
                        final Payoff m = mode.usesTargeting() ? Payoff.NONE : massEffect(mode, who);
                        if (!m.isEmpty()) {
                            out.add(new Entry(sa, c, MASS, 0, 0, cost, 1, true, false, List.of(), false, m, false,
                                    false, null, x, mode));
                        } else if (mode.usesTargeting()) {
                            wideLinkInto(who, c, sa, mode, mode, cost, x, out);   // a charm's targeted mode
                        }
                    }
                } else if (api == ApiType.Protection && sa.usesTargeting()) {
                    for (List<String> pk : protectionKws(sa, who)) {
                        out.add(withX(x, new Entry(sa, c, PUMP, 0, 0, cost, 1, true, false, pk, false)));
                    }
                } else if (api == ApiType.Destroy && sa.usesTargeting()) {
                    out.add(withX(x, new Entry(sa, c, DESTROY, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.ChangeZone && leavesPlay(sa) >= 0) {
                    out.add(withX(x, new Entry(sa, c, EXILE, leavesPlay(sa), 0, cost, 1, true, false, List.of(), false)));
                } else if (bounce && api == ApiType.ChangeZone && bouncesOne(sa)) {
                    out.add(withX(x, new Entry(sa, c, BOUNCE, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.Sacrifice && isEdict(sa)) {
                    out.add(withX(x, new Entry(sa, c, EDICT, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.DealDamage && sa.usesTargeting()) {
                    final int n = num(sa, "NumDmg", x);
                    if (n > 0) {
                        out.add(withX(x, new Entry(sa, c, DAMAGE, 0, n, cost, 1, true, false, List.of(), false)));
                    }
                } else if (api == ApiType.Fog) {
                    out.add(withX(x, new Entry(sa, c, FOG, 0, 0, cost, 1, true, false, List.of(), false)));
                } else if (api == ApiType.ChooseSource) {
                    final int n = redirectAmount(sa);
                    if (n > 0) {
                        out.add(withX(x, new Entry(sa, c, REDIRECT, 0, n, cost, 1, true, false, List.of(), false)));
                    }
                } else if (api == ApiType.Counter && sa.usesTargeting()) {
                    out.add(withX(x, new Entry(sa, c, COUNTER, 0, 0, cost, 1, true, false, List.of(), false)));
                }
                if (out.size() == atSpell && api != ApiType.Charm) {
                    wideLinkInto(who, c, sa, targetingLink(sa), null, cost, x, true, false, false, sacFor, out);   // left out above
                }
                if (sacFor != null) {
                    for (int i = atSpell; i < out.size(); i++) {
                        final Entry e = out.get(i);
                        out.set(i, new Entry(e.sa(), e.host(), e.kind(), e.p(), e.t(), e.cost(), e.max(), e.fromHand(),
                                e.self(), e.kws(), e.attach(), e.payoff(), false, false, sacFor, e.x(), e.mode()));
                    }
                }
            } catch (RuntimeException ignored) {
                Failures.fail("CombatTricks.catalogue.spell", ignored);
                // a spell this cannot read is not modelled
            }
        }
        if (out.size() == before) {
            final Entry etb = etbEntry(who, c, spells);
            if (etb != null) {
                out.add(etb);
                ETB_TRICKS.incrementAndGet();
            }
        }
        if (!pay.isEmpty()) {
            for (int i = before; i < out.size(); i++) {
                final Entry e = out.get(i);
                // the mode stays with the entry: dropped, a modal trick with a cast payoff was played
                // on the copy with no mode at all
                out.set(i, new Entry(e.sa(), e.host(), e.kind(), e.p(), e.t(), e.cost(), e.max(), e.fromHand(),
                        e.self(), e.kws(), e.attach(), pay, e.tapsHost(), e.sacsHost(), e.sacType(), e.x(),
                        e.mode(), e.etb()));
            }
            if (out.size() == before) {
                // nothing it does reaches the combat: cast for its triggers alone, a spell with no target to choose
                for (SpellAbility sa : c.getSpells()) {
                    try {
                        if (sa.usesTargeting() || (sa.getPayCosts() != null && !sa.getPayCosts().isOnlyManaCost())) {
                            continue;
                        }
                        if (!offBoard(sa)) {
                            CAST_EFFECT_UNREAD.add(c.getName());
                            continue;
                        }
                        final int[] cost = dueCost(sa, who);
                        if (cost != null) {
                            out.add(new Entry(sa, c, CAST, 0, 0, cost, 1, true, false, List.of(), false, pay));
                            break;
                        }
                    } catch (RuntimeException ignored) {
                        Failures.fail("CombatTricks.catalogue.cast", ignored);
                        // not modelled
                    }
                }
            }
        }
    }

    /** A trick the opponent may hold in hand: its entry on a template they own, and its expected unseen copies. */
    record Hidden(Entry entry, String name, double expected) {}

    /** Whether {@code opp}'s untapped sources pay {@code sa} at its target-reduced cost ({@link #reducedForTarget}). */
    private static Boolean reducedPays(SpellAbility sa, Player opp) {
        final ManaCost due = reducedForTarget(sa, ManaPlans.manaDue(sa, opp));
        if (due == null) {
            return null;
        }
        return ManaPlans.maxRepeatsOn(sa, due, opp, 1, ManaPlans.payableSources(opp), Set.of()) >= 1;
    }

    /**
     * *** KINDS A HIDDEN TRICK IS READ AS: ONLY WHAT CAN WIN THEM MORE THAN THE CARD IT COSTS. *** A pump with which
     * their attacker both survives and kills, and removal (destroy, damage, exile, edict, bounce) that breaks a double
     * block into a two-for-one; a mass pump or a redirect only through the same test, per cell. Fogs and regeneration are
     * not read: each spends a card to undo one combat, which we take. Whether a kind matters to a given block is decided
     * per (trick, plan) by the save-and-kill test, not here.
     */
    static boolean readable(int kind) {
        return kind == PUMP || kind == DESTROY || kind == DAMAGE || kind == EXILE || kind == EDICT || kind == BOUNCE
                || kind == MASS || kind == REDIRECT || kind == RECALL;
    }

    static final java.util.concurrent.atomic.AtomicLong HIDDEN_UNMODELLED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** THE TRICKS {@code opp} COULD CAST NOW FROM A HAND WE CANNOT SEE. *** Every card of their estimate
     * ({@code unseen}: expected unseen copies by name, OppEstimate.unseenExpected) with copies left, read on a template
     * they own ({@link CardTemplates#of}) by {@link #handEntriesInto}, kept when it changes a combat after blocks and
     * the mana planner pays it from their untapped sources now (ManaPlans.hasPlan: colours, cost raises). A cost the
     * planner does not model is not a candidate, and is counted ({@link #HIDDEN_UNMODELLED}).
     */
    static List<Hidden> hiddenCandidates(Player opp, Map<String, Double> unseen) {
        return hiddenCandidates(opp, unseen, null);
    }

    /**
     * {@link #hiddenCandidates}, counting where each name drops out into {@code funnel} when given (8 counts: names
     * with copies, templates built, instant or flash, entries, combat kinds, payment unmodelled, unpaid, paid).
     */
    static List<Hidden> hiddenCandidates(Player opp, Map<String, Double> unseen, int[] funnel) {
        final int[] f = funnel != null ? funnel : new int[8];
        final List<Hidden> out = new ArrayList<>();
        if (opp == null || unseen == null) {
            return out;
        }
        for (Map.Entry<String, Double> e : unseen.entrySet()) {
            if (e.getValue() == null || e.getValue() <= 1e-9) {
                continue;
            }
            f[0]++;
            final Card t = CardTemplates.of(e.getKey(), opp);
            if (t == null) {
                continue;
            }
            f[1]++;
            if (t.isLand() || (!t.isInstant() && !t.hasKeyword(Keyword.FLASH) && !flashNow(t, opp))) {
                continue;
            }
            f[2]++;
            final List<Entry> es = new ArrayList<>();
            handEntriesInto(opp, t, es, true);
            f[3] += es.size();
            for (Entry en : es) {
                if (!readable(en.kind())) {
                    continue;
                }
                f[4]++;
                en.sa().setActivatingPlayer(opp);
                final TargetReduction red = targetReduction(t);
                final Boolean pays = red == null ? ManaPlans.hasPlan(en.sa(), opp)
                        : reducedPays(en.sa(), opp);
                if (pays == null) {
                    HIDDEN_UNMODELLED.incrementAndGet();
                    f[5]++;
                    continue;
                }
                if (pays) {
                    f[7]++;
                    out.add(new Hidden(en, e.getKey(), e.getValue()));
                } else {
                    f[6]++;
                }
            }
        }
        return out;
    }

    /**
     * The chance a hand of {@code hand} cards drawn from {@code unseen} holds at least one of {@code expected} copies:
     * each copy is in the hand with probability hand / unseen, independently.
     */
    static double heldChance(double expected, int hand, int unseen) {
        if (unseen <= 0 || hand <= 0 || expected <= 0) {
            return 0.0;
        }
        final double q = Math.min(1.0, hand / (double) unseen);
        return 1.0 - Math.pow(1.0 - q, expected);
    }

    /**
     * The chance trick reading weighs a hidden trick by: {@link #heldChance} recalibrated against the hands our own pilot
     * really held at its block decisions (tools/opp_deck_estimate --trick-odds on -Daz.trace=trickreaddiag), as
     * logit P = READ_A + READ_B * logit(heldChance).
     *
     * <p>*** TWO NUMBERS, NOT A SCALE ON THE COPIES. *** The raw chance is too low on average (a hand keeps its tricks
     * longer than a uniform draw from the unseen cards) AND too spread out (the estimate tells one trick from another more
     * sharply than the hands bear out), so a scale alone fixes the mean and leaves both tails wrong. Fitted on our pilot,
     * not Forge: reading is played and measured against our own pilot, and the two hold tricks at different rates. The
     * trickreaddiag trace keeps logging the RAW chance, so a refit never compounds on this one.
     */
    static double readChance(double expected, int hand, int unseen) {
        final double p = heldChance(expected, hand, unseen);
        if (p <= 0.0) {
            return 0.0;
        }
        final double x = Math.log(Math.min(p, 1.0 - 1e-9) / (1.0 - Math.min(p, 1.0 - 1e-9)));
        return 1.0 / (1.0 + Math.exp(-(READ_A + READ_B * x)));
    }

    /** {@link #readChance}'s recalibration: its intercept and slope on the logit of the raw chance. */
    static final double READ_A = -0.868;
    static final double READ_B = 0.499;

    /**
     * The opponent's action on the stack as a committed template -- a pump or -N/-N (+1/+1 counters as a pump), damage,
     * destroy or fog, with its target -- or null when it is none of those (the policy answers it).
     */
    static Tpl fromStack(SpellAbility sa) {
        if (sa == null) {
            return null;
        }
        try {
            final ApiType api = sa.getApi();
            final Card host = sa.getHostCard();
            Card target = sa.usesTargeting() ? sa.getTargetCard() : null;
            if (api == ApiType.Pump || (api == ApiType.PutCounter && "P1P1".equals(sa.getParam("CounterType")))) {
                int p;
                int t;
                if (api == ApiType.Pump) {
                    p = num(sa, "NumAtt");
                    t = num(sa, "NumDef");
                } else {
                    p = sa.hasParam("CounterNum") ? num(sa, "CounterNum") : 1;
                    t = p;
                }
                final List<String> kws = api == ApiType.Pump ? combatKws(sa) : List.of();
                if (p == Integer.MIN_VALUE || t == Integer.MIN_VALUE || (p == 0 && t == 0 && kws.isEmpty())) {
                    return null;
                }
                if (!sa.usesTargeting()) {
                    final String d = sa.getParam("Defined");
                    target = d == null || "Self".equals(d) ? host
                            : "Enchanted".equals(d) || "Equipped".equals(d) ? attachedTo(host) : null;
                }
                return target == null ? null : new Tpl(sa, host, target, PUMP, p, t, new int[6], 1, false, kws);
            }
            if (api == ApiType.Regenerate) {
                if (!sa.usesTargeting()) {
                    final String d = sa.getParam("Defined");
                    target = d == null || "Self".equals(d) ? host
                            : "Enchanted".equals(d) || "Equipped".equals(d) ? attachedTo(host) : null;
                }
                return target == null ? null : new Tpl(sa, host, target, REGEN, 0, 0, new int[6], 1, false);
            }
            if (api == ApiType.DealDamage) {
                final int n = num(sa, "NumDmg");
                return n <= 0 || target == null ? null : new Tpl(sa, host, target, DAMAGE, 0, n, new int[6], 1, false);
            }
            if (api == ApiType.Destroy) {
                return target == null ? null : new Tpl(sa, host, target, DESTROY, 0, 0, new int[6], 1, false);
            }
            if (api == ApiType.ChangeZone && leavesPlay(sa) >= 0) {
                return target == null ? null : new Tpl(sa, host, target, EXILE, leavesPlay(sa), 0, new int[6], 1, false);
            }
            if (api == ApiType.Fog) {
                return new Tpl(sa, host, null, FOG, 0, 0, new int[6], 1, false);
            }
        } catch (RuntimeException ignored) {
            Failures.fail("CombatTricks.fromStack", ignored);
            // not readable: not modelled
        }
        return null;
    }



    /**
     * *** A COST WITH CHOICE PIPS IS PAID BY THE PLANNER; THIS IS ONLY ITS FLOOR. *** (Dismember's {B/P}, Gut Shot's
     * {R/P}, Pit Fight's {R/G}, a {2/W}.) Each such pip has more than one payment -- a Phyrexian pip its colour or 2 life,
     * a hybrid pip either colour, a {2/X} two generic or X -- and which is the planner's choice: the trick's payment is
     * the judge's plan (ExternalController.rankFor, ManaPlans), a plan's life comes off the caster in the combat model
     * (CombatSolver, Commitment.lifeToPay), and the copy pays the same way (RolloutController.payManaCost). This cost
     * vector is only the mana the cost needs whatever the choices -- the generic and the plain coloured pips, a hybrid pip
     * as one generic, a Phyrexian pip as none -- the floor the quick set checks (combo, payHosts) compare with the
     * sources, the plan deciding from there.
     */
    private static int[] manaFloor(ManaCost mc) {
        final int[] c = new int[6];
        c[0] = mc.getGenericCost();
        for (ManaCostShard sh : mc) {
            if (sh.isGeneric() || sh.isPhyrexian()) {
                continue;                                      // in the generic cost already, or payable with life
            }
            final int k = !sh.isMonoColor() || sh.isOr2Generic() ? -1 : sh.isWhite() ? 0 : sh.isBlue() ? 1
                    : sh.isBlack() ? 2 : sh.isRed() ? 3 : sh.isGreen() ? 4 : -1;
            if (k < 0) {
                c[0]++;                                        // a hybrid or {2/X} pip: one mana of some kind
            } else {
                c[k + 1]++;
            }
        }
        return c;
    }

    /** Life the planner's Phyrexian choices and life costs took off casters in the combat model. */
    static final java.util.concurrent.atomic.AtomicLong LIFE_PAID = new java.util.concurrent.atomic.AtomicLong();

    /** The life {@code sa}'s cost itself pays (CostPayLife: Thrull Parasite's 2); 0 for none. */
    static int lifeCost(SpellAbility sa) {
        if (sa == null || sa.getPayCosts() == null) {
            return 0;
        }
        int n = 0;
        for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
            if (part instanceof forge.game.cost.CostPayLife) {
                final Integer a = part.convertAmount();
                n += a == null ? 0 : a;
            }
        }
        return n;
    }

    /**
     * *** A SPELL THAT MARKS ITS TARGETS AND EXILES THEM IN ITS NEXT LINK IS AN EXILE. *** (Silence the Believers:
     * "exile any number of target creatures", scripted as a Pump with no amounts that remembers its targets, then a
     * ChangeZoneAll of the remembered cards to exile.) Its targeted link changes nothing by itself, so every pattern that
     * reads that link alone left it out, and a creature it could exile was never answered by it in combat. Aimed at one
     * creature it is that creature's removal at its base cost; more targets cost more (Strive) and are not modelled.
     */
    static boolean exilesTargeted(SpellAbility sa) {
        if (sa == null || !sa.usesTargeting() || sa.getApi() != ApiType.Pump || sa.getMinTargets() > 1
                || sa.hasParam("NumAtt") || sa.hasParam("NumDef") || sa.hasParam("KW")
                || sa.getTargetRestrictions() == null) {
            return false;
        }
        for (final String v : sa.getTargetRestrictions().getValidTgts()) {
            if (v == null || !v.startsWith("Creature")) {
                return false;
            }
        }
        final SpellAbility sub = sa.getSubAbility();
        if (sub == null || sub.getApi() != ApiType.ChangeZoneAll || !"Exile".equals(sub.getParam("Destination"))
                || !String.valueOf(sub.getParam("Origin")).contains("Battlefield")) {
            return false;
        }
        final String ct = String.valueOf(sub.getParam("ChangeType"));
        if (!(ct.contains("Targeted") || (ct.contains("IsRemembered") && sa.hasParam("RememberTargets")))) {
            return false;
        }
        for (SpellAbility x = sub.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() != ApiType.Cleanup) {
                return false;                                  // more than the exile: not this shape
            }
        }
        return true;
    }

    /**
     * Does a blink of {@code sa} bring its creature back tapped? Its chain's delayed return says so (Mystifying Maze:
     * "Tapped$ True" on the ChangeZone its delayed trigger executes); a self-blink's return does not, so it comes back
     * untapped as the combat model has always had it.
     */
    static boolean blinkReturnsTapped(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.DelayedTrigger && x.hasParam("Execute")) {
                final String ex = x.getSVar(x.getParam("Execute"));
                if (ex != null && ex.contains("Tapped$ True")) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Can {@code link} aim at a creature: every valid-target word is a creature, or a permanent, which includes one. */
    private static boolean aimsAtCreatures(SpellAbility link) {
        if (link.getTargetRestrictions() == null) {
            return false;
        }
        for (final String v : link.getTargetRestrictions().getValidTgts()) {
            if (v == null || !(v.startsWith("Creature") || v.startsWith("Permanent"))) {
                return false;
            }
        }
        return true;
    }

    /**
     * {@link #leavesPlay} with the wide trick shapes: the target may be any nonland permanent as well as a creature (Utter End,
     * an Azorius Charm's library mode), since a creature is one of them and Forge's targeting check picks the
     * creatures; -1 where {@link #leavesPlay} already answers, or for anything else.
     */
    static int leavesPlayWide(SpellAbility sa) {
        if (leavesPlay(sa) >= 0 || !sa.usesTargeting() || sa.getMinTargets() > 1 || sa.getMaxTargets() < 1
                || !"Battlefield".equals(sa.getParam("Origin")) || !aimsAtCreatures(sa)) {
            return -1;
        }
        final String d = sa.getParam("Destination");
        return "Exile".equals(d) ? 0 : "Library".equals(d) ? 1 : -1;
    }

    /** {@link #bouncesOne} with the wide trick shapes: one target that may be any nonland permanent (Disperse, Into the Roil). */
    static boolean bouncesWide(SpellAbility sa) {
        return (bouncesOne(sa) || (sa.usesTargeting() && sa.getMinTargets() <= 1 && sa.getMaxTargets() >= 1
                && "Battlefield".equals(sa.getParam("Origin")) && "Hand".equals(sa.getParam("Destination"))
                && aimsAtCreatures(sa)));
    }

    /**
     * *** A LINK AFTER THE EFFECT THAT DOES NOT TOUCH THIS COMBAT IS NO REASON TO LEAVE A TRICK OUT. *** (Vapor Snag's
     * life loss, Ulcerate's, Voyage's End's scry, a kicked Into the Roil's draw, Virulent Wound's delayed poison, a tap
     * after blocks, the remembered-card cleanup, Bake into a Pie's Food: a token that is no creature, read from the
     * token's own script, so a creature token -- a blocker, an attacker -- is never waved through.) Every later link of
     * {@code sub}'s chain is one of those. Bile Blight's
     * -3/-3 to the other creatures of the target's name is allowed too: it is not ignored but modelled, on every creature
     * of that name (boosts, sameNamePump).
     */
    /**
     * {@link #harmlessAfter} before attackers ({@link #preCombat}): its same-name shrink is not, because there it kills
     * creatures (Bile Blight's others) the pre-combat overlay would not show leaving, nor a tap, which there keeps a
     * creature from blocking.
     */
    static boolean harmlessBefore(SpellAbility sub) {
        for (SpellAbility x = sub; x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.PumpAll || x.getApi() == ApiType.Tap) {
                return false;               // a tap before attackers keeps a creature from blocking: more than nothing
            }
        }
        return harmlessAfter(sub);
    }

    static boolean harmlessAfter(SpellAbility sub) {
        for (SpellAbility x = sub; x != null; x = x.getSubAbility()) {
            final ApiType a = x.getApi();
            final boolean sameName = a == ApiType.PumpAll && String.valueOf(x.getParam("ValidCards")).contains("sameName");
            if (!(a == ApiType.LoseLife || a == ApiType.GainLife || a == ApiType.Scry || a == ApiType.Surveil
                    || a == ApiType.Draw || a == ApiType.Discard || a == ApiType.Cleanup || a == ApiType.DelayedTrigger
                    || a == ApiType.Poison
                    || a == ApiType.Tap || sameName || (a == ApiType.Token && onlyNoncreatureTokens(x)))) {
                return false;
            }
        }
        return true;
    }

    /** Per token script: is its token a creature (null: the script built no token). Card data, fixed per name. */
    private static final java.util.Map<String, Boolean> TOKEN_IS_CREATURE = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Does {@code x} make only tokens that are not creatures (Food, Treasure, Clue)? Each script's token is built as
     * Forge builds it (TokenInfo) on the search's own id counters (OwnIds: building it must not renumber the game) and
     * read for its types; a script that builds nothing, or a link with no script, is not waved through.
     */
    static boolean onlyNoncreatureTokens(SpellAbility x) {
        final String scripts = x.getParam("TokenScript");
        final forge.game.card.Card host = x.getHostCard();
        if (scripts == null || scripts.isEmpty() || host == null || host.getGame() == null) {
            return false;
        }
        final forge.game.player.Player owner = x.getActivatingPlayer() != null ? x.getActivatingPlayer()
                : host.getController();
        for (String script : scripts.split(",")) {
            final String sc = script.trim();
            Boolean creature = TOKEN_IS_CREATURE.get(sc);
            if (creature == null && !TOKEN_IS_CREATURE.containsKey(sc)) {
                final forge.game.card.Card proto = OwnIds.mint(host.getGame(),
                        () -> forge.game.card.token.TokenInfo.getProtoType(sc, x, owner));
                creature = proto == null ? null : proto.isCreature();
                if (creature != null) {
                    TOKEN_IS_CREATURE.put(sc, creature);
                }
            }
            if (creature == null || creature) {
                return false;
            }
        }
        return true;
    }

    /**
     * The card's own ability {@code sa} casts: for a kicked copy (a catalogue variant, {@link #withKickers}, or a live
     * option: LegalMoves enumerates each paid version as a fresh copy) the host's spell it copies, by api and
     * description; else {@code sa}. *** MATCH AND FIND BY THIS. *** A kicked copy has its own id and is in no card's
     * ability list: a live option is matched to the plan, and a copy's ability found, by this.
     */
    static SpellAbility baseOf(SpellAbility sa) {
        if (sa == null || kickerMask(sa) == 0 || sa.getHostCard() == null) {
            return sa;
        }
        for (SpellAbility x : sa.getHostCard().getSpells()) {
            if (x.getApi() == sa.getApi() && kickerMask(x) == 0
                    && String.valueOf(x.getDescription()).equals(String.valueOf(sa.getDescription()))) {
                return x;
            }
        }
        return sa;
    }

    /** Which kicker costs {@code sa} has paid: bit 0 Kicker1, bit 1 Kicker2. */
    static int kickerMask(SpellAbility sa) {
        return (sa.isOptionalCostPaid(forge.game.spellability.OptionalCost.Kicker1) ? 1 : 0)
                | (sa.isOptionalCostPaid(forge.game.spellability.OptionalCost.Kicker2) ? 2 : 0);
    }

    /**
     * Arcbond's shape: a targeted Effect remembering its target creature, whose one trigger -- when that
     * creature is dealt damage, once per damage event -- has it deal the amount to every other creature and every
     * player, and nothing else.
     */
    static boolean arcShape(SpellAbility link) {
        if (link == null || link.getApi() != ApiType.Effect || !link.usesTargeting() || link.getMaxTargets() != 1
                || link.getSubAbility() != null || !"Targeted".equals(link.getParam("RememberObjects"))
                || link.hasParam("StaticAbilities") || link.hasParam("ReplacementEffects")) {
            return false;
        }
        final String tr = link.getParam("Triggers");
        if (tr == null || tr.contains(",")) {
            return false;
        }
        final Map<String, String> t = forge.util.FileSection.parseToMap(link.getSVar(tr.trim()),
                forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
        if (t == null || !"DamageDoneOnce".equals(t.get("Mode")) || !"Card.IsRemembered".equals(t.get("ValidTarget"))
                || t.get("Execute") == null) {
            return false;
        }
        final Map<String, String> ex = forge.util.FileSection.parseToMap(link.getSVar(t.get("Execute")),
                forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
        return ex != null && "DamageAll".equals(ex.get("DB")) && "Creature.!IsRemembered".equals(ex.get("ValidCards"))
                && "Player".equals(ex.get("ValidPlayers")) && "Remembered".equals(ex.get("DamageSource"))
                && ex.get("SubAbility") == null && ex.get("NumDmg") != null
                && "TriggerCount$DamageAmount".equals(link.getSVar(ex.get("NumDmg")));
    }

    /** The parameters a {@link #GRANT_BOUNCE} Animate may carry: anything else changes the creature, and is not it. */
    private static final Set<String> GRANT_PARAMS = Set.of("SP", "AB", "Cost", "ValidTgts", "TgtPrompt", "Abilities",
            "SpellDescription", "StackDescription", "AILogic", "AITgts");

    /**
     * Retraction Helix's shape: an Animate of one target creature that only grants one ability, a tap
     * that returns one target nonland permanent to its owner's hand ({@link #tapBounce}). The granted ability's SVar
     * name, or null.
     */
    static String grantedTapBounce(SpellAbility link) {
        if (link == null || link.getApi() != ApiType.Animate || !link.usesTargeting()
                || link.getMaxTargets() != 1 || (link.getSubAbility() != null && !harmlessAfter(link.getSubAbility()))
                || !GRANT_PARAMS.containsAll(link.getMapParams().keySet())) {
            return null;
        }
        final String ab = link.getParam("Abilities");
        if (ab == null || ab.contains(",") || link.getHostCard() == null) {
            return null;
        }
        return tapBounce(granted(link, link.getHostCard(), ab.trim())) ? ab.trim() : null;
    }

    /**
     * The ability {@code link} grants, as Forge builds it on the creature it is granted to (AnimateEffectBase): a fresh
     * object each call. *** NEVER CACHED ACROSS CALLS. *** It reaches its creature and so its game; any static holding it
     * keeps that game alive. Its targets are checked directly ({@link #aim}), not through the solver's per-ability memo.
     */
    static SpellAbility granted(SpellAbility link, Card on, String svar) {
        return forge.game.ability.AbilityFactory.getAbility(on, svar, link);
    }

    /** "{T}: return target nonland permanent to its owner's hand", its cost the tap alone. */
    static boolean tapBounce(SpellAbility g) {
        return g != null && g.getApi() == ApiType.ChangeZone && g.getPayCosts() != null && g.getPayCosts().hasTapCost()
                && g.getPayCosts().getCostParts().size() == 1 && bouncesWide(g)
                && (g.getSubAbility() == null || harmlessAfter(g.getSubAbility()));
    }

    /** A cast's identity across copies of its ability: the card's own ability and the kicker paid. */
    static String castKey(SpellAbility sa) {
        return baseOf(sa).getId() + "/" + kickerMask(sa);
    }

    /** The kicker costs of a spell, as its cast offers them (Kicker1, Kicker2); empty without any. */
    static List<forge.game.spellability.OptionalCostValue> kickerCosts(SpellAbility sa) {
        final List<forge.game.spellability.OptionalCostValue> out = new ArrayList<>();
        for (forge.game.spellability.OptionalCostValue v : forge.game.GameActionUtil.getOptionalCostValues(sa)) {
            if (v.getType() == forge.game.spellability.OptionalCost.Kicker1
                    || v.getType() == forge.game.spellability.OptionalCost.Kicker2) {
                out.add(v);
            }
        }
        return out;
    }

    /**
     * {@code spells}, each followed by its kicked variants: one per non-empty set of its kicker costs,
     * the ability Forge casts when those are paid. The catalogue reads a variant as any spell, so its cost carries the
     * kicker and its amounts are read kicked (Vines of Vastwood's Count$Kicked.4.0: +4/+4).
     */
    static List<SpellAbility> withKickers(Iterable<SpellAbility> spells) {
        final List<SpellAbility> out = new ArrayList<>();
        for (SpellAbility sa : spells) {
            out.add(sa);
            try {
                final List<forge.game.spellability.OptionalCostValue> ks = kickerCosts(sa);
                for (int m = 1; m < (1 << ks.size()); m++) {
                    final List<forge.game.spellability.OptionalCostValue> pick = new ArrayList<>();
                    for (int i = 0; i < ks.size(); i++) {
                        if ((m & (1 << i)) != 0) {
                            pick.add(ks.get(i));
                        }
                    }
                    final SpellAbility kicked = forge.game.GameActionUtil.addOptionalCosts(sa, pick);
                    if (kicked != null && kicked != sa) {
                        out.add(kicked);
                    }
                }
            } catch (RuntimeException e) {
                Failures.fail("CombatTricks.catalogue.kicker", e);   // its kicked variants are not modelled
            }
        }
        return out;
    }

    /**
     * The ability a copy casts for the plan's {@code planned}: {@code csa} (the copy's own base), with the kicker costs
     * the planned variant paid added as Forge adds them; {@code csa} itself when the plan paid none.
     */
    static SpellAbility kickedOnCopy(SpellAbility csa, SpellAbility planned) {
        if (kickerMask(planned) == 0) {
            return csa;
        }
        final List<forge.game.spellability.OptionalCostValue> pick = new ArrayList<>();
        for (forge.game.spellability.OptionalCostValue v : kickerCosts(csa)) {
            if (planned.isOptionalCostPaid(v.getType())) {
                pick.add(v);
            }
        }
        if (pick.isEmpty()) {
            throw new IllegalStateException("the planned kicker is not offered on the copy: " + planned);
        }
        return forge.game.GameActionUtil.addOptionalCosts(csa, pick);
    }

    /**
     * The link of {@code sa} that takes the target: {@code sa} itself when it targets, else its first later link that
     * does (Wild Slash: an effect first, then the damage). Every pattern that aims, matches or plays a trick reads its
     * target there; for an ability that targets on its first link, as every one did before the wide trick shapes, it is
     * {@code sa}.
     */
    static SpellAbility targetingLink(SpellAbility sa) {
        if (sa == null || sa.usesTargeting()) {
            return sa;
        }
        for (SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                return x;
            }
        }
        return sa;
    }

    /**
     * *** A "WHEN YOU DO" TARGET IS THE SPELL'S TARGET. *** (Faebloom Trick: create two Faeries; when you do, tap target
     * creature an opponent controls.) The cast takes no target, so its option bundles none; the reflexive trigger's
     * ability takes it as the spell resolves, and what that ability does to its target is what the spell does to a
     * creature. That ability, when it is the one targeting part of {@code sa}'s chain; null otherwise (a chain with a
     * target of its own, or two reflexive triggers, is not read this way). Its target is staged like an enters
     * trigger's ({@link Tpl#etb}).
     */
    static SpellAbility reflexiveLink(SpellAbility sa) {
        SpellAbility found = null;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                return null;
            }
            if (x.getApi() == ApiType.ImmediateTrigger) {
                final SpellAbility ex = x.getAdditionalAbility("Execute");
                if (ex == null || !ex.usesTargeting() || found != null) {
                    return null;
                }
                found = ex;
            }
        }
        return found;
    }

    /**
     * The {power, toughness} a link of {@code sa}'s chain gives every OTHER creature with its target's name (Bile Blight:
     * "and all creatures with the same name as that creature get -3/-3"); null for none.
     */
    static int[] sameNamePump(SpellAbility sa) {
        for (SpellAbility x = sa == null ? null : sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.PumpAll && String.valueOf(x.getParam("ValidCards")).contains("sameName")) {
                final int p = num(x, "NumAtt");
                final int t = num(x, "NumDef");
                return p == Integer.MIN_VALUE || t == Integer.MIN_VALUE ? null : new int[]{p, t};
            }
        }
        return null;
    }

    /**
     * The keywords a link of {@code sa}'s chain grants the creatures its target was blocking (Ride Down: "creatures that
     * were blocked by that creature this combat gain trample"); null for none.
     */
    static List<String> kwsToBlockedBy(SpellAbility sa) {
        for (SpellAbility x = sa == null ? null : sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.PumpAll && String.valueOf(x.getParam("ValidCards")).contains("blockedByRemembered")
                    && x.hasParam("KW")) {
                return List.of(x.getParam("KW").split(" & "));
            }
        }
        return null;
    }

    /**
     * What a counter removal gives its own host per counter removed (Hex Parasite: "it gets +1/+0 for each counter
     * removed this way" -- a Pump of Defined Self by the count of the remembered removals); null for none.
     */
    static int[] selfPumpPerCounter(SpellAbility sa) {
        for (SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.getApi() == ApiType.Pump && "Self".equals(x.getParam("Defined"))) {
                final String a = String.valueOf(x.getParam("NumAtt")).replace("+", "");
                final String d = String.valueOf(x.getParam("NumDef")).replace("+", "");
                final boolean pa = !"null".equals(a) && String.valueOf(x.getSVar(a)).contains("Remembered");
                final boolean pd = !"null".equals(d) && String.valueOf(x.getSVar(d)).contains("Remembered");
                if (pa || pd) {
                    return new int[]{pa ? 1 : 0, pd ? 1 : 0};
                }
            }
        }
        return null;
    }

    /** A split card's half that is cast at instant speed (Far // Away's halves). */
    private static boolean instantHalf(Card c, SpellAbility sa) {
        try {
            return sa.getCardStateName() != null && c.getState(sa.getCardStateName()).getType().isInstant();
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.instantHalf", e);
            return false;
        }
    }

    /**
     * *** BLOODRUSH IS A PUMP FROM HAND. *** (Ghor-Clan Rampager: {R}{G}, discard it: target attacking creature gets
     * +4/+4 and trample.) An activated ability played from hand whose cost is mana and discarding the card itself, so it
     * spends the card as a spell from hand does; the creature card itself is no instant, which is why the hand loop never
     * read it.
     */
    private static void bloodrushInto(Player who, Card c, List<Entry> out) {
        for (SpellAbility sa : c.getSpellAbilities()) {
            try {
                if (!sa.isActivatedAbility() || sa.getApi() != ApiType.Pump || !sa.usesTargeting()
                        || !"Hand".equals(sa.getParam("ActivationZone")) || sa.getPayCosts() == null) {
                    continue;
                }
                boolean discardsSelf = false;
                for (forge.game.cost.CostPart part : sa.getPayCosts().getCostParts()) {
                    if (part instanceof forge.game.cost.CostDiscard && part.payCostFromSource()) {
                        discardsSelf = true;
                    } else if (!(part instanceof forge.game.cost.CostPartMana)) {
                        discardsSelf = false;
                        break;
                    }
                }
                final int x = trickX(sa, who);
                final int[] cost = discardsSelf ? dueCost(sa, who, x) : null;
                final int p = num(sa, "NumAtt", x);
                final int t = num(sa, "NumDef", x);
                if (cost == null || p == Integer.MIN_VALUE || t == Integer.MIN_VALUE || p < 0 || t < 0) {
                    continue;
                }
                final List<String> kws = combatKws(sa);
                if (p > 0 || t > 0 || !kws.isEmpty()) {
                    out.add(withX(x, new Entry(sa, c, PUMP, p, t, cost, 1, true, false, kws, false)));
                    WIDE_ENTRIES.incrementAndGet();
                }
            } catch (RuntimeException e) {
                Failures.fail("CombatTricks.catalogue.bloodrush", e);
            }
        }
    }

    /**
     * A damage entry's amount that is its sacrificed creature's power (Fling): {@link #aim} makes one template per
     * creature its cost may take, that creature its only fodder and its power the damage.
     */
    static final int FODDER_POWER = -1_000;

    /** Creatures the trick game returned by undying or persist (the wide trick shapes, CombatSolver.leaf). */
    static final java.util.concurrent.atomic.AtomicLong UNDYING_RETURNED = new java.util.concurrent.atomic.AtomicLong();

    /** Entries the the wide trick shapes shapes added to a catalogue, for the readout. */
    static final java.util.concurrent.atomic.AtomicLong WIDE_ENTRIES = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The entries of ONE targeted link of a hand spell: the spell's own first link, or a charm's mode ({@code mode},
     * carried on the entry so the copy and the live cast take that mode). Destroy, exile or top of library, bounce,
     * damage, a pump or shrink (its later links harmless), +1/+1 or -1/-1 counters (Feat of Resistance's protection
     * after the counter read as its keywords), protection, and a tap whose next link exiles the creature when its
     * condition holds now (Dispatch with metalcraft). Called only.
     */
    private static void wideLinkInto(Player who, Card c, SpellAbility sa, SpellAbility link,
                                     forge.game.spellability.AbilitySub mode, int[] cost, int x, List<Entry> out) {
        wideLinkInto(who, c, sa, link, mode, cost, x, true, false, false, null, out);
    }

    /**
     * {@link #wideLinkInto} for a hand spell ({@code fromHand}) or a board ability (its host tapped or sacrificed as its
     * cost says, or another permanent of {@code sacType} sacrificed). Also a bestow cast (Boon Satyr), a pump of what
     * its aura grants. A steal (Act of Aggression) is not here: what it does is gain a blocker, which is the ambush
     * search's (Ambush, "steal").
     */
    private static void wideLinkInto(Player who, Card c, SpellAbility sa, SpellAbility link,
                                     forge.game.spellability.AbilitySub mode, int[] cost, int x, boolean fromHand,
                                     boolean taps, boolean sacs, String sacType, List<Entry> out) {
        final int before = out.size();
        final java.util.function.BiConsumer<int[], List<String>> add = (kpt, kws) -> out.add(new Entry(sa, c, kpt[0],
                kpt[1], kpt[2], cost, 1, fromHand, false, kws, false, Payoff.NONE, taps, sacs, sacType, x, mode));
        final ApiType a = link.getApi();
        if (FightSearch.shape(link) != null) {
            final FightSearch.Shape fs = FightSearch.shape(link);
            add.accept(new int[]{FIGHT, fs.buffP(), fs.buffT()}, List.of());
            WIDE_ENTRIES.addAndGet(out.size() - before);
            return;
        }
        if (a == ApiType.Pump && String.valueOf(link.getParam("KW")).contains("power and toughness are switched")
                && (link.getSubAbility() == null || harmlessAfter(link.getSubAbility()))) {
            add.accept(new int[]{SWITCH, 0, 0}, List.of());
            WIDE_ENTRIES.addAndGet(out.size() - before);
            return;
        }
        if (arcShape(link)) {
            add.accept(new int[]{ARC, 0, 0}, List.of());   // Arcbond: aimed at any creature of this combat
            WIDE_ENTRIES.addAndGet(out.size() - before);
            return;
        }
        if (grantedTapBounce(link) != null) {
            add.accept(new int[]{GRANT_BOUNCE, 0, 0}, List.of());   // Retraction Helix: aimed per (helper, victim)
            WIDE_ENTRIES.addAndGet(out.size() - before);
            return;
        }
        if (a == ApiType.Attach && sa.isBestow()) {
            final int[] pt = bestowPump(c);
            if (pt != null) {
                add.accept(new int[]{PUMP, pt[0], pt[1]}, List.of());
            }
            WIDE_ENTRIES.addAndGet(out.size() - before);
            return;
        }
        if (!link.usesTargeting()) {
            return;
        }
        if (a == ApiType.Destroy) {
            add.accept(new int[]{DESTROY, 0, 0}, List.of());
        } else if (a == ApiType.ChangeZone && (leavesPlay(link) >= 0 || leavesPlayWide(link) >= 0)) {
            add.accept(new int[]{EXILE, leavesPlay(link) >= 0 ? leavesPlay(link) : leavesPlayWide(link), 0}, List.of());
        } else if (a == ApiType.ChangeZone && bouncesWide(link)) {
            add.accept(new int[]{BOUNCE, 0, 0}, List.of());
        } else if (a == ApiType.DealDamage) {
            final int n = num(link, "NumDmg", x);
            if (n > 0 && n != Integer.MIN_VALUE) {
                add.accept(new int[]{DAMAGE, 0, n}, List.of());
            } else if (sacType != null && "Sacrificed$CardPower".equals(link.getSVar(String.valueOf(link.getParam("NumDmg"))))) {
                add.accept(new int[]{DAMAGE, 0, FODDER_POWER}, List.of());   // the sacrificed creature's power: aim
            }
        } else if (a == ApiType.Pump) {
            final int p = num(link, "NumAtt", x);
            final int t = num(link, "NumDef", x);
            final List<String> kws = new ArrayList<>(combatKws(link));
            // undying or persist granted (Undying Evil): a keyword trigger on the creature while the leaf grants it, so a
            // death of it is the engine's -- the trigger gate rolls that outcome (engineTrigger) and Forge returns it
            for (String k : String.valueOf(link.getParam("KW")).split("&")) {
                if ("Undying".equalsIgnoreCase(k.trim()) || "Persist".equalsIgnoreCase(k.trim())) {
                    kws.add(k.trim().substring(0, 1).toUpperCase() + k.trim().substring(1).toLowerCase());
                }
            }
            final boolean rest = link.getSubAbility() == null || harmlessAfter(link.getSubAbility());
            final SpellAbility sub = link.getSubAbility();
            if (p != Integer.MIN_VALUE && t != Integer.MIN_VALUE && rest
                    && ((p >= 0 && t >= 0 && (p > 0 || t > 0 || !kws.isEmpty())) || (kws.isEmpty() && hostile(PUMP, p, t)))) {
                add.accept(new int[]{PUMP, p, t}, kws);
            } else if (p == 0 && t == 0 && kws.isEmpty() && sub != null && sub.getApi() == ApiType.Destroy
                    && ("Remembered".equals(sub.getParam("Defined")) || "Targeted".equals(sub.getParam("Defined")))) {
                // its target marked, then destroyed by the next link (Ride Down); the trample it gives the creatures that
                // blocker held is granted in the model (grants, kwsToBlockedBy)
                add.accept(new int[]{DESTROY, 0, 0}, List.of());
            }
        } else if (a == ApiType.PutCounter && ("P1P1".equals(link.getParam("CounterType"))
                || "M1M1".equals(link.getParam("CounterType")))) {
            int n = num(link, "CounterNum", x);
            if (n == 0 && !link.hasParam("CounterNum")) {
                n = 1;
            }
            if (n == Integer.MIN_VALUE || n <= 0) {
                return;
            }
            final int k = "M1M1".equals(link.getParam("CounterType")) ? -n : n;
            final SpellAbility sub = link.getSubAbility();
            if (sub != null && sub.getApi() == ApiType.Protection && "Targeted".equals(sub.getParam("Defined"))
                    && (sub.getSubAbility() == null || harmlessAfter(sub.getSubAbility()))) {
                for (List<String> pk : protectionKws(sub, who)) {
                    add.accept(new int[]{PUMP, k, k}, pk);
                }
            } else if (sub == null || harmlessAfter(sub)) {
                add.accept(new int[]{PUMP, k, k}, List.of());
            }
        } else if (a == ApiType.Protection) {
            for (List<String> pk : protectionKws(link, who)) {
                add.accept(new int[]{PUMP, 0, 0}, pk);
            }
        } else if (a == ApiType.Tap) {
            final SpellAbility sub = link.getSubAbility();
            if (sub != null && sub.getApi() == ApiType.ChangeZone && "Exile".equals(sub.getParam("Destination"))
                    && "Targeted".equals(sub.getParam("Defined")) && sub.metConditions()
                    && (sub.getSubAbility() == null || harmlessAfter(sub.getSubAbility()))) {
                add.accept(new int[]{EXILE, 0, 0}, List.of());
            }
        }
        WIDE_ENTRIES.addAndGet(out.size() - before);
    }

    /**
     * What a bestow card grants the creature it enchants: the first continuous static affecting "Creature.EnchantedBy"
     * with power and toughness amounts (Boon Satyr: +4/+2); null when it grants anything else or nothing readable.
     */
    private static int[] bestowPump(Card c) {
        for (forge.game.staticability.StaticAbility st : c.getStaticAbilities()) {
            final String aff = String.valueOf(st.getParam("Affected"));
            if (!aff.startsWith("Creature.EnchantedBy") && !aff.startsWith("Card.EnchantedBy")) {
                continue;
            }
            final int p = fixed(st.getParam("AddPower"));
            final int t = fixed(st.getParam("AddToughness"));
            if (p == Integer.MIN_VALUE || t == Integer.MIN_VALUE || st.hasParam("AddKeyword") || p < 0 || t < 0) {
                return null;
            }
            return new int[]{p, t};
        }
        return null;
    }

    /**
     * The destination of a spell that puts ONE targeted creature out of play for good: 0 exile, 1 its owner's library;
     * -1 for anything else (a bounce returns the card, a multi-target or non-creature move is not a combat removal).
     */
    static int leavesPlay(SpellAbility sa) {
        if (!sa.usesTargeting() || sa.getMinTargets() != 1 || sa.getMaxTargets() != 1
                || !"Battlefield".equals(sa.getParam("Origin")) || sa.getTargetRestrictions() == null) {
            return -1;
        }
        for (final String v : sa.getTargetRestrictions().getValidTgts()) {
            if (v == null || !v.startsWith("Creature")) {
                return -1;
            }
        }
        final String d = sa.getParam("Destination");
        return "Exile".equals(d) ? 0 : "Library".equals(d) ? 1 : -1;
    }

    /**
     * *** AN ILLUSION DIES TO BEING TARGETED. *** Does {@code sa}, aimed at {@code c}, set off {@code c}'s own "when this
     * becomes the target of a spell or ability, sacrifice it" (Illusionary Servant, Phantasmal Bear): a BecomesTarget
     * trigger on {@code c} itself whose effect sacrifices {@code c}, its source restriction met -- none, or "Spell" by a
     * spell. A source restriction this does not read counts as not met, so a kill is never assumed. Read by the policy's
     * target shield (ExternalController.selfHarmRule: ours never, theirs always) and by the search (aim, preCombat: a
     * targeted effect at theirs is a kill, at ours never aimed).
     */
    static boolean diesWhenTargetedBy(Card c, SpellAbility sa) {
        if (c == null || sa == null || !c.isInZone(ZoneType.Battlefield)) {
            return false;
        }
        try {
            final SpellAbility root = sa.getRootAbility();
            for (final forge.game.trigger.Trigger t : c.getTriggers()) {
                final String mode = t.getMode() == null ? "" : t.getMode().name();
                if (!("BecomesTarget".equals(mode) || "BecomesTargetOnce".equals(mode))
                        || !"Card.Self".equals(t.getParam("ValidTarget"))) {
                    continue;
                }
                final String exec = t.hasParam("Execute") ? c.getSVar(t.getParam("Execute")) : "";
                if (exec == null || !exec.contains("DB$ Sacrifice")
                        || (exec.contains("Defined$") && !exec.contains("Defined$ Self"))
                        || (exec.contains("SacValid$") && !exec.contains("SacValid$ Self"))) {
                    continue;
                }
                final String vs = t.getParam("ValidSource");
                if (vs == null || ("Spell".equals(vs) && root.isSpell())) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.diesWhenTargetedBy", e);
        }
        return false;
    }

    static final java.util.concurrent.atomic.AtomicLong ILLUSION_KILLS = new java.util.concurrent.atomic.AtomicLong();

    /**
     * What aiming at a creature costs its caster on top of the spell: the mana and the life a "counter it unless its
     * controller pays" trigger asks. {@code unreadable}: the trigger asks something else (a discard), so the aim is not
     * modelled at all; a free one is {@link #NO_TAX}.
     */
    record Tax(ManaCost mana, int life, boolean unreadable) {
        boolean isFree() {
            return !unreadable && life == 0 && (mana == null || mana.isNoCost());
        }
    }

    static final Tax NO_TAX = new Tax(null, 0, false);
    static final Tax UNREADABLE_TAX = new Tax(null, 0, true);
    static final java.util.concurrent.atomic.AtomicLong TAXED_AIMS = new java.util.concurrent.atomic.AtomicLong();
    /** Aims that pay back a target reduction they do not earn ({@link #targetReduction}). */
    static final java.util.concurrent.atomic.AtomicLong REDUCTION_TAXED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TAX_UNREADABLE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.Set<String> TAX_UNREADABLE_PRINTED = java.util.concurrent.ConcurrentHashMap.newKeySet();

    /**
     * *** AIMING AT A WARDED CREATURE COSTS THE WARD. *** The tax {@code caster} pays for {@code sa} to aim at
     * {@code target}: every "becomes the target of a spell or ability an opponent controls, counter it unless its
     * controller pays" trigger on the target's controller's battlefield that this aim sets off -- ward (Forge builds it as
     * that trigger), Frost Titan's own, and Diffusion Sliver's for any Sliver -- read from the trigger's kind and matched
     * by Forge's own ValidSource and ValidTarget tests, never by a card or keyword name. Two such triggers add up: each
     * counters the spell unless paid. Our own creature, or a player, is never taxed (an opponent's spell sets them off).
     */
    static Tax targetTax(Card target, SpellAbility sa, Player caster) {
        return targetTax(target, sa, caster, false);
    }

    /** {@link #targetTax}, {@code tappedNow}: the target is an attacker this combat taps ({@link #earnsReduction}). */
    static Tax targetTax(Card target, SpellAbility sa, Player caster, boolean tappedNow) {
        if (target == null || sa == null || caster == null || !target.isInZone(ZoneType.Battlefield)
                || caster.equals(target.getController())) {
            return NO_TAX;
        }
        final Player wasAct = sa.getActivatingPlayer();
        ManaCost mana = null;
        int life = 0;
        try {
            sa.setActivatingPlayer(caster);
            for (Card h : target.getController().getCardsIn(ZoneType.Battlefield)) {
                for (forge.game.trigger.Trigger t : h.getTriggers()) {
                    final String mode = t.getMode() == null ? "" : t.getMode().name();
                    if (!("BecomesTarget".equals(mode) || "BecomesTargetOnce".equals(mode))) {
                        continue;
                    }
                    final List<Map<String, String>> chain = effectChain(h, t);
                    if (chain.isEmpty() || !"TriggeredSourceSA".equals(chain.get(0).get("Defined"))
                            && !"TriggeredSourceSAController".equals(chain.get(0).get("Defined"))) {
                        continue;                              // not a tax on the aiming spell (an illusion's sacrifice)
                    }
                    if (!t.matchesValidParam("ValidTarget", target) || !t.matchesValidParam("ValidSource", sa)) {
                        continue;
                    }
                    final Map<String, String> head = chain.get(0);
                    final String unless = head.get("UnlessCost");
                    if (!"Counter".equals(head.get("API")) || unless == null
                            || !"TriggeredSourceSAController".equals(head.get("UnlessPayer"))) {
                        return unreadable(h, head);
                    }
                    final forge.game.cost.Cost cost = new forge.game.cost.Cost(unless, false);
                    for (forge.game.cost.CostPart part : cost.getCostParts()) {
                        if (part instanceof forge.game.cost.CostPartMana pm) {
                            mana = mana == null ? pm.getMana() : ManaCost.combine(mana, pm.getMana());
                        } else if (part instanceof forge.game.cost.CostPayLife pl && pl.convertAmount() != null) {
                            life += pl.convertAmount();
                        } else {
                            return unreadable(h, head);
                        }
                    }
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.targetTax", e);
            return UNREADABLE_TAX;
        } finally {
            sa.setActivatingPlayer(wasAct);
        }
        final TargetReduction red = sa.isSpell() ? targetReduction(sa.getHostCard()) : null;
        if (red != null && !earnsReduction(red, target, caster, sa.getHostCard(), tappedNow)) {
            final ManaCost back = ManaCost.get(red.amount());
            mana = mana == null ? back : ManaCost.combine(mana, back);
            REDUCTION_TAXED.incrementAndGet();
        }
        if (mana == null && life == 0) {
            return NO_TAX;
        }
        TAXED_AIMS.incrementAndGet();
        return new Tax(mana, life, false);
    }

    /** A target tax this cannot read: counted, named once, and the aim not modelled. */
    private static Tax unreadable(Card host, Map<String, String> head) {
        TAX_UNREADABLE.incrementAndGet();
        if (TAX_UNREADABLE_PRINTED.add(host.getName())) {
            System.out.println("[target-tax] unreadable on " + host.getName() + ": " + head);
        }
        return UNREADABLE_TAX;
    }

    /**
     * The spell or ability an "unless its controller pays" target tax ({@link #targetTax}) counters, when {@code unless}
     * (the trigger's Counter, as Forge asks for the payment) is one; null otherwise.
     */
    static SpellAbility taxedSpell(SpellAbility unless) {
        try {
            for (SpellAbility s = unless; s != null; s = s.getSubAbility()) {
                if (s.getApi() == ApiType.Counter && "TriggeredSourceSA".equals(s.getParam("Defined"))
                        && s.hasParam("UnlessCost") && "TriggeredSourceSAController".equals(s.getParam("UnlessPayer"))) {
                    final List<SpellAbility> d = forge.game.ability.AbilityUtils.getDefinedSpellAbilities(
                            s.getHostCard(), "TriggeredSourceSA", s);
                    return d.isEmpty() ? null : d.get(0);
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.taxedSpell", e);
        }
        return null;
    }

    /** A spell returning ONE target creature from the battlefield to its owner's hand (Unsummon), as {@link #leavesPlay}
     *  reads its out-of-play twin. */
    static boolean bouncesOne(SpellAbility sa) {
        if (!sa.usesTargeting() || sa.getMinTargets() != 1 || sa.getMaxTargets() != 1
                || !"Battlefield".equals(sa.getParam("Origin")) || !"Hand".equals(sa.getParam("Destination"))
                || sa.getTargetRestrictions() == null) {
            return false;
        }
        for (final String v : sa.getTargetRestrictions().getValidTgts()) {
            if (v == null || !v.startsWith("Creature")) {
                return false;
            }
        }
        return true;
    }

    /** "Target player sacrifices ONE creature (of a kind)": a targeted Sacrifice of creatures, one of them. */
    static boolean isEdict(SpellAbility sa) {
        final String valid = sa.getParam("SacValid");
        final String amount = sa.getParamOrDefault("Amount", "1");
        return sa.usesTargeting() && valid != null && valid.startsWith("Creature") && "1".equals(amount)
                && sa.getTargetRestrictions() != null && !sa.hasParam("Defined");
    }

    /**
     * The creature {@code foe} gives up to {@code sa} (an edict) cast by {@code who}, among this combat's
     * {@code participants}, as FORGE'S AI chooses it; null when the spell cannot target {@code foe} or {@code foe} has
     * no creature it allows. A spell in hand has no activating player until one is set, and targeting reads it.
     */
    static Card edictChoice(SpellAbility sa, Player who, Player foe, List<Card> participants) {
        try {
            if (sa.getActivatingPlayer() == null) {
                sa.setActivatingPlayer(who);
            }
            if (!sa.canTarget(foe)) {
                return null;
            }
            final forge.game.card.CardCollection valid = new forge.game.card.CardCollection();
            for (final Card c : participants) {
                if (foe.equals(c.getController())
                        && c.isValid(sa.getParam("SacValid").split(","), who, sa.getHostCard(), sa)) {
                    valid.add(c);
                }
            }
            if (valid.isEmpty()) {
                return null;
            }
            final forge.game.card.CardCollection pick =
                    forge.ai.ComputerUtil.choosePermanentsToSacrifice(foe, valid, 1, sa, false, false);
            return pick == null || pick.isEmpty() ? null : pick.get(0);
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.edictChoice", e);
            return null;
        }
    }

    /**
     * *** WHAT A TRICK DOES TO ITS TARGET'S CONTROLLER IS PART OF THE TRICK. *** Condemn gives them life equal to the
     * creature's toughness; Chandra's Outrage deals them 2. Read from the chain's links Defined at TargetedController:
     * GainLife adds, DealDamage and LoseLife subtract. A link with a condition (kicked, "if it died") is not read and is
     * counted, as is an amount this cannot read: either counts 0, the trick's own effect still stands.
     * {@code out}, when given, receives the damage alone ({@code [0]}): "whenever an opponent is dealt damage" reads it.
     */
    static int controllerLife(SpellAbility sa, Card target) {
        int life = 0;
        for (SpellAbility cur = sa.getSubAbility(); cur != null; cur = cur.getSubAbility()) {
            final ApiType api = cur.getApi();
            final String param = api == ApiType.GainLife || api == ApiType.LoseLife ? "LifeAmount"
                    : api == ApiType.DealDamage ? "NumDmg" : null;
            if (param == null || !"TargetedController".equals(cur.getParam("Defined"))) {
                continue;
            }
            if (conditional(cur)) {
                LIFE_UNREAD.incrementAndGet();
                continue;
            }
            final int amount = targetedAmount(sa, cur, param, target);
            life += api == ApiType.GainLife ? amount : -amount;
        }
        return life;
    }

    /** The damage alone among {@link #controllerLife}'s links: what "whenever an opponent is dealt damage" reads. */
    static int controllerDamage(SpellAbility sa, Card target) {
        int dmg = 0;
        for (SpellAbility cur = sa.getSubAbility(); cur != null; cur = cur.getSubAbility()) {
            if (cur.getApi() == ApiType.DealDamage && "TargetedController".equals(cur.getParam("Defined"))
                    && !conditional(cur)) {
                dmg += targetedAmount(sa, cur, "NumDmg", target);
            }
        }
        return dmg;
    }

    /**
     * The regeneration that would shield {@code c}: the cheapest activated one that is not aimed and whose defined cards
     * include {@code c} -- its own ("regenerate this"), or an Equipment's or Aura's on it ("regenerate equipped /
     * enchanted creature", Ring of Xathrid) -- else the cheapest "regenerate target creature" among its controller's
     * permanents that can aim at it; null when none. Only a regeneration paid in mana alone counts here: one with another
     * cost is a trick the search weighs (catalogue, REGEN).
     *
     * <p>*** AN ATTACHMENT'S REGENERATION IS THE CREATURE'S. *** Looking only at the creature's own abilities missed every
     * "regenerate equipped creature": the overlay (ComputerUtil.canRegenerate, which scans every permanent) said the
     * creature could regenerate, then found nothing here to pay for and let it die, while the live seat regenerated it.
     * The defined-cards test is CombatRollout.regenerationFor's, so the search and the rollout agree.
     */
    static SpellAbility regenFor(Card c) {
        final Player p = c.getController();
        SpellAbility best = null;
        int bestCmc = Integer.MAX_VALUE;
        final List<Card> hosts = new ArrayList<>();
        hosts.add(c);
        if (c.getAttachedCards() != null) {
            for (Card a : c.getAttachedCards()) {
                hosts.add(a);
            }
        }
        for (Card h : hosts) {
            for (SpellAbility sa : h.getSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getApi() == ApiType.Regenerate && !sa.usesTargeting()
                        && ExternalController.paidInManaOnly(sa) && manaValue(sa) < bestCmc
                        && (h == c && sa.getParam("Defined") == null
                            || forge.game.ability.AbilityUtils.getDefinedCards(h, sa.getParam("Defined"), sa)
                                .contains(c))) {
                    best = sa;
                    bestCmc = manaValue(sa);
                }
            }
        }
        if (best != null || p == null) {
            return best;
        }
        for (Card h : p.getCardsIn(ZoneType.Battlefield)) {
            for (SpellAbility sa : h.getSpellAbilities()) {
                if (sa.isActivatedAbility() && sa.getApi() == ApiType.Regenerate && sa.usesTargeting()
                        && ExternalController.paidInManaOnly(sa) && manaValue(sa) < bestCmc) {
                    sa.setActivatingPlayer(p);
                    if (sa.canTarget(c)) {
                        best = sa;
                        bestCmc = manaValue(sa);
                    }
                }
            }
        }
        return best;
    }

    private static int manaValue(SpellAbility sa) {
        return sa.getPayCosts() == null || sa.getPayCosts().getTotalMana() == null ? 0
                : sa.getPayCosts().getTotalMana().getCMC();
    }

    /** The trigger parameters a graveyard return may carry (Chandra's Phoenix). */
    private static final Set<String> GRAVE_RETURN_PARAMS = Set.of("Mode", "ValidSource", "ValidTarget", "TriggerZones",
            "Execute", "TriggerDescription");

    /**
     * *** A SPELL'S DAMAGE TO THE OPPONENT CAN BRING A CARD BACK. *** The cards in {@code caster}'s graveyard that its
     * {@code spell} dealing an opponent damage returns to hand: a DamageDone trigger that works from the graveyard, an
     * opponent as its target, a source filter the spell passes, and an effect that is the card moving itself from the
     * graveyard to its owner's hand. Read from the trigger's kind, never from a card name.
     */
    static List<Card> graveReturns(Player caster, Card spell) {
        List<Card> out = null;
        for (Card c : caster.getCardsIn(ZoneType.Graveyard)) {
            for (forge.game.trigger.Trigger t : c.getTriggers()) {
                try {
                    if (t.getMode() != forge.game.trigger.TriggerType.DamageDone
                            || !"Graveyard".equals(t.getParam("TriggerZones")) || !"Opponent".equals(t.getParam("ValidTarget"))
                            || !GRAVE_RETURN_PARAMS.containsAll(t.getMapParams().keySet())) {
                        continue;
                    }
                    final String vs = t.getParam("ValidSource");
                    if (vs != null && !spell.isValid(vs.split(","), caster, c, null)) {
                        continue;
                    }
                    final List<Map<String, String>> chain = effectChain(c, t);
                    if (chain.size() != 1) {
                        continue;
                    }
                    final Map<String, String> sv = chain.get(0);
                    if ("ChangeZone".equals(sv.get("API")) && "Self".equals(sv.get("Defined"))
                            && "Graveyard".equals(sv.get("Origin")) && "Hand".equals(sv.get("Destination"))) {
                        if (out == null) {
                            out = new ArrayList<>();
                        }
                        out.add(c);
                        break;
                    }
                } catch (RuntimeException e) {
                    Failures.fail("CombatTricks.graveReturns", e);
                }
            }
        }
        return out == null ? List.of() : out;
    }

    /** Does this link carry a condition (kicked, a count, "if it died") the trick leaf does not evaluate? */
    private static boolean conditional(SpellAbility x) {
        for (String k : x.getMapParams().keySet()) {
            if (k.startsWith("Condition")) {
                return true;
            }
        }
        return false;
    }

    /** One link's amount: the target's toughness or power where the script reads them, else its live value. */
    private static int targetedAmount(SpellAbility sa, SpellAbility link, String param, Card target) {
        final String amt = link.getParamOrDefault(param, "0");
        final Card host = sa.getHostCard();
        final String def = host != null && host.hasSVar(amt) ? host.getSVar(amt) : amt;
        if ("Targeted$CardToughness".equals(def)) {
            return Math.max(0, target.getNetToughness());
        }
        if ("Targeted$CardPower".equals(def)) {
            return Math.max(0, target.getNetPower());
        }
        if (def.contains("Targeted")) {
            LIFE_UNREAD.incrementAndGet();                 // an amount read off the target some other way
            return 0;
        }
        return Math.max(0, CandidateFeatures.liveAmount(host, amt, link));
    }

    /**
     * Does a spell of {@code spell} deal its caster's opponent noncombat damage as a combat trick: an unconditional link
     * dealing damage to the targeted creature's controller (Chandra's Outrage)? Our tricks aim removal at their side.
     */
    static boolean damagesTargetController(Card spell) {
        for (SpellAbility sa : spell.getSpellAbilities()) {
            for (SpellAbility cur = sa; cur != null; cur = cur.getSubAbility()) {
                if (cur.getApi() == ApiType.DealDamage && "TargetedController".equals(cur.getParam("Defined"))
                        && !conditional(cur)) {
                    return true;
                }
            }
        }
        return false;
    }

    static final java.util.concurrent.atomic.AtomicLong LIFE_UNREAD = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Aim {@code who}'s catalogue at this combat's {@code participants}: pumps on its own creatures (a self-pump only on
     * its host), removal and damage on the other side's, a fog at nothing. {@code canTarget} is Forge's targeting
     * check (the caller memoises it; blocks must be assigned for "attacking or blocking creature").
     */
    static List<Tpl> aim(List<Entry> cat, Player who, List<Card> participants,
                         java.util.function.BiPredicate<SpellAbility, Card> canTarget) {
        final List<Tpl> out = new ArrayList<>();
        for (Entry e0 : cat) {
            if (e0.kind() == COUNTER) {
                continue;                                      // aimed at a committed stack item only (CombatSolver)
            }
            final List<Card> fod = e0.sacType() == null ? null : fodder(e0, who, participants);
            if (fod != null && fod.isEmpty()) {
                continue;                                      // nothing to feed it
            }
            final Entry e = fod == null || e0.max() <= fod.size() ? e0 : new Entry(e0.sa(), e0.host(), e0.kind(),
                    e0.p(), e0.t(), e0.cost(), fod.size(), e0.fromHand(), e0.self(), e0.kws(), e0.attach(), e0.payoff(),
                    e0.tapsHost(), e0.sacsHost(), e0.sacType(), e0.x());
            FODDER.set(fod);
            if (e.kind() == EDICT) {
                // the spell targets a player; the creature is the one that player's choice gives up
                for (Player foe : who.getOpponents()) {
                    final Card gives = edictChoice(e.sa(), who, foe, participants);
                    if (gives != null) {
                        out.add(withHost(withPayoff(new Tpl(e.sa(), e.host(), gives, EDICT, 0, 0, e.cost(), 1,
                                e.fromHand()), e, participants), e));
                    }
                }
                continue;
            }
            if (e.kind() == REDIRECT) {
                // each opposing creature of this combat as the source; its damage to an opposing creature (itself
                // included) or to an opponent
                final SpellAbility tgt = redirectTargeting(e.sa());
                for (Card src : participants) {
                    if (who.equals(src.getController()) || src.getNetPower() <= 0 || tgt == null) {
                        continue;
                    }
                    for (Card tc : participants) {
                        if (!who.equals(tc.getController()) && canTarget.test(tgt, tc)) {
                            final Tpl tp = withHost(new Tpl(e.sa(), e.host(), tc, REDIRECT, 0, e.t(), e.cost(), 1,
                                    e.fromHand()), e);
                            tp.source = src;
                            out.add(tp);
                        }
                    }
                    for (Player foe : who.getOpponents()) {
                        final Tpl tp = withHost(new Tpl(e.sa(), e.host(), null, REDIRECT, 0, e.t(), e.cost(), 1,
                                e.fromHand()), e);
                        tp.source = src;
                        tp.face = foe;
                        out.add(tp);
                    }
                }
                continue;
            }
            if (e.kind() == FOG || e.kind() == CAST || e.kind() == MASS || e.kind() == RECALL) {
                final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), null, e.kind(), 0, 0, e.cost(), 1,
                        e.fromHand()), e, participants), e);
                tp.mode = e.mode();
                // a mass effect touching nobody in this combat is no trick, nor a land fetched for a landfall that
                // touches nobody in it (fetchesLand); a spell cast for its triggers stays, as it always has
                if ((e.kind() != MASS && !fetchesLand(tp)) || !tp.payoff.isEmpty()) {
                    out.add(tp);
                }
                continue;
            }
            if (e.self() || e.attach()) {
                final Card on = e.self() ? e.host() : attachedTo(e.host());
                if (e.kind() == SACVALUE && !chumpNow(on)) {
                    continue;                                  // a survivor's sacrifice is the policy's, not the combat's
                }
                if (on != null && participants.contains(on) && who.equals(on.getController())) {
                    out.add(withHost(withPayoff(new Tpl(e.sa(), e.host(), on, e.kind(), e.p(), e.t(), e.cost(), e.max(),
                            e.fromHand(), e.kws()), e, participants), e));
                }
                continue;
            }
            if (e.kind() == ARC) {
                // any creature of this combat, either side; none where a creature strikes first (each step triggers it
                // apart), and none on a creature whose damage is counters (infect, wither): the arc is plain damage here
                boolean strikesFirst = false;
                for (Card c : participants) {
                    strikesFirst |= c.hasFirstStrike() || c.hasDoubleStrike();
                }
                if (strikesFirst) {
                    ARC_FIRST_STRIKE.incrementAndGet();
                    continue;
                }
                final SpellAbility link = targetingLink(e.sa());
                for (Card c : participants) {
                    if (!c.hasKeyword(Keyword.INFECT) && !c.hasKeyword(Keyword.WITHER) && canTarget.test(link, c)) {
                        out.add(withHost(withPayoff(new Tpl(e.sa(), e.host(), c, ARC, 0, 0, e.cost(), 1, e.fromHand(),
                                List.of()), e, participants), e));
                    }
                }
                continue;
            }
            if (e.kind() == GRANT_BOUNCE) {
                // per creature of ours that can be granted it and tap now (untapped, not summoning sick), per creature of
                // theirs in this combat the granted ability can target as that creature's: a bounce the tap pays
                final SpellAbility link = targetingLink(e.sa());
                final String svar = grantedTapBounce(link);
                if (svar == null) {
                    continue;
                }
                for (Card h : who.getCreaturesInPlay()) {
                    if (h.isTapped() || h.isSick() || !canTarget.test(link, h)) {
                        continue;
                    }
                    final SpellAbility g = granted(link, h, svar);
                    if (g == null) {
                        continue;
                    }
                    g.setActivatingPlayer(who);
                    for (Card c : participants) {
                        if (c == h || who.equals(c.getController()) || !canTarget(g, c, who)) {
                            continue;
                        }
                        final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, BOUNCE, 0, 0, e.cost(), 1,
                                e.fromHand(), List.of()), e, participants), e);
                        tp.helper = h;
                        tp.granted = g;
                        out.add(tp);
                    }
                }
                continue;
            }
            final boolean ownSide = (e.kind() == PUMP && !e.hostile()) || e.kind() == REGEN;   // a shield is ours
            // a charm's mode is what targets: its own restrictions decide (Abzan Charm: power 3 or more)
            final SpellAbility aimSa = e.mode() != null ? e.mode() : e.etb() != null ? e.etb() : targetingLink(e.sa());
            for (Card c : participants) {
                // *** AN ILLUSION (diesWhenTargetedBy): ours is never a target, theirs dies to any targeted trick. ***
                if (diesWhenTargetedBy(c, aimSa)) {
                    if (!who.equals(c.getController()) && canTarget.test(aimSa, c)) {
                        final Tpl tp = withHost(new Tpl(e.sa(), e.host(), c, DESTROY, 0, 0, e.cost(), 1, e.fromHand()), e);
                        tp.mode = e.mode();
                        out.add(tp);
                        ILLUSION_KILLS.incrementAndGet();
                    }
                    continue;
                }
                if (e.kind() == FIGHT) {
                    // THEIR creature in this combat as the victim, any creature of ours FightSearch says eats or trades
                    // with it as the fighter (one template per pair)
                    final FightSearch.Shape sh = FightSearch.shape(aimSa);
                    if (sh != null && !who.equals(c.getController()) && canTarget.test(sh.victimLink(), c)) {
                        for (Card f : who.getCreaturesInPlay()) {
                            if (f == c || !canTarget.test(sh.fighterLink(), f)
                                    || FightSearch.outcome(c.getGame(), f, c, sh) == FightSearch.NONE) {
                                continue;
                            }
                            final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, FIGHT, e.p(), e.t(), e.cost(), 1,
                                    e.fromHand(), List.of()), e, participants), e);
                            tp.source = f;
                            tp.mode = e.mode();
                            out.add(tp);
                        }
                    }
                    continue;
                }
                if (e.kind() == SWITCH) {
                    // any creature of this combat whose switched values differ: shrinking theirs or growing ours
                    if (c.getNetPower() != c.getNetToughness() && canTarget.test(aimSa, c)) {
                        final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, SWITCH, 0, 0, e.cost(), 1,
                                e.fromHand(), List.of()), e, participants), e);
                        tp.mode = e.mode();
                        out.add(tp);
                    }
                    continue;
                }
                if (e.kind() == SHED) {
                    // the +1/+1 counters THIS creature would lose: a shrink by that many, nothing for one without any; an
                    // X removal (Hex Parasite) is paid at the X that takes them, never at the most payable
                    final int k = Math.min(e.p(), c.getCounters(forge.game.card.CounterEnumType.P1P1));
                    if (k > 0 && !who.equals(c.getController()) && canTarget.test(aimSa, c)) {
                        final int[] cc = e.x() >= 0 ? dueCost(e.sa(), who, k) : e.cost();
                        if (cc != null) {
                            final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, PUMP, -k, -k, cc, 1,
                                    e.fromHand(), List.of()), e, participants), e);
                            if (e.x() >= 0) {
                                tp.x = k;
                            }
                            out.add(tp);
                        }
                    }
                    continue;
                }
                // a hostile trick may also go at a creature of its caster's that an opposing Aura holds: the search
                // values it (ExternalController.heldByOpponent)
                if (ownSide != who.equals(c.getController())
                        && !(!ownSide && ExternalController.heldByOpponent(c, who))) {
                    continue;
                }
                if (e.kind() == DESTROY && c.hasKeyword(Keyword.INDESTRUCTIBLE)) {
                    continue;
                }
                if (e.kind() == DAMAGE && e.t() == FODDER_POWER) {
                    // one template per creature the cost may take: that creature its fodder, its power the damage
                    if (fod != null && canTarget.test(aimSa, c)) {
                        for (Card f : fod) {
                            if (f == c || f.getNetPower() <= 0) {
                                continue;
                            }
                            final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, DAMAGE, 0, f.getNetPower(),
                                    e.cost(), 1, e.fromHand(), List.of()), e, participants), e);
                            tp.fodder = List.of(f);
                            tp.mode = e.mode();
                            out.add(tp);
                        }
                    }
                    continue;
                }
                if (canTarget.test(aimSa, c)) {
                    final int xc = e.kind() == DAMAGE && e.x() > 1 ? leastKillingX(e.sa(), List.of(c), 1, e.x()) : e.x();
                    final int[] cc = xc == e.x() ? e.cost() : dueCost(e.sa(), who, xc);
                    final int tc = xc == e.x() ? e.t() : num(e.sa(), "NumDmg", xc);
                    if (cc == null || tc == Integer.MIN_VALUE) {
                        continue;
                    }
                    final int pc = e.kind() == PUMP ? multiplied(aimSa, "NumAtt", c, e.p()) : e.p();
                    final int tm = e.kind() == PUMP ? multiplied(aimSa, "NumDef", c, tc) : tc;
                    if (e.kind() == PUMP && pc == 0 && tm == 0 && e.kws().isEmpty() && (multiplies(aimSa, "NumAtt")
                            || multiplies(aimSa, "NumDef"))) {
                        continue;                          // doubling a 0: nothing changes
                    }
                    final Tpl tp = withHost(withPayoff(new Tpl(e.sa(), e.host(), c, e.kind(), pc, tm, cc, e.max(),
                            e.fromHand(), e.kws()), e, participants), e);
                    tp.mode = e.mode();
                    tp.etb = e.etb();
                    tp.x = xc;                             // its own least killing X, never the most payable
                    out.add(tp);
                }
            }
            if (SAC_IN_COMBAT && e.kind() == DAMAGE && COMBAT_CTX.get() != null) {
                addFaceShots(e, who, fod, out);
            }
        }
        return out;
    }

    /**
     * {@link #SAC_IN_COMBAT}: damage {@code e} at an opponent after blocks, when it is lethal with this combat's damage or
     * paid with a creature dying in the combat (its own host, or fodder of those alone).
     */
    private static void addFaceShots(Entry e, Player who, List<Card> fod, List<Tpl> out) {
        final CombatCtx cx = COMBAT_CTX.get();
        final List<Card> dyingFod = new ArrayList<>();
        if (fod != null) {
            for (Card c : fod) {
                if (chumpNow(c)) {
                    dyingFod.add(c);
                }
            }
        }
        final boolean hostDies = e.sacsHost() && chumpNow(e.host());
        for (Player foe : who.getOpponents()) {
            try {
                if (!e.sa().usesTargeting() || !e.sa().canTarget(foe) || e.t() <= 0) {
                    continue;
                }
            } catch (RuntimeException ex) {
                Failures.fail("CombatTricks.addFaceShots", ex);
                continue;
            }
            final boolean lethal = e.t() >= cx.lifeAfter().getOrDefault(foe, foe.getLife());
            if (!lethal && !hostDies && dyingFod.isEmpty()) {
                continue;
            }
            final Tpl tp = withHost(new Tpl(e.sa(), e.host(), null, FACE, 0, e.t(), e.cost(), 1, e.fromHand()), e);
            tp.face = foe;
            tp.x = e.x();
            if (!lethal && !hostDies) {
                tp.fodder = dyingFod;                      // paid with what dies here, never a survivor
            }
            out.add(tp);
            SAC_IN_COMBAT_FACE.incrementAndGet();
        }
    }

    /**
     * {@link #REDIRECT}'s N for a "choose a source" spell whose one sub-ability is a targeted Effect replacing damage
     * that source deals to its caster and the caster's permanents with damage to the target (ReplaceSplitDamage over a
     * fixed shield amount); 0 for anything else, which is not modelled.
     */
    static int redirectAmount(SpellAbility sa) {
        final SpellAbility sub = sa.getSubAbility();
        if (sub == null || sub.getApi() != ApiType.Effect || !sub.usesTargeting() || sub.getSubAbility() != null
                || !sub.hasParam("ReplacementEffects")) {
            return 0;
        }
        int n = 0;
        for (String r : sub.getParam("ReplacementEffects").split(",")) {
            final Map<String, String> re = forge.util.FileSection.parseToMap(sub.getSVar(r.trim()),
                    forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
            if (re == null || !"DamageDone".equals(re.get("Event")) || re.get("ReplaceWith") == null
                    || !String.valueOf(re.get("ValidTarget")).contains("You")) {
                return 0;
            }
            final Map<String, String> with = forge.util.FileSection.parseToMap(sub.getSVar(re.get("ReplaceWith")),
                    forge.util.FileSection.DOLLAR_SIGN_KV_SEPARATOR);
            if (with == null || !"ReplaceSplitDamage".equals(with.get("DB")) || with.get("VarName") == null) {
                return 0;
            }
            final String amt = sub.getSVar(with.get("VarName"));
            if (amt == null || !amt.startsWith("Number$")) {
                return 0;
            }
            try {
                n = Integer.parseInt(amt.substring("Number$".length()).trim());
            } catch (NumberFormatException ex) {
                return 0;
            }
        }
        return n;
    }

    /** The first targeted link of a spell: for a {@link #REDIRECT}, its Effect, which names where the damage goes. */
    static SpellAbility redirectTargeting(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                return x;
            }
        }
        return null;
    }

    /** The entry's use of its host (a tap, a sacrifice) and its fodder (sacrifice tricks) on the template. */
    private static Tpl withHost(Tpl t, Entry e) {
        t.x = e.x();
        t.tapsHost = e.tapsHost();
        t.sacsHost = e.sacsHost();
        t.fodder = e.sacType() == null ? null : FODDER.get();
        return t;
    }

    /** The fodder of the entry {@link #aim} is aiming, for {@link #withHost}. */
    private static final ThreadLocal<List<Card>> FODDER = new ThreadLocal<>();

    /**
     * Sacrifice tricks: the creatures {@code e}'s "sacrifice another creature" cost may take in this combat -- {@code who}'s,
     * outside {@code participants}, not its host, matching the cost's type -- weakest first (power plus toughness,
     * then mana value), so the leaf feeds it what costs least.
     */
    static List<Card> fodder(Entry e, Player who, List<Card> participants) {
        final List<Card> out = new ArrayList<>();
        final String[] valid = e.sacType().split(",");
        for (Card c : who.getCreaturesInPlay()) {
            try {
                // a creature of this combat feeds an outlet only under -Daz.sacincombat, where the leaf prices its loss
                if (c.equals(e.host()) || (participants.contains(c) && !SAC_IN_COMBAT)
                        || !c.isValid(valid, who, e.host(), e.sa())) {
                    continue;
                }
            } catch (RuntimeException ex) {
                Failures.fail("CombatTricks.fodder", ex);
                continue;
            }
            out.add(c);
        }
        // what dies in this combat anyway first, then creatures outside it, then surviving combatants (an unblocked
        // attacker gives up its damage, which the leaf counts); the weakest first within each
        final java.util.function.ToIntFunction<Card> tier = c -> dyingNow(c) ? 0 : participants.contains(c) ? 2 : 1;
        out.sort((a, b) -> {
            final int r = Integer.compare(tier.applyAsInt(a), tier.applyAsInt(b));
            if (r != 0) {
                return r;
            }
            final int x = a.getNetPower() + a.getNetToughness() - b.getNetPower() - b.getNetToughness();
            return x != 0 ? x : Integer.compare(a.getCMC(), b.getCMC());
        });
        return out;
    }

    /**
     * The creatures a set sacrifices to its outlets (sacrifice tricks): each outlet, the one with the fewest candidates
     * first, takes its uses from its own fodder in order, a creature once.
     */
    static List<Card> sacrificed(Sel s) {
        final List<Card> out = new ArrayList<>();
        for (List<Card> taken : fodderTaken(s).values()) {
            out.addAll(taken);
        }
        return out;
    }

    /**
     * *** THE CARDS THE PLAN SACRIFICES ARE THE CARDS THE CAST PAYS. *** The creatures {@link #sacrificed} gives
     * {@code t}'s uses in {@code s}, in the order they are taken: the trick plan's execution stages them for the
     * sacrifice cost (NetAgent.trickPick), or the cost is paid by a ranking of the board before the trick resolves, which
     * reads an outlet about to save its host as a blocker about to die and sacrifices the host.
     */
    static List<Card> sacrificedBy(Sel s, Tpl t) {
        final List<Card> taken = fodderTaken(s).get(s.tpls.indexOf(t));
        return taken == null ? List.of() : taken;
    }

    /** Per sacrifice trick of {@code s} (by index), the creatures its uses take: the outlet with the fewest candidates
     *  first, each taking from its own fodder in order, a creature once. */
    private static Map<Integer, List<Card>> fodderTaken(Sel s) {
        final List<Integer> order = new ArrayList<>();
        for (int i = 0; i < s.tpls.size(); i++) {
            if (s.tpls.get(i).fodder != null) {
                order.add(i);
            }
        }
        final Map<Integer, List<Card>> by = new java.util.LinkedHashMap<>();
        if (order.isEmpty()) {
            return by;
        }
        order.sort((a, b) -> Integer.compare(s.tpls.get(a).fodder.size(), s.tpls.get(b).fodder.size()));
        final List<Card> used = new ArrayList<>();
        for (int i : order) {
            final List<Card> taken = new ArrayList<>();
            int left = s.counts.get(i);
            for (Card c : s.tpls.get(i).fodder) {
                if (left == 0) {
                    break;
                }
                if (!used.contains(c)) {
                    used.add(c);
                    taken.add(c);
                    left--;
                }
            }
            by.put(i, taken);
        }
        return by;
    }

    /** The entry's payoff on the template, its pumps limited to the creatures in this combat. */
    private static Tpl withPayoff(Tpl t, Entry e, List<Card> participants) {
        if (e.payoff().isEmpty()) {
            return t;
        }
        final Map<Card, int[]> in = new HashMap<>();
        for (Map.Entry<Card, int[]> x : e.payoff().pump().entrySet()) {
            if (participants.contains(x.getKey())) {
                in.put(x.getKey(), x.getValue());
            }
        }
        final Map<Card, List<String>> kin = new HashMap<>();
        for (Map.Entry<Card, List<String>> x : e.payoff().kws().entrySet()) {
            if (participants.contains(x.getKey())) {
                kin.put(x.getKey(), x.getValue());
            }
        }
        // the counters stay whole: they land on every creature the effect touches, in this combat or not
        final Payoff p = new Payoff(in, e.payoff().untap(), kin, e.payoff().shields(), e.payoff().counters());
        t.payoff = p.isEmpty() ? Payoff.NONE : p;
        return t;
    }

    /** Does the set untap our creatures once cast (an engine's untap)? */
    static boolean untapsOurs(Sel s) {
        for (Tpl t : s.tpls) {
            if (t.payoff.untap()) {
                return true;
            }
        }
        return false;
    }

    /** Can {@code sa} aim at {@code c}? Forge's own targeting check, with the activator set; false on any doubt. */
    static boolean canTargetLive(SpellAbility sa, Card c, Player who) {
        return canTarget(sa, c, who);
    }

    /** {@link #catalogue} aimed at once (no memo): for the occasional one-off question. */
    static List<Tpl> templates(Player who, List<Card> participants, boolean hand) {
        return aim(catalogue(who, hand), who, participants, (sa, c) -> canTarget(sa, c, who));
    }

    private static int sum(int[] c) {
        int s = 0;
        for (int x : c) {
            s += x;
        }
        return s;
    }

    /**
     * Our sets: nothing, then each action alone -- an ability at every count the mana pays, a spell once -- up to
     * {@code cap}. Combining two actions is not considered.
     */
    static List<Sel> singles(List<Tpl> tpls, List<Source> avail, int cap) {
        final List<Sel> out = new ArrayList<>();
        out.add(new Sel());
        for (Tpl t : tpls) {
            for (int c = 1; c <= t.max && out.size() < cap; c++) {
                final Sel s = new Sel();
                s.tpls.add(t);
                s.counts.add(c);
                if (!payInto(s, avail)) {
                    break;
                }
                out.add(s);
            }
        }
        return out;
    }

    /**
     * Every set of {@code tpls} payable together from {@code avail}, the empty set first, up to {@code cap}: each
     * action at one of its candidate counts ({@code counts}, per template) or not at all, a card from hand once.
     */
    static List<Sel> combos(List<Tpl> tpls, List<int[]> counts, List<Source> avail, int cap) {
        return combos(tpls, counts, avail, cap, null);
    }

    /**
     * {@link #combos} keeping only the sets {@code keep} accepts (null: all); the cap counts kept sets only, so a filter
     * never lets the sets it drops crowd out the ones it keeps.
     */
    static List<Sel> combos(List<Tpl> tpls, List<int[]> counts, List<Source> avail, int cap,
                            java.util.function.Predicate<Sel> keep) {
        final List<Sel> out = new ArrayList<>();
        out.add(new Sel());
        if (!tpls.isEmpty() && !avail.isEmpty()) {
            combo(tpls, counts, 0, new int[tpls.size()], avail, cap, out, new HashSet<>(), keep,
                    new Prefix(PayState.start(List.of(), avail, null)));
        }
        return out;
    }

    /** Combination nodes that paid only their own action, and those that paid their prefix again, by why. */
    static final java.util.concurrent.atomic.AtomicLong COMBO_EXTENDED = new java.util.concurrent.atomic.AtomicLong(),
            COMBO_REPAID_HOST = new java.util.concurrent.atomic.AtomicLong(),
            COMBO_REPAID_CAST = new java.util.concurrent.atomic.AtomicLong();

    /**
     * What a set of the combination search has committed: its payment so far, the creatures its sacrifices may feed on
     * and how many they take, and the life its taxes cost each caster. {@link #payHosts} builds one for a whole set; the
     * search extends its prefix's by one action.
     */
    static final class Prefix {
        final PayState pay;
        final Set<Card> fodder;
        int fed;
        final Map<Player, Integer> taxLife;

        Prefix(PayState pay) {
            this(pay, java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()), 0, new HashMap<>());
        }

        private Prefix(PayState pay, Set<Card> fodder, int fed, Map<Player, Integer> taxLife) {
            this.pay = pay;
            this.fodder = fodder;
            this.fed = fed;
            this.taxLife = taxLife;
        }

        Prefix copy() {
            final Set<Card> f = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
            f.addAll(fodder);
            return new Prefix(pay.copy(), f, fed, new HashMap<>(taxLife));
        }
    }

    private static void combo(List<Tpl> tpls, List<int[]> counts, int i, int[] chosen, List<Source> avail, int cap,
                              List<Sel> out, Set<Integer> handUsed, java.util.function.Predicate<Sel> keep, Prefix pre) {
        if (out.size() >= cap) {
            return;
        }
        if (i == tpls.size()) {
            final Sel s = new Sel();
            for (int j = 0; j < tpls.size(); j++) {
                if (chosen[j] > 0) {
                    s.tpls.add(tpls.get(j));
                    s.counts.add(chosen[j]);
                }
            }
            if (!s.isEmpty() && (keep == null || keep.test(s))) {
                // the set's payment is its prefix's, carried: paying it again would ask the same questions
                final Map<Tpl, List<ManaPlans.Commitment>> plans = new java.util.IdentityHashMap<>();
                final Map<Tpl, ManaPlans.Commitment> taxPlans = new java.util.IdentityHashMap<>();
                pre.pay.fillPlans(plans, taxPlans);
                s.paidBy = new ArrayList<>(pre.pay.out);
                s.plans = plans;
                s.taxPlans = taxPlans;
                out.add(s);
            }
            return;
        }
        combo(tpls, counts, i + 1, chosen, avail, cap, out, handUsed, keep, pre);   // not used
        final Tpl t = tpls.get(i);
        if (t.fromHand && handUsed.contains(t.host.getId())) {
            return;
        }
        for (int c : counts.get(i)) {
            chosen[i] = c;
            final Prefix next = extend(tpls, chosen, i, avail, pre);
            if (next == null) {
                continue;
            }
            if (t.fromHand) {
                handUsed.add(t.host.getId());
            }
            combo(tpls, counts, i + 1, chosen, avail, cap, out, handUsed, keep, next);
            if (t.fromHand) {
                handUsed.remove(t.host.getId());
            }
        }
        chosen[i] = 0;
    }

    /**
     * *** A NODE PAYS ITS OWN ACTION. *** {@code pre}, the set {@code tpls[0..i)} at {@code chosen}, with action
     * {@code i} added at {@code chosen[i]}, or null when the set cannot be paid. The action is paid from what the prefix
     * left, after it, as paying the whole set would pay it, except where the action changes how the prefix itself is
     * paid; then the set is paid again from the start ({@link #prefixOf}), counted: its host or helper leaves the
     * sources every action pays from, or it is a further target of a cast already in the set, which that cast is paid
     * with.
     */
    private static Prefix extend(List<Tpl> tpls, int[] chosen, int i, List<Source> avail, Prefix pre) {
        final Tpl t = tpls.get(i);
        if (t.tapsHost || t.sacsHost || t.helper != null) {
            COMBO_REPAID_HOST.incrementAndGet();
            return prefixOf(tpls, chosen, i + 1, avail);
        }
        for (int j = 0; j < i; j++) {
            if (chosen[j] > 0 && tpls.get(j).sa == t.sa) {
                COMBO_REPAID_CAST.incrementAndGet();
                return prefixOf(tpls, chosen, i + 1, avail);
            }
        }
        COMBO_EXTENDED.incrementAndGet();
        final Prefix n = pre.copy();
        if (t.fodder != null) {
            n.fodder.addAll(t.fodder);
            n.fed += chosen[i];
            if (n.fed > n.fodder.size()) {
                return null;                                   // more sacrifices than creatures to feed them
            }
        }
        final Tax tx = t.tax();
        if (tx.unreadable()) {
            return null;                                       // a tax this cannot read: the aim is not modelled
        }
        if (tx.life() > 0) {
            final Player caster = t.caster();
            if (n.taxLife.merge(caster, tx.life() * chosen[i], Integer::sum) > caster.getLife()) {
                return null;                                   // more life than the caster has: the tax cannot be paid
            }
        }
        final forge.game.GameEntity at = t.target != null ? t.target : t.face;
        final List<forge.game.GameEntity> targets = at == null ? null : new ArrayList<>(List.of(at));
        if (!n.pay.pay(t.use(chosen[i], targets), t, null)) {
            return null;
        }
        final Use tax = taxUseOf(tpls, chosen, i, i + 1);
        if (tax != null && !n.pay.pay(tax, null, t)) {
            return null;
        }
        return n;
    }

    /**
     * {@link #pay} for the actions {@code tpls[0..upto)} used {@code counts} times: a host that taps or is sacrificed
     * for its ability (board tricks) is no mana source in the same set, and two actions using one host cannot both
     * be paid (null). Without host use it is {@link #pay} itself.
     */
    static List<Card> payHosts(List<Tpl> tpls, int[] counts, int upto, int[] need, List<Source> avail) {
        return payHosts(tpls, counts, upto, need, avail, null);
    }

    /** {@link #payHosts}, the judge's plans of each cast recorded under its first template ({@code plansOut}, when given). */
    static List<Card> payHosts(List<Tpl> tpls, int[] counts, int upto, int[] need, List<Source> avail,
                               Map<Tpl, List<ManaPlans.Commitment>> plansOut) {
        return payHosts(tpls, counts, upto, need, avail, plansOut, null);
    }

    /** {@link #payHosts}, each taxed cast's tax plan recorded under its first template ({@code taxOut}, when given). */
    static List<Card> payHosts(List<Tpl> tpls, int[] counts, int upto, int[] need, List<Source> avail,
                               Map<Tpl, List<ManaPlans.Commitment>> plansOut, Map<Tpl, ManaPlans.Commitment> taxOut) {
        final Prefix p = prefixOf(tpls, counts, upto, avail);
        if (p == null) {
            return null;
        }
        if (plansOut != null) {
            p.pay.fillPlans(plansOut, taxOut);
        }
        return p.pay.out;
    }

    /** The set {@code tpls[0..upto)} at {@code counts}, paid from the start ({@link #payHosts}), or null when it cannot be. */
    static Prefix prefixOf(List<Tpl> tpls, int[] counts, int upto, List<Source> avail) {
        int fed = 0;
        Set<Card> pool = null;
        for (int j = 0; j < upto; j++) {
            final Tpl x = tpls.get(j);
            if (counts[j] > 0 && x.fodder != null) {
                if (pool == null) {
                    pool = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                }
                pool.addAll(x.fodder);
                fed += counts[j];
            }
        }
        if (pool != null && fed > pool.size()) {
            return null;                                       // more sacrifices than creatures to feed them
        }
        Map<Player, Integer> taxLife = null;
        for (int j = 0; j < upto; j++) {
            if (counts[j] <= 0) {
                continue;
            }
            final Tax tx = tpls.get(j).tax();
            if (tx.unreadable()) {
                return null;                                   // a tax this cannot read: the aim is not modelled
            }
            if (tx.life() > 0) {
                if (taxLife == null) {
                    taxLife = new HashMap<>();
                }
                taxLife.merge(tpls.get(j).caster(), tx.life() * counts[j], Integer::sum);
            }
        }
        if (taxLife != null) {
            for (Map.Entry<Player, Integer> e : taxLife.entrySet()) {
                if (e.getValue() > e.getKey().getLife()) {
                    return null;                               // more life than the caster has: the tax cannot be paid
                }
            }
        }
        Set<Card> hosts = null;
        for (int j = 0; j < upto; j++) {
            final Tpl x = tpls.get(j);
            if (counts[j] > 0 && (x.tapsHost || x.sacsHost)) {
                if (hosts == null) {
                    hosts = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                }
                if (!hosts.add(x.host)) {
                    return null;
                }
            }
            if (counts[j] > 0 && x.helper != null) {
                // the creature a granted ability taps: no mana from it, and no other action tapping it
                if (hosts == null) {
                    hosts = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                }
                if (counts[j] > 1 || !hosts.add(x.helper)) {
                    return null;
                }
            }
        }
        List<Source> left = avail;
        if (hosts != null) {
            left = new ArrayList<>(avail.size());
            for (Source s : avail) {
                if (!hosts.contains(s.card())) {
                    left.add(s);
                }
            }
        }
        final List<Tpl> firsts = new ArrayList<>();
        final List<Tpl> taxOf = new ArrayList<>();
        final List<Use> uses = usesOf(tpls, counts, upto, firsts, taxOf);
        final PayState st = PayState.start(uses, left, null);
        if (st == null) {
            return uses.isEmpty() ? new Prefix(PayState.empty()) : null;
        }
        for (int k = 0; k < uses.size(); k++) {
            if (!st.pay(uses.get(k), firsts.get(k), taxOf.get(k))) {
                return null;
            }
        }
        return new Prefix(st, pool == null ? java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>()) : pool,
                fed, taxLife == null ? new HashMap<>() : taxLife);
    }

    /** The tap-only cards of {@code avail} that can pay {@code t} (convoke: creatures; improvise: artifacts). */
    private static int tapOnlyCount(List<Source> avail, Tpl t) {
        final boolean conv = ManaPlans.convokes(t.sa);
        final boolean impr = ManaPlans.improvises(t.sa);
        if (!conv && !impr) {
            return 0;
        }
        int n = 0;
        for (Source s : avail) {
            n += s.tapOnly() && ((conv && s.card().isCreature()) || (impr && s.card().isArtifact())) ? 1 : 0;
        }
        return n;
    }

    /** The sources that can pay for {@code t} alone: all of them, less its host when its cost taps or sacrifices it. */
    private static List<Source> avail(Tpl t, List<Source> avail) {
        if (!t.tapsHost && !t.sacsHost && t.helper == null) {
            return avail;
        }
        final List<Source> left = new ArrayList<>(avail.size());
        for (Source s : avail) {
            if (s.card() != ((t.tapsHost || t.sacsHost) ? t.host : t.helper)) {
                left.add(s);
            }
        }
        return left;
    }

    /**
     * Can {@code sa} aim at {@code c} once this combat has tapped it ({@code tappedNow}: an attacker without vigilance)?
     * Forge's own check reads the live card, and a declaration has not tapped its attackers yet, so a "target tapped
     * creature" ability (Royal Assassin) is asked with its tapped requirement read as
     * met; every other part of the check is Forge's.
     */
    static boolean canTargetInCombat(SpellAbility sa, Card c, Player who, boolean tappedNow) {
        if (canTarget(sa, c, who)) {
            return true;
        }
        return tappedNow && !c.isTapped() && canTargetAs(sa, c, who, Set.of("tapped"));
    }

    /**
     * Forge's target check of {@code sa} on {@code c} with the properties {@code met} ("tapped", "attacking") taken as
     * true: each valid-target alternative with them removed, then the card's own targetability (hexproof, shroud,
     * protection). False when no alternative names one of them -- the live check then already said no -- or on doubt.
     */
    static boolean canTargetAs(SpellAbility sa, Card c, Player who, Set<String> met) {
        try {
            final forge.game.spellability.TargetRestrictions tr = sa.getTargetRestrictions();
            if (tr == null || tr.getValidTgts() == null) {
                return false;
            }
            boolean stripped = false;
            final String[] valid = tr.getValidTgts().clone();
            for (int i = 0; i < valid.length; i++) {
                final String v = valid[i];
                final int dot = v.indexOf('.');
                if (dot < 0) {
                    continue;
                }
                final StringBuilder props = new StringBuilder();
                for (String pr : v.substring(dot + 1).split("\\+")) {
                    if (met.contains(pr)) {
                        stripped = true;
                    } else {
                        props.append(props.length() == 0 ? "" : "+").append(pr);
                    }
                }
                valid[i] = props.length() == 0 ? v.substring(0, dot) : v.substring(0, dot) + "." + props;
            }
            if (!stripped) {
                return false;
            }
            if (sa.getActivatingPlayer() == null) {
                sa.setActivatingPlayer(who);
            }
            return c.canBeTargetedBy(sa) && c.isValid(valid, who, sa.getHostCard(), sa);
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.canTargetAs", e);
            return false;
        }
    }

    /**
     * One board ability of a player that removes a creature, as the race and the crack-back read it
     * (the race's board removal): destroy, {@code amount} damage, or -{@code amount} toughness; its mana
     * per use; whether it taps or sacrifices its host; whether its target must be tapped (an attacker without vigilance).
     */
    record Removal(SpellAbility sa, Card host, int kind, int amount, int[] cost, boolean tapsHost, boolean sacsHost,
                   boolean needsTapped) {
        /** Does it kill a creature of toughness {@code tough} that {@code survives} destruction (indestructible, regen)? */
        boolean kills(int tough, boolean survives) {
            return kind == DESTROY ? !survives : kind == DAMAGE ? !survives && tough <= amount : tough <= amount;
        }

        /** Can it aim at {@code c} as an attacker this turn: tapped unless vigilant, and attacking? */
        boolean canAimAtAttacker(Card c, Player who) {
            final boolean tapped = !c.hasKeyword(Keyword.VIGILANCE);
            if (needsTapped && !tapped) {
                return false;
            }
            return canTarget(sa, c, who) || canTargetAs(sa, c, who, Set.of("tapped", "attacking"));
        }
    }

    /**
     * {@code who}'s board abilities that remove a creature (destroy, damage, a shrink that takes toughness): the
     * board-trick reading of its battlefield, with {@code now} (a tap host that cannot act now is out) or not (the
     * race's later turns), {@code sacrifices} letting one-shot sacrifice abilities in.
     */
    static List<Removal> boardRemoval(Player who, boolean now, boolean sacrifices) {
        final List<Removal> out = new ArrayList<>();
        for (Entry e : catalogue(who, false, now)) {
            if (!e.sa().usesTargeting() || (e.sacsHost() && !sacrifices)) {
                continue;
            }
            final int kind;
            final int amount;
            if (e.kind() == DESTROY) {
                kind = DESTROY;
                amount = 0;
            } else if (e.kind() == DAMAGE) {
                kind = DAMAGE;
                amount = e.t();
            } else if (e.kind() == PUMP && e.t() < 0) {
                kind = PUMP;
                amount = -e.t();
            } else {
                continue;
            }
            boolean needsTapped = false;
            try {
                final String[] valid = e.sa().getTargetRestrictions().getValidTgts();
                for (String v : valid) {
                    needsTapped |= java.util.Arrays.asList(v.substring(v.indexOf('.') + 1).split("\\+")).contains("tapped");
                }
            } catch (RuntimeException ex) {
                Failures.fail("CombatTricks.boardRemoval", ex);
                continue;
            }
            out.add(new Removal(e.sa(), e.host(), kind, amount, e.cost(), e.tapsHost(), e.sacsHost(), needsTapped));
        }
        return out;
    }

    /** The combat keywords a set grants, per creature. */
    static Map<Card, List<String>> grants(Sel s) {
        final Map<Card, List<String>> g = new HashMap<>();
        for (Tpl t : s.tpls) {
            if (t.kind == PUMP && !t.kws.isEmpty() && t.target != null) {
                g.computeIfAbsent(t.target, k -> new ArrayList<>()).addAll(t.kws);
            }
            // Ride Down: the creatures its destroyed blocker was blocking gain trample, so they reach the
            // player though still blocked (CombatSolver: "its blockers gone: only trample reaches the player")
            final List<String> toBlocked = t.kind == DESTROY && t.target != null ? kwsToBlockedBy(t.sa) : null;
            if (toBlocked != null) {
                final forge.game.combat.Combat combat = t.target.getGame().getCombat();
                if (combat != null) {
                    for (Card a : combat.getAttackersBlockedBy(t.target)) {
                        g.computeIfAbsent(a, k -> new ArrayList<>()).addAll(toBlocked);
                    }
                }
            }
            for (Map.Entry<Card, List<String>> e : t.payoff.kws().entrySet()) {
                g.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).addAll(e.getValue());
            }
        }
        return g;
    }

    /**
     * Does a stack action leave the combat as it is -- life, mana, cards, untapping, a player as its target, or a pump
     * that grants nothing combat reads? Answering it is then never better than letting it resolve and re-planning.
     */
    static boolean leavesCombat(SpellAbility sa) {
        if (sa == null) {
            return false;
        }
        try {
            final ApiType api = sa.getApi();
            if (api == ApiType.GainLife || api == ApiType.LoseLife || api == ApiType.Mana || api == ApiType.Draw
                    || api == ApiType.Untap || api == ApiType.Scry) {
                return true;
            }
            if (sa.usesTargeting() && sa.getTargetCard() == null) {
                return true;                                   // it targets a player
            }
            return api == ApiType.Pump && num(sa, "NumAtt") == 0 && num(sa, "NumDef") == 0 && combatKws(sa).isEmpty();
        } catch (RuntimeException e) {
            Failures.fail("CombatTricks.leavesCombat", e);
            return false;
        }
    }

    /** Pump totals per creature of a set: {power, toughness} added, a damage spell as minus toughness. */
    static Map<Card, int[]> boosts(Sel s) {
        final Map<Card, int[]> b = new HashMap<>();
        for (int i = 0; i < s.tpls.size(); i++) {
            final Tpl t = s.tpls.get(i);
            final int n = s.counts.get(i);
            if (t.kind == PUMP) {
                final int[] x = b.computeIfAbsent(t.target, k -> new int[2]);
                x[0] += t.p * n;
                x[1] += t.t * n;
                // a counter removal that pumps its own host per counter removed (Hex Parasite: +1/+0
                // each): the host gains what the target lost
                final int[] per = t.sa.getApi() == ApiType.RemoveCounter ? selfPumpPerCounter(t.sa) : null;
                if (per != null && t.p < 0) {
                    final int[] h = b.computeIfAbsent(t.host, k -> new int[2]);
                    h[0] += per[0] * -t.p * n;
                    h[1] += per[1] * -t.p * n;
                }
                // the same amounts on every other creature of the target's name (Bile Blight): one that
                // reaches 0 toughness dies with the rest of the leaf's (CombatSolver: every boosted creature is checked)
                final int[] same = t.target != null ? sameNamePump(t.sa) : null;
                if (same != null) {
                    for (Player pl : t.target.getGame().getPlayers()) {
                        for (Card c : pl.getCreaturesInPlay()) {
                            if (c != t.target && c.getName().equals(t.target.getName())) {
                                final int[] y = b.computeIfAbsent(c, k -> new int[2]);
                                y[0] += same[0] * n;
                                y[1] += same[1] * n;
                            }
                        }
                    }
                }
            } else if (t.kind == DAMAGE) {
                b.computeIfAbsent(t.target, k -> new int[2])[1] -= t.t;
            } else if (t.kind == FIGHT && t.source != null) {
                // the fighter: its buff, and the damage the victim deals back marked as lost toughness (none for a bite)
                final FightSearch.Shape sh = FightSearch.shape(t.mode != null ? t.mode : targetingLink(t.sa));
                final int[] x = b.computeIfAbsent(t.source, k -> new int[2]);
                x[0] += t.p;
                x[1] += t.t - (sh == null ? 0 : FightSearch.backDamage(t.source, t.target, sh));
            }
            for (Map.Entry<Card, int[]> e : t.payoff.pump().entrySet()) {
                final int[] x = b.computeIfAbsent(e.getKey(), k -> new int[2]);
                x[0] += e.getValue()[0] * n;
                x[1] += e.getValue()[1] * n;
            }
        }
        return b;
    }
}
