package forge.azbridge;

import forge.ai.AiCostDecision;
import forge.ai.ComputerUtilAbility;
import forge.ai.ComputerUtilCost;
import forge.ai.ComputerUtilMana;
import forge.ai.PlayerControllerAi;
import forge.card.ColorSet;
import forge.card.mana.ManaCost;
import forge.game.GameEntity;
import forge.game.GameObject;
import forge.game.card.Card;
import forge.game.card.CardCollection;
import forge.game.card.CardCollectionView;
import forge.game.combat.Combat;
import forge.game.combat.CombatUtil;
import forge.game.cost.CostPartMana;
import forge.game.cost.CostPayment;
import forge.game.mana.ManaConversionMatrix;
import forge.game.player.DelayedReveal;
import forge.game.player.Player;
import forge.game.player.PlayerController;
import forge.game.player.PlayerActionConfirmMode;
import forge.game.spellability.AbilitySub;
import forge.game.spellability.OptionalCostValue;
import forge.game.spellability.SpellAbility;
import forge.game.spellability.TargetRestrictions;
import forge.LobbyPlayer;
import forge.game.Game;
import forge.game.zone.ZoneType;
import forge.game.zone.MagicStack;
import forge.util.collect.FCollectionView;

import org.apache.commons.lang3.tuple.ImmutablePair;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Who decides X for our seat: one owner for every X our seat plays. Reading X from a cost ({@link #hasXCost},
 * {@link #hasNonManaX}, {@link #xPaid}); the most X a cost can be paid for ({@link #affordableX}: Forge's leftover-mana
 * count capped by the planner, {@link #maxNonManaX}); the X >= 1 rule at enumeration ({@link #dropZeroX}) and at the
 * cast; the X lines an option is built from (a target that fixes X, {@link XTargets}; an X a resolution choice reads,
 * {@link XExpand#choiceOptions}); THE X OF EACH OPTION ({@link #xOf}), which everything that reads an option's X asks
 * (the lethal check, the probe's copy cast, the veto, the cast itself), staged at the pick and played at the cast
 * ({@link #decideAtCast}); and X for a cast no option staged, decided by the same rule ({@link #decide}). One per
 * controller, because the staged X belongs to that seat's next cast.
 *
 * <p>*** ONE X PER OPTION, DECIDED ONCE. *** An option's X used to exist only at its cast, so everything that judged the
 * option before the pick saw X unset: an Earthquake for the opponent's whole life was priced at X 0 and passed. Now the
 * option's X is decided the first time anything asks, for the option's own target, and that same X is what the cast
 * plays.
 */
final class XDecision {
    private final ExternalController ec;

    XDecision(ExternalController ec) {
        this.ec = ec;
    }

    /**
     * Does a part of this cost other than mana pay X (counters, life, sacrifices, discards)? Such an X is decided like a
     * mana X. Chandra Nalaar's -X is paid in loyalty (SubCounter<X/LOYALTY>); with only the mana cost checked nothing
     * set X, so she paid no loyalty and dealt no damage, whatever the policy aimed it at.
     */
    static boolean hasNonManaX(SpellAbility sa) {
        try {
            if (sa == null || sa.getPayCosts() == null) {
                return false;
            }
            for (forge.game.cost.CostPart p : sa.getPayCosts().getCostParts()) {
                if (!(p instanceof forge.game.cost.CostPartMana) && "X".equals(p.getAmount())) {
                    return true;
                }
            }
            return false;
        } catch (RuntimeException e) {
            Failures.fail("XDecision.hasNonManaX", e);
            return false;
        }
    }

    /** The largest X every non-mana part of the cost can pay (Forge's own per-part maximum), or -1 if none says. */
    static int maxNonManaX(SpellAbility sa, Player player) {
        int mx = Integer.MAX_VALUE;
        for (forge.game.cost.CostPart p : sa.getPayCosts().getCostParts()) {
            if (!(p instanceof forge.game.cost.CostPartMana) && "X".equals(p.getAmount())) {
                final Integer m = p.getMaxAmountX(sa, player, false);
                if (m != null) {
                    mx = Math.min(mx, m);
                }
            }
        }
        return mx == Integer.MAX_VALUE ? -1 : mx;
    }


    static boolean hasXCost(SpellAbility sa) {
        try {
            return sa != null && sa.getPayCosts() != null && sa.getPayCosts().getCostMana() != null
                    && sa.getPayCosts().getCostMana().getAmountOfX() > 0;
        } catch (RuntimeException e) {
            Failures.fail("XDecision.hasXCost", e);
            return false;
        }
    }

    /** The X this ability has been told to pay, or null while nothing has decided it. */
    static Integer xPaid(SpellAbility sa) {
        try {
            return sa == null ? null : sa.getXManaCostPaid();
        } catch (RuntimeException e) {
            Failures.fail("XDecision.xPaid", e);
            return null;
        }
    }

    /**
     * The most X {@code sa} can be paid for now: the planner's answer alone ({@link ManaPlans#maxPayableX}), from its
     * own sources, so a source Forge's AI does not count (Nykthos, a Signet) raises it. 0 when no X >= 1 has a plan
     * (two Springleaf Drums and one creature to tap) and when the planner cannot model the cost: such a cast is not
     * offered, as no cast the planner cannot say about is.
     */
    static int affordableX(SpellAbility sa, Player player) {
        final int planX = ManaPlans.maxPayableX(sa, player);
        if (planX == ManaPlans.NO_X_PLAN) {
            X_PLAN_ZERO.incrementAndGet();
            return 0;
        }
        if (planX < 0) {
            // a cost the planner cannot say about is not offered, as for every other cast (LegalMoves)
            LegalMoves.noPlanUnknown(sa);
            return 0;
        }
        return planX;
    }

    /** No plan pays the cost even at X 0: the cast is not offered. */
    static final java.util.concurrent.atomic.AtomicLong X_PLAN_ZERO = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** X IS NEVER 0 FOR OUR AGENT (user decision). ***
     *
     * <p>An ability whose only cost is {X} is FREE at X=0, and an X=0 activation that changes nothing
     * returns priority to an IDENTICAL state -- where a greedy (temperature 0) policy picks the
     * identical action again -- forever, until the game timeout kills it, holding its whole batch.
     * Vengeful Archon ({X}: prevent the next X damage) with every land tapped is the canonical case.
     *
     * <p>The cast path below asks Forge for the affordable X when nothing decided one, and when that is 0
     * it used to play the ability anyway. Refusing THERE is not enough: the option stays on the list and
     * a greedy net picks it again. So an X-cost ability is dropped at ENUMERATION unless X >= 1 is
     * affordable. X=0 is legal in Magic but almost never right in Limited (a 0/0 X creature cast for a
     * death trigger is the rare exception), and it is exactly the free, state-preserving action a greedy
     * policy can loop on.
     */
    List<SpellAbility> dropZeroX(List<SpellAbility> spells) {
        if (spells == null || spells.isEmpty()) {
            return spells;
        }
        List<SpellAbility> out = null;
        for (int i = 0; i < spells.size(); i++) {
            final SpellAbility sa = spells.get(i);
            boolean keep = true;
            if (hasXCost(sa) && XTargets.link(sa) == null) {   // a target-fixed X was checked against its targets' X
                try {
                    // The same call option-building already makes, on the same state: deterministic.
                    keep = affordableX(sa, ec.getPlayer()) >= 1;
                } catch (RuntimeException e) {
                    Failures.rethrowRetired(e);
                    Failures.fail("XDecision.dropZeroX.affordable", e);
                    X_FILTER_ERRORS.incrementAndGet();   // keep it: never drop a legal option on an error
                }
            }
            if (keep && hasNonManaX(sa)) {
                // an X paid by exiling, sacrificing, discarding or removing counters: the play-time rule refuses it when
                // those parts cannot pay X >= 1 (Harvest Pyre with an empty graveyard), so the option goes here too,
                // or a greedy policy re-picks the refused play
                try {
                    final int cap = maxNonManaX(sa, ec.getPlayer());
                    keep = cap >= 1;
                } catch (RuntimeException e) {
                    Failures.fail("XDecision.dropZeroX.nonManaX", e);
                    X_FILTER_ERRORS.incrementAndGet();
                }
            }
            if (keep && (hasXCost(sa) || hasNonManaX(sa)) && targetBound(sa, ec.getPlayer()) == 0) {
                // an X that must take X targets with none legal now (Return to the Ranks, no small creature in the
                // graveyard): the cast can only be X=0, which the play-time rule refuses, so a greedy policy re-picked it
                keep = false;
            }
            if (!keep) {
                X_ZERO_DROPPED.incrementAndGet();
                if (out == null) {
                    out = new ArrayList<>(spells.subList(0, i));
                }
            } else if (out != null) {
                out.add(sa);
            }
        }
        return out == null ? spells : out;
    }

    /** X-cost options dropped because X >= 1 was unaffordable; refusals at play time (MUST stay 0). */
    static final java.util.concurrent.atomic.AtomicLong X_ZERO_DROPPED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong X_ZERO_REFUSED = new java.util.concurrent.atomic.AtomicLong();
    /** The refused plays by card. */
    static final FailureKinds X_ZERO_KINDS = new FailureKinds();
    static final java.util.concurrent.atomic.AtomicLong X_FILTER_ERRORS = new java.util.concurrent.atomic.AtomicLong();

    static String xZeroByCard() {
        final StringBuilder sb = new StringBuilder();
        X_ZERO_KINDS.appendTo(sb, "");
        return sb.length() == 0 ? "" : " [refused by card: " + sb.toString().replace("failed ", "").trim()
                .replace(System.lineSeparator(), "; ") + "]";
    }

    /**
     * The card an X decision chose together with its X ({hostId, cardId, turn}, XExpand.choose), supplied when that
     * ability's choice is asked; null when none is pending.
     */
    volatile int[] pendingChoice;
    /** The X an X-choice option bundled ({hostId, x, turn}), played as it is when that ability announces X. */
    volatile int[] pendingX;
    static final java.util.concurrent.atomic.AtomicLong X_CHOICE_OPTIONS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong X_CHOICE_EMPTY = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong X_STAGED_PLAYED = new java.util.concurrent.atomic.AtomicLong();

    // The options of the current spell decision (beginOptions): each option's ability, bundled target key (-1 none), the
    // X it was built with (a target that fixes X, an X-choice line), and its X once decided (xOf).
    private List<SpellAbility> optSpells = List.of();
    private List<Integer> optTargets = List.of();
    private XExpand.Choice[] optFixed = new XExpand.Choice[0];
    private XExpand.Choice[] optX = new XExpand.Choice[0];
    private boolean[] optDone = new boolean[0];
    /** This decision's most-X per ability: the options of one ability (one per target) share its answer, asked once. */
    private final java.util.IdentityHashMap<SpellAbility, Integer> capOf = new java.util.IdentityHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong X_OPTION_DECIDED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong X_CAST_DECIDED = new java.util.concurrent.atomic.AtomicLong();

    /** A new spell decision's options, in order: {@code fixed} holds the X an option was built with, else null. */
    void beginOptions(List<SpellAbility> spells, List<Integer> targetKeys, List<XExpand.Choice> fixed) {
        optSpells = spells;
        optTargets = targetKeys;
        optFixed = fixed.toArray(new XExpand.Choice[0]);
        optX = new XExpand.Choice[spells.size()];
        optDone = new boolean[spells.size()];
        capOf.clear();
    }

    /**
     * The X option {@code idx} (0-based) plays, with the card a chained choice takes at it; null when it pays no X.
     * Decided the first time it is asked in this decision and kept, so every reader sees the one X the cast plays.
     */
    XExpand.Choice xOf(int idx) {
        if (idx < 0 || idx >= optDone.length) {
            return null;
        }
        if (!optDone[idx]) {
            // the bound first: xBound reads optX once the option is marked decided
            final Integer bound = optFixed[idx] != null ? null : abilityCap(optSpells.get(idx));
            optDone[idx] = true;
            optX[idx] = optFixed[idx] != null ? optFixed[idx]
                    : decideUnder(optSpells.get(idx), ec.bundledTargetEntity(optTargets.get(idx)), bound);
            if (optFixed[idx] == null && optX[idx] != null) {
                X_OPTION_DECIDED.incrementAndGet();
            }
        }
        return optX[idx];
    }

    /**
     * The most X option {@code idx} can pay, without deciding it: the X it was built with, else the cap {@link #decide}
     * chooses under. Null when it pays no X. For arithmetic that only needs a bound (is this option lethal at all?).
     */
    Integer xBound(int idx) {
        if (idx < 0 || idx >= optDone.length) {
            return null;
        }
        if (optDone[idx]) {
            return optX[idx] == null ? null : optX[idx].x();
        }
        if (optFixed[idx] != null) {
            return optFixed[idx].x();
        }
        return abilityCap(optSpells.get(idx));
    }

    /** This decision's most X for {@code sa}, asked once per ability (its options, one per target, share it). */
    private Integer abilityCap(SpellAbility sa) {
        if (!capOf.containsKey(sa)) {
            capOf.put(sa, cap(sa));                    // null too: an ability that pays no X is asked once
        }
        return capOf.get(sa);
    }

    /** The most X {@code sa} can pay now (every cost part and the spare mana); null when it pays no X. */
    private Integer cap(SpellAbility sa) {
        final Player me = ec.getPlayer();
        Integer cap;
        if (hasNonManaX(sa)) {
            int c = maxNonManaX(sa, me);
            if (hasXCost(sa)) {
                final int manaX = affordableX(sa, me);
                c = c < 0 ? manaX : Math.min(c, manaX);
            }
            cap = c;
        } else {
            cap = hasXCost(sa) ? affordableX(sa, me) : null;
        }
        if (cap == null) {
            return null;                               // pays no X
        }
        final int targets = targetBound(sa, me);
        return targets < 0 ? cap : Integer.valueOf(Math.min(cap, targets));
    }

    /**
     * *** X TARGETS NEED X LEGAL TARGETS. *** For an ability that must take X targets (TargetMin$ X: Return to the Ranks'
     * "return X target creature cards"), the number of legal targets it has now; -1 when its targets do not bound X.
     * X past it cannot be cast at all (the cast fails to target), so the bound is the X decision's as much as the
     * mana is: with none, the option's X is 0 and it is not offered (dropZeroX).
     */
    static int targetBound(SpellAbility sa, Player me) {
        int bound = -1;
        try {
            for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
                if (x.usesTargeting() && x.getTargetRestrictions() != null && "X".equals(x.getParam("TargetMin"))) {
                    x.setActivatingPlayer(me);
                    final int n = ExternalDecisionSupport.filterTargetCandidates(x, x.getTargetRestrictions()).size();
                    bound = bound < 0 ? n : Math.min(bound, n);
                }
            }
        } catch (RuntimeException e) {
            Failures.rethrowRetired(e);
            Failures.fail("XDecision.targetBound", e);
        }
        return bound;
    }

    /**
     * Our X for {@code sa} aimed at {@code target} (null: untargeted, or no single target): XExpand's choice up to the
     * most it can pay ({@link #cap}), the cap itself with no solver agent, 0 when nothing above 0 is payable (the X >= 1
     * rule then refuses the cast). Null when {@code sa} pays no X.
     */
    XExpand.Choice decide(SpellAbility sa, GameEntity target) {
        return decideUnder(sa, target, sa == null ? null : cap(sa));
    }

    /** {@link #decide} under a most-X already known ({@code cap}, null: pays no X). */
    private XExpand.Choice decideUnder(SpellAbility sa, GameEntity target, Integer cap) {
        if (cap == null) {
            return null;
        }
        if (cap <= 0) {
            return XExpand.Choice.of(0);
        }
        final NetAgent xa = ec.solverAgent();
        return xa == null ? XExpand.Choice.of(cap) : XExpand.choose(ec, xa, ec.getPlayer(), sa, cap, target);
    }

    /** The staged X if {@code sa} is the ability its option bundled it for, this turn; consumes it. */
    Integer takePendingX(SpellAbility sa) {
        final int[] p = pendingX;
        if (p == null || sa == null || sa.getHostCard() == null || sa.getHostCard().getId() != p[0]
                || ec.getGame() == null || ec.getGame().getPhaseHandler().getTurn() != p[2]) {
            return null;
        }
        pendingX = null;
        return p[1];
    }
    static final java.util.concurrent.atomic.AtomicLong X_CHOICE_SUPPLIED = new java.util.concurrent.atomic.AtomicLong();

    /** The pending X-chained card if this is its ability's choice and it is offered; consumes the pending choice. */
    Card takeXChoice(Iterable<? extends GameEntity> options, SpellAbility sa) {
        final Integer forced = XExpand.FORCED_CHOICE.get();
        final int[] p = pendingChoice;
        final int want;
        if (forced != null) {
            want = forced;
        } else if (p != null && sa != null && sa.getHostCard() != null && sa.getHostCard().getId() == p[0]
                && ec.getGame() != null && ec.getGame().getPhaseHandler().getTurn() == p[2]) {
            pendingChoice = null;
            want = p[1];
        } else {
            return null;
        }
        for (GameEntity o : options) {
            if (o instanceof Card c && c.getId() == want) {
                if (forced == null) {
                    X_CHOICE_SUPPLIED.incrementAndGet();
                }
                return c;
            }
        }
        return null;
    }

    /**
     * Drops what an earlier pick staged: a pick stages only its own X and chained card, so nothing an unplayed earlier
     * option staged can reach a later cast of the same card in the same turn.
     */
    void clearStaged() {
        pendingX = null;
        pendingChoice = null;
    }

    /** The picked option's X ({@link #xOf}), staged for its cast, with the card a chained choice takes at it. */
    /**
     * A pre-combat line's X for its cast at several targets (PreCombat.trickSets: read with every target set, so a
     * per-target raise lowers it): staged for {@code hostId}'s cast this turn, ahead of the option's own X.
     */
    void stageLineX(int hostId, int x) {
        lineX = ec.getGame() == null ? null : new int[]{hostId, x, ec.getGame().getPhaseHandler().getTurn()};
    }

    private volatile int[] lineX;

    void stagePicked(SpellAbility picked, int idx) {
        final XExpand.Choice c = xOf(idx);
        if (c == null || picked.getHostCard() == null || ec.getGame() == null) {
            return;
        }
        final int turn = ec.getGame().getPhaseHandler().getTurn();
        final int[] lx = lineX;
        lineX = null;
        if (lx != null && lx[0] == picked.getHostCard().getId() && lx[2] == turn) {
            pendingX = lx;                             // the line's X at its targets, not the one-target option's
            return;
        }
        pendingX = new int[]{picked.getHostCard().getId(), c.x(), turn};
        if (c.cardId() >= 0) {
            pendingChoice = new int[]{picked.getHostCard().getId(), c.cardId(), turn};
        }
    }

    /** The first entity any link of {@code sa} targets now, or null. */
    private static GameEntity firstTarget(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.usesTargeting() && x.getTargets() != null) {
                for (GameEntity t : x.getTargets().getTargetEntities()) {
                    return t;
                }
            }
        }
        return null;
    }

    /** One option per (target, the X it fixes) for an ability whose target fixes X ({@link XTargets#lines}). */
    List<int[]> targetLines(SpellAbility sa) {
        return XTargets.lines(sa, ec.getPlayer(), affordableX(sa, ec.getPlayer()));
    }

    /** One option per (X, card) line for an X a resolution choice reads, or null when its X is not such an X
     *  ({@link XExpand#choiceOptions}). */
    List<int[]> choiceLines(SpellAbility sa) {
        return XExpand.choiceOptions(sa, ec.getPlayer(), maxNonManaX(sa, ec.getPlayer()), hasXCost(sa));
    }

    /**
     * *** X BEFORE TARGETS WHEN THE TARGET FIXES X (XTargets). *** The X the option was built for is written before
     * its targets are set up, so the target is legal; true when it was (nothing at the cast re-decides it).
     */
    boolean fixedByTarget(SpellAbility sa) {
        if (XTargets.link(sa) != null) {
            final Integer tx = takePendingX(sa);
            if (tx != null) {
                sa.setXManaCostPaid(tx);
                XTargets.CASTS.incrementAndGet();
                return true;
            }
        }
        return false;
    }

    /**
     * X at the cast of our seat's chosen ability: the X its option staged at the pick ({@link #stagePicked}), or, for a
     * cast no option staged (an untap step's spell cast at a later priority, a cast Forge chose for a delegated
     * decision), decided here by the same rule ({@link #decide}), aimed at the targets it already holds; then the X >= 1
     * rule. False when the rule refuses the play. {@code xFixedByTarget}: the target fixed X ({@link #fixedByTarget}), so
     * there is nothing to decide and the rule does not apply.
     */
    boolean decideAtCast(SpellAbility sa, boolean xFixedByTarget) {
        if (!xFixedByTarget && (hasXCost(sa) || hasNonManaX(sa)) && ec.isLiveGameController()) {
            final Integer staged = takePendingX(sa);
            if (staged != null) {
                sa.setXManaCostPaid(staged);
                X_STAGED_PLAYED.incrementAndGet();
            } else {
                final XExpand.Choice c = decide(sa, firstTarget(sa));
                if (c != null) {
                    sa.setXManaCostPaid(c.x());
                    X_CAST_DECIDED.incrementAndGet();
                    if (c.cardId() >= 0 && ec.getGame() != null) {
                        pendingChoice = new int[]{sa.getHostCard().getId(), c.cardId(),
                                ec.getGame().getPhaseHandler().getTurn()};
                    }
                }
            }
        }
        // a target-fixed X is legal at 0 (Spell Blast on a spell with mana value 0): the X >= 1 rule is for an X we choose
        if (!xFixedByTarget && (hasXCost(sa) || hasNonManaX(sa)) && ec.isLiveGameController()) {
            final Integer xNow = xPaid(sa);
            if (xNow == null || xNow < 1) {
                // The enumeration filter should make this unreachable; refusing and COUNTING it means a
                // missed path shows up in the readout instead of as another timeout loop.
                if (X_ZERO_REFUSED.incrementAndGet() <= 5) {
                    System.out.println("  [x-refused] " + sa.getHostCard() + " X=" + xNow + " mana X " + hasXCost(sa)
                            + " affordable " + (hasXCost(sa) ? affordableX(sa, ec.getPlayer()) : -1) + " plan X "
                            + (hasXCost(sa) ? ManaPlans.maxPayableX(sa, ec.getPlayer()) : -1) + " | " + sa + LogTag.where(ec.getGame()));
                }
                X_ZERO_KINDS.record(sa.getHostCard() == null ? "?" : sa.getHostCard().getName(), null);
                return false;
            }
        }
        return true;
    }
}
