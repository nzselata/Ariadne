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
 * Forge {@code PlayerController} that routes every in-game decision to whichever decider is
 * currently in charge: an in-process decider (net, solvers, heads) or whoever submits a move while
 * waitForChoice blocks, Forge's own AI (super.*, via useForgeAiDelegate), or auto-resolution inside
 * a lookahead copy (isSimulating). One controller class serves live play and lookahead copies,
 * instead of duplicating Forge's PlayerController surface per mode.
 */
public final class ExternalController extends PlayerControllerAi {
    private final int playerIndex;
    private final int birthGeneration;
    private final ExternalLobbyPlayer lobbyPlayer;
    /** This seat's cross-turn combat-solver state: its last attack, worst responses, crack-back plan (CombatSolver.Memo). */
    final CombatSolver.Memo solverMemo = new CombatSolver.Memo();
    /** This turn's pre-combat line (PreCombat.Line): what the root chose, followed until attackers are declared. */
    /**
     * *** THE SWEEP-HOLD BAN, AUDITED WHERE A CAST LEAVES THIS SEAT. *** Every pick of ours is replaced before it gets
     * here while the ban lasts (NetAgent.sweepBan); the banned creature cast reaching this point inside the ban is a path
     * the ban misses, counted (SWEEP_BAN_LEAKED, in the batch's done.properties) and printed.
     */
    private void sweepBanAudit(SpellAbility sa) {
        final Game g = getGame();
        if (sweepBanName == null || g == null || g.getPhaseHandler() == null
                || !NetAgent.sweepBanLive(this, g) || !NetAgent.castsCreature(sa)
                || !sweepBanName.equals(sa.getHostCard().getName())) {
            return;
        }
        SWEEP_BAN_LEAKED.incrementAndGet();
        System.out.println("SWEEP BAN LEAK: " + sweepBanName + " cast on turn " + g.getPhaseHandler().getTurn()
                + " (ban until " + sweepBanUntil + ")");
    }

    static final java.util.concurrent.atomic.AtomicLong SWEEP_BAN_LEAKED = new java.util.concurrent.atomic.AtomicLong();

    PreCombat.Line preLine;
    /** The cards this seat is holding (HoldOptions), in the order they were planned. */
    final java.util.List<HoldOptions.Plan> holdPlans = new java.util.ArrayList<>();
    /** The turn this seat passed with "pass the turn" (HoldOptions), or -1. */
    int passTurn = -1;
    /** An idle replay's card (NetAgent.idlePass): not cast again by this seat during turn {@code withholdTurn}. */
    String withholdName;
    int withholdTurn = -1;
    /**
     * A sweep-hold replay (SelfPlay.ROLL_SWEEP_HOLD, NetAgent.sweepHold): before turn {@code sweepBanUntil} -- our next
     * turn -- this seat casts no creature spell of this name, by any pick (the policy's or a solver's) and holds none
     * for a window: the replay asks what keeping that creature out of our own sweeper's way is worth, so casting it a
     * priority window later would empty it. Null = none.
     */
    String sweepBanName;
    int sweepBanUntil = -1;
    /** TapEngine's token prototypes on this seat's live game, by token script (built once, reused by every outcome). */
    final Map<String, List<forge.game.card.Card>> tapEngineTokens = new java.util.concurrent.ConcurrentHashMap<>();
    /** Bind: a spell or ability of the opponent was on the stack at one of our decisions and has not yet been followed
     *  by an empty-stack decision (the re-plan after it resolved). */
    boolean bindTheirItemSeen;
    /** The plan whose window this spell decision is, taken before any pick (HoldOptions.takeDue), or null. */
    HoldOptions.Plan holdDue;
    /** A hold was just planned on our own turn: ask the same spell decision again (HoldOptions). */
    boolean holdReask;
    private final AtomicBoolean waiting = new AtomicBoolean(false);
    private final AtomicInteger chosenMoveId = new AtomicInteger(-1);
    private volatile String decisionType = "";
    private volatile String decisionPrompt = "";
    private volatile List<ExternalDecisionOption> pendingOptions = List.of();
    private volatile List<SpellAbility> pendingSpells = List.of();
    // Parallel to pendingSpells: the pre-chosen target entity-id bundled into each spell option
    // (-1 = no bundled target). Bundling a single-target spell's target INTO the spell candidate
    // (like combat bundles creature+target) is what lets search evaluate each (spell,target) pair
    // via the value head -- targets can't be searched as a separate sub-decision (resume_line can't
    // reconstruct mid-cast sub-choices). Set when a spell option is chosen; consumed in chooseTargetsFor.
    private volatile List<Integer> pendingSpellTargets = List.of();
    /** Parallel to pendingSpells: the {X, card id} an X-choice option bundles (XExpand.choiceOptions), or null. */
    private volatile List<int[]> pendingSpellChoices = List.of();
    /** Parallel to pendingSpells, by option position: a fight option's fighter (FightSearch), its target the victim. */
    private volatile Map<Integer, Integer> pendingSpellFighters = Map.of();
    /** Parallel to pendingSpells: the X a target-fixed-X option's target makes legal (XTargets), or null. */
    /** Target key -> its interchangeable representative's key, for the spell decision on offer (collapseTargets). */
    private volatile Map<Integer, Integer> pendingTargetRep = Map.of();
    /** Forge's own target when its pick matched an option through a representative, and that option's index. */
    private int forgeRawTarget = -1;
    private int forgeRawIdx = -1;

    /**
     * A spell's per-target options keep ONE of each set of interchangeable card targets, and
     * a targeted untap drops the targets that are not tapped. Interchangeable: same name, controller, owner, zone and
     * every piece of observable state (interchangeKey) -- the net could tell them apart only by board slot, so they
     * are one choice, and one ability offering every land padded every batch it was in. An untap of an untapped
     * card changes nothing. Both are facts of the game, not judgements of value.
     */
    static final java.util.concurrent.atomic.AtomicLong TARGETS_MERGED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNTAPS_DROPPED = new java.util.concurrent.atomic.AtomicLong();

    private static List<GameEntity> collapseTargets(SpellAbility sa, List<GameEntity> tgts, Map<Integer, Integer> reps) {
        final boolean untap = sa.getApi() == forge.game.ability.ApiType.Untap;
        final Map<String, GameEntity> byKey = new java.util.LinkedHashMap<>();
        final List<GameEntity> out = new ArrayList<>(tgts.size());
        for (GameEntity t : tgts) {
            if (t instanceof Card c) {
                if (untap && !c.isTapped()) {
                    UNTAPS_DROPPED.incrementAndGet();
                    continue;
                }
                final GameEntity first = byKey.putIfAbsent(interchangeKey(c), c);
                if (first != null) {
                    reps.put(targetKey(c), targetKey(first));
                    TARGETS_MERGED.incrementAndGet();
                    continue;
                }
            }
            out.add(t);
        }
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong CHOICES_MERGED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * A card choice's options with ONE card of each interchangeable set (interchangeKey), in first-seen order: the same
     * collapse a spell's targets get. Copies the net could tell apart only by board slot are one choice -- picking any
     * of them is the same move -- and a token army offered one option per token padded its decision to hundreds of
     * candidates. The pick is the set's first card.
     */
    private static List<Card> collapseChoices(List<Card> cards) {
        final Map<String, Card> byKey = new java.util.LinkedHashMap<>();
        for (Card c : cards) {
            if (byKey.putIfAbsent(interchangeKey(c), c) != null) {
                CHOICES_MERGED.incrementAndGet();
            }
        }
        return new ArrayList<>(byKey.values());
    }

    /** Everything observable about a card that a target choice could depend on; equal keys = interchangeable. */
    private static String interchangeKey(Card c) {
        final StringBuilder k = new StringBuilder(c.getName()).append('|')
                .append(c.getController() == null ? -1 : c.getController().getId()).append('|')
                .append(c.getOwner() == null ? -1 : c.getOwner().getId()).append('|')
                .append(c.getZone() == null ? "" : c.getZone().getZoneType()).append('|')
                .append(c.isTapped()).append(c.isSick()).append(c.isFaceDown()).append(c.isToken())
                .append(c.isPhasedOut()).append('|')
                .append(c.getType()).append('|')
                .append(c.getNetPower()).append('/').append(c.getNetToughness()).append('/').append(c.getDamage())
                .append('|').append(c.getCounters()).append('|');
        c.getKeywords().stream().map(Object::toString).sorted().forEach(s -> k.append(s).append(';'));
        k.append('|');
        if (c.isAttachedToEntity()) {
            k.append("on").append(c.getEntityAttachedTo().getId());
        }
        if (c.hasCardAttachments()) {
            c.getAttachedCards().forEach(a -> k.append('+').append(a.getId()));      // an attachment makes it unique
        }
        final forge.game.combat.Combat cb = c.getGame() == null ? null : c.getGame().getCombat();
        if (cb != null && (cb.isAttacking(c) || cb.isBlocking(c))) {
            k.append("combat").append(c.getId());                                    // in combat: never merged
        }
        return k.toString();
    }
    private volatile int pendingForcedTarget = -1;
    /** A spell to cast once this seat's untap step has resolved (UntapRamp); null when no plan is under way. */
    volatile UntapRamp.Pending untapPending;
    /** UntapRamp's per-spell steps and planner plans for this player's enumerations. Held HERE, by the game's own
     *  controller, so they die with the game: a static weak-keyed map leaked every game, because a step's cards (and a
     *  plan's sources) reach the spell it is keyed by. Only the game's thread touches them. */
    final java.util.IdentityHashMap<forge.game.spellability.SpellAbility, UntapRamp.Step> azUntapSteps =
            new java.util.IdentityHashMap<>();
    final java.util.IdentityHashMap<forge.game.spellability.SpellAbility, ManaPlans.Commitment> azPlanned =
            new java.util.IdentityHashMap<>();
    // Parallel to pendingSpells, on the same principle as pendingSpellTargets: the card ids this
    // candidate commits to tapping (null = let Forge choose). Which sources pay is a real decision
    // whenever two payments leave different colors untapped, and it is decided DURING the cast, so
    // like targeting it can only reach search by riding along in the spell candidate.
    private volatile List<ManaPlans.Commitment> pendingSpellPlans = List.of();
    /** This seat's payment executor: the chosen plan's staged one-shots and their execution. */
    final PaymentExecutor payment = new PaymentExecutor(this);
    /** This seat's X decisions: the X >= 1 rule, the X lines of its options, the staged X of a pick, X at the cast. */
    final XDecision xDecision = new XDecision(this);
    // Parallel to pendingSpells: the charm MODE a candidate bundles (null = none), one of the charm's own
    // "Choices" sub-abilities, so identity names it. Consumed by chooseModeForAbility during the cast.
    private volatile List<AbilitySub> pendingSpellModes = List.of();
    private volatile AbilitySub pendingForcedMode = null;
    private volatile boolean preparingDecision = false;
    private volatile boolean forgeAiDelegate = false;
    private final ExternalChoiceWaiter choiceWaiter = this::waitForChoice;









    /**
     * Set while this thread drives a lookahead copy (CombatRollout, XExpand). The copy runs
     * synchronously on the calling thread, so its ExternalControllers see this flag and
     * auto-resolve their decisions instead of blocking forever on a move that will never arrive.
     * The live game runs on its own thread, where this stays false.
     */
    static final ThreadLocal<Boolean> SIMULATING = ThreadLocal.withInitial(() -> Boolean.FALSE);

    static void setSimulating(boolean on) {
        SIMULATING.set(on);
    }

    static boolean isSimulating() {
        return Boolean.TRUE.equals(SIMULATING.get());
    }

    /**
     * Decisions reaching the net's decider from a controller attached to a CLONE, not the live game.
     *
     * <p>Nonzero means a hypothetical line is being answered by the policy and recorded as if it
     * were real play -- the defect that put one attacker in a replay four times. It is expected to
     * be nonzero ONLY while a 1-ply expansion is running with its thread-local unset, which is a
     * bug; the expansion sets {@link #setSimulating}, so this must stay 0.
     */
    static final java.util.concurrent.atomic.AtomicLong CLONE_DECISIONS =
            new java.util.concurrent.atomic.AtomicLong();
    /** Decisions asked by a game whose session was already closed: a halted game that had not yet stopped. */
    static final java.util.concurrent.atomic.AtomicLong ZOMBIE_DECISIONS =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * Is this controller attached to the session's LIVE game, rather than to a clone of it?
     *
     * The SIMULATING ThreadLocal above only covers OUR simulation entry points
     * (CombatRollout and XExpand set it around their copies). Forge's own GameSimulator runs on
     * the GAME THREAD, where that flag is false -- so when Forge's simulation AI searched, every
     * hypothetical line it explored reached the `isForgeAiSession() && !isSimulating()`
     * branch and was CAPTURED AS A REAL DECISION. Observed immediately: a depth-3 replay recorded
     * Kargan Dragonrider declared as an attacker four times in one turn, once per line searched,
     * where a heuristic-AI game records exactly one commit row per attacker plus one "done".
     *
     * The clone is trivially identifiable: GameCopier builds a NEW Game, so a controller whose
     * game is not the session's live game is by construction inside somebody's simulation. That
     * test does not care WHOSE simulator it is, which is why it covers Forge's as well as ours.
     *
     * Only the RECORDING is affected -- the clone's declareAttackers acts on the clone's Combat,
     * so live play was never corrupted -- but the recorded replay is what every downstream
     * analysis and any future training run reads.
     */
    /** The session this controller's player belongs to (NetAgent refuses decisions from a RETIRED one). */
    GameSession ownerSession() {
        return lobbyPlayer == null ? null : lobbyPlayer.getSession();
    }

    static String xZeroReadout() {
        return String.format("X >= 1 RULE: %,d X-cost options dropped (X=1 unaffordable), %,d played-at-X<1 refusals "
                        + "(MUST be 0 -- a path the filter missed), %,d filter errors (option kept)",
                XDecision.X_ZERO_DROPPED.get(), XDecision.X_ZERO_REFUSED.get(), XDecision.X_FILTER_ERRORS.get()) + XDecision.xZeroByCard()
                + String.format(" | AUTO-REGEN: %,d regenerations played (%,d against the stack), %,d through an untap step "
                                + "first, %,d held back for a combat trick, %,d regenerate options kept from the policy | "
                                + "TARGET SANITY: %,d self-harm options dropped, %,d optional triggers declined (every target self-harm)",
                        AUTO_REGEN_PLAYED.get(), AUTO_REGEN_STACK.get(), AUTO_REGEN_STEPPED.get(), AUTO_REGEN_YIELDED.get(),
                        REGEN_DROPPED.get(),
                        SELF_HARM_DROPPED.get(), SELF_HARM_DECLINED.get())
                + " | " + FightSearch.report() + ", " + CHARM_FIGHT_MODES.get() + " of them charm modes | LAND FETCH: " + LAND_FETCH_OFFERED.get()
                + " offered, " + LAND_FETCH_HELD.get() + " held back (no land drop to fill or no spell it enables) | "
                + RegenSearch.report()
                + String.format(" | FAILED PLAYS: %,d (MUST be 0 -- an option offered that its payment refused) | STRIVE: "
                                + "%,d extra targets withheld (unpayable)", PLAYS_FAILED.get(), STRIVE_TARGETS_WITHHELD.get())
                + String.format(" | LAND RULE: %,d sevens mulliganed (0-1 / 6-7 lands)", MULL_LAND_RULE.get())
                + String.format(" | CHARMS: %,d modes staged, %,d lost, %,d Forge modes unmapped, %,d feature "
                                + "copies failed | TRIGGER TARGETS: %,d chosen by us",
                        CHARM_MODE_STAGED.get(), CHARM_MODE_LOST.get(),
                        CHARM_MODE_UNMAPPED.get(), CHARM_FEATURE_COPY_FAILED.get(),
                        TRIGGER_TARGETS_OURS.get())
                + String.format(" | DOES NOTHING: %,d abilities and %,d modes not offered (they would resolve to nothing)",
                        NOTHING_ABILITY_DROPPED.get(), NOTHING_MODE_DROPPED.get())
                + String.format(" | FORGE SPELLS WITH NO LEGAL OPTION (not written): %,d", FORGE_SPELL_NOT_LEGAL.get())
                + String.format(" | TARGET COLLAPSE: %,d interchangeable merged, %,d no-op untaps dropped, "
                        + "%,d interchangeable card-choice options merged",
                        TARGETS_MERGED.get(), UNTAPS_DROPPED.get(), CHOICES_MERGED.get())
                + String.format(" | STACK TARGETS: %,d spells offered by their card, %,d cards aimed as the spell",
                        ExternalDecisionSupport.STACK_SPELLS_ADDED.get(),
                        STACK_CARD_RETARGETED.get())
                + String.format(" | FORGE SEAT ANSWERS: %,d answered by Forge, %,d failed (our path played)",
                        FORGE_SUB_ANSWERED.get(), FORGE_SUB_FAILED.get())
                + String.format(" | MANA PLANS: %,d applied, %,d abandoned (%,d tapped a card twice: MUST be 0), %,d"
                                + " untap-step casts ran the rest of their plan; Forge payments mapped %,d, unmapped %,d; %s",
                        PaymentExecutor.MANA_PLAN_APPLIED.get(), PaymentExecutor.MANA_PLAN_ABANDONED.get(),
                        PaymentExecutor.FLOAT_DOUBLE_TAP.get(), PaymentExecutor.FLOAT_STEP_DONE.get(),
                        FORGE_PLAN_MAPPED.get(), FORGE_PLAN_UNMAPPED.get(),
                        "bundle activations floated " + new java.util.TreeMap<>(PaymentExecutor.BUNDLES_FLOATED) + ", "
                                + ManaPlans.unmodelledReadout() + "; convoke/improvise: " + LegalMoves.TAP_PAY_LEGAL.get()
                                + " offers legal only by tapping, " + PaymentExecutor.TAP_PAY_TAPPED.get() + " cards tapped by plans"
                                + "; phyrexian/{2/X}: " + PaymentExecutor.CHOICE_PIPS_ASSIGNED.get() + " payments assigned, "
                                + PaymentExecutor.PHYREXIAN_LIFE.get() + " pips paid with life; riders: draws priced "
                                + RIDER_DRAWS_PRICED.get() + ", multi-draws unpriced " + RIDER_DRAWS_UNPRICED.get()
                                + ", other unpriced " + new java.util.TreeMap<>(RIDERS_UNPRICED)
                                + "; X: no plan pays even X 0, not offered " + XDecision.X_PLAN_ZERO.get()
                                + ", X candidates the exact search refuted " + ManaPlans.X_BOUND_STEPPED.get()
                                + "; casts Forge allowed that no plan pays, not offered: " + LegalMoves.NO_PLAN_REFUSED.get()
                                + "; casts the planner could not say about, not offered (by card): "
                                + new java.util.TreeMap<>(LegalMoves.NO_PLAN_UNKNOWN)
                                + "; chosen casts with no plan when they executed, dropped: " + EXEC_NO_PLAN.get()
                                + " (own-exile refusals " + LegalMoves.OWN_EXILE_REFUSED.get()
                                + "); plans dropped with no permanent left for a tap-another cost: "
                                + ManaPlans.TAP_OTHER_SHORT.get() + " (spell tap costs kept " + ManaPlans.TAP_COST_KEPT.get()
                                + "); spell shards not planned: "
                                + new java.util.TreeMap<>(ManaPlans.UNSUPPORTED_SHARDS))
                + String.format(" | UNLESS COSTS: %,d not offered (unpayable), %,d paid, %,d payments failed; their mana "
                                + "planned by the judge %,d, left to Forge (no plan) %,d",
                        UNLESS_UNPAYABLE.get(), UNLESS_PAID.get(), UNLESS_PAY_FAILED.get(), UNLESS_MANA_PLANNED.get(),
                        UNLESS_NO_PLAN.get())
                + String.format(" | NO SACRIFICE ALONE: %,d plans dropped, %,d spells not offered",
                        ManaPlans.SAC_ALONE_PLANS.get(),
                        ManaPlans.SAC_ALONE_SPELLS.get())
                + String.format(" | CONTROL-CHANGE RE-ENTRIES stopped: %,d",
                        forge.game.GameAction.AZ_CONTROL_REENTRIES.get())
                + String.format(" | JUDGE PAYS: %,d casts paid by the judge's plan (%,d plans ranked), %,d with no plan"
                                + " (Forge paid); %,d kept plans paid",
                        JUDGE_PAID.get(),
                        JUDGE_PLANS_RANKED.get(), JUDGE_NO_PLAN.get(), PLANS_KEPT.get())
                + String.format(" | JUDGE RANKINGS: %,d questions valued their plans, %.1f s wall",
                        JUDGE_RANK_CALLS.get(), JUDGE_RANK_NS.get() / 1e9)
                + String.format(" | KEPT PLANS: main ranked %,d, per-free-set ranked %,d / kept %,d, on copies ranked %,d;"
                                + " live repeats staged %,d, not staged (no joint plan) %,d",
                        PLANS_MAIN_RANKED.get(), PLANS_PER_FREE_RANKED.get(), PLANS_PER_FREE_KEPT.get(),
                        PLANS_COPY_RANKED.get(), NetAgent.REPEAT_STAGED.get(), NetAgent.REPEAT_UNSTAGED.get())
                + String.format(" | PLAN CAPS: %,d boards past the combination cap planned greedily, %,d too wide to plan at all,"
                                + " %,d spells past the plan cap"
                                + " | FORGE PAID WASTEFULLY: %,d (labelled with the closest dominating plan)"
                                + " | PLANS PER SPELL: %s",
                        ManaPlans.COMBOS_GREEDY.get(), ManaPlans.TOO_MANY_COMBOS.get(), ManaPlans.TOO_MANY_PLANS.get(),
                        FORGE_PLAN_DOMINATED.get(),
                        ManaPlans.planCountHistogram())
                + (ManaPlans.PLAN_WALK_AUDIT ? String.format(" | PLAN WALK AUDIT: %,d boards walked both ways, %,d MISMATCHED"
                        + " (must be 0); ALLOCATION PRUNING AUDIT: %,d searched both ways, %,d MISMATCHED (must be 0);"
                        + " PLAN EXISTENCE AUDIT: %,d answered both ways, %,d MISMATCHED (must be 0)",
                        ManaPlans.PLAN_WALK_AUDITED.get(), ManaPlans.PLAN_WALK_MISMATCH.get(), ManaPlans.ALLOC_AUDITED.get(),
                        ManaPlans.ALLOC_MISMATCH.get(), ManaPlans.EXISTENCE_AUDITED.get(), ManaPlans.EXISTENCE_MISMATCH.get())
                        : "")
                + " | " + ManaPlans.profReadout()
                + " | " + CostSolver.readout() + " | " + DivisionSolver.readout() + " | " + routingReadout();
    }


    /**
     * Is {@code p} decided by the live game's own controller, outside any simulation? *** LOOKAHEAD COPIES KEEP FORGE'S
     * LEGALITY. *** A copy's player is run by a RolloutController or by a clone of this controller, and neither plays the
     * rule picks that finish an untap step: a step started there was left half played, biasing what the copy valued.
     */
    static boolean livePlayer(Player p) {
        return p != null && p.getController() instanceof ExternalController ec && ec.isLiveGameController()
                && !isSimulating();
    }

    boolean isLiveGameController() {
        GameSession s = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        return s != null && s.liveGame() != null && s.liveGame() == getGame();
    }

    public ExternalController(Game game, Player player, LobbyPlayer lobby) {
        super(game, player, lobby);
        if (lobby instanceof ExternalLobbyPlayer external) {
            this.playerIndex = external.getSlot();
            this.lobbyPlayer = external;
            GameSession session = external.getSession();
            this.birthGeneration = session == null ? 0 : session.getGeneration();
        } else {
            this.playerIndex = 0;
            this.lobbyPlayer = null;
            this.birthGeneration = 0;
        }
    }


    boolean isAwaitingMove() {
        return waiting.get();
    }



    public int getPlayerIndex() {
        return playerIndex;
    }

    public String getDecisionType() {
        return decisionType;
    }









    public void submitMove(int moveId) {
        chosenMoveId.set(moveId);
        waiting.set(false);
        synchronized (this) {
            notifyAll();
        }
    }

    /** *** DEFAULT OFF: THE INLINE PATH IS BROKEN. Opt in with -Daz.autopilot=1. ***
     *
     * Deciding inline on the game thread is several times faster on games that complete, but
     * tools/autopilot_ab measured it WRONG on the self-play collection:
     *   - some games HANG only with it on (all pairings against one particular deck), timing
     *     out where the parked path finishes them in seconds;
     *   - some games that DID decide on both arms had DIFFERENT WINNERS, so it is not
     *     outcome-neutral and no measurement may be compared across it.
     * An earlier smaller check showed identical winners and no hangs -- a deck set that
     * happened to miss the interaction. Do not re-enable on a passing sample; run
     * tools/autopilot_ab on the decks that hung.
     *
     * Likely cause, untested: applyForgeAiMoveJson does more than compute a move -- it runs under
     * the session lock, waits for a game-thread safe point, and records the applied action. The
     * inline path returns the move id straight out of waitForChoice and skips all of that. */
    private static final boolean AUTOPILOT = Job.flag("autopilot");

    private boolean isAllForgeAiSession() {
        GameSession session = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        return session != null && session.allSeatsForgeAi();
    }

    boolean isForgeAiSession() {
        GameSession session = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        return session != null && session.usesForgeAi(playerIndex);
    }

    // *** IS EVERY DECISION ACTUALLY POLICY? ***
    // R-NaD needs mu -- the probability the LEARNING policy assigned to the action taken -- for
    // every recorded decision. A decision made by Forge's AI has no such distribution, so a row
    // carrying mu for it is not merely off-policy, it is undefined. Counted rather than asserted:
    // useForgeAiDelegate should be structurally false in net self-play, but the combat paths fall
    // back to super.declareAttackers/Blockers when the net's declaration fails validation, and
    // that fallback would be silent.
    public static final java.util.concurrent.atomic.AtomicLong AZ_NONPOLICY_DELEGATE =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_NONPOLICY_ATTACK =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong AZ_NONPOLICY_BLOCK =
            new java.util.concurrent.atomic.AtomicLong();


    public static String azPolicyPurityReport() {
        return String.format("policy purity: forge-ai delegate %,d | invalid-attack fallback %,d "
                        + "| invalid-block fallback %,d  (all three MUST be 0 for v-trace)",
                AZ_NONPOLICY_DELEGATE.get(), AZ_NONPOLICY_ATTACK.get(), AZ_NONPOLICY_BLOCK.get());
    }

    boolean useForgeAiDelegate() {
        // GameSimulator copies must use Forge AI for sub-choices (divided damage, X costs, …).
        final boolean d = isSimulating() || (forgeAiDelegate && isForgeAiSession());
        if (d && !isSimulating()) {
            AZ_NONPOLICY_DELEGATE.incrementAndGet();
        }
        return d;
    }

    /**
     * Whether this seat pays by the planner's plans, so the planner's answer is what it can cast. Not a seat Forge's AI
     * plays (isForgeAiSession): it pays with Forge's own payment, which never convokes before combat on its own turn, so
     * its castability is Forge's own check -- a cast our plans make legal is one its payment then fails to make, and an
     * eval against Forge must face Forge as it plays.
     */
    boolean paysByPlans() {
        return !useForgeAiDelegate() && !isForgeAiSession();
    }

    private <T> T runWithForgeAi(java.util.concurrent.Callable<T> action) throws Exception {
        // SAVED, not just set -- the finally below used to clear this unconditionally, so an INNER
        // delegation returning would drop the OUTER one's flag and every remaining sub-choice of
        // the outer decision would be treated as a real decision. forgeAiCardChoice calls straight
        // back into here, so the nesting is not hypothetical. The simulation guard immediately
        // below already saves/restores for exactly this reason; the flag it sits next to did not.
        final boolean priorDelegate = forgeAiDelegate;
        forgeAiDelegate = true;
        try {
            return action.call();
        } finally {
            forgeAiDelegate = priorDelegate;
        }
    }


    /** Counts delegations that produced no usable option, so a silent fallback cannot hide. */
    static final java.util.concurrent.atomic.AtomicInteger FORGE_AI_DELEGATE_MISSES =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger FORGE_AI_DELEGATE_HITS =
            new java.util.concurrent.atomic.AtomicInteger();
    /** Casts whose real target was not among the enumerated options, so the record cannot match. */
    static final java.util.concurrent.atomic.AtomicInteger FORGE_AI_TARGET_MISSES =
            new java.util.concurrent.atomic.AtomicInteger();

    /** The card a pending "scry" decision is about, so the Forge-AI path can answer it properly. */
    private volatile Card pendingScryCard;
    static final java.util.concurrent.atomic.AtomicInteger SCRY_AI_TOP =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger SCRY_AI_BOTTOM =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger SCRY_AI_FAILED =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger SCRY_NO_CARD =
            new java.util.concurrent.atomic.AtomicInteger();

    /** The optional trigger a pending "confirm_trigger" decision is about, so the Forge-AI path can
     *  answer it properly. Same stash-then-ask discipline as pendingScryCard, and for the same
     *  reason: without it confirm_trigger fell through to autoPickMoveId, which answered "yes" --
     *  option id 1 of yesNo(), whose FIRST entry is the "no" pass -- every single time. That is not
     *  merely a dead label, it is a seat that always uses every optional trigger. */
    private volatile forge.game.trigger.WrappedAbility pendingTriggerWrapper;

    /** The optional trigger the pending confirm_trigger decision is about (NetAgent's lethal line reads it). */
    forge.game.trigger.WrappedAbility pendingTrigger() {
        return pendingTriggerWrapper;
    }
    // As with scry, the delegate and autoPickMoveId BOTH yield 1 for "yes", so the replay data
    // alone cannot say which one answered. These counters are the only way to tell a live delegate
    // from a silent fallback -- the scry rollout is precedent that the distinction is not academic.
    static final java.util.concurrent.atomic.AtomicInteger TRIGGER_AI_YES =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger TRIGGER_AI_NO =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger TRIGGER_AI_FAILED =
            new java.util.concurrent.atomic.AtomicInteger();
    static final java.util.concurrent.atomic.AtomicInteger TRIGGER_NO_WRAPPER =
            new java.util.concurrent.atomic.AtomicInteger();

    /**
     * Forge's REAL spell choice for this seat, as one of our enumerated move ids; -1 when it could
     * not be mapped.
     *
     * Delegates to {@code PlayerControllerAi.chooseSpellAbilityToPlay()} inside
     * {@link #runWithForgeAi} -- without that, the sub-choices Forge makes while deciding (targets,
     * modes, X costs) would come back through our own overrides and block on an external decision
     * that is never coming.
     */
    private int forgeAiSpellChoice() {
        // Forge's decision is a query exactly like our enumeration -- nothing is
        // played until playChosenSpellAbility, well after this returns -- so the same memo window
        // applies. Opened here, on the game thread, so the eval thread Forge spawns inherits it.
        final boolean scoped = openAiScope();
        final long azD0 = AZ_DECISION_LOG ? System.nanoTime() : 0L;
        int azOut = -99;
        try {
            azOut = forgeAiSpellChoiceInner();
            return azOut;
        } finally {
            if (AZ_DECISION_LOG) {
                azLogDecision("spell", azOut == 0 ? "pass" : azOut < 0 ? "unmapped" : "play",
                        System.nanoTime() - azD0);
            }
            closeAiScope(scoped);
        }
    }

    /**
     * A seat Forge's AI decides asks Forge DIRECTLY for its spell, with no
     * enumeration of our own in front of it.
     *
     * <p>The seam path enumerates every legal ability, builds options, hands them to ForgeAiDecider,
     * which asks Forge -- whose AI then runs its OWN enumeration -- and maps Forge's pick back onto
     * ours. The mapping exists for net seats and recorded corpora; a Forge seat records no policy rows
     * (see ForgeAiDecider), so for it our enumeration was pure overhead, and a large share of
     * game-thread CPU. Scripted, simulating and autopilot seats keep the seam path.
     *
     * <p>NOT bit-identical to the seam path, and knowingly so: that path never consulted Forge when
     * our enumeration came back empty, while Forge's AI evaluates even unaffordable spells (and rolls
     * dice doing it) before its payability check. Here Forge is asked at every window, as stock does.
     */
    static final java.util.concurrent.atomic.AtomicLong DIRECT_CHOICES = new java.util.concurrent.atomic.AtomicLong();

    private boolean directForgeAi() {
        if (isSimulating() || AUTOPILOT) {
            return false;
        }
        final InProcessDecider d = inProcessDecider != null ? inProcessDecider : threadDecider();
        return d instanceof ForgeAiDecider;
    }


    private List<SpellAbility> forgeAiDirectSpellChoice() {
        EnumScope.ensureScanned(getGame());
        pendingSpells = List.of();
        DIRECT_CHOICES.incrementAndGet();
        final boolean scoped = openAiScope();
        final long azD0 = AZ_DECISION_LOG ? System.nanoTime() : 0L;
        String outcome = "pass";
        try {
            final List<SpellAbility> chosen = runWithForgeAi(super::chooseSpellAbilityToPlay);
            if (chosen == null || chosen.isEmpty()) {
                forgeAiTargeted = null;
                return null;                 // Forge declined: pass
            }
            forgeAiTargeted = chosen.get(0); // Forge's AI targeted it itself; see playChosenSpellAbility
            outcome = "play";
            return List.of(chosen.get(0));
        } catch (Throwable t) {
            Failures.fail("ExternalController.forgeAiDirectSpellChoice", t);
            forgeAiTargeted = null;
            outcome = "error";
            return null;                     // as the seam path: an AI failure passes
        } finally {
            if (AZ_DECISION_LOG) {
                azLogDecision("spell", outcome, System.nanoTime() - azD0);
            }
            closeAiScope(scoped);
        }
    }

    private int forgeAiSpellChoiceInner() {
        try {
            List<SpellAbility> chosen = runWithForgeAi(super::chooseSpellAbilityToPlay);
            if (chosen == null || chosen.isEmpty()) {
                forgeAiTargeted = null;
                return 0;                       // Forge genuinely declined: PASS, and mean it.
            }
            // Forge's AI set this ability's targets itself; see playChosenSpellAbility.
            forgeAiTargeted = chosen.get(0);
            int moveId = moveIdForSpellAbility(chosen.get(0));
            if (moveId > 0) {
                FORGE_AI_DELEGATE_HITS.incrementAndGet();
                return moveId;
            }
            return -1;
        } catch (Throwable t) {
            Failures.fail("ExternalController.forgeAiSpellChoiceInner", t);
            return -1;
        }
    }

    /**
     * Open the memo scopes around one Forge-AI decision, unless one is already open on this
     * thread. NESTING-SAFE ON PURPOSE: EnumScope.open overwrites and close REMOVES, so opening
     * inside an open scope and closing would silently end the outer one early. Returns whether
     * this call opened it, for {@link #closeAiScope}.
     */
    private boolean openAiScope() {
        if (EnumScope.active()) {
            return false;
        }
        forge.ai.ComputerUtilMana.beginEnumerationScope();
        EnumScope.open(getGame());
        return true;
    }

    private static void closeAiScope(boolean opened) {
        if (opened) {
            forge.ai.ComputerUtilMana.endEnumerationScope();
            EnumScope.close();
        }
    }

    /** Forge's own block declaration, inside the AI scope window. */
    private void forgeAiDeclareBlockers(Player defender, Combat combat) {
        final boolean scoped = openAiScope();
        final long azD0 = AZ_DECISION_LOG ? System.nanoTime() : 0L;
        try {
            super.declareBlockers(defender, combat);
        } finally {
            if (AZ_DECISION_LOG) {
                azLogDecision("block", "n=" + combat.getAllBlockers().size(), System.nanoTime() - azD0);
            }
            closeAiScope(scoped);
        }
    }

    /**
     * {@code -Daz.decisionlog=1}: one row per Forge-AI decision -- what it cost and what state it
     * was made in. The question it answers: how much of a straggler's time is the AI re-deciding
     * "pass" in a state that has not changed since its previous decision?
     */
    static final boolean AZ_DECISION_LOG = AzFlags.on("decisionlog");
    static final java.util.List<String> AZ_DECISION_ROWS =
            java.util.Collections.synchronizedList(new java.util.ArrayList<>());

    private void azLogDecision(String kind, String outcome, long nanos) {
        final Game g = getGame();
        final forge.game.phase.PhaseHandler ph = g.getPhaseHandler();
        final Player me = getPlayer();
        final Player opp = me.getSingleOpponent();
        AZ_DECISION_ROWS.add(String.join("\t", Thread.currentThread().getName(),
                String.valueOf(ph.getTurn()), String.valueOf(ph.getPhase()),
                String.valueOf(g.getPlayers().indexOf(me)), String.valueOf(ph.getPlayerTurn() == me),
                kind, outcome, String.valueOf(nanos / 1000),
                String.valueOf(MutationEpoch.current(g)), String.valueOf(g.getStack().size()),
                String.valueOf(me.getCardsIn(ZoneType.Hand).size()),
                String.valueOf(me.getCardsIn(ZoneType.Battlefield).size()),
                String.valueOf(opp == null ? -1 : opp.getCardsIn(ZoneType.Battlefield).size()),
                String.valueOf(me.getCardsIn(ZoneType.Battlefield).stream().filter(c -> c.isLand() && !c.isTapped()).count())));
    }

    /**
     * Pick a move for a Forge-AI seat, using Forge's real {@code AiController}.
     *
     * *** THE SORT-AND-CAST POLICY IS GONE. DO NOT REINTRODUCE IT. ***
     * This used to sort candidates by {@code ComputerUtilAbility.saEvaluator} and play the first
     * playable one. That is a static comparator, not Forge's AI: it never reached AiController, so
     * none of Forge's timing, mana-holding or decline-to-act logic ran, and because it returned 0
     * only when nothing mapped it could not pass by choice -- where the real path passes often.
     *
     * It was not merely weak, it was actively misleading. Every "vs Forge AI" number this project
     * produced was measured against it, and a whole training collection was nearly run on it
     * under the label "Forge AI" -- caught only because the recorded pass rate was zero. A weak
     * opponent you can see is a baseline; one that impersonates a strong opponent is a trap.
     *
     * Removing it costs exact reproduction of the numbers measured against it. That is the intended trade:
     * those numbers should be re-measured against a real opponent, not re-created against a fake
     * one.
     */
    /** Set per batch by SelfPlay (cmd "forgecombat"): Forge declares combat for this
     *  NET seat (spells stay the net's) -- an evaluation graft, never a training setting. */
    // 2 = BOTH seats: Forge's combat AI as a stand-in combat SOLVER in training self-play, so
    // combat is part of the environment and the net learns everything around it.
    static volatile int FORGE_COMBAT_SEAT = -1;
    /** Set per batch by SelfPlay (cmd "forgespells"): Forge answers this NET seat's spell decisions. */
    static volatile int FORGE_SPELL_SEAT = -1;
    /** Set per batch by SelfPlay (cmd "graftp"): each grafted decision goes to Forge with this
     *  probability, else to the net. ThreadLocalRandom, so MyRandom's stream is not consumed. */
    static volatile double FORGE_GRAFT_P = 1.0;

    private static boolean graftRoll() {
        final double p = FORGE_GRAFT_P;
        return p >= 1.0 || java.util.concurrent.ThreadLocalRandom.current().nextDouble() < p;
    }
    public int computeForgeAiMoveId() {
        if (pendingOptions.isEmpty()) {
            return 0;
        }
        if ("spell".equals(decisionType) && !pendingSpells.isEmpty()) {
            forgeSpellUnmapped = false;
            int viaAi = forgeAiSpellChoice();
            if (viaAi >= 0) {
                return viaAi;          // 0 here is Forge genuinely declining to act
            }
            // Forge chose an ability we could not map onto this enumeration. PASS rather than
            // casting something arbitrary: an unmappable choice is a bug, and passing is both legal
            // at a priority window and the conservative response. Never fall back to picking a
            // spell by comparator -- that is precisely the behaviour this class no longer has.
            // This should stay at zero; if the counter climbs, fix the mapping rather than
            // softening this.
            if (FORGE_AI_DELEGATE_MISSES.incrementAndGet() == 1) {
                System.out.println("[bridge] WARNING: Forge AI chose an ability that does not map "
                        + "onto the enumerated options; passing instead. This is a MAPPING BUG -- "
                        + "the seat is not playing the move Forge selected.");
            }
            return 0;
        }
        // A mode decision: the modes Forge's AI fixed while choosing the spell, in order.
        if ("mode".equals(decisionType) && pendingModeSa != null && pendingModeSa.getChosenList() != null) {
            final List<AbilitySub> done = pendingModeChosen == null ? List.of() : pendingModeChosen;
            for (AbilitySub want : pendingModeSa.getChosenList()) {
                if (done.contains(want)) {
                    continue;
                }
                for (ExternalDecisionOption o : pendingOptions) {
                    if (!o.isPass && o.contextAbility == want) {
                        return o.moveId;
                    }
                }
            }
            return 0;
        }
        if ("scry".equals(decisionType)) {
            try {
                final Card scryCard = pendingScryCard;
                if (scryCard == null) {
                    if (SCRY_NO_CARD.incrementAndGet() == 1) {
                        System.out.println("[scry] no card stashed -- delegate NOT reachable, "
                                + "falling back to autoPickMoveId (always 'top')");
                    }
                } else {
                    boolean top = runWithForgeAi(() -> super.willPutCardOnTop(scryCard));
                    // The delegate and autoPickMoveId BOTH yield 1 for "top", so the replay data
                    // alone cannot say whether Forge answered or the default did. These counters
                    // are the only way to tell a live delegate from a silent fallback.
                    int n = (top ? SCRY_AI_TOP : SCRY_AI_BOTTOM).incrementAndGet();
                    if (n == 1) {
                        System.out.println("[scry] Forge AI answered " + (top ? "TOP" : "BOTTOM")
                                + " -- delegate IS live");
                    }
                    return top ? 1 : 2;
                }
            } catch (Throwable t) {
                Failures.fail("ExternalController.scryDelegate", t);
                if (SCRY_AI_FAILED.incrementAndGet() == 1) {
                    System.out.println("[scry] delegate threw: " + t);
                }
            }
        }
        if ("confirm_trigger".equals(decisionType)) {
            try {
                final forge.game.trigger.WrappedAbility wrapper = pendingTriggerWrapper;
                if (wrapper == null) {
                    if (TRIGGER_NO_WRAPPER.incrementAndGet() == 1) {
                        System.out.println("[trigger] no wrapper stashed -- delegate NOT reachable, "
                                + "falling back to autoPickMoveId (always 'yes')");
                    }
                } else {
                    boolean use = runWithForgeAi(() -> super.confirmTrigger(wrapper));
                    int n = (use ? TRIGGER_AI_YES : TRIGGER_AI_NO).incrementAndGet();
                    if (n == 1) {
                        System.out.println("[trigger] Forge AI answered " + (use ? "YES" : "NO")
                                + " -- delegate IS live");
                    }
                    // yesNo() is [pass("no") -> 0, "yes" -> 1]; confirmTrigger reads moveId > 0.
                    return use ? 1 : 0;
                }
            } catch (Throwable t) {
                Failures.fail("ExternalController.triggerDelegate", t);
                if (TRIGGER_AI_FAILED.incrementAndGet() == 1) {
                    System.out.println("[trigger] delegate threw: " + t);
                }
            }
        }
        if ("mulligan".equals(decisionType) || "mulligan_scry".equals(decisionType)) {
            try {
                int tuckCount = 0;
                for (ExternalDecisionOption opt : pendingOptions) {
                    if ("mulligan".equals(opt.optionType) && !opt.isPass) {
                        tuckCount = Math.max(tuckCount, opt.entityId);
                    }
                }
                final int tuck = tuckCount;
                boolean keep = runWithForgeAi(() -> mulliganKeepHand(getPlayer(), tuck));
                return keep ? 1 : 0;
            } catch (Exception e) {
                Failures.fail("ExternalController.mulliganDelegate", e);
                return autoPickMoveId();
            }
        }
        return autoPickMoveId();
    }

    /**
     * The id of the entity this ability is actually aimed at, or -1 when it targets nothing.
     *
     * Only the single-target case is meaningful here: buildSpellOptions expands one option per
     * target exactly when getMinTargets()==getMaxTargets()==1 (see bundleableTargets), so the
     * first target is the whole choice for every option this disambiguates.
     */
    private static int chosenTargetId(SpellAbility sa) {
        try {
            for (GameObject go : sa.getTargets()) {
                if (go instanceof GameEntity ge) {
                    return targetKey(ge);
                }
            }
        } catch (Throwable ignored) {
            Failures.fail("ExternalController.chosenTargetId", ignored);
            // Same defensive posture as bundleableTargets: never let target inspection break a turn.
        }
        return -1;
    }

    /**
     * Map the ability Forge's AI chose back onto our enumeration.
     *
     * *** THE TARGET IS PART OF THE IDENTITY. DO NOT MATCH ON THE SpellAbility ALONE. ***
     * buildSpellOptions expands a targeted spell into one option per legal target but pushes the
     * SAME SpellAbility instance into pendingSpells for each (the target lives only in the parallel
     * pendingSpellTargets). So `candidate == sa` matches the FIRST option every time and the
     * recorded move id was always the first enumerated target, whatever the AI actually aimed at.
     *
     * The games themselves were fine -- the AI sets its targets during chooseSpellAbilityToPlay and
     * chooseTargetsFor does not overwrite an already-targeted ability, so the right spell resolved
     * on the right creature. Only the RECORD was wrong, which is worse in its way: it is invisible
     * in play and lands directly in the training labels: every multi-target cast was recorded as
     * the first option, where a correct recording shows Forge picking later targets routinely.
     *
     * Matching the target as well as the ability is what makes the record reflect the game.
     */
    private int moveIdForSpellAbility(SpellAbility sa) {
        if (sa == null) {
            return 0;
        }
        forgeRawTarget = -1;
        forgeRawIdx = -1;
        final int rawTarget = chosenTargetId(sa);
        int wantTarget = pendingTargetRep.getOrDefault(rawTarget, rawTarget);
        // A charm Forge chose: its AI fixed the mode (and the mode's target) while choosing (CharmAi).
        AbilitySub wantMode = null;
        try {
            final List<AbilitySub> cl = sa.getChosenList();
            if (cl != null && cl.size() == 1) {
                wantMode = cl.get(0);
            }
        } catch (Throwable ignored) {
            Failures.fail("ExternalController.moveIdForSpellAbility", ignored);
            // no readable mode: matched below as the ability alone, and counted
        }
        int abilityOnlyMatch = 0;
        int modeFallback = 0;
        for (int i = 0; i < pendingSpells.size(); i++) {
            SpellAbility candidate = pendingSpells.get(i);
            if (candidate != sa && !candidate.equals(sa)) {
                continue;
            }
            int optTarget = i < pendingSpellTargets.size() ? pendingSpellTargets.get(i) : -1;
            final AbilitySub optMode = i < pendingSpellModes.size() ? pendingSpellModes.get(i) : null;
            if (optMode != null) {
                if (modeFallback == 0) {
                    modeFallback = i + 1;
                }
                if (optMode != wantMode) {
                    continue;
                }
                final int rawMode = chosenTargetId(optMode);
                if (optTarget == pendingTargetRep.getOrDefault(rawMode, rawMode) || optTarget < 0) {
                    if (optTarget >= 0 && optTarget != rawMode) {
                        forgeRawTarget = rawMode;
                        forgeRawIdx = i;
                    }
                    return pickForgePlan(sa, i) + 1;
                }
                if (abilityOnlyMatch == 0) {
                    abilityOnlyMatch = i + 1;
                }
                continue;
            }
            if (optTarget == wantTarget) {
                if (optTarget >= 0 && optTarget != rawTarget) {
                    forgeRawTarget = rawTarget;
                    forgeRawIdx = i;
                }
                return pickForgePlan(sa, i) + 1;
            }
            if (abilityOnlyMatch == 0) {
                abilityOnlyMatch = i + 1;
            }
        }
        // *** NO LEGAL OPTION IS FORGE'S ACTION. *** Forge's mode or target is not among ours: its AI can keep a target
        // from an earlier evaluation after that card died (Valorous Stance at a Seeker already in the graveyard); the
        // cast goes on the stack and fizzles. The game plays exactly that (nothing is staged), and no row is written:
        // recording the nearest legal option would teach a play Forge did not make.
        if (abilityOnlyMatch == 0 && modeFallback > 0) {
            CHARM_MODE_UNMAPPED.incrementAndGet();
            forgeSpellUnmapped = true;
            unmappedLine("forge-mode-not-offered", "spell", ExternalDecisionSupport.describeSpell(sa),
                    describeAnswer(wantMode), pendingOptions);
            return modeFallback;
        }
        // Untargeted abilities (every option carries -1) resolve on the first branch. Reaching here
        // with a match means the ability is targeted but its target is not one we enumerated, so
        // the option list and the AI disagree -- surface it rather than silently recording option 1.
        if (abilityOnlyMatch > 0) {
            if (wantTarget >= 0 || wantMode != null) {
                forgeSpellUnmapped = true;
                FORGE_SPELL_NOT_LEGAL.incrementAndGet();
                unmappedLine("forge-target-not-offered (spell row not written)", "spell",
                        ExternalDecisionSupport.describeSpell(sa), wantMode != null
                                ? describeAnswer(currentTargets(wantMode)) : describeAnswer(sa.getTargets()),
                        pendingOptions);
            }
            if (wantTarget >= 0 && FORGE_AI_TARGET_MISSES.incrementAndGet() == 1) {
                System.out.println("[bridge] WARNING: Forge AI targeted entity " + wantTarget
                        + " which is not among the enumerated options for this spell; recording the "
                        + "first option. This is a MAPPING BUG -- the recorded target is not the "
                        + "one played.");
            }
            return abilityOnlyMatch;
        }
        String saDesc = ExternalDecisionSupport.describeSpell(sa);
        for (ExternalDecisionOption opt : pendingOptions) {
            if (!opt.isPass && saDesc.equals(opt.description)) {
                return opt.moveId;
            }
        }
        return 0;
    }

    /** Wake a blocked decision loop during session halt/restore. */
    void abort() {
        waiting.set(false);
        chosenMoveId.set(0);
        pendingOptions = List.of();
        decisionType = "";
        decisionPrompt = "";
        synchronized (this) {
            notifyAll();
        }
    }



    boolean matchesGeneration(int generation) {
        return birthGeneration == generation;
    }








    /**
     * An agent that answers decisions IN PROCESS, on the game thread.
     *
     * <p>*** THIS IS WHAT RETIRES THE HTTP BOUNDARY. ***
     * The parking path below exists to hand a decision to a client over HTTP and wait. That
     * handshake dominated wall-clock in all-Forge-AI games, which is why {@code AUTOPILOT} already
     * decides inline for those. This is the same
     * shape for a NET-driven seat: no parking, no quiescence, no drain buffer.
     *
     * <p>Every recorder bug found in the bridge's last weeks was an artifact of that boundary -- a read-only GET
     * consuming the recording buffer, a quiescence race dropping combat rows, a residual
     * reordering. None can occur when the decision is answered on the thread that asked.
     */
    interface InProcessDecider {
        /**
         * @param options the legal options, already built (targets and mana plans expanded)
         * @return the chosen moveId
         */
        int decide(ExternalController controller, String type, String prompt,
                   java.util.List<ExternalDecisionOption> options);
    }


    /**
     * Where does a decision WINDOW's time go? Three buckets, on the model of Root's
     * {@code RootStepProfile}.
     *
     * <p>*** SPLIT BECAUSE THE THREE HAVE COMPLETELY DIFFERENT FIXES. ***
     * {@code enumerate} is Forge deciding what is LEGAL -- the analogue of Root's {@code avail}, and
     * the part a rules engine cannot avoid. {@code decide} is the agent (encoder plus network),
     * timed separately. Everything left is the game itself: applying the move, triggers,
     * state-based actions, priority. Optimising the wrong one of these is how a week disappears.
     *
     * <p>*** REPORTED PER WINDOW, NOT PER RECORDED DECISION. ***
     * Most of Forge's windows are forced and never reach the agent. Dividing wall clock by RECORDED
     * decisions attributes all of their engine cost to the few that were real, and inflated this
     * project's engine share several-fold before it was caught. Root's profiler carries the same
     * warning.
     *
     * <p>Shares matter more than absolutes: the same code times very differently minutes apart
     * with a training run alongside. The shares survive that; the microseconds do not.
     */
    /** This thread's decide [0] and enumerate [1] nanoseconds. Nested-time subtractions must use these: the global
     *  PROF_* sums also hold every OTHER game thread's decisions, which drove the subtracted "phase advance" negative
     *  on a multi-threaded run. */
    private static final ThreadLocal<long[]> THREAD_DEC_NS = ThreadLocal.withInitial(() -> new long[2]);

    public static long threadDecideNanos() {
        return THREAD_DEC_NS.get()[0];
    }

    public static long threadDecisionNanos() {
        final long[] t = THREAD_DEC_NS.get();
        return t[0] + t[1];
    }

    public static final java.util.concurrent.atomic.AtomicLong PROF_ENUMERATE =
            new java.util.concurrent.atomic.AtomicLong();
    public static final java.util.concurrent.atomic.AtomicLong PROF_DECIDE =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_WINDOWS =
            new java.util.concurrent.atomic.AtomicLong();
    static final boolean AZ_WINDOW_STATS = AzFlags.on("windowstats");
    static final java.util.Map<String, long[]> AZ_BY_TYPE =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** windows and forced-windows per decision type, worst first. */
    static String windowStats() {
        if (AZ_BY_TYPE.isEmpty()) {
            return "window stats: (not instrumented -- needs -Daz.windowstats)";
        }
        final java.util.List<java.util.Map.Entry<String, long[]>> rows =
                new java.util.ArrayList<>(AZ_BY_TYPE.entrySet());
        rows.sort((a, b) -> Long.compare(b.getValue()[1], a.getValue()[1]));
        final StringBuilder sb = new StringBuilder(String.format("windows by type (forced = options were BUILT, then found to be <=1):%n"));
        for (final java.util.Map.Entry<String, long[]> e : rows) {
            final long[] v = e.getValue();
            sb.append(String.format("  %-28s %,8d windows  %,8d forced (%5.1f%%)%n",
                    e.getKey(), v[0], v[1], 100.0 * v[1] / Math.max(1, v[0])));
        }
        return sb.toString();
    }

    static final java.util.concurrent.atomic.AtomicLong PROF_FORCED =
            new java.util.concurrent.atomic.AtomicLong();

    static void profReset() {
        PROF_ENUMERATE.set(0);
        PROF_DECIDE.set(0);
        PROF_WINDOWS.set(0);
        PROF_FORCED.set(0);
    }

    private volatile InProcessDecider inProcessDecider;

    /**
     * Fallback decider for an in-process harness, used when no per-controller one is set.
     *
     * *** SINGLE-SESSION, AND THAT IS A KNOWN LIMIT RATHER THAN AN OVERSIGHT. ***
     * Controllers are constructed by the game thread that create() starts, so there is no moment
     * between "session exists" and "first decision" in which a harness could attach one instance by
     * instance. A static covers one game per JVM, which is what the first end-to-end run needs.
     * *** NOW PER THREAD, WHICH IS WHAT MAKES IN-JVM PARALLELISM POSSIBLE. ***
     * A shared static would have every worker's games answered by one agent, silently serialising
     * them behind its scratch buffers. The fix is not to drop the static but to make it
     * thread-local and hand it a FACTORY: each game thread builds its own agent, so `Net.Scratch`,
     * the RNG and the corpus writer are private, while the weights and the card table -- the large
     * read-only structures -- stay SHARED.
     *
     * <p>Sharing them is the entire point. The parallel ceiling is the per-worker READ WORKING
     * SET: N processes hold N private copies of the card database, class metadata and JIT code, and
     * a `chase` probe sized to match reproduces the scaling curve. Threads collapse those N copies
     * to one.
     *
     * <p>{@code defaultDeciderFactory} is consulted once per thread. Setting
     * {@code defaultDecider} directly still works and binds the CALLING thread only, which is what
     * the single-threaded harness has always done.
     */
    // INHERITABLE, for the same reason MyRandom is: the decider is set by the harness thread and
    // consulted on the `forge-game-selfplay` thread that GameSession creates afterwards. A plain
    // ThreadLocal hands that child null, no decider runs, and SelfPlay exits on "NO DECISIONS
    // RECORDED". Under threaded self-play each worker sets its own agent before starting its game
    // thread, so the child inherits that worker's agent rather than a shared one.
    private static final ThreadLocal<InProcessDecider> THREAD_DECIDER = new InheritableThreadLocal<>();
    static volatile java.util.function.Supplier<InProcessDecider> defaultDeciderFactory;

    /** The net agent deciding for this seat, for the combat solver's valuations; null if none. */
    NetAgent solverAgent() {
        final InProcessDecider d = inProcessDecider != null ? inProcessDecider : threadDecider();
        if (d instanceof NetAgent na) {
            if (!isSimulating() && isLiveGameController()) {
                na.valuer().useSeat(seatIndex());
            }
            return na;
        }
        return null;
    }

    /** The calling thread's decider, built from the factory on first use. */
    static InProcessDecider threadDecider() {
        InProcessDecider d = THREAD_DECIDER.get();
        if (d == null) {
            final java.util.function.Supplier<InProcessDecider> f = defaultDeciderFactory;
            if (f != null) {
                d = f.get();
                THREAD_DECIDER.set(d);
            }
        }
        return d;
    }

    static void setDefaultDecider(InProcessDecider d) {
        THREAD_DECIDER.set(d);
    }

    static void clearDefaultDecider() {
        THREAD_DECIDER.remove();
        defaultDeciderFactory = null;
    }

    /** Where this seat's live decisions are recorded ({@link DecisionRecord}); null records nothing. */
    private volatile DecisionRecord decisionRecord;

    void setDecisionRecord(DecisionRecord r) {
        this.decisionRecord = r;
    }

    /** This seat's record, for a decision of the live game only: a copy's or a simulation's decision is not one. */
    private DecisionRecord liveRecord() {
        final DecisionRecord r = decisionRecord;
        return r != null && !isSimulating() && isLiveGameController() ? r : null;
    }

    /** Whether a TwoPiles effect puts its chosen pile whole into a hand (a ChangeZone to Hand). */
    private static boolean chosenPileToHand(SpellAbility sa) {
        final SpellAbility chosen = sa.getAdditionalAbility("ChosenPile");
        return chosen != null && (chosen.getApi() == forge.game.ability.ApiType.ChangeZone
                || chosen.getApi() == forge.game.ability.ApiType.ChangeZoneAll)
                && "Hand".equals(chosen.getParam("Destination"));
    }

    /**
     * Our split of our own two piles ({@link HandSolver#splitPilesForOurHand}), recorded as a decision: it is made here,
     * not through the decision loop, and a tester asks about it like any other.
     */
    private List<Card> splitOurPiles(SpellAbility sa, String title, List<Card> cards) {
        final DecisionRecord rec = liveRecord();
        final String before = rec == null ? null : stateNow();
        final List<String> outer = rec == null ? null : DecisionRecord.Notes.begin();
        List<Card> down = null;
        List<String> notes = null;
        try {
            down = HandSolver.splitPilesForOurHand(solverAgent(), getGame(), getPlayer(), seatIndex(), cards);
        } finally {
            if (rec != null) {
                notes = DecisionRecord.Notes.end(outer);
            }
        }
        if (rec != null) {
            final List<String> texts = new ArrayList<>(cards.size());
            for (Card c : cards) {
                texts.add(c.getName());
            }
            final String pick = down == null ? "(left to the policy)" : down.stream().map(Card::getName).toList().toString();
            try {
                rec.decided(getGame(), "piles", title + " [" + (sa.getHostCard() == null ? "?" : sa.getHostCard().getName()) + "]", texts, pick, notes, before);
            } catch (RuntimeException e) {
                Failures.fail("DecisionRecord.decided", e);
            }
        }
        return down;
    }

    /** The whole live game in Forge's game-state format (hidden zones included), or null when it cannot be read. */
    private String stateNow() {
        try {
            final forge.game.GameState gs = new forge.game.GameState();
            gs.initFromGame(player.getGame());
            return gs.toString();
        } catch (Exception e) {
            Failures.fail("ExternalController.stateNow", e);
            return null;
        }
    }

    /** A record's declaration text: each of the seat's attackers and its defender, or each block, or "(none)". */
    private String declarationText(Combat combat, boolean attack) {
        final StringBuilder b = new StringBuilder();
        for (Card a : combat.getAttackers()) {
            if (attack && player.equals(a.getController())) {
                b.append(b.length() == 0 ? "" : "; ").append(a).append(" -> ").append(combat.getDefenderByAttacker(a));
            } else if (!attack) {
                final StringBuilder bl = new StringBuilder();
                for (Card c : combat.getBlockers(a)) {
                    if (player.equals(c.getController())) {
                        bl.append(bl.length() == 0 ? "" : " + ").append(c);
                    }
                }
                if (bl.length() > 0) {
                    b.append(b.length() == 0 ? "" : "; ").append(bl).append(" blocks ").append(a);
                }
            }
        }
        if (!attack) {
            final StringBuilder at = new StringBuilder();
            for (Card a : combat.getAttackers()) {
                at.append(at.length() == 0 ? "" : ", ").append(a);
            }
            return (b.length() == 0 ? "(no blocks)" : b) + " | attackers: " + at;
        }
        return b.length() == 0 ? "(no attack)" : b.toString();
    }

    void setInProcessDecider(InProcessDecider d) {
        this.inProcessDecider = d;
    }

    /** The seat this controller plays, for an in-process decider that needs the perspective. */
    int seatIndex() {
        try {
            return getGame().getPlayers().indexOf(player);
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.seatIndex", e);
            return -1;
        }
    }


    /** -Daz.logdecisions=1: log every decision window the GAME THREAD creates, and how it was
     *  answered. Diagnostic only; nothing branches on it. It is the game thread's own view, so it
     *  shows a window that was created and answered without reaching a decider as well as one that
     *  was never created. */
    static final boolean AZ_LOG_DECISIONS = AzFlags.on("logdecisions");

    /**
     * *** REGENERATION IS NEVER THE POLICY'S. *** A shield is played by rule, before the policy is asked, whenever it
     * saves a creature of ours that holds none: during combat once blockers are declared, when combat damage would kill
     * it; and when an opponent's item on the stack would destroy it or deal it lethal damage and none of the stack's
     * threats to it is one a shield cannot stop (exile, bounce, -X/-X, "can't be regenerated"). A targeted
     * regeneration ("regenerate target creature") is aimed at the creature it saves. Anywhere else a shield is mana
     * spent on nothing, so a Regenerate option is never offered to the policy, and RespondSearch never weighs one: the
     * rule has already played it where it saves something. Only a regeneration paid in mana alone is played by the
     * rule: one whose cost is anything else (Vampire Warlord's "sacrifice another creature") is not played at all,
     * since paying it is a trade the rule cannot weigh.
     *
     * <p>*** IN THE DECLARE-BLOCKERS STEP THE COMBAT SEARCH GOES FIRST. *** Its trick plan values the no-trick branch
     * with our creature regenerating (the overlay regenerates ours as this rule does), so a pump it plans beat the
     * shield. Playing the shield first spent the mana that pump needed, and the plan was never asked for. So when the
     * search plans a trick at this priority, the trick is played (the plan handed to trickPick, not searched again) and
     * the shield waits: the rule asks again at the next priority, once the trick has resolved.
     *
     * <p>*** THE SOLVER PLANS ON IT, NOTHING MADE IT HAPPEN. *** Forge's combat predictor, which the solver's outcomes
     * rest on, counts a creature that CAN regenerate as surviving, so a block by our Troll with {G} open was chosen
     * as a safe block; whether the shield was then activated was an ordinary policy decision among every other
     * instant, and the Troll died. Lethality here is a damage count, not Forge's destroyed-check, precisely because
     * that check already assumes the regeneration.
     */
    private static final java.util.concurrent.atomic.AtomicLong CONVOKE_NO_PLAN_PRINTED = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong ATTACK_FALLBACK_PRINTED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong AUTO_REGEN_PLAYED = new java.util.concurrent.atomic.AtomicLong();
    /** Regenerations played by the rule against a threat on the stack (a subset of AUTO_REGEN_PLAYED). */
    static final java.util.concurrent.atomic.AtomicLong AUTO_REGEN_STACK = new java.util.concurrent.atomic.AtomicLong();
    /** Regenerate options removed from a decision the policy would have been offered. */
    static final java.util.concurrent.atomic.AtomicLong REGEN_DROPPED = new java.util.concurrent.atomic.AtomicLong();
    /** Shields the rule held back because the combat search played a trick at that priority instead. */
    static final java.util.concurrent.atomic.AtomicLong AUTO_REGEN_YIELDED = new java.util.concurrent.atomic.AtomicLong();
    /** Regenerations whose untap step was played first (UntapRamp.stepNow). */
    static final java.util.concurrent.atomic.AtomicLong AUTO_REGEN_STEPPED = new java.util.concurrent.atomic.AtomicLong();

    /** -Daz.selfharmlog (DIAGNOSTIC): write each target the filter drops to the unmapped log, with its rule. */
    static final boolean SELF_HARM_LOG = AzFlags.on("selfharmlog");
    /**
     * Options whose target is plainly self-harm are removed before the policy sees
     * them, when anything else remains, for every target we choose (spells, abilities, triggers): damage or life loss
     * aimed at our own face, destroying or exiling our own permanent, a trigger bouncing or tapping our own permanent, a trigger putting a +1/+1 counter on or animating theirs or milling us, a debuffing
     * aura or pump (negative P/T) on our own creature, a buffing one on the opponent's, countering our own spell, or
     * countering a spell a counter of ours on the stack already targets (the second one fizzles, the card spent).
     *
     * <p>Never correct in limited, and the policy gets them wrong exactly because they are rare: a target is one
     * candidate among many, and a decision seen a few times a game-thousand is too little training to learn that
     * Lava Axe at our own face is not an option. P/T amounts are the live ones ({@link CandidateFeatures#attachDelta},
     * {@code liveAmount}).
     */
    static final java.util.concurrent.atomic.AtomicLong SELF_HARM_DROPPED = new java.util.concurrent.atomic.AtomicLong();
    /** Optional triggers declined because every target they hold is self-harm (see confirmTrigger). */
    static final java.util.concurrent.atomic.AtomicLong SELF_HARM_DECLINED = new java.util.concurrent.atomic.AtomicLong();

    /** The regeneration the rule plays now, its target staged in {@link #regenTarget} (-1: untargeted), or null. */
    private SpellAbility regenerationToPlay(List<SpellAbility> legal) {
        regenTarget = -1;
        regenPay = null;
        final Game g = getGame();
        if (g == null) {
            return null;
        }
        final Combat combat = g.getCombat();
        final forge.game.phase.PhaseType ph = g.getPhaseHandler().getPhase();
        final boolean damageStep = combat != null && (ph == forge.game.phase.PhaseType.COMBAT_DECLARE_BLOCKERS
                || ph == forge.game.phase.PhaseType.COMBAT_FIRST_STRIKE_DAMAGE);
        final boolean stack = !g.getStack().isEmpty();
        if (!damageStep && !stack) {
            return null;
        }
        // our own item on top resolves first (a pump may make the shield needless): asked again once it has
        final forge.game.spellability.SpellAbility top = stack ? g.getStack().peekAbility() : null;
        if (top != null && getPlayer().equals(top.getActivatingPlayer())) {
            return null;
        }
        List<Card> doomed = null;
        for (SpellAbility sa : legal) {
            if (sa == null || sa.getApi() != forge.game.ability.ApiType.Regenerate) {
                continue;
            }
            // another cost (Vampire Warlord's sacrifice) is never paid blindly: against a threat on the stack the
            // regeneration search weighs it; against combat damage it is a trick the combat search plays (trickPick)
            final boolean manaOnly = paidInManaOnly(sa);
            if (!manaOnly && (isForgeAiSession() || !canJudge() || !stack)) {
                continue;
            }
            for (Card c : regenerates(sa)) {
                if (c.getController() != getPlayer() || c.getShieldCount() > 0 || shieldOnStack(g, c)) {
                    continue;
                }
                final boolean onStack = stack && shieldStopsStack(c);
                if (!manaOnly && !onStack) {
                    continue;
                }
                if (onStack || (damageStep && (combat.isAttacking(c) || combat.isBlocking(c))
                        && lethalCombatDamageTo(c, combat))) {
                    if (!manaOnly) {
                        if (doomed == null) {
                            doomed = doomedByStack();
                        }
                        final RegenSearch.Pay pay = RegenSearch.decide(this, sa, c, doomed);
                        if (pay == null) {
                            continue;
                        }
                        regenPay = pay;
                    }
                    regenOnStack = onStack;
                    if (sa.usesTargeting()) {
                        regenTarget = targetKey(c);
                    }
                    return sa;
                }
            }
        }
        return null;
    }

    /**
     * Is a regeneration of ours for {@code c} already on the stack? A shield exists only once its activation resolves,
     * and we keep priority after activating, so without this the rule fires again at every priority until it runs out
     * of mana: one shield is enough until the threat has used it.
     */
    private boolean shieldOnStack(Game g, Card c) {
        for (forge.game.spellability.SpellAbilityStackInstance si : g.getStack()) {
            final SpellAbility sa = si.getSpellAbility();
            if (sa == null || sa.getApi() != forge.game.ability.ApiType.Regenerate
                    || !getPlayer().equals(sa.getActivatingPlayer())) {
                continue;
            }
            if (sa.usesTargeting() ? sa.getTargets() != null && sa.getTargets().contains(c) : regenerates(sa).contains(c)) {
                return true;
            }
        }
        return false;
    }

    /**
     * What dies anyway while the regeneration search decides (RegenSearch's shared board): our creatures an opponent's
     * item on the stack removes. Never a combatant this combat would kill: the shield must be up before damage, so a
     * combatant sacrificed for it deals no damage -- that trade is the combat search's (a REGEN trick).
     */
    private List<Card> doomedByStack() {
        final List<Card> out = new ArrayList<>();
        for (Card x : getPlayer().getCreaturesInPlay()) {
            if (!Protect.incoming(getPlayer(), x).isEmpty()) {
                out.add(x);
            }
        }
        return out;
    }

    /** Is {@code sa}'s cost mana alone (or nothing)? The regeneration rule pays such costs without a search. */
    static boolean paidInManaOnly(SpellAbility sa) {
        return sa.getPayCosts() == null || sa.getPayCosts().isOnlyManaCost();
    }

    /** The target {@link #regenerationToPlay} chose for a targeted regeneration (targetKey), -1 for none. */
    private int regenTarget = -1;
    /** The search's payment for {@link #regenerationToPlay}'s regeneration when its cost is not mana alone, or null. */
    private RegenSearch.Pay regenPay;
    /** Whether {@link #regenerationToPlay}'s shield answers a threat on the stack (rather than combat damage). */
    private boolean regenOnStack;

    /** The combat search's trick plan the rule read at this priority, for trickPick to play without searching again. */
    private NetAgent.TrickPlan trickPlanHandoff;

    /** Takes the trick plan read at this priority (one-shot: cleared by the taking), or null. */
    NetAgent.TrickPlan takeTrickPlan() {
        final NetAgent.TrickPlan t = trickPlanHandoff;
        trickPlanHandoff = null;
        return t;
    }

    /**
     * At declare blockers (or after first-strike damage, CombatSolver.trickStep): does the combat search play a trick
     * at this priority? Its plan is handed to trickPick for this decision, so it is searched once.
     */
    private boolean trickBeforeShield() {
        final Game g = getGame();
        if (g == null || !CombatSolver.trickStep(g.getPhaseHandler().getPhase())
                || g.getCombat() == null || !CombatSolver.wants(playerIndex)) {
            return false;
        }
        final NetAgent agent = solverAgent();
        if (agent == null) {
            return false;
        }
        final NetAgent.TrickPlan tp = agent.trickPlanNow(this, g);
        if (!tp.plays()) {
            return false;
        }
        trickPlanHandoff = tp;
        return true;
    }

    /** The creatures {@code sa} may shield: our creatures it can target, or the cards it defines (by default its host). */
    private List<Card> regenerates(SpellAbility sa) {
        final Card host = sa.getHostCard();
        if (host == null) {
            return List.of();
        }
        if (sa.usesTargeting()) {
            final List<Card> out = new ArrayList<>();
            for (Card c : getPlayer().getCreaturesInPlay()) {
                if (sa.canTarget(c)) {
                    out.add(c);
                }
            }
            return out;
        }
        try {
            return new ArrayList<>(forge.game.ability.AbilityUtils.getDefinedCards(host,
                    sa.hasParam("Defined") ? sa.getParam("Defined") : "Self", sa));
        } catch (RuntimeException e) {
            Failures.fail("regenerates", e);
            return List.of();
        }
    }

    /**
     * Would a shield save {@code c} from the stack: some opponent's item on it destroys {@code c} or deals it lethal
     * damage, and none of the items threatening it is one a shield cannot stop?
     */
    private boolean shieldStopsStack(Card c) {
        final List<Protect.Threat> threats = Protect.incoming(getPlayer(), c);
        if (threats.isEmpty()) {
            return false;
        }
        for (Protect.Threat t : threats) {
            if (t.noRegen() || (t.kind() != Protect.Kind.DESTROY && t.kind() != Protect.Kind.DAMAGE)) {
                return false;
            }
        }
        return true;
    }

    /**
     * The regenerations the combat search's trick plan plays at this priority (a REGEN trick: a cost not mana alone),
     * by ability id; the plan is handed to trickPick, which plays them. Empty outside declare blockers or with none legal.
     */
    private Set<Integer> plannedRegenerations(List<SpellAbility> legal) {
        // any regeneration the plan may name: a board one whose cost is not mana alone, or a Regenerate spell from hand
        // (paid in mana, but a trick the plan casts: the rule yields to the plan, so dropping it here loses it)
        boolean any = false;
        for (SpellAbility sa : legal) {
            any |= sa != null && sa.getApi() == forge.game.ability.ApiType.Regenerate
                    && (!paidInManaOnly(sa) || (sa.isSpell() && sa.getHostCard() != null
                        && sa.getHostCard().isInZone(ZoneType.Hand)));
        }
        if (!any || (trickPlanHandoff == null && !trickBeforeShield())) {
            return Set.of();
        }
        final Set<Integer> out = new HashSet<>();
        for (CombatTricks.Tpl t : trickPlanHandoff.plan().tpls) {
            if (t.kind == CombatTricks.REGEN && getPlayer().equals(t.host.getController())) {
                out.add(CombatTricks.baseOf(t.sa).getId());
            }
        }
        return out;
    }

    /** {@code spells} without its Regenerate options but {@code keep} (by id, the trick plan's): the rule plays a
     *  regeneration, or the combat search does, never the policy. */
    private static List<SpellAbility> withoutRegeneration(List<SpellAbility> spells, Set<Integer> keep) {
        List<SpellAbility> out = null;
        for (int i = 0; i < spells.size(); i++) {
            final SpellAbility sa = spells.get(i);
            final boolean regen = sa != null && sa.getApi() == forge.game.ability.ApiType.Regenerate
                    && !keep.contains(sa.getId());
            if (regen && out == null) {
                out = new ArrayList<>(spells.subList(0, i));
            }
            if (regen) {
                REGEN_DROPPED.incrementAndGet();
            } else if (out != null) {
                out.add(sa);
            }
        }
        return out == null ? spells : out;
    }

    /** Does the combat as it stands deal lethal damage to {@code c}? Counted, not predicted: no regeneration assumed. */
    private static boolean lethalCombatDamageTo(Card c, Combat combat) {
        final List<Card> from = new ArrayList<>();
        if (combat.isAttacking(c)) {
            from.addAll(combat.getBlockers(c));
        } else {
            for (Card a : combat.getAttackersBlockedBy(c)) {
                from.add(a);
            }
        }
        final int left = c.getNetToughness() - c.getDamage();
        int dmg = 0;
        for (Card s : from) {
            final int p = Math.max(0, CardStats.damage(s));
            if (p > 0 && s.hasKeyword(forge.game.keyword.Keyword.DEATHTOUCH)) {
                return true;
            }
            dmg += p;
        }
        return dmg >= left && left > 0;
    }

    private static boolean stealsWhatItEnchants(Card aura) {
        if (aura == null) {
            return false;
        }
        if ("GainControl".equals(aura.getSVar("AttachAILogic"))) {
            return true;
        }
        for (forge.game.staticability.StaticAbility st : aura.getStaticAbilities()) {
            if (st.hasParam("GainControl")) {
                return true;
            }
        }
        return false;
    }

    /** Every step of {@code sa} draws cards: nothing else happens to its target. */
    private static boolean drawsOnly(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() != forge.game.ability.ApiType.Draw) {
                return false;
            }
        }
        return true;
    }

    /** Is aiming {@code sa} (its bundled single target) at {@code t} plainly self-harm? See {@link #SELF_HARM_DROPPED}. */
    private boolean selfHarmTarget(SpellAbility sa, GameEntity t) {
        return selfHarmRule(sa, t) > 0;
    }

    /** Which of the rules below drops this target, or 0. */
    /**
     * Is life loss everything {@code sa} does to its targeted player? Every link of the chain that targets, or acts on
     * what was targeted, is a LoseLife, and at least one is. What the caster gets ("you gain 1 life") is not done to the
     * target and does not count.
     */
    private static boolean onlyLosesLife(SpellAbility sa) {
        boolean loses = false;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final String d = x.getParam("Defined");
            final boolean onTarget = x.usesTargeting() || (d != null && (d.contains("Targeted") || d.contains("ParentTarget")));
            if (!onTarget) {
                continue;
            }
            if (x.getApi() != forge.game.ability.ApiType.LoseLife) {
                return false;
            }
            loses = true;
        }
        return loses;
    }

    private int selfHarmRule(SpellAbility sa, GameEntity t) {
        final Player me = getPlayer();
        final forge.game.ability.ApiType api = sa.getApi();
        if (api == null) {
            return 0;
        }
        // *** NEVER ATTACH TO WHAT IT IS ALREADY ON (rule 22). *** Re-equipping the creature an Equipment already holds
        // pays the cost and leaves the board as it was (an attachment to the object it is attached to does nothing), so
        // it is never an option; with no other target the equip is not offered at all.
        if (api == forge.game.ability.ApiType.Attach && t instanceof Card tc && sa.getHostCard() != null
                && sa.getHostCard().getEntityAttachedTo() instanceof Card on && on.getId() == tc.getId()) {
            return 22;
        }
        {
            {
                if (api == forge.game.ability.ApiType.DealDamage && t == me) {
                    return 1;
                }
                // life loss is the same harm as damage: a drain ("target player loses N life") aimed at us takes from us
                // what it was meant to take from them. Only when life loss is ALL the action does to its target: Sign in
                // Blood (the target draws, then loses life) stays ours to aim at ourselves.
                if (t == me && onlyLosesLife(sa)) {
                    return 10;
                }
                // *** A CARD THAT ONLY DRAWS IS AIMED AT US. *** Ancestral Recall, Braingeyser: every step is "target
                // player draws", and handing the opponent cards is never the play. The policy, trained where targeted
                // spells nearly all hurt their target, aimed every Ancestral at the opponent.
                if (t instanceof Player && t != me && drawsOnly(sa)) {
                    return 9;
                }
                final boolean trigger = sa.isTrigger() || sa.getRootAbility().isTrigger();
                // *** A TRIGGER NEVER MILLS US (rule 15). *** Jace's Erasure fires on every draw of ours; aimed at us it
                // only shortens our own library.
                if (t == me && trigger && api == forge.game.ability.ApiType.Mill) {
                    return 15;
                }
                // *** AN EFFECT THAT ONLY HARMS ITS TARGET PLAYER IS NEVER AIMED AT US (rule 17). *** Millstone's mill,
                // Liliana Vess's discard, Monomania, Tormod's Crypt, Sleep, Celestial Flare's edict, Door to Nothingness:
                // aimed at us they only cost us, and no card of these sets pays us for it. The policy, offered both
                // players, split them about evenly.
                if (t == me && harmsTargetPlayer(sa)) {
                    return 17;
                }
                // *** A GIFT TO ITS TARGET PLAYER IS NEVER AIMED AT THEM (rule 18). *** Congregate's life, Time Warp's
                // extra turn: aimed at the opponent they work for them.
                if (t instanceof Player && t != me && giftsTargetPlayer(sa)) {
                    return 18;
                }
                if (!(t instanceof Card)) {
                    return 0;
                }
                final Card tc = (Card) t;
                final boolean ours = tc.getController() == me;
                // *** AN ILLUSION DIES TO BEING TARGETED (rule 19; CombatTricks.diesWhenTargetedBy). *** Ours is never a
                // target of anything that sets its trigger off; theirs is a target of anything, whatever the effect would
                // otherwise do to it -- a pump or a tap at it is a kill -- so none of the rules below drops it.
                if (CombatTricks.diesWhenTargetedBy(tc, sa)) {
                    return ours ? 19 : 0;
                }
                if (api == forge.game.ability.ApiType.Counter && tc.isInZone(ZoneType.Stack)) {
                    if (ours) {
                        return 7;
                    }
                    if (counteredByUs(tc, me, sa)) {
                        return 8;
                    }
                }
                // *** DAMAGE IS NEVER AIMED AT A PLANESWALKER OF OURS (rule 21). *** Chandra, Pyromaster's +1 ("1 damage
                // to target player or planeswalker") offered Chandra herself: our loyalty spent for nothing
                if (ours && tc.isPlaneswalker() && tc.isInZone(ZoneType.Battlefield)
                        && api == forge.game.ability.ApiType.DealDamage) {
                    return 21;
                }
                // only a PERMANENT of ours is lost to destroy/exile: exiling a card from our graveyard (Pharika) is
                // often the point
                if (ours && tc.isInZone(ZoneType.Battlefield) && (api == forge.game.ability.ApiType.Destroy
                        || (api == forge.game.ability.ApiType.ChangeZone
                            && "Exile".equals(sa.getParam("Destination"))))) {
                    return 2;
                }
                // *** A TRIGGER NEVER BOUNCES OR TAPS OUR OWN PERMANENT. *** A spell or an activated ability may mean to
                // (saving a creature from removal, re-using an enters effect), so those stay the policy's choice; a
                // triggered one (Aether Adept, Frost Titan) fires whether or not we want it, and aimed at our own
                // permanent it only undoes our own board. An optional trigger whose every target is ours is declined.
                if (ours && tc.isInZone(ZoneType.Battlefield) && trigger
                        && (api == forge.game.ability.ApiType.Tap
                            || (api == forge.game.ability.ApiType.ChangeZone && "Hand".equals(sa.getParam("Destination"))))) {
                    return 14;
                }
                // *** A TRIGGER NEVER BUILDS UP THE OPPONENT'S BOARD (rule 15). *** Bond Beetle's +1/+1 counter, Awakener
                // Druid's animated Forest: aimed at their permanent, the trigger works for them. A single counter rarely
                // decides a game, so rollouts cannot teach the side, and the policy learned "aim at theirs" from the
                // harmful triggers, which is exactly wrong here.
                if (!ours && tc.isInZone(ZoneType.Battlefield) && trigger
                        && ((api == forge.game.ability.ApiType.PutCounter && "P1P1".equals(sa.getParam("CounterType")))
                            || api == forge.game.ability.ApiType.Animate)) {
                    return 15;
                }
                // A steal aura (Domestication, Mind Control) on a creature we already control takes nothing and
                // spends the card; Forge's scripts mark them by their AI logic and their "GainControl$ You" static.
                if (ours && api == forge.game.ability.ApiType.Attach && stealsWhatItEnchants(sa.getHostCard())) {
                    return 3;
                }
                // The same for a steal EFFECT (Dragonlord Silumgar's "gain control of target creature or planeswalker
                // for as long as you control it", Threaten): aimed at a permanent we control, it takes nothing. Aimed at
                // Silumgar itself it also ties Silumgar's control to its own, a link Forge's control-change code
                // follows into itself without end once anything else changes Silumgar's controller.
                if (ours && tc.isInZone(ZoneType.Battlefield) && api == forge.game.ability.ApiType.GainControl) {
                    return 13;
                }
                // Forge's scripts mark curses explicitly: Pacifism has no P/T change but is a curse all the same.
                final boolean curse = "Curse".equals(sa.getParam("AILogic")) || "True".equals(sa.getParam("IsCurse"));
                if (ours && curse && (api == forge.game.ability.ApiType.Attach || api == forge.game.ability.ApiType.Pump)) {
                    return 4;
                }
                // *** A CURSE IS NEVER AIMED AT OURS, WHATEVER IT DOES (rule 20, -Daz.cursenotours). *** Rule 4 read the
                // curse mark only on Auras and pumps; Xathrid Gorgon's petrification is a PutCounter marked a curse, and
                // aimed at our own creature it only shuts that creature down.
                if (ours && curse) {
                    return 20;
                }
                // *** A BENEFICIAL AURA GOES ON OURS (rule 16). *** Forge's scripts mark the Auras that only help what they
                // enchant (AttachAILogic Pump): Lure, Invisibility, Flight, Rancor, Caustic Tar on a land. On a permanent
                // of theirs it works for them -- Lure on their creature makes our creatures block it -- and the P/T
                // check below misses every one that changes no P/T.
                if (!ours && api == forge.game.ability.ApiType.Attach && sa.getHostCard() != null
                        && ("Pump".equals(sa.getHostCard().getSVar("AttachAILogic"))
                            || "Animate".equals(sa.getHostCard().getSVar("AttachAILogic")))) {
                    return 16;                             // Animate: Ensoul Artifact on their artifact makes them a 5/5
                }
                if (api == forge.game.ability.ApiType.Attach || api == forge.game.ability.ApiType.Pump) {
                    final int[] d = api == forge.game.ability.ApiType.Attach ? CandidateFeatures.attachDelta(sa)
                            : new int[]{CandidateFeatures.liveAmount(sa.getHostCard(), sa.getParam("NumAtt"), sa),
                                        CandidateFeatures.liveAmount(sa.getHostCard(), sa.getParam("NumDef"), sa)};
                    final int sum = d[0] + d[1];
                    if (ours && sum < 0) {
                        return 5;
                    }
                    if (!ours && tc.isCreature() && sum > 0 && (d[0] >= 0 && d[1] >= 0)) {
                        return 6;
                    }
                    // a pump that only grants a beneficial keyword (Serpent's Gift's deathtouch, Jorubai Murk Lurker's
                    // lifelink) changes no P/T, so the check above passed it to their creature
                    if (!ours && tc.isCreature() && api == forge.game.ability.ApiType.Pump && !curse
                            && d[0] >= 0 && d[1] >= 0 && grantsBeneficialKeyword(sa)) {
                        return 6;
                    }
                }
                // *** DAMAGE AT A CREATURE EITHER KILLS IT OR DOES NOTHING. *** When damage is all the action does to
                // its target (Boros Reckoner passing on what it was dealt), a creature it does not kill is a target
                // that changes nothing -- the fizzle veto's own rule, which never reached a trigger's target -- and a
                // creature of OURS it kills is thrown away unless its death pays (one of our drains takes life for it,
                // or it comes back: undying, persist). The policy aimed Reckoner at its own Thragtusk and at itself.
                if (tc.isCreature() && tc.isInZone(ZoneType.Battlefield) && onlyDamages(sa)) {
                    final int dmg = damageAmount(sa);
                    if (dmg > 0) {
                        final boolean dies = !tc.hasKeyword(forge.game.keyword.Keyword.INDESTRUCTIBLE)
                                && (dmg >= tc.getNetToughness() - tc.getDamage() || deathtouchSource(sa));
                        if (!dies) {
                            return 12;
                        }
                        if (ours && !Lethal.deathPays(tc, me)) {
                            return 11;
                        }
                    }
                }
            }
        }
        return 0;
    }

    /**
     * Does {@code sa} (the link that targets a player) only harm that player: a discard, a mill, a graveyard or hand
     * exiled, a hand gutted, an edict, all their creatures tapped or turned to frogs, their turn controlled, the game
     * lost -- or an effect Forge's script marks as a curse?
     */
    private static boolean harmsTargetPlayer(SpellAbility sa) {
        if ("True".equals(sa.getParam("IsCurse")) || "Curse".equals(sa.getParam("AILogic"))) {
            return true;
        }
        final forge.game.ability.ApiType api = sa.getApi();
        if (api == null) {
            return false;
        }
        switch (api) {
            case Discard, Mill, LosesGame, Sacrifice, TapAll, AnimateAll, ControlPlayer:
                return true;
            case ChooseCard:
                return "True".equals(sa.getParam("TargetControls"));      // Monomania: they keep one card
            case ChangeZone, ChangeZoneAll: {
                final String from = String.valueOf(sa.getParam("Origin"));
                final String to = String.valueOf(sa.getParam("Destination"));
                return (from.contains("Graveyard") || from.contains("Hand") || from.contains("Library"))
                        && "Exile".equals(to);
            }
            default:
                return false;
        }
    }

    /** Does {@code sa} (the link that targets a player) only give that player something: life, an extra turn? */
    private static boolean giftsTargetPlayer(SpellAbility sa) {
        final forge.game.ability.ApiType api = sa.getApi();
        if (api == forge.game.ability.ApiType.AddTurn) {
            return true;
        }
        if (api != forge.game.ability.ApiType.GainLife) {
            return false;
        }
        for (SpellAbility x = sa.getSubAbility(); x != null; x = x.getSubAbility()) {
            final String d = x.getParam("Defined");
            if (d != null && (d.contains("Targeted") || d.contains("ParentTarget"))) {
                return false;                              // something else happens to the target too
            }
        }
        return true;
    }

    /** Does pump {@code sa} grant a keyword that helps its creature (no drawback: not hidden, not a "can't")? */
    private static boolean grantsBeneficialKeyword(SpellAbility sa) {
        final String kw = sa.getParam("KW");
        if (kw == null || kw.isBlank()) {
            return false;
        }
        final String k = kw.toLowerCase(java.util.Locale.ROOT);
        return !k.contains("hidden") && !k.contains("can't") && !k.contains("doesn't") && !k.contains("defender");
    }

    /** Is damage all {@code sa} does to its target? Every link that targets, or acts on what was targeted, deals damage. */
    private static boolean onlyDamages(SpellAbility sa) {
        boolean deals = false;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            final String d = x.getParam("Defined");
            final boolean onTarget = x.usesTargeting() || (d != null && (d.contains("Targeted") || d.contains("ParentTarget")));
            if (!onTarget) {
                continue;
            }
            if (x.getApi() != forge.game.ability.ApiType.DealDamage) {
                return false;
            }
            deals = true;
        }
        return deals;
    }

    /** The damage {@code sa}'s targeted DealDamage links deal, at its live value; 0 when it cannot be read. */
    private static int damageAmount(SpellAbility sa) {
        int total = 0;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.DealDamage && x.usesTargeting()) {
                try {
                    total += Math.max(0, forge.game.ability.AbilityUtils.calculateAmount(x.getHostCard(),
                            x.getParam("NumDmg"), x));
                } catch (RuntimeException e) {
                    Failures.fail("ExternalController.damageAmount", e);
                    return 0;
                }
            }
        }
        return total;
    }

    /** Does the damage come from a deathtouch source (any amount kills)? */
    private static boolean deathtouchSource(SpellAbility sa) {
        final Card h = sa.getHostCard();
        return h != null && h.hasKeyword(forge.game.keyword.Keyword.DEATHTOUCH);
    }
    /** Whether a counter of ours already on the stack (other than {@code sa}) targets {@code spellCard}'s spell. */
    private static boolean counteredByUs(Card spellCard, Player me, SpellAbility sa) {
        for (forge.game.spellability.SpellAbilityStackInstance si : spellCard.getGame().getStack()) {
            for (SpellAbility x = si.getSpellAbility(); x != null; x = x.getSubAbility()) {
                if (x == sa || x.getApi() != forge.game.ability.ApiType.Counter || x.getActivatingPlayer() != me
                        || x.getTargets() == null) {
                    continue;
                }
                for (forge.game.GameObject o : x.getTargets()) {
                    if (o == spellCard || (o instanceof SpellAbility tsa && spellCard.equals(tsa.getHostCard()))) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static final java.util.concurrent.atomic.AtomicLong AZ_DEC_SEQ =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * The ability whose resolution is asking the current question (see ExternalDecisionOption.contextAbility), set by
     * the overrides that receive one and restored on their way out, so a question asked inside another sees its own.
     */
    private SpellAbility choiceContext;
    /** While a target of {@link #chooseTargetsFor} is decided: the ability aimed, and the candidates in option order
     *  (option moveId i+1 is candidate i); null otherwise -- an entity chosen while an effect resolves is not a target. */
    SpellAbility targetingSa;
    List<GameEntity> targetingCands;

    private int waitForChoice(String type, String prompt, List<ExternalDecisionOption> options) {
        if (choiceContext != null) {
            for (ExternalDecisionOption o : options) {
                if (o != null && !o.isPass && o.sourceAbility == null && o.contextAbility == null) {
                    o.contextAbility = choiceContext;
                }
            }
        }
        // The deck scan runs at match.createGame(), before cards are dealt, so it decides nothing
        // there. This is the earliest point with a Game and a populated board. Idempotent.
        EnumScope.ensureScanned(getGame());
        PROF_WINDOWS.incrementAndGet();
        if (options.size() <= 1) {
            PROF_FORCED.incrementAndGet();
        }
        // *** WHICH windows are forced, not just how many. ***
        // Most windows have <=1 option, and `options` arrives here ALREADY BUILT -- so a real
        // share of play wall is spent discovering there is nothing to decide. Skipping that needs a
        // cheap precheck, and a precheck can only be written against a KNOWN decision type. A total
        // says the prize exists; this says where to aim.
        if (AZ_WINDOW_STATS) {
            final long[] c = AZ_BY_TYPE.computeIfAbsent(type == null ? "?" : type,
                    k -> new long[2]);
            synchronized (c) {
                c[0]++;
                if (options.size() <= 1) {
                    c[1]++;
                }
            }
        }
        decisionType = type;
        decisionPrompt = prompt == null ? "" : prompt;
        pendingOptions = options;
        final long azDecId = AZ_LOG_DECISIONS ? AZ_DEC_SEQ.incrementAndGet() : 0L;
        if (AZ_LOG_DECISIONS) {
            System.out.println("[az/dec] create id=" + azDecId + " type=" + type
                    + " nopts=" + options.size() + " allpass=" + onlyPassAvailable());
        }
        // *** AUTOPILOT: ALL-FORGE-AI GAMES DECIDE INLINE AND NEVER PARK. ***
        // When every seat is Forge's AI there is no external agent to ask, so parking here only to
        // have an HTTP thread call computeForgeAiMoveId and hand the answer back is pure overhead,
        // most of the wall clock. Deciding on the game thread removes the handshake entirely.
        // Placed AFTER decisionType/decisionPrompt/pendingOptions are set, because
        // computeForgeAiMoveId reads exactly that state -- it is the same computation the HTTP
        // path runs, just without the cross-thread trip.
        // Sub-decisions inside it delegate via useForgeAiDelegate (runWithForgeAi sets the flag),
        // so they resolve through super.* rather than re-entering this parking path.
        // NOT applied while scripting or simulating: search replays queued move-ids and a
        // GameSimulator copy auto-resolves, and both already bypass parking on their own terms.
        // -Daz.autopilot=0 restores the old handshake for A/B comparison.
        // *** PER SEAT, NOT ALL SEATS. ***
        // This gated on isAllForgeAiSession(), so it could only ever produce Forge-vs-Forge -- a
        // MIXED session fell through to the decider below and the NET chose spells for the
        // "Forge" seat. -Daz.forgeai only ever delegated COMBAT (declareAttackers/Blockers
        // short-circuit on isForgeAiSession), so every "net vs Forge" evaluation was really
        // net-spells+net-combat against net-spells+FORGE-combat: the same policy playing both
        // sides, differing only on combat: the Forge-combat seat's spell rows carried the net's own
        // sampling distribution, not Forge's picks.
        //
        // isForgeAiSession() is already per-seat, and each controller instance is one seat, so
        // this is the gate that was intended.
        if (AUTOPILOT && !isSimulating() && isForgeAiSession()) {
            int mv = computeForgeAiMoveId();
            pendingOptions = List.of();
            decisionType = "";
            decisionPrompt = "";
            return mv;
        }
        // *** IN-PROCESS NET DECIDER: the same inline shape, for a net-driven seat. ***
        // Deliberately checked AFTER autopilot and gated on the same isSimulating
        // condition: a lookahead copy auto-resolves and must not consult a policy. Placed after decisionType/decisionPrompt/pendingOptions
        // are set, because a decider reads exactly that state -- the same reason autopilot is.
        // SPELL GRAFT (evaluation only, cmd "forgespells"): Forge's own AI answers this NET
        // seat's priority decisions -- what to cast and when -- while combat and everything
        // else stay the net's. With the combat graft this decomposes the gap to Forge.
        if (FORGE_SPELL_SEAT >= 0 && seatIndex() == FORGE_SPELL_SEAT && "spell".equals(type)
                && graftRoll()
                && !isSimulating()) {
            final int mv = computeForgeAiMoveId();
            pendingOptions = List.of();
            decisionType = "";
            decisionPrompt = "";
            return mv;
        }
        final InProcessDecider decider =
                inProcessDecider != null ? inProcessDecider : threadDecider();
        // *** THE STRUCTURAL TEST, NOT JUST THE THREAD-LOCAL. ***
        // isSimulating() only covers simulations WE enter and set the flag around. Forge's own
        // GameSimulator runs on the GAME thread where it is false, and this path then handed every
        // hypothetical line to the net AND RECORDED IT: a depth-3 replay logged one attacker
        // declared four times in a turn, once per line searched (see isLiveGameController). Combat
        // and mulligan were fixed with the structural test; this path never was, so it is still the
        // hole a clone can walk through -- including a clone WE make for 1-ply expansion.
        if (!isLiveGameController() && isStaleSession()) {
            // a closed session's game still running (GameSession.haltGameThread): it records nothing, it is not a clone
            ZOMBIE_DECISIONS.incrementAndGet();
        } else if (!isLiveGameController()) {
            final long k = CLONE_DECISIONS.incrementAndGet();
            if (k <= 5) {
                // Which path brings a decision from a clone here: the counter alone cannot say.
                final StringBuilder sb = new StringBuilder(String.format(
                        "CLONE DECISION #%d: type=%s prompt=%s simulating=%s game=%s live=%s%n", k, type,
                        String.valueOf(prompt).split("\\R")[0], isSimulating(), System.identityHashCode(getGame()),
                        lobbyPlayer == null || lobbyPlayer.getSession() == null ? "none"
                                : String.valueOf(System.identityHashCode(lobbyPlayer.getSession().liveGame()))));
                final GameSession azS = lobbyPlayer == null ? null : lobbyPlayer.getSession();
                final Game azLive = azS == null ? null : azS.liveGame();
                sb.append(String.format("      game label %s | controller's game id %s age %s | session live game id %s age %s"
                                + " | player's controller is this %s | player's game is the controller's %s"
                                + " | session generation %s, born %d | thread %s%n",
                        SelfPlay.GAME_LABEL.get(), getGame() == null ? "null" : getGame().getId(),
                        getGame() == null ? "null" : getGame().getAge(), azLive == null ? "null" : azLive.getId(),
                        azLive == null ? "null" : azLive.getAge(), getPlayer() != null && getPlayer().getController() == this,
                        getPlayer() != null && getPlayer().getGame() == getGame(),
                        azS == null ? "null" : azS.getGeneration(), birthGeneration, Thread.currentThread().getName()));
                if (azLive != null) {
                    final Player lp = azLive.getPhaseHandler().getPriorityPlayer();
                    final Player lt = azLive.getPhaseHandler().getPlayerTurn();
                    sb.append(String.format("      live priority player %s (game %s, controller is this %s, controller %s@%s)"
                                    + " | live turn player %s (game %s) | live players %s%n",
                            lp, lp == null || lp.getGame() == null ? "null" : lp.getGame().getId(),
                            lp != null && lp.getController() == this,
                            lp == null ? "null" : lp.getController().getClass().getSimpleName(),
                            lp == null ? "null" : System.identityHashCode(lp.getController()),
                            lt, lt == null || lt.getGame() == null ? "null" : lt.getGame().getId(),
                            azLive.getPlayers()));
                }
                final StackTraceElement[] st = new Throwable().getStackTrace();
                for (int i = 1; i < Math.min(st.length, 70); i++) {
                    sb.append("      at ").append(st[i]).append(System.lineSeparator());
                }
                System.out.print(sb);
            }
        }
        if (decider != null && !isSimulating() && isLiveGameController()) {
            final DecisionRecord rec = options.size() > 1 ? liveRecord() : null;
            final String before = rec == null ? null : stateNow();
            final List<String> outer = rec == null ? null : DecisionRecord.Notes.begin();
            List<String> notes = null;
            final long tDecide = System.nanoTime();
            int mv;
            try {
                mv = decider.decide(this, type, prompt, options);
            } finally {
                if (rec != null) {
                    notes = DecisionRecord.Notes.end(outer);
                }
            }
            if (rec != null) {
                final List<String> texts = new ArrayList<>(options.size());
                String picked = "?";
                for (ExternalDecisionOption o : options) {
                    texts.add(o.isPass ? "(pass)" : o.description);
                    if (o.moveId == mv) {
                        picked = o.isPass ? "(pass)" : o.description;
                    }
                }
                try {
                    rec.decided(getGame(), type, prompt, texts, picked, notes, before);
                } catch (RuntimeException e) {
                    Failures.fail("DecisionRecord.decided", e);
                }
            }
            final long azDt = System.nanoTime() - tDecide;
            PROF_DECIDE.addAndGet(azDt);
            THREAD_DEC_NS.get()[0] += azDt;
            pendingOptions = List.of();
            decisionType = "";
            decisionPrompt = "";
            return mv;
        }
        // Inside a GameSimulator lookahead copy: never block on an external move. Pass on
        // spell priority (don't add extra plays to the leaf) and pick the first valid option
        // for forced sub-choices (targets, modes, costs, ...) so the simulated line resolves.
        if (isSimulating()) {
            int pick = "spell".equals(type) ? 0 : autoPickMoveId();
            pendingOptions = List.of();
            decisionType = "";
            decisionPrompt = "";
            return pick;
        }
        waiting.set(true);
        // Once options are built and we are blocking for an answer, preparation is done.
        // (chooseSpellAbilityToPlayOnce keeps preparingDecision=true via its finally until
        // this call returns, so clearing it here is what surfaces the decision to the driver.)
        preparingDecision = false;
        chosenMoveId.set(-1);
        while (waiting.get()) {
            if (isStaleSession()) {
                waiting.set(false);
                return 0;
            }
            synchronized (this) {
                try {
                    wait(100);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return -1;
                }
            }
        }
        pendingOptions = List.of();
        decisionType = "";
        decisionPrompt = "";
        if (AZ_LOG_DECISIONS) {
            System.out.println("[az/dec] answer id=" + azDecId + " move=" + chosenMoveId.get());
        }
        return chosenMoveId.get();
    }

    private boolean isStaleSession() {
        if (lobbyPlayer == null) {
            return false;
        }
        GameSession session = lobbyPlayer.getSession();
        return session != null && session.getGeneration() != birthGeneration;
    }

    @Override
    public void declareAttackers(Player player, Combat combat) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.COMBAT);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            declareAttackersAzW(player, combat);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private void declareAttackersAzW(Player player, Combat combat) {
        final DecisionRecord rec = liveRecord();
        if (rec == null) {
            declareAttackersOnce(player, combat);
            return;
        }
        final String before = stateNow();
        final List<String> outer = DecisionRecord.Notes.begin();
        List<String> notes;
        try {
            declareAttackersOnce(player, combat);
        } finally {
            notes = DecisionRecord.Notes.end(outer);
        }
        try {
            rec.decided(getGame(), "attack", "", List.of(), declarationText(combat, true), notes, before);
        } catch (RuntimeException e) {
            Failures.fail("DecisionRecord.decided", e);
        }
    }

    /**
     * -Daz.trace=dumpattacks (DIAGNOSTIC, off by default): for each attack the solver declares, the live game's whole
     * state as it stood BEFORE the declaration, in Forge's own game-state format (forge.game.GameState, what
     * tools/state_probe applies), and the attackers chosen -- so a declaration made where nobody watched (Forge's app,
     * against a human) can be decided again on the desktop from exactly that state. It reads every zone, hidden ones
     * included, into a file; nothing here reaches the agent.
     */
    static final String DUMP_ATTACKS = AzFlags.traceDirOf("dumpattacks");
    private static final AtomicInteger DUMPED = new AtomicInteger();

    /** The game state before the solver declares, or null when not dumping. */
    private String attackStateBefore() {
        if (DUMP_ATTACKS.isEmpty()) {
            return null;
        }
        try {
            final forge.game.GameState gs = new forge.game.GameState();
            gs.initFromGame(player.getGame());
            return gs.toString();
        } catch (Exception e) {
            System.out.println("[dumpattacks] could not read the state: " + e);
            return null;
        }
    }

    private void dumpAttackState(String stateBefore, Combat combat) {
        if (stateBefore == null) {
            return;
        }
        try {
            final Game g = player.getGame();
            final java.nio.file.Path dir = java.nio.file.Paths.get(DUMP_ATTACKS);
            java.nio.file.Files.createDirectories(dir);
            final String name = String.format("attack_t%03d_%05d.txt", g.getPhaseHandler().getTurn(),
                    DUMPED.incrementAndGet());
            // Files.write of bytes, not writeString: this also runs in Forge's Android app.
            java.nio.file.Files.write(dir.resolve(name), stateBefore.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            final StringBuilder atk = new StringBuilder();
            for (final Card a : combat.getAttackers()) {
                if (player.equals(a.getController())) {
                    atk.append(atk.length() == 0 ? "" : "; ").append(a.getName());
                }
            }
            java.nio.file.Files.write(dir.resolve("attacks.tsv"), (name + "\t" + g.getPhaseHandler().getTurn() + "\t"
                            + (atk.length() == 0 ? "(no attack)" : atk) + "\n").getBytes(java.nio.charset.StandardCharsets.UTF_8),
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (Exception e) {
            System.out.println("[dumpattacks] could not write: " + e);
        }
    }

    /** Combat split three ways: Forge's constraint computation, our option building, and the net.
     *  COMBAT_DECLARE_ATTACKERS is timed with PROF_DECIDE already subtracted, but combat
     *  options are NOT built by enumerateLegal, so our own builder was still counted as engine
     *  cost. These separate it. */
    static final java.util.concurrent.atomic.AtomicLong PROF_COMBAT_CONSTRAINTS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_COMBAT_HELPER =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_COMBAT_N =
            new java.util.concurrent.atomic.AtomicLong();

    /**
     * -Daz.attacktrace (DIAGNOSTIC, off by default): one line per solver attack declaration -- the creatures able to
     * attack, those that did, the attack rules that changed the pick (counter deltas: exact only single-threaded), the
     * noncreature spells in hand and the payoffs they would trigger.
     */
    static final boolean ATTACK_TRACE = AzFlags.on("attacktrace");

    private void attackTrace(Player player, Combat combat, long[] before) {
        final long[] after = CombatSolver.attackRuleCounts();
        final StringBuilder rules = new StringBuilder();
        final String[] rn = CombatSolver.ATTACK_RULE_NAMES;
        for (int i = 0; i < rn.length; i++) {
            if (after[i] != before[i]) {
                rules.append(rules.length() == 0 ? "" : ",").append(rn[i]).append('+').append(after[i] - before[i]);
            }
        }
        final List<String> able = new ArrayList<>();
        final List<String> went = new ArrayList<>();
        for (Card c : player.getCreaturesInPlay()) {
            final boolean attacked = combat.isAttacking(c);
            if (attacked || (CombatUtil.canAttack(c) && !c.isTapped())) {
                able.add(c.getName() + " " + c.getNetPower() + "/" + c.getNetToughness());
            }
            if (attacked) {
                went.add(c.getName());
            }
        }
        int spells = 0;
        int instants = 0;
        for (Card c : player.getCardsIn(ZoneType.Hand)) {
            if (!c.isCreature() && !c.isLand()) {
                spells++;
                if (c.isInstant() || c.hasKeyword(forge.game.keyword.Keyword.FLASH)) {
                    instants++;
                }
            }
        }
        final java.util.Set<Integer> azAtk = new java.util.HashSet<>();
        for (Card a : combat.getAttackers()) {
            azAtk.add(a.getId());
        }
        final int mana = CombatTricks.manaCount(CombatTricks.sources(player, azAtk));
        final Player opp = player.getWeakestOpponent();
        int blockers = 0;
        for (Card c : opp.getCreaturesInPlay()) {
            if (!c.isTapped()) {
                blockers++;
            }
        }
        System.out.printf("ATTACKTRACE %s turn %d life %d-%d | able %d attacked %d | their untapped creatures %d | "
                        + "noncreature spells in hand %d | instants %d | untapped mana %d | rules %s | able %s | attacked %s%n",
                player.getRegisteredPlayer() == null || player.getRegisteredPlayer().getDeck() == null ? player.getName()
                        : player.getRegisteredPlayer().getDeck().getName(),
                player.getGame().getPhaseHandler().getTurn(), player.getLife(), opp.getLife(),
                able.size(), went.size(), blockers, spells, instants, mana, rules.length() == 0 ? "-" : rules, able, went);
    }

    private void declareAttackersOnce(Player player, Combat combat) {
        stagedAttackTriggers = null;                       // a previous combat's answers never reach this one
        final long azC0 = System.nanoTime();
        combat.initConstraints();
        PROF_COMBAT_CONSTRAINTS.addAndGet(System.nanoTime() - azC0);
        PROF_COMBAT_N.incrementAndGet();
        // A forge-ai seat (or the grafted combat seat) declares through Forge's AI, and so does every
        // seat of a lookahead copy (isSimulating): its declarations are hypotheticals.
        if ((isForgeAiSession() || ((FORGE_COMBAT_SEAT == 2 || seatIndex() == FORGE_COMBAT_SEAT) && graftRoll())) || isSimulating()) {
            // A GameSimulator sub-eval (hypotheticals, not real decisions) declares through super.
            // !isLiveGameController() catches FORGE's own simulator, which the SIMULATING
            // ThreadLocal cannot see because it runs on the game thread.
            if (isSimulating() || !isLiveGameController()) {
                super.declareAttackers(player, combat);
            } else {
                forgeAiDeclareAttackers(player, combat);
            }
            return;
        }
        // COMBAT SOLVER (cmd "solvercombat"): the solver declares this net seat's attack instead of
        // the per-step policy; Forge's AI declares only if the solver fails (counted).
        if (CombatSolver.wants(seatIndex()) && isLiveGameController()) {
            final NetAgent agent = solverAgent();
            final long[] azTr0 = ATTACK_TRACE ? CombatSolver.attackRuleCounts() : null;
            final String stateBefore = attackStateBefore();
            // the pre-combat line's own search, when the board is still the one it searched; else a search now
            final CombatSolver searched = agent == null || agent.combatPianoActive() ? null : PreCombat.lineDecl(this, agent);
            // -Daz.precombatrootaudit: the declaration the line carries against a search of this board now
            final float fresh = searched != null && PreCombat.ROOT_AUDIT
                    ? new CombatSolver(this, agent, player).dryAttackValue() : Float.NaN;
            boolean declared = searched != null && searched.commitAttack(combat);
            if (searched != null && PreCombat.ROOT_AUDIT) {
                PreCombat.commitAudit(searched.lastAttackValue(), fresh, agent.gameId(),
                        getGame().getPhaseHandler().getTurn());
            }
            if (searched != null && !declared) {
                PreCombat.LINE_RESEARCHED.incrementAndGet();
            }
            final boolean fromLine = declared;
            if (declared && !CombatUtil.validateAttackers(combat)) {
                // the line's declaration is no longer legal on this board: drop it and search afresh, as a moved board does
                for (Card a : new CardCollection(combat.getAttackers())) {
                    if (player.equals(a.getController())) {
                        combat.removeFromCombat(a);
                    }
                }
                PreCombat.LINE_RESEARCHED.incrementAndGet();
                declared = false;
            }
            if (!declared) {
                declared = agent != null && new CombatSolver(this, agent, player).declareAttacks(combat);
            }
            if (declared && CombatUtil.validateAttackers(combat)) {
                if (azTr0 != null) {
                    attackTrace(player, combat, azTr0);
                }
                dumpAttackState(stateBefore, combat);
                return;
            }
            CombatSolver.FALLBACK.incrementAndGet();
            CombatSolver.FAIL_KINDS.record(agent == null ? "attack fallback: no agent"
                    : declared ? "attack fallback: declaration invalid" : "attack fallback: solver declined", null);
            Failures.fail(agent == null ? "combat.attackFallback.noAgent" : declared ? "combat.attackFallback.invalid"
                    : "combat.attackFallback.declined", "the combat solver's attack was not used: Forge's AI declares");
            if (ATTACK_FALLBACK_PRINTED.incrementAndGet() <= 30) {
                final StringBuilder at = new StringBuilder();
                for (Card a : combat.getAttackers()) {
                    at.append(' ').append(a).append("->").append(combat.getDefenderByAttacker(a));
                }
                System.out.println("  [attack-fallback] " + (declared ? "invalid" : "declined") + " | attackers:" + at
                        + " | line " + (searched != null) + " (its declaration " + (fromLine ? "invalid, searched afresh"
                        : "not used") + ")" + LogTag.where(getGame()));
            }
            for (Card a : new CardCollection(combat.getAttackers())) {
                if (player.equals(a.getController())) {
                    combat.removeFromCombat(a);
                }
            }
            super.declareAttackers(player, combat);
            return;
        }
        final long azH0 = System.nanoTime();
        final long azD0 = threadDecideNanos();
        ExternalCombatHelper.declareAttackers(choiceWaiter, player, combat);
        PROF_COMBAT_HELPER.addAndGet(System.nanoTime() - azH0 - (threadDecideNanos() - azD0));
        if (!CombatUtil.validateAttackers(combat)) {
            // The net declared an attack Forge rejects, and FORGE AI now picks instead. The row
            // recorded for this decision would carry a mu the policy never produced.
            AZ_NONPOLICY_ATTACK.incrementAndGet();
            Failures.fail("combat.policyAttackInvalid", "the policy's attack failed validation: Forge's AI declares");
            combat.clearAttackers();
            forgeAiDeclareAttackers(player, combat);
        }
    }

    @Override
    public void declareBlockers(Player player, Combat combat) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.COMBAT);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            declareBlockersAzW(player, combat);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private void declareBlockersAzW(Player player, Combat combat) {
        final DecisionRecord rec = liveRecord();
        if (rec == null) {
            declareBlockersOnce(player, combat);
            return;
        }
        final String before = stateNow();
        final List<String> outer = DecisionRecord.Notes.begin();
        List<String> notes;
        try {
            declareBlockersOnce(player, combat);
        } finally {
            notes = DecisionRecord.Notes.end(outer);
        }
        try {
            rec.decided(getGame(), "block", "", List.of(), declarationText(combat, false), notes, before);
        } catch (RuntimeException e) {
            Failures.fail("DecisionRecord.decided", e);
        }
    }



    /** -Daz.diagattack=1: print every declaration the AI got wrong, with the rule it broke. */
    static final boolean AZ_DIAG_ATTACK = AzFlags.on("diagattack");

    /** Declarations where pruning removed at least one attacker. */
    static final java.util.concurrent.atomic.AtomicLong AZ_ATTACK_PRUNED =
            new java.util.concurrent.atomic.AtomicLong();
    /** ...of which the result is exactly what Forge's fallback would have produced. */
    static final java.util.concurrent.atomic.AtomicLong AZ_ATTACK_PRUNE_SAME =
            new java.util.concurrent.atomic.AtomicLong();
    /** ...of which the result keeps legal attackers Forge's fallback would have thrown away. */
    static final java.util.concurrent.atomic.AtomicLong AZ_ATTACK_PRUNE_DIFFERENT =
            new java.util.concurrent.atomic.AtomicLong();
    /** Declarations still invalid after pruning, handed to Forge's own fallback. */
    static final java.util.concurrent.atomic.AtomicLong AZ_ATTACK_STILL_INVALID =
            new java.util.concurrent.atomic.AtomicLong();

    private static final java.lang.reflect.Field AGGRESSION_FIELD;
    private static final java.lang.reflect.Method REMOVE_UNPAYABLE;
    static {
        java.lang.reflect.Field f = null;
        java.lang.reflect.Method m = null;
        try {
            f = forge.ai.AiController.class.getDeclaredField("lastAttackAggression");
            f.setAccessible(true);
            m = forge.ai.AiController.class.getDeclaredMethod("removeUnpayableAttackers",
                    Combat.class);
            m.setAccessible(true);
        } catch (ReflectiveOperationException e) {
            // Refuse to run a half-faithful replica: without these two it is not Forge's sequence.
            throw new ExceptionInInitializerError("AiController internals changed: " + e);
        }
        AGGRESSION_FIELD = f;
        REMOVE_UNPAYABLE = m;
    }

    /** Let Forge's AI declare this seat's attack; see forgeAiDeclareAttackersInScope for the one change. */
    private void forgeAiDeclareAttackers(Player player, Combat combat) {
        final boolean scoped = openAiScope();
        final long azD0 = AZ_DECISION_LOG ? System.nanoTime() : 0L;
        try {
            forgeAiDeclareAttackersInScope(player, combat);
        } finally {
            if (AZ_DECISION_LOG) {
                azLogDecision("attack", "n=" + combat.getAttackers().size(), System.nanoTime() - azD0);
            }
            closeAiScope(scoped);
        }
    }

    /**
     * Forge's AiController.declareAttackers, step for step, with ONE change: attackers whose
     * restriction the rest of the attack breaks are dropped before validation.
     *
     * <p>*** THE BLIND SPOT. *** AiAttackController picks attackers one creature at a time, and the
     * per-creature check (CombatUtil.canAttack) passes a "can't attack alone" creature. But
     * NOT_ALONE is a restriction on the SET of attackers, so when that creature is the only one
     * the AI wants to send, the declaration is illegal. validateAttackers rejects it, and
     * AiController discards the whole thing for the required-attacker set -- printing "AI Attack
     * declaration invalid, defaulting to: {}". The rejected declarations were all a
     * Jackal Familiar declared alone, and none came from our fast paths or recorder (identical
     * rates with both switched off).
     *
     * <p>*** THE FIX: DECIDE A RESTRICTED CREATURE LAST. *** After the AI has chosen, any attacker
     * whose restriction is violated by the REST of the declaration is removed, one at a time, and
     * the rest re-checked (removing one can strand another). For NOT_ALONE that is exactly "it
     * attacks only if something else does". It is general rather than keyed to one card, so
     * NEED_TWO_OTHERS, O\nY_ALONE and the colour/power restrictions get the same treatment.
     *
     * <p>*** WHAT IT CHANGES. *** Every sequence step here is read off Forge's bytecode, including
     * the lastAttackAggression write and removeUnpayableAttackers (private, via reflection), so
     * apart from the repair this is Forge. A declaration the fallback would have rescued is
     * repaired in place instead; the audit counters below say whether that ever produces a
     * DIFFERENT attack than the fallback would have, rather than assuming it cannot.
     *
     * <p>Simulation and non-live controllers keep calling super: those are hypotheticals.
     */
    private void forgeAiDeclareAttackersInScope(Player player, Combat combat) {
        final forge.ai.AiController ai = getAi();
        final forge.ai.AiAttackController aiAtk = new forge.ai.AiAttackController(player);
        final int aggression = aiAtk.declareAttackers(combat);
        try {
            AGGRESSION_FIELD.setInt(ai, aggression);
            aiAtk.reinforceWithBanding(combat);
            REMOVE_UNPAYABLE.invoke(ai, combat);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("could not replay AiController.declareAttackers", e);
        }
        if (CombatUtil.validateAttackers(combat)) {
            return;                             // the AI's attack is legal as chosen
        }
        final forge.game.combat.AttackConstraints ac = combat.getAttackConstraints();
        final org.apache.commons.lang3.tuple.Pair<java.util.Map<Card, GameEntity>, Integer> best =
                ac.getLegalAttackers();
        final java.util.Map<Card, GameEntity> chosen =
                new java.util.LinkedHashMap<>(combat.getAttackersAndDefenders());
        if (AZ_DIAG_ATTACK) {
            diagPrintInvalidAttack(combat, ac, best, chosen);
        }
        int removed = 0;
        boolean changed = true;
        while (changed) {
            changed = false;
            final java.util.Map<Card, GameEntity> decl =
                    new java.util.LinkedHashMap<>(combat.getAttackersAndDefenders());
            for (final java.util.Map.Entry<Card, GameEntity> e : decl.entrySet()) {
                final forge.game.combat.AttackRestriction r = ac.getRestrictions().get(e.getKey());
                if (r != null && !r.canAttack(e.getValue(), decl)) {
                    // One at a time: the rest must be re-judged against the smaller attack.
                    combat.removeFromCombat(e.getKey());
                    removed++;
                    changed = true;
                    break;
                }
            }
        }
        if (removed > 0) {
            AZ_ATTACK_PRUNED.incrementAndGet();
        }
        if (CombatUtil.validateAttackers(combat)) {
            if (removed > 0) {
                if (combat.getAttackersAndDefenders().equals(best.getLeft())) {
                    AZ_ATTACK_PRUNE_SAME.incrementAndGet();
                } else {
                    AZ_ATTACK_PRUNE_DIFFERENT.incrementAndGet();
                    if (AZ_DIAG_ATTACK) {
                        System.out.println("[attackprune] kept " + combat.getAttackersAndDefenders()
                                + " where Forge's fallback would give " + best.getLeft());
                    }
                }
            }
            return;
        }
        AZ_ATTACK_STILL_INVALID.incrementAndGet();
        // ---- Forge's own fallback, unchanged ----
        combat.clearAttackers();
        for (final java.util.Map.Entry<Card, GameEntity> e : best.getLeft().entrySet()) {
            combat.addAttacker(e.getKey(), e.getValue());
        }
        if (!CombatUtil.validateAttackers(combat)) {
            aiAtk.declareAttackers(combat);
        }
    }

    private void diagPrintInvalidAttack(Combat combat, forge.game.combat.AttackConstraints ac,
            org.apache.commons.lang3.tuple.Pair<java.util.Map<Card, GameEntity>, Integer> best,
            java.util.Map<Card, GameEntity> decl) {
        final int v = ac.countViolations(decl);
        final var g = getGame();
        final StringBuilder sb = new StringBuilder();
        sb.append("[diagattack] ").append(Thread.currentThread().getName())
          .append(" turn=").append(g.getPhaseHandler().getTurn())
          .append(" violations=").append(v).append(v == -1 ? " (RESTRICTION broken)" : "")
          .append(" best=").append(best.getRight()).append(" bestSize=").append(best.getLeft().size())
          .append(" declared=").append(decl.size()).append('\n');
        for (final java.util.Map.Entry<Card, GameEntity> e : decl.entrySet()) {
            final Card c = e.getKey();
            final forge.game.combat.AttackRestriction r = ac.getRestrictions().get(c);
            sb.append("    ").append(c.getName()).append(" (").append(c.getId()).append(") -> ")
              .append(e.getValue()).append(" | types=")
              .append(r == null ? "-" : r.getTypes() + " violation=" + r.getViolation(decl))
              .append('\n');
        }
        System.out.print(sb);
        System.out.flush();
    }

    private void declareBlockersOnce(Player player, Combat combat) {
        combat.initConstraints();
        if ((isForgeAiSession() || ((FORGE_COMBAT_SEAT == 2 || seatIndex() == FORGE_COMBAT_SEAT) && graftRoll())) || isSimulating()) {
            // A GameSimulator hypothetical declares through super -- including Forge's OWN
            // simulator, which runs on the game thread and so is invisible to SIMULATING. See
            // isLiveGameController.
            if (isSimulating() || !isLiveGameController()) {
                super.declareBlockers(player, combat);
            } else {
                forgeAiDeclareBlockers(player, combat);
            }
            return;
        }
        if (CombatSolver.wants(seatIndex()) && isLiveGameController()) {
            final NetAgent agent = solverAgent();
            String why = agent == null ? "no agent" : "solver declined";
            if (agent != null && new CombatSolver(this, agent, player).declareBlocks(combat)) {
                final String err = CombatUtil.validateBlocks(combat, player);
                if (err == null || err.isEmpty()) {
                    return;
                }
                why = "declaration invalid: " + err;
                if (BLOCK_FALLBACK_DUMPS.incrementAndGet() <= 5) {
                    final StringBuilder sb = new StringBuilder("  [block-fallback] " + err + " | our creatures:");
                    for (Card c : player.getCreaturesInPlay()) {
                        sb.append(' ').append(c).append(c.isTapped() ? "(T)" : "").append(" blocks ")
                                .append(combat.getAttackersBlockedBy(c)).append(" must-block-some ")
                                .append(CombatUtil.mustBlockAnAttacker(c, combat, null)).append(';');
                    }
                    sb.append(" | attackers:");
                    for (Card a : combat.getAttackers()) {
                        sb.append(' ').append(a).append(" kw ").append(a.getKeywords().stream().map(Object::toString)
                                .filter(k -> k.toLowerCase().contains("block")).toList()).append(';');
                    }
                    System.out.println(sb.append(" | ").append(SelfPlay.GAME_LABEL.get()));
                }
            }
            CombatSolver.FALLBACK.incrementAndGet();
            CombatSolver.FAIL_KINDS.record("block fallback: " + why, null);
            Failures.fail(agent == null ? "combat.blockFallback.noAgent" : why.startsWith("declaration invalid")
                    ? "combat.blockFallback.invalid" : "combat.blockFallback.declined", why);
            for (Card attacker : new CardCollection(combat.getAttackers())) {
                for (Card blocker : new CardCollection(combat.getBlockers(attacker))) {
                    if (player.equals(blocker.getController())) {
                        combat.removeBlockAssignment(attacker, blocker);
                    }
                }
            }
            super.declareBlockers(player, combat);
            return;
        }
        ExternalCombatHelper.declareBlockers(choiceWaiter, player, combat);
        String err = CombatUtil.validateBlocks(combat, player);
        if (err != null && !err.isEmpty()) {
            // Same hole as the attack fallback: the net's block assignment failed validation and
            // FORGE AI now assigns instead, while the recorded row still carries the policy's mu.
            AZ_NONPOLICY_BLOCK.incrementAndGet();
            Failures.fail("combat.policyBlockInvalid", "the policy's blocks failed validation: Forge's AI blocks");
            for (Card attacker : new CardCollection(combat.getAttackers())) {
                for (Card blocker : new CardCollection(combat.getBlockers(attacker))) {
                    combat.removeBlockAssignment(attacker, blocker);
                }
            }
            super.declareBlockers(player, combat);
        }
    }

    /** Ours vs Forge's, inside the mulligan phase: this times everything the
     *  CONTROLLER does -- prompt building, hand summary, the net call -- so whatever is left is
     *  Forge's own machinery (shuffle, draw, zone changes). */
    static final java.util.concurrent.atomic.AtomicLong PROF_MULL_CTRL =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_MULL_PROMPT =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_MULL_N =
            new java.util.concurrent.atomic.AtomicLong();

    @Override
    public boolean mulliganKeepHand(Player firstPlayer, int tuckCount) {
        final long azM0 = System.nanoTime();
        try {
            return azMulliganKeepHand(firstPlayer, tuckCount);
        } finally {
            PROF_MULL_CTRL.addAndGet(System.nanoTime() - azM0);
            PROF_MULL_N.incrementAndGet();
        }
    }

    private boolean azMulliganKeepHand(Player firstPlayer, int tuckCount) {
        if (useForgeAiDelegate()) {
            return super.mulliganKeepHand(firstPlayer, tuckCount);
        }
        CardCollectionView hand = getPlayer().getCardsIn(ZoneType.Hand);
        // The PROMPT is a human-readable string nothing in self-play reads. describeCard walks a
        // card's text, so timing it separately says whether the mulligan phase is paying for
        // diagnostics.
        final long azP0 = System.nanoTime();
        StringBuilder handSummary = new StringBuilder();
        int i = 0;
        for (Card card : hand) {
            if (i++ > 0) handSummary.append(", ");
            handSummary.append(ExternalDecisionSupport.describeCard(card));
        }
        PROF_MULL_PROMPT.addAndGet(System.nanoTime() - azP0);
        // Attach the hand summary to BOTH options. Without it these two differ only by a constant
        // action-feature vector -- both carry a pad entity and zero features -- and the policy was
        // measurably blind: 7 distinct probabilities over 456 decisions. See
        // ExternalDecisionOption.handFeat.
        final java.util.List<Card> handList = new java.util.ArrayList<>();
        for (Card c : hand) {
            handList.add(c);
        }
        // *** getPlayerTurn() IS NOT MEANINGFUL DURING THE MULLIGAN. *** Turns have not started, so
        // this read 0 on every mulligan row -- an input the net trains on that never once carried
        // a bit, and on-the-play/on-the-draw is a first-order mulligan consideration.
        // Game.startingPlayer is set before mulligans and is what the question actually asks.
        // Game.getStartingPlayer() is still null here -- GameAction.startGame sets it AFTER
        // MulliganService.perform (:2351 then :2372). GameSession captures it from
        // GameEventGameStarted, which fires before the mulligan and is the only place the answer
        // exists at the time the question is asked.
        final GameSession sess = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        final boolean onPlay = sess != null && sess.isOnPlay(getPlayer());
        // *** FORCED MULLIGANS COME FIRST AND ANSWER WITHOUT ASKING ANYONE. ***
        // The depth is an experimental condition, so it outranks the head, the solver and the
        // policy alike; see ForcedMulligan for why the keep has to be exogenous. The decision is
        // deliberately NOT routed through waitForChoice: a forced action recorded as a policy
        // decision would enter the R-NaD corpus asserting pi/mu = 1 for an action the policy did
        // not choose. The training row is written by ForcedMulligan's own log at game end instead.
        if (ForcedMulligan.wants(seatIndex()) && isLiveGameController()) {
            ForcedMulligan.FORCED.incrementAndGet();
            final boolean forcedKeep = tuckCount >= ForcedMulligan.depthFor(sess, seatIndex());
            if (forcedKeep) {
                // Also stash HERE, because tuckCardsViaMulligan returns early on count <= 0 and a
                // kept SEVEN would otherwise never be captured. Whichever of the two runs last
                // wins, and both hold the hand that was kept.
                final java.util.List<String> kn = new java.util.ArrayList<>();
                for (Card c : handList) {
                    kn.add(c.getName());
                }
                ForcedMulligan.stashKept(sess, seatIndex(), kn, tuckCount, onPlay);
            }
            return forcedKeep;
        }
        // *** THE LAND RULE, ON EVERY NET SEAT: an opening seven with 0-1 or 6-7 lands is a mulligan. ***
        // The one mulligan rule outside the head, and the only copy of it: no such hand is kept in natural play, so no
        // fit on kept hands can support keeping one. It applies whether or not the seat has a head.
        if (LAND_RULE && tuckCount == 0 && isLiveGameController()) {
            int lands = 0;
            for (Card c : handList) {
                lands += c.isLand() ? 1 : 0;
            }
            if (lands < 2 || lands > 5) {
                MULL_LAND_RULE.incrementAndGet();
                return false;
            }
        }
        // *** MULLIGAN BY THE MULLIGAN-V2 HEAD (cmd "mullhead"): keep iff keep(h, k) >= V(k). ***
        // Fine-tuned on our own Forge games; see MulliganHead. Takes precedence over HandSolver.
        if (MulliganHead.wants(seatIndex()) && isLiveGameController()) {
            final MulliganHead mh = MulliganHead.ACTIVE;
            final java.util.List<String> hn = new java.util.ArrayList<>();
            for (Card c : handList) {
                hn.add(c.getName());
            }
            final java.util.List<String> deckNames = new java.util.ArrayList<>(hn);
            for (Card c : getPlayer().getCardsIn(ZoneType.Library)) {
                deckNames.add(c.getName());
            }
            final Boolean keep = mh == null ? null
                    : mh.decide(getPlayer().getId(), hn, deckNames, tuckCount, onPlay);
            if (keep != null) {
                return keep;
            }
        }
        // *** MULLIGAN BY THE VALUE NET (cmd "solvermull"): keep iff K_t(hand) >= M_t. ***
        if (HandSolver.wantsMulligan(seatIndex()) && isLiveGameController()) {
            final NetAgent agent = solverAgent();
            if (agent != null) {
                final Boolean keep = HandSolver.decideMulligan(agent, getGame(), getPlayer(), seatIndex(),
                        tuckCount, onPlay);
                if (keep != null) {
                    return keep;
                }
            }
        }
        final float[] handFeat = CandidateFeatures.handSummary(handList, tuckCount, onPlay);
        final ExternalDecisionOption mullOpt = ExternalDecisionOption.pass("mulligan");
        final ExternalDecisionOption keepOpt =
                // *** -1, NOT hand.size(). *** This slot is an ENTITY ID, and NetAgent looks it
                // up with slots.get(opt.entityId). Card ids are small integers, so a hand of 7 wound
                // up resolving to a real, unrelated card on some mulligan candidates, which then
                // carried that card's features AND its embedding as cand_primary.
                // The hand is already summarised properly in handFeat.
                new ExternalDecisionOption(1, "keep hand", "mulligan_keep", -1, "", false);
        mullOpt.handFeat = handFeat;
        keepOpt.handFeat = handFeat;
        List<ExternalDecisionOption> moveOptions = List.of(mullOpt, keepOpt);
        String prompt = "Opening hand (" + hand.size() + " cards): " + handSummary;
        if (tuckCount > 0) {
            prompt += " — keeping puts " + tuckCount + " card(s) on bottom";
        }
        int moveId = waitForChoice("mulligan", prompt, moveOptions);
        return moveId > 0;
    }

    /**
     * Upstream renamed londonMulliganReturnCards(Player, int) to
     * tuckCardsViaMulligan(CardCollectionView, int) and now passes the hand in rather than making
     * the controller fetch it (Forge 2.0.14). Same decision, same external move id.
     */
    @Override
    public CardCollectionView tuckCardsViaMulligan(CardCollectionView hand, int count) {
        if (count <= 0) {
            return new CardCollection();
        }
        // *** FORCED: BOTTOM AT RANDOM, and capture the hand that survives. ***
        // If the bottoming policy picks the cards, the kept six is selected all over again and we
        // would be measuring the bottomer rather than the hand. The surviving hand is stashed here
        // because this is the only point that sees the EXACT kept hand -- Forge tucks right after
        // each redraw, so a later mulligan simply overwrites the stash and the last one stands.
        if (ForcedMulligan.wants(seatIndex()) && isLiveGameController()) {
            final java.util.List<Card> hl = new java.util.ArrayList<>();
            for (Card c : hand) {
                hl.add(c);
            }
            final GameSession bs = lobbyPlayer == null ? null : lobbyPlayer.getSession();
            final java.util.List<Integer> drop =
                    ForcedMulligan.randomBottom(bs, seatIndex(), count, hl.size(), count);
            final CardCollection out = new CardCollection();
            final java.util.List<String> keptNames = new java.util.ArrayList<>();
            for (int i = 0; i < hl.size(); i++) {
                if (drop.contains(i)) {
                    out.add(hl.get(i));
                } else {
                    keptNames.add(hl.get(i).getName());
                }
            }
            ForcedMulligan.stashKept(bs, seatIndex(), keptNames, count,
                    bs != null && bs.isOnPlay(getPlayer()));
            return out;
        }
        // *** THE MULLIGAN HEAD BOTTOMS (argmax of f(subset, 0, k)), asked HERE: Forge tucks right after
        // the redraw, before it asks keep, so a bottoming parked by decide() arrived too late -- see
        // MulliganHead. Every NET seat the head serves -- never a Forge-AI seat: with the
        // head on both seats (cmd mullheadseat 2) a mixed game's Forge seat reaches this tuck too, and must bottom
        // as Forge does.
        if (MulliganHead.wants(seatIndex()) && isLiveGameController() && !isForgeAiSession()
                && MulliganHead.ACTIVE != null) {
            final java.util.List<String> hn = new java.util.ArrayList<>();
            for (Card c : hand) {
                hn.add(c.getName());
            }
            final java.util.List<String> deckNames = new java.util.ArrayList<>(hn);
            for (Card c : getPlayer().getCardsIn(ZoneType.Library)) {
                deckNames.add(c.getName());
            }
            final GameSession sess = lobbyPlayer == null ? null : lobbyPlayer.getSession();
            final boolean onPlay = sess != null && sess.isOnPlay(getPlayer());
            final java.util.List<String> names = MulliganHead.ACTIVE.chooseBottom(hn, deckNames, count, onPlay);
            if (names != null && names.size() == count) {
                final java.util.List<String> want = new java.util.ArrayList<>(names);
                final CardCollection out = new CardCollection();
                for (Card c : hand) {
                    if (want.remove(c.getName())) {
                        out.add(c);
                    }
                }
                if (out.size() == count) {
                    return out;
                }
            }
        }
        // The bottoming HandSolver chose when it decided to keep (the argmax of K_t).
        if (HandSolver.wantsMulligan(seatIndex()) && isLiveGameController()) {
            final List<Card> t = HandSolver.pendingTuck(getPlayer(), hand, count);
            if (t != null) {
                return new CardCollection(t);
            }
        }
        // *** NO useForgeAiDelegate() GUARD HERE, DELIBERATELY -- it was tried and reverted. ***
        // The premise the other three guards rest on ("a real decision happens outside any
        // delegation") is FALSE for this one: the mulligan keep/mull choice is itself delegated
        // (`runWithForgeAi(() -> mulliganKeepHand(...))`), and Forge resolves the London bottoming
        // inside that same call. Guarding here therefore deletes the genuine row rather than a
        // phantom: a smoke run recorded no mulligan_bottom groups at all although Forge took
        // mulligans.
        // The phantom rows this looked like it should fix are the per-card top/bottom queries
        // Forge makes while deciding, and those are cut at willPutCardOnTop, which CAN tell the
        // two apart. Leave this one recording.
        List<Card> viaAi = forgeAiCardChoice(hand, () -> super.tuckCardsViaMulligan(hand, count));
        if (viaAi != null && viaAi.size() >= count) {
            return new CardCollection(viaAi);
        }
        List<Card> picked = chooseCardsFromCollection(
                hand,
                count,
                count,
                "Choose " + count + " card(s) for bottom of library",
                "mulligan_bottom"
        );
        if (picked.size() < count) {
            return super.tuckCardsViaMulligan(hand, count);
        }
        return new CardCollection(picked);
    }


    @Override
    public ImmutablePair<CardCollection, CardCollection> arrangeForScry(CardCollection cards) {
        if (forgeSeatSub() && cards != null && !cards.isEmpty()) {
            // Forge's whole arrangement, replayed as our per-card top/bottom rows and then the top pile's order
            // (topmost first, the last card implied), as ExternalScryHelper asks them
            final ImmutablePair<CardCollection, CardCollection> ans = forgeAnswered(
                    () -> super.arrangeForScry(new CardCollection(cards)),
                    () -> ExternalScryHelper.arrangeForTopBottom(choiceWaiter, cards, "scry", c -> pendingScryCard = c));
            noteLibraryLook(cards.size(), ans.getLeft().size(), true);
            return ans;
        }
        int revealed = cards == null ? 0 : cards.size();
        ImmutablePair<CardCollection, CardCollection> result =
                ExternalScryHelper.arrangeForTopBottom(choiceWaiter, cards, "scry",
                        c -> pendingScryCard = c);
        noteLibraryLook(revealed, result.getLeft().size(), true);
        return result;
    }

    @Override
    public ImmutablePair<CardCollection, CardCollection> arrangeForSurveil(CardCollection cards) {
        int revealed = cards == null ? 0 : cards.size();
        ImmutablePair<CardCollection, CardCollection> result =
                ExternalScryHelper.arrangeForTopBottom(choiceWaiter, cards, "surveil",
                        c -> pendingScryCard = c);
        noteLibraryLook(revealed, result.getLeft().size(), false);   // rejects go to the graveyard
        return result;
    }

    /**
     * Tell the session what this seat now knows about the top of its own library, so
     * determinization stops reshuffling the part the player can actually see (see
     * GameSession.LibraryKnowledge).
     *
     * <p>LIVE decisions only. A search clone gets a fresh ExternalController but the SAME
     * ExternalLobbyPlayer, hence the same GameSession -- so recording a scry made inside a scripted
     * replay or a simulation copy would corrupt the real game's knowledge with a hypothetical.
     */
    private void noteLibraryLook(int revealed, int kept, boolean rejectedToBottom) {
        if (isSimulating() || revealed <= 0) {
            return;
        }
        GameSession session = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        if (session != null) {
            session.noteLibraryLook(playerIndex, revealed, kept, rejectedToBottom);
        }
    }

    @Override
    public boolean willPutCardOnTop(Card card) {
        // *** RE-ENTRANCY GUARD -- the same one forgeAiCardChoice documents, in the method it does
        // not cover. *** A London mulligan on a forge_ai seat runs
        // forgeAiCardChoice(hand, () -> super.tuckCardsViaMulligan(hand, count)),
        // and PlayerControllerAi's implementation of that decides by calling willPutCardOnTop once
        // per card -- i.e. straight back into THIS override. Each internal call then raised and
        // RECORDED a full external "scry" decision, so Forge's private deliberation became training
        // rows: 768 of them in 800 collected games (~5 per mulligan), every one with an empty
        // battlefield, a 7-card hand and a 53-card library.
        //
        // The agent's seat never reaches PlayerControllerAi at all (tuckCardsViaMulligan falls
        // through to chooseCardsFromCollection), so it produced ZERO -- and the corpus ended up
        // spending 768 of its 901 pre-game bottoming rows on a decision type the agent is never
        // served, leaving 133 for the mulligan_bottom framing it actually meets.
        //
        // While delegating, behave like a plain super call. Same answer for the seat -- this is the
        // very method computeForgeAiMoveId would have delegated to -- minus the phantom row.
        // useForgeAiDelegate() is the general form of this and subsumes delegatingCardChoice (it
        // also covers isSimulating()); both are kept because this class of bug has now cost two
        // corpora and the second test is free.
        if (useForgeAiDelegate() || delegatingCardChoice) {
            return super.willPutCardOnTop(card);
        }
        List<ExternalDecisionOption> moveOptions = List.of(
                new ExternalDecisionOption(1, "top of library", "scry_top", card.getId(), card.getName(), false),
                new ExternalDecisionOption(2, "bottom of library", "scry_bottom", card.getId(), card.getName(), false)
        );
        // Stash the card so computeForgeAiMoveId can hand this decision to Forge's real AI. Without
        // it, scry falls through to autoPickMoveId and takes the first option -- "top" -- EVERY
        // time, i.e. a corpus that says a scry is never worth bottoming -- and scry is the
        // highest-volume of these defaults.
        pendingScryCard = card;
        int moveId = waitForChoice("scry", "Put " + card.getName() + " on top or bottom?", moveOptions);
        return moveId == 1;
    }

    @Override
    public List<SpellAbility> chooseSpellAbilityToPlay() {
        // *** THE ONLY PLACE FORGE EVER INVALIDATES AiCache -- and overriding this method took it
        // away. *** forge.ai.AiCache is a STATIC Multimap<String, List<Object>> whose entries are
        // {cachedValue, arg0, arg1, ...}; forge.ai.ComputerUtilCombat's
        // isCombatDamagePreventedThisTurnCached(Game) passes the GAME as arg0, and the entries are
        // matched by AiCache::identity (reference equality). Stock Forge keeps that bounded because
        // PlayerControllerAi.chooseSpellAbilityToPlay() opens with AiCache.clear(), so the cache
        // never outlives one priority decision. Every IS-MCTS clone runs Forge's combat AI, so every
        // clone appends an entry keyed on ITSELF -- and with this override skipping super, nothing
        // ever cleared it: a heap dump at OOM showed nearly every live forge.game.Game reachable
        // by exactly one path, static AiCache.dataMap -> ArrayListMultimap -> ... -> entry[1] --
        // enough to fill the heap within minutes of search.
        forge.ai.AiCache.clear();
        return chooseSpellAbilityToPlayOnce();
    }

    private List<SpellAbility> chooseSpellAbilityToPlayOnce() {
        if (getPlayer() == null || getGame() == null || getGame().isGameOver()) {
            return null;
        }
        if (directForgeAi()) {
            return forgeAiDirectSpellChoice();
        }
        if (Bind.passes(this)) {
            return null;                                   // the plan holds: pass, nothing enumerated, no net
        }
        preparingDecision = true;
        try {
            final long tEnum = System.nanoTime();
            pendingSpells = xDecision.dropZeroX(enumerateLegal());
            trickPlanHandoff = null;
            SpellAbility regen = regenerationToPlay(pendingSpells);
            if (regen != null && !isForgeAiSession() && trickBeforeShield()) {
                AUTO_REGEN_YIELDED.incrementAndGet();
                regen = null;                              // the trick first; the rule asks again after it resolves
            }
            // a regeneration payable only through an untap step plays the step first: the untap now, the shield at
            // the next priority once it resolves (UntapRamp.pick, or this rule again with the land untapped); a
            // step that cannot start leaves the shield to the decision, never paid without its mana
            final UntapRamp.Step rst = regen == null || isForgeAiSession() ? null
                    : UntapRamp.stepNow(getPlayer(), regen);
            if (rst != null) {
                final SpellAbility untap = UntapRamp.begin(this, rst, regen, regenTarget);
                if (untap != null) {
                    AUTO_REGEN_STEPPED.incrementAndGet();
                    if (rst.lands().size() > 1) {
                        stageUntapTargets(rst);            // a one-land step here is aimed as it always was
                    }
                    return List.of(untap);
                }
            } else if (regen != null) {
                AUTO_REGEN_PLAYED.incrementAndGet();
                if (regenOnStack) {
                    AUTO_REGEN_STACK.incrementAndGet();
                }
                pendingForcedTarget = regenTarget;         // a targeted shield is aimed at the creature it saves
                if (regenPay != null && regenPay.card() != null) {
                    // the card the search judged is the card the cost takes
                    CostSolver.STAGED.get().put(CostSolver.stageKey(regen, regenPay.part()),
                            new forge.game.card.CardCollection(List.of(regenPay.card())));
                }
                return List.of(regen);
            }
            if (!isForgeAiSession()) {                    // Forge's own seats keep their choices whole
                pendingSpells = withoutRegeneration(pendingSpells, plannedRegenerations(pendingSpells));
            }
            final List<ExternalDecisionOption> built = buildSpellOptions(pendingSpells);
            final long azEt = System.nanoTime() - tEnum;
            PROF_ENUMERATE.addAndGet(azEt);
            THREAD_DEC_NS.get()[1] += azEt;
            return chooseFromBuiltSpellOptions(built);
        } finally {
            preparingDecision = false;
        }
    }

    /**
     * Build the option list for a spell decision, ORDERED as move-ids expect: pass is move_id 0,
     * then lands, then non-lands.
     *
     * *** THE ORDER IS THE WIRE FORMAT. *** move_id i+1 is "the i-th entry of this list", so a
     * change to the ordering here silently remaps every move in a search tree: a searched move
     * would apply as a different move on the live game. This is the only place that ordering is
     * decided -- a second, unused enumerateLegalOrdered() used to duplicate it "so
     * GameSession.simulateLineJson reproduces the SAME enumeration", and was deleted after
     * simulate_line itself was removed. If another caller ever needs the same
     * order, call this rather than reimplementing it.
     */
    /** Direct cost of building the option list -- OUR code, counted by neither PROF_ENUMERATE
     *  nor PROF_DECIDE, and therefore inside the wall time no other block accounts for. */
    static final java.util.concurrent.atomic.AtomicLong PROF_BUILDOPTS =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PROF_BUILDOPTS_N =
            new java.util.concurrent.atomic.AtomicLong();

    private List<ExternalDecisionOption> buildSpellOptions(List<SpellAbility> spells) {
        final long azT0 = System.nanoTime();
        try {
            return buildSpellOptionsInner(spells);
        } finally {
            PROF_BUILDOPTS.addAndGet(System.nanoTime() - azT0);
            PROF_BUILDOPTS_N.incrementAndGet();
        }
    }

    private List<ExternalDecisionOption> buildSpellOptionsInner(List<SpellAbility> spells) {
        final int azWs = forge.azbridge.WalkCensus.enter(forge.azbridge.WalkCensus.OPTIONS);   // -Daz.walkcensus: the scope its visits are charged to
        try {
            return buildSpellOptionsInnerAzW(spells);
        } finally {
            forge.azbridge.WalkCensus.exit(azWs);
        }
    }

    private List<ExternalDecisionOption> buildSpellOptionsInnerAzW(List<SpellAbility> spells) {
        AltAnswers.newOptions();
        CandidateFeatures.newOptions();
        pendingForcedTarget = -1;  // stale-target guard: cleared at the start of every spell decision
        chainLinkTarget = null;
        payment.pendingForcedPlan = null;
        pendingForcedMode = null;
        List<ExternalDecisionOption> options = new ArrayList<>();
        options.add(ExternalDecisionOption.pass("pass"));
        List<SpellAbility> ordered = new ArrayList<>();
        for (SpellAbility sa : spells) {
            if (sa.isLandAbility()) {
                ordered.add(sa);
            }
        }
        for (SpellAbility sa : spells) {
            if (!sa.isLandAbility()) {
                if (!isForgeAiSession() && doesNothing(sa)) {
                    NOTHING_ABILITY_DROPPED.incrementAndGet();   // it would resolve to nothing (doesNothing)
                    continue;
                }
                ordered.add(sa);
            }
        }
        // Expand each single-target spell into one option PER legal target so the target is part of
        // the (searchable) spell decision. Non-targeted spells, lands, and multi/divided-target spells
        // stay as a single option (targetId -1) and fall back to the normal target sub-decision.
        List<SpellAbility> expandedSpells = new ArrayList<>();
        final Map<Integer, Integer> targetReps = new HashMap<>();
        List<Integer> expandedTargets = new ArrayList<>();
        List<ManaPlans.Commitment> expandedPlans = new ArrayList<>();
        List<AbilitySub> expandedModes = new ArrayList<>();
        List<int[]> expandedChoices = new ArrayList<>();
        List<XExpand.Choice> expandedX = new ArrayList<>();
        final Map<Integer, Integer> fighters = new HashMap<>();
        final java.util.Set<Integer> searchOnly = new java.util.HashSet<>();
        for (SpellAbility sa : ordered) {
            // *** A FIGHT SPELL IS ONE OPTION PER CREATURE OF THEIRS IT EATS (FightSearch). *** Its target is the victim; the
            // fighter is the search's, staged with it at the pick. Nothing eaten: the spell is not offered.
            final FightSearch.Shape fight = isForgeAiSession() || !canJudge() ? null : FightSearch.shape(sa);
            if (fight != null) {
                for (int[] vf : FightSearch.options(this, sa, fight)) {
                    if (vf[2] != 0) {
                        searchOnly.add(expandedSpells.size());
                    }
                    fighters.put(expandedSpells.size(), vf[1]);
                    expandedSpells.add(sa);
                    expandedTargets.add(vf[0]);
                    expandedPlans.add(null);
                    expandedModes.add(null);
                    expandedChoices.add(null);
                    expandedX.add(null);
                }
                continue;
            }
            // A choose-one charm is one candidate per (mode, target): the mode is part of the action exactly as a
            // target is, and without it the decision saw "cast the charm" and nothing of what it would do.
            final List<AbilitySub> modes = expandableModes(sa);
            final List<AbilitySub> modeList = new ArrayList<>();
            if (modes == null) {
                modeList.add(null);
            } else {
                modeList.addAll(modes);
            }
            for (AbilitySub mode : modeList) {
                final SpellAbility tgtSa = mode == null ? sa : mode;
                // *** A BASIC-LAND FETCH ONLY WHEN THE LAND IS THE NEXT LAND DROP AND ENABLES A SPELL (user's rule). ***
                if (!isForgeAiSession() && fetchesBasicToHand(tgtSa) && !landFetchEnables(getPlayer())) {
                    LAND_FETCH_HELD.incrementAndGet();
                    continue;
                }
                if (!isForgeAiSession() && fetchesBasicToHand(tgtSa)) {
                    LAND_FETCH_OFFERED.incrementAndGet();
                }
                // *** A CHARM'S FIGHT MODE IS A FIGHT SPELL TOO (FightSearch). *** Asked only of the whole spell above, a
                // charm never reached the search: Bushwhack's fight mode was one option per creature of ours, its victim a
                // later target decision that never asked whether ours kills it or survives. The mode is staged with the
                // fighter and victim as any mode is (pendingForcedMode).
                if (mode != null && !isForgeAiSession() && canJudge()) {
                    final FightSearch.Shape mf = FightSearch.shape(mode);
                    if (mf != null) {
                        for (int[] vf : FightSearch.options(this, mode, mf)) {
                            if (vf[2] != 0) {
                                searchOnly.add(expandedSpells.size());
                            }
                            fighters.put(expandedSpells.size(), vf[1]);
                            expandedSpells.add(sa);
                            expandedTargets.add(vf[0]);
                            expandedPlans.add(null);
                            expandedModes.add(mode);
                            expandedChoices.add(null);
                            expandedX.add(null);
                        }
                        CHARM_FIGHT_MODES.incrementAndGet();
                        continue;
                    }
                }
                // *** A TARGET THAT FIXES X IS ONE OPTION PER (TARGET, ITS X) (XTargets). *** Spell Blast's target is
                // legal at exactly one X; read at whatever X the ability happens to hold, it had no target and no option.
                if (mode == null && XTargets.link(sa) != null) {
                    final List<int[]> lines = xDecision.targetLines(sa);
                    for (int[] ln : lines) {
                        expandedSpells.add(sa);
                        expandedTargets.add(ln[1]);
                        expandedPlans.add(null);
                        expandedModes.add(null);
                        expandedChoices.add(null);
                        expandedX.add(XExpand.Choice.of(ln[0]));
                    }
                    XTargets.LINES.addAndGet(lines.size());
                    continue;
                }
                List<GameEntity> tgts = bundleableTargets(tgtSa);
                if (AZ_TRACE_CAST && damageChainLink(tgtSa) != null) {
                    System.out.println("  [chain-bundle] " + tgtSa.getHostCard() + " link deals "
                            + damageChainLink(tgtSa).getParam("NumDmg") + ": candidates " + tgts + LogTag.where(getGame()));
                }
                if (tgts != null && !tgts.isEmpty()) {
                    final List<GameEntity> sane = new ArrayList<>(tgts.size());
                    for (GameEntity t : tgts) {
                        final int rule = selfHarmRule(bundleLink(tgtSa) != null ? bundleLink(tgtSa) : tgtSa, t);
                        if (rule == 0) {
                            sane.add(t);
                        } else if (SELF_HARM_LOG) {
                            unmappedLine("selfharm-rule-" + rule, isForgeAiSession() ? "forge-seat" : "net-seat",
                                    ExternalDecisionSupport.describeSpell(tgtSa),
                                    ExternalDecisionSupport.describeEntity(t), null);
                        }
                    }
                    if (sane.size() < tgts.size()) {
                        SELF_HARM_DROPPED.addAndGet(tgts.size() - sane.size());
                        if (sane.isEmpty()) {
                            continue;              // only self-harming targets: not casting it beats casting it
                        }
                        tgts = sane;
                    }
                }
                if (tgts != null && tgts.size() > 1) {
                    tgts = collapseTargets(tgtSa, tgts, targetReps);
                    if (tgts.isEmpty()) {
                        continue;                  // every target a no-op: casting it changes nothing
                    }
                }
                // *** AN X THAT A RESOLUTION CHOICE READS IS PART OF THE ACTION. *** Ashiok's -X is "fetch THIS creature":
                // one option per (X, card) line, the card as the option's target, so the policy sees what each would
                // fetch; an ability with no line offers nothing, because casting it would only pay its cost.
                if (mode == null && (tgts == null || tgts.isEmpty())) {
                    final List<int[]> lines = xDecision.choiceLines(sa);
                    if (lines != null) {
                        if (lines.isEmpty()) {
                            XDecision.X_CHOICE_EMPTY.incrementAndGet();
                            continue;
                        }
                        for (int[] ln : lines) {
                            expandedSpells.add(sa);
                            expandedTargets.add(-1);
                            expandedPlans.add(null);
                            expandedModes.add(null);
                            expandedChoices.add(ln);
                            expandedX.add(new XExpand.Choice(ln[0], ln[1]));
                        }
                        XDecision.X_CHOICE_OPTIONS.addAndGet(lines.size());
                        continue;
                    }
                }
                List<Integer> targetIds = new ArrayList<>();
                if (tgts == null || tgts.isEmpty()) {
                    targetIds.add(-1);
                } else {
                    for (GameEntity t : tgts) {
                        targetIds.add(targetKey(t));
                    }
                }
                for (int targetId : targetIds) {
                    // per target: a cost can depend on it (Ghostfire Blade's equip to a colourless creature)
                    // a spell legal only through an untap step carries that plan: its features show the step. Asked of
                    // the board now (stepNow), never the held map alone: a step held from an older board carried a plan
                    // tapping a land twice after its untapper had died, for a spell castable without it
                    final UntapRamp.Step ust = UntapRamp.stepNow(getPlayer(), sa);
                    final ManaPlans.Commitment plegal = ust == null ? UntapRamp.plannedOf(sa) : null;
                    // a convoke spell whose effect reads which of our creatures stay untapped (Overwhelm) is paid by
                    // the plan ranked on the board after it (rankFor: paymentShapesEffect), chosen here before the cast:
                    // at the payment the spell is already leaving the hand and no copy can cast it again
                    final ManaPlans.Commitment shaped = ust == null && plegal == null && paymentShapesEffect(sa, getPlayer())
                            ? rankFor(sa, getPlayer(), freeNow(getPlayer()), null) : null;
                    final List<ManaPlans.Commitment> plans = ust != null ? List.of(ust.plan())
                            : plegal != null ? List.of(plegal) : shaped != null ? List.of(shaped) : null;
                    if (plans == null) {
                        expandedSpells.add(sa);
                        expandedTargets.add(targetId);
                        expandedPlans.add(null);
                        expandedModes.add(mode);
                        expandedChoices.add(null);
                        expandedX.add(null);
                    } else {
                        for (ManaPlans.Commitment plan : plans) {
                            expandedSpells.add(sa);
                            expandedTargets.add(targetId);
                            expandedPlans.add(plan);
                            expandedModes.add(mode);
                            expandedChoices.add(null);
                            expandedX.add(null);
                        }
                    }
                }
            }
        }
        pendingSpells = expandedSpells;
        pendingTargetRep = targetReps;
        pendingSpellTargets = expandedTargets;
        pendingSpellPlans = expandedPlans;
        pendingSpellModes = expandedModes;
        pendingSpellChoices = expandedChoices;
        pendingSpellFighters = fighters;
        xDecision.beginOptions(expandedSpells, expandedTargets, expandedX);
        for (int i = 0; i < pendingSpells.size(); i++) {
            // an X-choice option shows its card as its target (description, target slot, pairing features); the cast
            // never targets it: the card is handed to the resolution's choice (spellChoiceFromMoveId)
            final int[] ch = expandedChoices.get(i);
            final Integer fk = fighters.get(i);
            if (fk != null) {
                // a charm's fight option reads its mode's shape: the charm itself has none
                final AbilitySub fm = pendingSpellModes.get(i);
                final FightSearch.Shape sh = FightSearch.shape(fm != null ? fm : pendingSpells.get(i));
                final GameEntity fe = findTargetEntity(fk);
                final GameEntity ve = findTargetEntity(pendingSpellTargets.get(i));
                if (sh != null && fe instanceof Card fc && ve instanceof Card vc) {
                    CandidateFeatures.FIGHT.set(new FightSearch.Ctx(sh.victimLink(), fc, vc, sh.buffP(), sh.deathtouch()));
                }
            }
            try {
                final ExternalDecisionOption so = spellOption(i + 1, pendingSpells.get(i),
                        ch != null ? ch[1] : pendingSpellTargets.get(i), pendingSpellPlans.get(i), pendingSpellModes.get(i));
                if (fk != null) {
                    so.fighterKey = fk;
                }
                so.searchOnly = searchOnly.contains(i);
                options.add(so);
            } finally {
                CandidateFeatures.FIGHT.remove();
            }
        }
        // AFTER every real option: holds take pass's move id, so no real option's move id moves
        options.addAll(HoldOptions.build(this, options));
        return options;
    }


    /** Past this many non-dominated plans the judge does not rank them and Forge's AI pays (counted). */
    private static final int MAX_JUDGE_PLANS = 4096;
    /** Payment questions whose plans the judge valued (more than one plan), and the wall time of those valuations. */
    static final java.util.concurrent.atomic.AtomicLong JUDGE_RANK_CALLS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong JUDGE_RANK_NS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong JUDGE_PAID = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong JUDGE_PLANS_RANKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong JUDGE_NO_PLAN = new java.util.concurrent.atomic.AtomicLong();

    /** Whether this seat has a judge to rank payments with (CombatTricks.judge): its solver's value net, live or not. */
    boolean canJudge() {
        return solverAgent() != null && getPlayer() != null;
    }

    /**
     * The payment for our seat's cast of {@code sa}, chosen by the judge: every non-dominated plan is applied to the
     * board as what it leaves -- sources tapped, creatures convoked, life paid, graveyard cards delved -- and the solver
     * value net ranks them. Which cards a plan delves: the k whose loss the judge minds least, each valued alone. Null
     * when there is no plan to rank (Forge's AI then pays).
     *
     * <p>{@code dueCost} non-null: a GIVEN mana cost paid as an effect payment (an unless-cost), {@code lifeKept} the life
     * the rest of that payment takes; {@code dueCost} null = {@code sa}'s cast. The plans differ only in what they pay
     * (ManaPlans.judgePlansFor); the judge ranks them the same way.
     *
     * <p>*** THE PLAN THE SEARCH RANKED IS THE PLAN PAID. *** When this payment was already ranked on these free sources
     * ({@link #rankFor}: the search pricing this spell, or an earlier ask), that plan is paid, not ranked again.
     */
    ManaPlans.Commitment judgePlan(SpellAbility sa, ManaCost dueCost, int lifeKept) {
        final NetAgent agent = costSolverAgent();
        final Player me = getPlayer();
        if (agent == null || me == null) {
            // a copy never pays here (RolloutController pays it) and a Forge seat pays Forge's way before reaching it
            // (payManaCost's guard): our live seat with no judge is a failure
            Failures.fail("pay.noJudge", "our seat paying with no judge (not the live controller): Forge's AI pays");
            if (AZ_TRACE_CAST) {
                System.out.println("  [noplan] no judge for " + sa + ": agent=" + (agent != null) + " forgeAiDelegate="
                        + forgeAiDelegate + " simulating=" + isSimulating() + " forgeAiSession=" + isForgeAiSession()
                        + " live=" + isLiveGameController() + " solver=" + (solverAgent() != null));
            }
            return null;
        }
        try {
            final List<ManaPlans.Source> payable = ManaPlans.payableSources(me);
            final List<ManaPlans.Commitment> plans = dueCost == null
                    ? ManaPlans.judgePlans(payable, sa, me, MAX_JUDGE_PLANS)
                    : ManaPlans.judgePlansFor(payable, dueCost, sa, me, lifeKept, MAX_JUDGE_PLANS);
            if (plans == null && dueCost != null) {
                UNLESS_NO_PLAN.incrementAndGet();          // Forge's AI pays this one (counted in the readout)
                Failures.fail("pay.unlessNoPlan", "an unless-cost's mana has no plan: Forge's AI pays it");
                return null;
            }
            if (plans == null) {
                if (ManaPlans.requirement(sa) == null) {
                    return null;                 // nothing to pay (a loyalty ability, a cost already paid)
                }
                JUDGE_NO_PLAN.incrementAndGet();
                Failures.fail("pay.judgeNoPlan", "a cast's mana has no plan to judge: Forge's AI pays it");
                if (AZ_TRACE_CAST) {
                    final ManaPlans.Requirement rq = ManaPlans.requirementDue(sa, me);
                    System.out.println("  [noplan] " + sa + " req=" + (rq == null ? "null" : java.util.Arrays.toString(rq.pips)
                            + "+" + rq.generic + " hyb" + rq.hybrid.size() + " phy" + rq.phyrexian + " 2x" + rq.twoOr)
                            + " poolCounts=" + java.util.Arrays.toString(ManaPlans.poolCounts(me))
                            + " poolTotal=" + me.getManaPool().totalMana() + " delve=" + ManaPlans.delves(sa)
                            + " | sources " + ManaPlans.describeSources(payable)
                            + " | existence: " + ManaPlans.explainExistence(sa, me));
                }
                if (!UNMAPPED_LOG.isEmpty()) {
                    final boolean req = ManaPlans.requirement(sa) != null;
                    final boolean due = ManaPlans.requirementDue(sa, me) != null;
                    unmappedLine("judge-no-plan req=" + req + " due=" + due, sa.isSpell() ? "spell" : "ability",
                            ExternalDecisionSupport.describeSpell(sa), String.valueOf(sa.getPayCosts())
                                    + " || sources: " + ManaPlans.describeSources(payable)
                                    + " || pool " + java.util.Arrays.toString(ManaPlans.poolCounts(me)), null);
                }
                return null;
            }
            int maxDelve = 0;
            for (ManaPlans.Commitment c : plans) {
                maxDelve = Math.max(maxDelve, c.delve);
            }
            final List<Card> delveOrder = maxDelve > 0 ? delveOrder(agent, me) : List.of();
            final java.util.Set<Integer> free = new java.util.HashSet<>();
            for (ManaPlans.Source x : payable) {
                free.add(x.card.getId());
            }
            final String key = dueCost == null || lifeKept == 0 ? spellKey(sa, me, dueCost) : null;
            final ManaPlans.Commitment kept = key == null ? null : keptPlan(key, sa, me, dueCost, free);
            int best = -1;
            if (kept != null) {
                for (int pi = 0; pi < plans.size() && best < 0; pi++) {
                    if (plans.get(pi).signature.equals(kept.signature)) {
                        best = pi;
                    }
                }
            }
            payment.unstageCardChoices();
            final List<java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection>> choices =
                    new ArrayList<>();
            final List<java.util.Map<String, forge.game.card.CardCollection>> stageKeys = new ArrayList<>();
            java.util.Map<String, forge.game.card.CardCollection> stageKey = null;
            if (best >= 0) {
                PLANS_KEPT.incrementAndGet();
                if (plans.size() > 1) {
                    // the kept plan's own card choices, staged as a ranked plan's are; nothing ranked again
                    planScores(agent, List.of(plans.get(best)), me, getGame(), delveOrder, choices, stageKeys);
                    stageKey = stageKeys.isEmpty() ? null : stageKeys.get(0);
                }
            } else {
                best = 0;
                if (plans.size() > 1) {
                    final double[] sc = planScores(agent, plans, me, getGame(), delveOrder, choices, stageKeys);
                    if (sc == null) {
                        Failures.fail("pay.judgeNoValueNet", "no solver value net to rank the plans: Forge's AI pays");
                        if (AZ_TRACE_CAST) {
                            System.out.println("  [noplan] no solver value net to rank " + plans.size() + " plans for " + sa);
                        }
                        return null;
                    }
                    for (int pi = 1; pi < plans.size(); pi++) {
                        if (sc[pi] > sc[best]) {
                            best = pi;
                        }
                    }
                    JUDGE_PLANS_RANKED.addAndGet(plans.size());
                    stageKey = best < stageKeys.size() ? stageKeys.get(best) : null;
                }
                if (key != null) {
                    keep(key, plans.get(best), costKey(sa, me, dueCost));
                }
            }
            final ManaPlans.Commitment pick = plans.get(best);
            payment.stageJudged(pick, stageKey, delveOrder);
            JUDGE_PAID.incrementAndGet();
            return pick;
        } catch (RuntimeException e) {
            Failures.fail("pay.judgePlanThrew", e);
            if (AZ_TRACE_CAST) {
                System.out.println("  [noplan] judgePlan threw for " + sa + ": " + e);
                e.printStackTrace(System.out);
            }
            return null;
        }
    }

    /**
     * *** A PAYMENT THAT DECIDES WHAT THE SPELL DOES IS RANKED BY THE BOARD AFTER THE SPELL. *** A convoke spell whose
     * effect touches our creatures (Overwhelm's +3/+3): which creatures the payment taps decides which of them can use
     * the pump this turn, and the board the payment alone leaves cannot show that -- a convoked 2/2 is a 5/5 attacker
     * given up. Ranked for our seat's own game, never inside a lookahead copy (each plan is a copy of its own), when
     * there is more than one plan.
     */
    private boolean paymentShapesEffect(SpellAbility sa, Player who) {
        if (sa == null || sa.getHostCard() == null || getPlayer() == null || !getPlayer().equals(who)
                || isSimulating() || !who.equals(getPlayer())
                || !sa.getHostCard().hasKeyword(forge.game.keyword.Keyword.CONVOKE)) {
            return false;
        }
        try {
            for (Card c : CombatTricks.massEffect(sa, who).pump().keySet()) {
                if (who.equals(c.getController())) {
                    return true;
                }
            }
            for (Card c : CombatTricks.massEffect(sa, who).kws().keySet()) {
                if (who.equals(c.getController())) {
                    return true;
                }
            }
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.paymentShapesEffect", e);
        }
        return false;
    }

    /** Each plan's value on the board after {@code sa} is cast with it and resolves (PreCombat.castWithPlan), or null
     *  when a plan cannot be cast so: the ranking then stays the payment board's, and the miss is counted. */
    private double[] planScoresResolved(NetAgent agent, SpellAbility sa, List<ManaPlans.Commitment> plans, Player who) {
        if (agent == null) {
            return null;
        }
        final CopyProbe.Saved saved = CopyProbe.save();
        try {
            CopyProbe.simulate();
            final double[] out = new double[plans.size()];
            for (int i = 0; i < plans.size(); i++) {
                final Object[] cast = PreCombat.castWithPlan(this, who.getGame(), who, sa, plans.get(i));
                final Float v = cast == null ? null : agent.valuer().valueOfGame(this, (Game) cast[0], (Player) cast[1]);
                if (v == null) {
                    Failures.fail("ExternalController.planScoresResolved", "a plan of " + sa.getHostCard().getName()
                            + " did not cast on the copy: ranked by its payment board");
                    return null;
                }
                out[i] = v;
            }
            PLANS_RANKED_AFTER.incrementAndGet();
            if (KEPT_PLAN_TRACE) {
                final StringBuilder sb = new StringBuilder("[afterplans] " + sa.getHostCard().getName() + ":");
                for (int i = 0; i < plans.size(); i++) {
                    sb.append(" {").append(java.util.Arrays.toString(plans.get(i).names)).append(" convoke ")
                            .append(java.util.Arrays.toString(plans.get(i).convokeIds)).append(" -> ")
                            .append(String.format("%+.4f", out[i])).append('}');
                }
                System.out.println(sb);
            }
            return out;
        } finally {
            saved.restore();
        }
    }

    static final java.util.concurrent.atomic.AtomicLong PLANS_RANKED_AFTER = new java.util.concurrent.atomic.AtomicLong();

    /**
     * Each plan's value, as the judge ranks them: the board it leaves ({@link #planBoard}: its sources tapped, convoked,
     * life paid, cards delved, its card-choosing costs priced and recorded in {@code choicesOut}/{@code stageKeysOut}
     * when given), valued by the solver value net from this seat on {@code game}; a payment drawing a card is the average
     * over the library. Null when there is no net to value with.
     */
    private double[] planScores(NetAgent agent, List<ManaPlans.Commitment> plans, Player who, Game game,
                                List<Card> delveOrder,
                                List<java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection>> choicesOut,
                                List<java.util.Map<String, forge.game.card.CardCollection>> stageKeysOut) {
        if (agent == null) {
            return null;
        }
        final List<CombatOverlay> os = new ArrayList<>(plans.size());
        final List<Integer> planOf = new ArrayList<>();
        final List<Integer> weight = new ArrayList<>();
        for (int pi = 0; pi < plans.size(); pi++) {
            final ManaPlans.Commitment c = plans.get(pi);
            final java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection> ch =
                    new java.util.IdentityHashMap<>();
            final int[] draws = {0};
            final CombatOverlay o = planBoard(c, who, delveOrder, ch, true, null, draws);
            if (choicesOut != null) {
                choicesOut.add(ch);
            }
            if (stageKeysOut != null) {
                stageKeysOut.add(stageKeysOf(c, who, ch));
            }
            if (draws[0] == 1) {
                // a card drawn by the payment: the average over the library, one board per distinct card weighted by its
                // copies (CombatRollout.valueWithDraws' expectation)
                final Map<String, List<Card>> byName = new java.util.LinkedHashMap<>();
                for (Card l : who.getCardsIn(ZoneType.Library)) {
                    byName.computeIfAbsent(l.getName(), k -> new ArrayList<>()).add(l);
                }
                if (!byName.isEmpty()) {
                    for (List<Card> copies : byName.values()) {
                        os.add(planBoard(c, who, delveOrder, ch, false, copies.get(0), null));
                        planOf.add(pi);
                        weight.add(copies.size());
                    }
                    RIDER_DRAWS_PRICED.incrementAndGet();
                    continue;
                }
            } else if (draws[0] > 1) {
                RIDER_DRAWS_UNPRICED.incrementAndGet();
            }
            os.add(o);
            planOf.add(pi);
            weight.add(1);
        }
        final float[] raw = agent.valuer().handValues(game, seatIndex(), os, "spell");
        if (raw == null) {
            return null;
        }
        final double[] sum = new double[plans.size()];
        final double[] wsum = new double[plans.size()];
        for (int i = 0; i < raw.length; i++) {
            sum[planOf.get(i)] += raw[i] * weight.get(i);
            wsum[planOf.get(i)] += weight.get(i);
        }
        for (int i = 0; i < sum.length; i++) {
            sum[i] = wsum[i] > 0 ? sum[i] / wsum[i] : Double.NEGATIVE_INFINITY;
        }
        return sum;
    }

    /**
     * *** ONE RANKING PER SPELL, REPLACED ONLY WHEN IT CANNOT BE PAID FOR REAL. *** The plan the judge ranked for
     * {@code who} paying {@code sa} (its own cost, or {@code due} when given), from everything the live game has free, is
     * kept for that spell or ability -- by seat, card and ability -- and used by every search, every copy and the live
     * cast after it, as long as its own inputs hold (its sources free and in play, its pool and life there, the cost
     * unchanged: {@link #valid}).
     * <p>
     * A question whose {@code free} cannot pay the main plan (an attacker taps its land, an earlier spell of the line or
     * an earlier activation of a repeat took it) is answered by the plan ranked for exactly that {@code free}, kept under
     * it while valid: so the answer is a function of the question, never of which questions came before. Such a
     * question never replaces the main plan. Only the live game finding the main plan unpayable from what is ACTUALLY
     * free there ({@link #freeNow}: a source really tapped or gone) ranks it again; the plans kept per free set go with
     * it. A copy's question never replaces anything: a copy is another board, so what it cannot pay with the main plan is
     * ranked for it and not kept.
     * <p>
     * Ours is the best plan for us, the opponent's the worst for us (the search's estimate of their play). Null when
     * there is no plan: the spell cannot be paid from {@code free}, or the judge cannot rank (counted, printed -- never a
     * guessed plan).
     */
    ManaPlans.Commitment rankFor(SpellAbility sa, Player who, java.util.Set<Integer> free, ManaCost due) {
        return rankFor(sa, who, free, due, 1);
    }

    /**
     * {@link #rankFor} for {@code times} activations of {@code sa} in a row, paid together: one plan for all of them,
     * ranked by the board they leave, which carries each activation's own plan ({@code perActivation}). Kept apart from
     * the one-cast plan (its own key), by the same rule.
     */
    ManaPlans.Commitment rankFor(SpellAbility sa, Player who, java.util.Set<Integer> free, ManaCost due, int times) {
        if (!KEPT_PLAN_TRACE || !GameSession.isLiveGame(who.getGame())) {
            return rankFor0(sa, who, free, due, times, null);
        }
        traceBoard(who);
        final String[] how = {null};
        final ManaPlans.Commitment p = rankFor0(sa, who, free, due, times, how);
        final forge.game.Game g = who.getGame();
        System.out.println("[keptplan] g" + g.getId() + " t" + g.getPhaseHandler().getTurn() + " "
                + g.getPhaseHandler().getPhase() + " judge" + (getPlayer() == null ? "?" : String.valueOf(seatOf(getPlayer())))
                + " payer" + seatOf(who) + " " + (sa.getHostCard() == null ? "?" : sa.getHostCard().getName() + "#"
                + sa.getHostCard().getId()) + ": " + sa.getDescription() + (times > 1 ? " x" + times : "") + " cost "
                + costKey(sa, who, due) + " | free " + named(g, free) + " actual " + named(g, freeNow(who)) + " pool " + java.util.Arrays.toString(ManaPlans.poolCounts(who))
                + " life " + who.getLife() + " | " + how[0] + " -> "
                + (p == null ? "none" : java.util.Arrays.toString(p.names) + " colours "
                + java.util.Arrays.toString(p.colors)));
        return p;
    }

    /** Card ids as Name#id, in id order: what every trace prints for a set of cards. */
    private static String named(forge.game.Game g, java.util.Collection<Integer> ids) {
        final StringBuilder b = new StringBuilder("[");
        for (int id : new java.util.TreeSet<>(ids)) {
            final Card c = g.findById(id);
            b.append(b.length() > 1 ? ", " : "").append(c == null ? "?" : c.getName()).append('#').append(id);
        }
        return b.append(']').toString();
    }

    /** -Daz.keptplantrace: every live question {@link #rankFor} answers, with its board, free set and where the answer
     *  came from; the same (board, spell, free set) must always get the same plan. */
    static final boolean KEPT_PLAN_TRACE = AzFlags.on("keptplantrace");

    /** The last board the trace printed, per payer seat: the board is printed again only when it changed. */
    private final Map<Integer, String> tracedBoard = new HashMap<>();

    /**
     * The trace's board for {@code who}, by name: every card on the battlefield as Name#id with t (tapped) and s
     * (summoning sick), the sources the judge reads (ManaPlans.payableSourcesNow), and for each
     * untapped land those sources leave out, its delta history (-Daz.dzdiag). Printed only when it changed.
     */
    private void traceBoard(Player who) {
        final StringBuilder b = new StringBuilder();
        for (Card c : who.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            b.append(c.getName()).append('#').append(c.getId()).append(c.isTapped() ? "(t)" : "")
                    .append(c.isCreature() && c.hasSickness() ? "(s)" : "").append("; ");
        }
        final java.util.Set<Integer> listed = new java.util.HashSet<>();
        final StringBuilder src = new StringBuilder();
        for (ManaPlans.Source x : ManaPlans.payableSourcesNow(who)) {
            listed.add(x.card.getId());
            src.append(x.card.getName()).append('#').append(x.card.getId()).append(", ");
        }
        final StringBuilder missing = new StringBuilder();
        for (Card c : who.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
            if (c.isLand() && !c.isTapped() && !c.getManaAbilities().isEmpty() && !listed.contains(c.getId())) {
                missing.append("\n    [keptplan-board]   NOT LISTED ").append(c.getName()).append('#').append(c.getId())
                        .append(": ").append(Deltas.history(who.getGame(), c.getId())).append(" | events ")
                        .append(Deltas.sequence(who.getGame(), c.getId()));
            }
        }
        final String board = "board " + b + "| sources " + src + missing;
        if (!board.equals(tracedBoard.put(seatOf(who), board))) {
            final forge.game.Game g = who.getGame();
            System.out.println("    [keptplan-board] g" + g.getId() + " t" + g.getPhaseHandler().getTurn() + " "
                    + g.getPhaseHandler().getPhase() + " payer" + seatOf(who) + " " + board);
        }
    }

    private ManaPlans.Commitment rankFor0(SpellAbility sa, Player who, java.util.Set<Integer> free, ManaCost due,
                                          int times, String[] how) {
        final String key = spellKey(sa, who, due) + (times > 1 ? "|x" + times : "");
        final String cost = costKey(sa, who, due) + (times > 1 ? " x" + times : "");
        ManaPlans.Commitment main = keptPlan(key, cost, who, free);
        if (main != null) {
            PLANS_KEPT.incrementAndGet();
            if (how != null) {
                how[0] = "main";
            }
            return main;
        }
        final PlanTables t = tables(who.getGame());
        final boolean copy = !GameSession.isLiveGame(who.getGame());
        // the main plan does not pay from this question's free set: is that the question's (a hypothetical tap) or the
        // board's (a real one)?
        final java.util.Set<Integer> actual = freeNow(who);
        final Object[] h = t.spellPlans.get(key);
        final boolean holds = h != null && cost.equals(h[1]) && (h[0] != null
                ? valid((ManaPlans.Commitment) h[0], who, actual)
                : actual.equals(h[2]) && noMoreThan(who, (int[]) h[3], (Integer) h[4]));
        if (!holds) {
            (copy ? PLANS_COPY_RANKED : PLANS_MAIN_RANKED).incrementAndGet();
            main = rankOn(sa, who, actual, due, times);
            keep(key, main, cost, actual, who);
            if (how != null) {
                how[0] = "main-ranked";
            }
            if (main != null && valid(main, who, free)) {
                return main;
            }
            if (free.equals(actual)) {
                return main;
            }
        }
        final java.util.Map<java.util.Set<Integer>, Object[]> byFree = t.perFree.computeIfAbsent(key, k -> newPerFree());
        final Object[] a = byFree.get(free);
        if (a != null && cost.equals(a[1]) && (a[0] != null ? valid((ManaPlans.Commitment) a[0], who, free)
                : noMoreThan(who, (int[]) a[2], (Integer) a[3]))) {
            PLANS_PER_FREE_KEPT.incrementAndGet();
            if (how != null) {
                how[0] = (how[0] == null ? "" : how[0] + "+") + "per-free";
            }
            return (ManaPlans.Commitment) a[0];
        }
        (copy ? PLANS_COPY_RANKED : PLANS_PER_FREE_RANKED).incrementAndGet();
        if (how != null) {
            how[0] = (how[0] == null ? "" : how[0] + "+") + "per-free-ranked";
        }
        final ManaPlans.Commitment p = rankOn(sa, who, free, due, times);
        byFree.put(java.util.Set.copyOf(free), new Object[]{p, cost, ManaPlans.poolCounts(who), who.getLife()});
        return p;
    }

    /**
     * What {@code who} has free on its own board now, as every search question's free set is drawn from it
     * (CombatTricks.sources with nothing tapped by combat): the set the main plan of {@link #rankFor} is ranked on.
     */
    private static java.util.Set<Integer> freeNow(Player who) {
        final java.util.Set<Integer> out = new java.util.HashSet<>();
        for (CombatTricks.Source x : CombatTricks.sources(who, java.util.Set.of())) {
            out.add(x.card().getId());
        }
        return out;
    }

    /** An answer of "no plan" still holds while the pool holds no more of any colour and the life is no higher. */
    private static boolean noMoreThan(Player who, int[] pool, int life) {
        final int[] now = ManaPlans.poolCounts(who);
        for (int c = 0; c < now.length && c < pool.length; c++) {
            if (now[c] > pool[c]) {
                return false;
            }
        }
        return who.getLife() <= life;
    }

    /** The plans kept per free set for one spell: bounded, so a long game's hypothetical free sets cannot pile up. */
    private static java.util.Map<java.util.Set<Integer>, Object[]> newPerFree() {
        return new java.util.LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(java.util.Map.Entry<java.util.Set<Integer>, Object[]> e) {
                return size() > PER_FREE_CAP;
            }
        };
    }

    private static final int PER_FREE_CAP = 64;

    /** The judge's ranking of {@code who}'s plans for {@code sa} from {@code free}, kept nowhere: {@link #rankFor}'s
     *  questions, each asked once per kept answer. */
    private ManaPlans.Commitment rankOn(SpellAbility sa, Player who, java.util.Set<Integer> free, ManaCost due,
                                        int times) {
        try {
            final List<ManaPlans.Source> payable = new ArrayList<>();
            for (ManaPlans.Source x : ManaPlans.payableSourcesNow(who)) {
                if (free.contains(x.card.getId())) {
                    payable.add(x);
                }
            }
            final List<ManaPlans.Commitment> plans = times > 1
                    ? ManaPlans.judgePlansRepeat(payable, sa, due, who, times, MAX_JUDGE_PLANS, free)
                    : due == null
                    ? ManaPlans.judgePlans(payable, sa, who, MAX_JUDGE_PLANS, free)
                    : ManaPlans.judgePlansFor(payable, due, sa, who, 0, MAX_JUDGE_PLANS);
            if (plans == null || plans.isEmpty()) {
                return null;                               // not payable from what is free
            }
            final Integer[] order = new Integer[plans.size()];
            for (int i = 0; i < order.length; i++) {
                order[i] = i;
            }
            if (plans.size() > 1) {
                int maxDelve = 0;
                for (ManaPlans.Commitment c : plans) {
                    maxDelve = Math.max(maxDelve, c.delve);
                }
                final NetAgent agent = solverAgent();
                final List<Card> delveOrder = maxDelve > 0 && agent != null ? delveOrder(agent, who) : List.of();
                final long rankT0 = System.nanoTime();
                double[] sc = planScores(agent, plans, who, who.getGame(), delveOrder, null, null);
                if (sc != null && paymentShapesEffect(sa, who)) {
                    final double[] after = planScoresResolved(agent, sa, plans, who);
                    if (after != null) {
                        sc = after;                        // the board after the spell: its convoke taps priced
                    }
                }
                JUDGE_RANK_CALLS.incrementAndGet();
                JUDGE_RANK_NS.addAndGet(System.nanoTime() - rankT0);
                if (sc == null) {
                    if (JUDGE_UNRANKED.incrementAndGet() <= 10) {
                        System.out.println("JUDGE COULD NOT RANK " + plans.size() + " plans for " + sa + " (seat "
                                + seatOf(who) + "): no value net to rank with -- not paid");
                    }
                    return null;
                }
                final boolean ours = getPlayer() != null && seatOf(who) == seatOf(getPlayer());
                // best first; a tie keeps the planner's order (a stable sort), as the first-best pick did
                final double[] scF = sc;
                java.util.Arrays.sort(order, (x, y) -> ours ? Double.compare(scF[y], scF[x]) : Double.compare(scF[x], scF[y]));
                JUDGE_PLANS_RANKED.addAndGet(plans.size());
            }
            if (times <= 1) {
                return plans.get(order[0]);
            }
            // several activations: the best joint plan that divides into one plan per cast
            for (int i : order) {
                final ManaPlans.Commitment j = plans.get(i);
                final List<ManaPlans.Commitment> parts = ManaPlans.splitRepeat(j, sa, due, who, times, payable);
                if (parts != null) {
                    j.perActivation = parts;
                    return j;
                }
            }
            Failures.fail("ExternalController.repeatUnsplit", "no joint plan for " + times + " activations divides into"
                    + " one plan per cast: those activations are not offered");
            if (REPEAT_UNSPLIT_PRINTED.incrementAndGet() <= 20) {
                final StringBuilder sb = new StringBuilder("  [repeat-unsplit] " + sa + " x" + times + " (seat "
                        + seatOf(who) + ") pool " + java.util.Arrays.toString(ManaPlans.poolCounts(who)) + " | joint plans:");
                for (ManaPlans.Commitment j : plans) {
                    sb.append(" {").append(java.util.Arrays.toString(j.names)).append(" colours ")
                            .append(java.util.Arrays.toString(j.colors)).append(" poolKept ")
                            .append(java.util.Arrays.toString(j.poolKept)).append('}');
                }
                sb.append(" | free ").append(ManaPlans.describeSources(payable)).append(" | ")
                        .append(SelfPlay.GAME_LABEL.get());
                System.out.println(sb);
            }
            return null;
        } catch (GameSession.Halted e) {
            throw e;                                       // the game is retired: not a ranking failure, let it end
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.rankFor", e);
            if (JUDGE_UNRANKED.incrementAndGet() <= 10) {
                System.out.println("JUDGE COULD NOT RANK " + sa + ": " + e);
            }
            return null;
        }
    }

    /**
     * The judge's plan for {@code who} paying {@code sa} on a lookahead copy, from every source it can pay with there:
     * {@link #rankFor}'s kept ranking, the same plan the live cast and every search use. Null when no plan pays it (the
     * copy then pays Forge's way, counted by the caller's path).
     */
    ManaPlans.Commitment judgeOnCopy(SpellAbility sa, Player who) {
        final java.util.Set<Integer> free = new java.util.HashSet<>();
        for (CombatTricks.Source x : CombatTricks.sources(who, java.util.Set.of())) {
            free.add(x.card().getId());                    // its mana sources and what may convoke or improvise
        }
        final String[] how = {null};
        final ManaPlans.Commitment p = traceCast() ? rankFor0(sa, who, free, null, 1, how) : rankFor(sa, who, free, null);
        if (traceCast()) {
            System.out.println("  [copy-judge] " + sa.getHostCard() + " X=" + sa.getXManaCostPaid() + " cost "
                    + costKey(sa, who, null) + " from " + (how[0] == null ? "ranked on the copy" : how[0]) + " -> "
                    + (p == null ? "none" : java.util.Arrays.toString(p.names) + " convoke "
                    + java.util.Arrays.toString(p.convokeIds)) + " | free " + named(who.getGame(), free)
                    + LogTag.where(who.getGame()));
        }
        if (p == null && ManaPlans.requirementDue(sa, who) != null && COPY_NO_PLAN_PRINTED.incrementAndGet() <= 20) {
            // the copy pays Forge's way: what the judge saw, by name
            final StringBuilder b = new StringBuilder();
            for (Card c : who.getCardsIn(forge.game.zone.ZoneType.Battlefield)) {
                b.append(c.getName()).append('#').append(c.getId()).append(c.isTapped() ? "(t)" : "")
                        .append(c.isCreature() && c.hasSickness() ? "(s)" : "").append("; ");
            }
            System.out.println("  [copy-noplan] " + sa + " | board " + b + "| judge's sources "
                    + ManaPlans.describeSources(ManaPlans.payableSourcesNow(who)) + " | pool "
                    + java.util.Arrays.toString(ManaPlans.poolCounts(who)) + " | " + SelfPlay.GAME_LABEL.get());
        }
        return p;
    }

    static final java.util.concurrent.atomic.AtomicLong COPY_NO_PLAN_PRINTED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** ONE RANKING PER SPELL. *** {@code key}'s main plan when it is still valid for {@code free} -- every source of it
     * free, its floating mana and life still there, the spell's cost unchanged -- else null. Only the live game finding
     * it unpayable from what is actually free replaces it; a question it does not fit is answered by the plan kept for
     * exactly that free set ({@link #rankFor}).
     */
    private ManaPlans.Commitment keptPlan(String key, SpellAbility sa, Player who, ManaCost due, java.util.Set<Integer> free) {
        return keptPlan(key, costKey(sa, who, due), who, free);
    }

    private ManaPlans.Commitment keptPlan(String key, String cost, Player who, java.util.Set<Integer> free) {
        final Object[] h = tables(who.getGame()).spellPlans.get(key);
        if (h == null || h[0] == null) {
            return null;
        }
        return cost.equals(h[1]) && valid((ManaPlans.Commitment) h[0], who, free) ? (ManaPlans.Commitment) h[0] : null;
    }

    /**
     * The live cast of {@code sa} about to be made pays {@code plan}: one activation's part of a joint plan for a repeat
     * (NetAgent's trick play). It becomes the main plan, so the cast's payment ({@link #judgePlan}) finds it kept and
     * valid; the real board is about to change, so nothing ranked for the old one is kept.
     */
    void stagePlan(SpellAbility sa, Player who, ManaPlans.Commitment plan) {
        keep(spellKey(sa, who, null), plan, costKey(sa, who, null), null, who);
    }

    /** The live cast's new ranking for {@code key}, from what is free on the live board: it replaces the main plan. */
    private void keep(String key, ManaPlans.Commitment p, String cost) {
        keep(key, p, cost, null, getPlayer());
    }

    /**
     * A new main plan for {@code key}, ranked on {@code actual} (what the live game has free): it replaces the one before,
     * and the plans kept per free set, ranked while the old one stood, go with it. A main answer of "no plan" keeps the
     * free set, pool and life it was found on: it holds while those do.
     */
    private void keep(String key, ManaPlans.Commitment p, String cost, java.util.Set<Integer> actual, Player who) {
        final PlanTables t = tables(who == null ? getGame() : who.getGame());
        t.spellPlans.put(key, new Object[]{p, cost, actual == null ? null : java.util.Set.copyOf(actual),
                who == null ? new int[0] : ManaPlans.poolCounts(who), who == null ? 0 : who.getLife()});
        t.perFree.remove(key);
    }

    /** Whether plan {@code p} can still be paid: its sources free, its floating mana and life there, its outlets in play,
     *  and for a source it taps twice an untapper that can untap it in between. */
    private static boolean valid(ManaPlans.Commitment p, Player who, java.util.Set<Integer> free) {
        for (int i = 0; i < p.cardIds.length; i++) {
            final int id = p.cardIds[i];
            if (!free.contains(id)) {
                return false;
            }
            for (int j = 0; j < i; j++) {
                if (p.cardIds[j] == id && !untappable(who, id)) {
                    // *** A SECOND TAP NEEDS ITS UNTAP NOW. *** Kept from a board where Arbor Elf could untap the land,
                    // the plan was still offered with the Elf dead: the cast was chosen on mana that no longer exists.
                    return false;
                }
            }
        }
        for (int id : p.convokeIds) {
            if (!free.contains(id)) {
                return false;
            }
        }
        final int[] pool = ManaPlans.poolCounts(who);
        for (int c = 0; c < p.poolKept.length && c < pool.length; c++) {
            if (pool[c] < p.poolKept[c]) {
                return false;                              // the floating mana it takes is gone
            }
        }
        int life = 0;
        for (int n : p.phyLife) {
            life += 2 * n;
        }
        if (life > who.getLife()) {
            return false;                                  // the life it pays is no longer there
        }
        for (int[] ids : new int[][]{p.hosts, p.tapOther}) {
            for (int id : ids) {
                if (id >= 0) {
                    final Card c = who.getGame().findById(id);
                    if (c == null || !c.isInPlay()) {
                        return false;                      // an outlet or a permanent its cost taps is gone
                    }
                }
            }
        }
        return true;
    }

    /** Can an untapper of {@code who}'s be activated now to untap card {@code id} (UntapRamp.untappers; none on a copy)? */
    private static boolean untappable(Player who, int id) {
        final Card c = who.getGame().findById(id);
        if (c == null) {
            return false;
        }
        for (SpellAbility u : UntapRamp.untappers(who)) {
            if (u.canTarget(c)) {
                return true;
            }
        }
        return false;
    }

    /** A spell or ability by seat, card and ability text (and the cost asked, for an unless-cost): live and on copies. */
    private static String spellKey(SpellAbility sa, Player who, ManaCost due) {
        return seatOf(who) + "|" + (sa == null || sa.getHostCard() == null ? "-" : sa.getHostCard().getId() + "|"
                + sa.getDescription()) + (due == null ? "" : "|unless " + due.getShortString());
    }

    /** Whether {@code sa} (or the cost {@code due} it demands) asks for any payment. */
    boolean needsPayment(SpellAbility sa, Player who, ManaCost due) {
        return due != null || (sa != null && ManaPlans.requirementDue(sa, who) != null);
    }

    /** What a kept plan must still pay: the spell's cost now. */
    private static String costKey(SpellAbility sa, Player who, ManaCost due) {
        if (due != null) {
            return due.getShortString();
        }
        try {
            sa.setActivatingPlayer(who);
            final ManaCost now = ManaPlans.manaDue(sa, who);
            return now == null ? "-" : now.getShortString();
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.costKey", e);
            return "?";
        }
    }

    private static int seatOf(Player p) {
        return p.getGame().getRegisteredPlayers().indexOf(p);
    }

    /**
     * *** ONE PAYMENT MODEL, ON EVERY GAME. *** Each game this controller pays on keeps its own plans, the live game and
     * every copy alike, by the same rule (rankFor0). A copy's board is a what-if, so a plan ranked on another game's board
     * is not its ranking: a copy starts with none and ranks on its own board. Held weakly, so a discarded copy takes its
     * plans with it.
     */
    private static final class PlanTables {
        /** Spell key -> its one kept plan, {plan, the cost it was ranked for, ...}: replaced when it is invalid. */
        final Map<String, Object[]> spellPlans = new HashMap<>();
        /** Spell key -> the plans ranked for free sets the main plan could not pay from, {plan, cost, pool, life} per
         *  free set; dropped with the main plan. */
        final Map<String, java.util.Map<java.util.Set<Integer>, Object[]>> perFree = new HashMap<>();
    }

    private final Map<forge.game.Game, PlanTables> planTables = new java.util.WeakHashMap<>();

    private PlanTables tables(forge.game.Game g) {
        return planTables.computeIfAbsent(g, k -> new PlanTables());
    }
    static final java.util.concurrent.atomic.AtomicLong JUDGE_UNRANKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong PLANS_KEPT = new java.util.concurrent.atomic.AtomicLong(),
            PLANS_MAIN_RANKED = new java.util.concurrent.atomic.AtomicLong(),
            PLANS_PER_FREE_KEPT = new java.util.concurrent.atomic.AtomicLong(),
            PLANS_PER_FREE_RANKED = new java.util.concurrent.atomic.AtomicLong(),
            PLANS_COPY_RANKED = new java.util.concurrent.atomic.AtomicLong(),
            REPEAT_UNSPLIT_PRINTED = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The board payment plan {@code c} leaves, for the judge: its sources tapped, its convoke and improvise taps, its
     * sacrificed sources gone, life paid, cards delved, its activations' card-choosing costs paid ({@code price}: chosen
     * by the cost solver now and recorded in {@code choices}; else the recorded choices applied again), and the riders
     * on its mana a board can show -- life gained, +1/+1 counters, and with {@code drawn} that card in our hand.
     * {@code draws}, when given, receives how many cards the riders draw.
     */
    private CombatOverlay planBoard(ManaPlans.Commitment c, Player me, List<Card> delveOrder,
                                    java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection> choices,
                                    boolean price, Card drawn, int[] draws) {
        final CombatOverlay o = new CombatOverlay();
        o.postCombat = false;
        o.phase = null;
        for (int id : c.cardIds) {
            o.tapped.put(id, Boolean.TRUE);
        }
        if (price) {
            choices.putAll(priceCostChoices(c, o, me));
        } else {
            for (Map.Entry<forge.game.cost.CostPart, forge.game.card.CardCollection> e : choices.entrySet()) {
                CostSolver.applyChosen(me, e.getKey(), e.getValue(), o);
            }
        }
        for (int id : c.convokeIds) {
            o.tapped.put(id, Boolean.TRUE);
        }
        // a sacrificed source is GONE after the payment: scored as merely tapped, cracking Black Lotus looked as
        // free to the judge as tapping a spare artifact
        for (Card s : c.sacrificed) {
            o.kill(s);
        }
        final int gained = riders(c, me, o, draws);
        final int life = c.res.life;
        if (life > 0 || gained > 0) {
            o.life.put(me, me.getLife() - life + gained);
        }
        if (c.delve > 0) {
            final List<Card> ex = delveOrder.subList(0, Math.min(c.delve, delveOrder.size()));
            for (Card x : ex) {
                o.graveGone.add(x.getId());
            }
            o.exileExtra.put(me, new ArrayList<>(ex));
        }
        if (drawn != null) {
            final List<Card> h = o.hand.containsKey(me) ? new ArrayList<>(o.hand.get(me))
                    : new ArrayList<>(me.getCardsIn(ZoneType.Hand));
            h.add(drawn);
            o.hand.put(me, h);
        }
        return o;
    }

    /**
     * The effects riding on {@code c}'s mana activations that a board shows: +1/+1 counters put on our own permanent
     * (into {@code o}), cards we draw (into {@code draws}), and the life we gain (returned). Life a rider costs is
     * already in the plan's life (ManaPlans). Any other rider is counted, not priced.
     */
    private int riders(ManaPlans.Commitment c, Player me, CombatOverlay o, int[] draws) {
        int gained = 0;
        for (int j = 0; j < c.cardIds.length; j++) {
            final SpellAbility ma = activationOf(c, j, me);
            final Card src = ma == null ? null : ma.getHostCard();
            if (src == null) {
                continue;
            }
            for (SpellAbility x = ma; x != null; x = x.getSubAbility()) {
                if (x.getManaPart() != null || x.getApi() == null) {
                    continue;
                }
                final String defined = x.getParamOrDefault("Defined", "You");
                try {
                    switch (x.getApi()) {
                        case GainLife -> {
                            if ("You".equals(defined)) {
                                gained += forge.game.ability.AbilityUtils.calculateAmount(src,
                                        x.getParamOrDefault("LifeAmount", "1"), x);
                            }
                        }
                        case Draw -> {
                            if ("You".equals(defined) && draws != null) {
                                draws[0] += forge.game.ability.AbilityUtils.calculateAmount(src,
                                        x.getParamOrDefault("NumCards", "1"), x);
                            }
                        }
                        case PutCounter -> {
                            if ("Self".equals(x.getParamOrDefault("Defined", "Self"))
                                    && String.valueOf(x.getParam("CounterType")).toUpperCase(java.util.Locale.ROOT)
                                    .contains("P1P1")) {
                                o.counters.merge(src.getId(), forge.game.ability.AbilityUtils.calculateAmount(src,
                                        x.getParamOrDefault("CounterNum", "1"), x), Integer::sum);
                            } else {
                                RIDERS_UNPRICED.computeIfAbsent("PutCounter", k -> new java.util.concurrent.atomic.AtomicLong())
                                        .incrementAndGet();
                            }
                        }
                        case DealDamage, LoseLife, ChooseColor, Cleanup -> { }
                        default -> RIDERS_UNPRICED.computeIfAbsent(String.valueOf(x.getApi()),
                                k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
                    }
                } catch (RuntimeException e) {
                    Failures.fail("ExternalController.riders", e);
                    RIDERS_UNPRICED.computeIfAbsent("unreadable", k -> new java.util.concurrent.atomic.AtomicLong())
                            .incrementAndGet();
                }
            }
        }
        return gained;
    }

    /** {@code choices} keyed for staging (CostSolver.stageKey): by each part's activation, found on {@code c}'s sources. */
    private java.util.Map<String, forge.game.card.CardCollection> stageKeysOf(ManaPlans.Commitment c, Player me,
            java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection> choices) {
        final java.util.Map<String, forge.game.card.CardCollection> out = new java.util.HashMap<>();
        if (choices.isEmpty()) {
            return out;
        }
        for (int j = 0; j < c.cardIds.length; j++) {
            final SpellAbility ma = activationOf(c, j, me);
            if (ma == null || ma.getPayCosts() == null) {
                continue;
            }
            for (forge.game.cost.CostPart part : ma.getPayCosts().getCostParts()) {
                final forge.game.card.CardCollection cards = choices.get(part);
                if (cards != null) {
                    out.put(CostSolver.stageKey(ma, part), cards);
                }
            }
        }
        return out;
    }

    static final java.util.concurrent.atomic.AtomicLong RIDER_DRAWS_PRICED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong RIDER_DRAWS_UNPRICED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong> RIDERS_UNPRICED =
            new java.util.concurrent.ConcurrentHashMap<>();

    /** The ability slot {@code j} of {@code c} activates: an outlet's for a fodder mode, else the source's own. */
    private static SpellAbility activationOf(ManaPlans.Commitment c, int j, Player me) {
        if (c.hosts[j] >= 0) {
            final Card host = PaymentExecutor.battlefieldCard(me, c.hosts[j]);
            return host == null ? null : PaymentExecutor.manaAbilityAt(host, c.abilities[j]);
        }
        final Card src = PaymentExecutor.battlefieldCard(me, c.cardIds[j]);
        if (src == null) {
            return null;
        }
        return c.abilities[j] >= 0 ? PaymentExecutor.manaAbilityAt(src, c.abilities[j]) : PaymentExecutor.manaAbilityFor(src, c.colors[j]);
    }

    /** Each mana activation of {@code c} whose cost chooses cards (sacrifice another, tap another, discard, exile,
     *  return): the cost solver's choice applied to the plan's board {@code o}, by cost part, for staging. */
    private java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection> priceCostChoices(
            ManaPlans.Commitment c, CombatOverlay o, Player me) {
        final java.util.IdentityHashMap<forge.game.cost.CostPart, forge.game.card.CardCollection> out =
                new java.util.IdentityHashMap<>();
        for (int j = 0; j < c.cardIds.length; j++) {
            final SpellAbility ma = activationOf(c, j, me);
            if (ma == null || ma.getPayCosts() == null) {
                continue;
            }
            for (forge.game.cost.CostPart part : ma.getPayCosts().getCostParts()) {
                if (c.hosts[j] >= 0 && part == ManaPlans.fodderPart(ma)) {
                    continue;                      // the fodder is the plan's source, sacrificed on its board already
                }
                if (c.tapOther[j] >= 0 && part == ManaPlans.tapOtherPart(ma)) {
                    // the permanent the plan reserved, which execution stages: priced as paid
                    final Card tf = PaymentExecutor.battlefieldCard(me, c.tapOther[j]);
                    if (tf != null) {
                        CostSolver.applyChosen(me, part, List.of(tf), o);
                        out.put(part, new forge.game.card.CardCollection(tf));
                    }
                    continue;
                }
                final forge.game.card.CardCollection cards = CostSolver.priceInto(me, ma, part, o);
                if (cards != null) {
                    out.put(part, cards);
                }
            }
        }
        return out;
    }

    /** Our graveyard, the card whose exile the judge minds least first (each valued exiled alone). */
    private List<Card> delveOrder(NetAgent agent, Player me) {
        final List<Card> grave = new ArrayList<>(me.getCardsIn(ZoneType.Graveyard));
        if (grave.size() < 2) {
            return grave;
        }
        final List<CombatOverlay> os = new ArrayList<>(grave.size());
        for (Card c : grave) {
            final CombatOverlay o = new CombatOverlay();
            o.postCombat = false;
            o.phase = null;
            o.graveGone.add(c.getId());
            o.exileExtra.put(me, List.of(c));
            os.add(o);
        }
        final float[] v = agent.valuer().handValues(getGame(), seatIndex(), os, "spell");
        if (v == null) {
            return grave;
        }
        final Integer[] idx = new Integer[grave.size()];
        for (int i = 0; i < idx.length; i++) {
            idx[i] = i;
        }
        java.util.Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
        final List<Card> out = new ArrayList<>();
        for (int i : idx) {
            out.add(grave.get(i));
        }
        return out;
    }

    /**
     * Legal target candidates for a spell whose target should be BUNDLED into the spell option:
     * exactly one required target (min==max==1), uses targeting, not divided-as-you-choose. Returns
     * null (=> not bundleable, keep as a single option with a normal target sub-decision) for
     * non-targeted spells, lands, multi-target spells, or on any enumeration error.
     */
    /**
     * The link of an ability's chain whose single target the spell option bundles. The ability itself
     * when it targets; otherwise, when exactly one SUB-ability of its chain targets, that one (Wild Slash: the top-level
     * ability is the untargeted ferocious clause and the damage, with its target, is the sub-ability -- unbundled, the
     * policy chose "cast Wild Slash" aimed at nothing and the target was a separate decision after it). The cast applies
     * the bundled target to that link (setupTargets walks the chain; the first targeting link consumes it). Null: none.
     */
    static SpellAbility bundleLink(SpellAbility sa) {
        if (sa == null || sa.isLandAbility()) {
            return null;
        }
        final SpellAbility dc = damageChainLink(sa);
        if (dc != null) {
            return dc;
        }
        if (sa.usesTargeting()) {
            return sa;
        }
        SpellAbility only = null;
        for (SpellAbility cur = sa.getSubAbility(); cur != null; cur = cur.getSubAbility()) {
            if (cur.usesTargeting()) {
                if (only != null) {
                    return null;                 // two targeting links: a multi-target spell, the normal path
                }
                only = cur;
            }
        }
        return only;
    }

    /**
     * *** A DAMAGE CHAIN IS OFFERED BY ITS BIGGEST HIT. *** Cone of Flame deals 1, 2 and 3 damage to three targets, one
     * link each. Bundled by its first link, its options read "1 damage to this": the lethal flag saw a 1-toughness kill
     * at most, and the 3 that decides the card was a later, unseen choice. For a chain of two or more links that each
     * deal a fixed amount of damage to exactly one target, this is the link dealing the most (the later one on a tie):
     * the option is that link's target, its features read that link's amount, the cast holds the target for it
     * ({@link #chainLinkTarget}) and the links before it are planned around it (TargetSearch.jointChainPick). Null for
     * any other chain.
     */
    static SpellAbility damageChainLink(SpellAbility sa) {
        if (sa == null) {
            return null;
        }
        SpellAbility best = null;
        int bestDmg = -1;
        int links = 0;
        for (SpellAbility x = sa.getRootAbility(); x != null; x = x.getSubAbility()) {
            if (!x.usesTargeting()) {
                continue;
            }
            links++;
            if (x.getApi() != forge.game.ability.ApiType.DealDamage || x.getMinTargets() != 1 || x.getMaxTargets() != 1
                    || x.isDividedAsYouChoose() || !x.hasParam("NumDmg")) {
                return null;
            }
            final int d;
            try {
                d = Integer.parseInt(x.getParam("NumDmg").trim());
            } catch (NumberFormatException e) {
                return null;                   // an amount read from the game: not a fixed chain
            }
            if (d >= bestDmg) {
                bestDmg = d;
                best = x;
            }
        }
        return links >= 2 ? best : null;
    }

    /**
     * {@code cands} without the target held for {@code link}'s chain's biggest link, when {@code link} is a link before it
     * that must differ from it (TargetUnique). Taken out BEFORE the target rules: a link whose rules leave it only the held
     * target (Accursed Spirit, the one creature its 2 damage kills) took it, and the biggest link lost its target.
     */
    List<GameEntity> withoutHeldTarget(SpellAbility link, List<GameEntity> cands) {
        if (chainLinkTarget == null || link.getHostCard() == null || chainLinkTarget[0] != link.getHostCard().getId()) {
            return cands;
        }
        final SpellAbility big = damageChainLink(link);
        final GameEntity held = heldChainTarget();
        if (big == null || big == link || !big.hasParam("TargetUnique") || held == null || !cands.contains(held)) {
            return cands;
        }
        final List<GameEntity> out = new ArrayList<>(cands);
        out.remove(held);
        return out;
    }

    /** The target held for a damage chain's biggest link, or null. Its key is an option's target key (targetKey: a player
     *  as PLAYER_TARGET_BASE + id), read back by this controller's own decoder, never CombatSolver's seat keys. */
    GameEntity heldChainTarget() {
        return chainLinkTarget == null ? null : findTargetEntity(chainLinkTarget[1]);
    }

    /** A damage chain's bundled target, held for its biggest link while the links before it are aimed: {host id, target
     *  key}, or null (damageChainLink). */
    int[] chainLinkTarget = null;
    static final java.util.concurrent.atomic.AtomicLong CHAIN_LINK_HELD = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHAIN_LINK_APPLIED = new java.util.concurrent.atomic.AtomicLong();

    private List<GameEntity> bundleableTargets(SpellAbility top) {
        try {
            final SpellAbility sa = bundleLink(top);
            if (sa == null) {
                return null;
            }
            top.setActivatingPlayer(getPlayer());
            // *** DIVIDED SPELLS GET ONE TARGET, OR THE POLICY NEVER SEES THEM POINTED AT ANYTHING. ***
            // Fireball is {X}{R} "damage divided as you choose among any number of targets", so it
            // failed BOTH tests below and got a single candidate line with the target hidden and X
            // already chosen by Forge's mana code, and was almost never cast -- while Volcanic Geyser
            // ({X}{R}{R}, not divided) got a line per target and was cast more as mana grew, which is
            // what correct play looks like. The policy was not misjudging the card; it was asked
            // "cast this or not?" about a spell aimed at nothing.
            // The user's call: treat Fireball as Blaze -- allow single targets only. So a
            // divided spell is bundleable when ONE target is legal (min==1), and we offer exactly
            // one; chooseTargetsFor then allocates the whole amount to it, which is the sub-decision
            // that had no answer and was the reason this was not attempted sooner.
            // *** THE BLOCKER IS THE TARGET COUNT, NOT THE DIVIDE MECHANISM. *** Checked against
            // Forge's own script: Fireball is
            //   SP$ DealDamage | ValidTgts$ Any | TargetMin$ 0 | TargetMax$ MaxTargets
            //                  | DivideEvenly$ RoundedDown
            // so it is DivideEvenly, NOT DividedAsYouChoose -- isDividedAsYouChoose() is false for
            // it -- and getMinTargets() is ZERO. A first fix keyed on isDividedAsYouChoose() plus
            // min==1 therefore changed nothing: every offer still carried ONE distinct target, while
            // ordinary targeted spells carry one line per legal target.
            // What actually matters is whether a SINGLE target is legal. min<=1<=max covers
            // Fireball (0..many), "up to one target" spells (0..1), and plain single-target spells
            // (1..1) alike, and leaves anything demanding two or more (min>1) to the normal path.
            TargetRestrictions tr = sa.getTargetRestrictions();
            if (tr == null) {
                return null;
            }
            final int minT = sa.getMinTargets();
            final int maxT = sa.getMaxTargets();
            final boolean single = minT == 1 && maxT == 1;
            if (!single) {
                if (minT > 1 || maxT < 1) {
                    return null;
                }
            }
            sa.setActivatingPlayer(getPlayer());
            List<GameEntity> candidates = ExternalDecisionSupport.filterTargetCandidates(sa, tr);
            return candidates.isEmpty() ? null : candidates;
        } catch (Throwable t) {
            Failures.fail("ExternalController.bundleableTargets", t);
            return null;
        }
    }

    /**
     * *** A DIVIDED SPELL HAS ONE TARGET (user decision: Fireball plays as Blaze). *** Fireball divides EVENLY (not "as
     * you choose"), so after its bundled target it fell into the "up to N targets" loop and was aimed at every legal
     * target; each target past the first costs {1} more, the X no longer reached 1, and the cast was refused.
     */
    static boolean singleTargetDivided(SpellAbility sa) {
        return sa != null && (sa.isDividedAsYouChoose() || sa.hasParam("DivideEvenly"));
    }

    /**
     * The spell options this seat has now, enumerated and built exactly as a spell decision builds them, without
     * deciding or playing anything: for scoring another seat's options (Hints), on a controller that is not the seat's.
     */
    List<ExternalDecisionOption> hintSpellOptions() {
        preparingDecision = true;
        try {
            pendingSpells = xDecision.dropZeroX(enumerateLegal());
            return buildSpellOptions(pendingSpells);
        } finally {
            preparingDecision = false;
        }
    }

    private List<SpellAbility> chooseFromBuiltSpellOptions(List<ExternalDecisionOption> options) {
        holdReask = false;
        int chosenMoveId = waitForChoice("spell", "Choose a spell or ability to play", options);
        // a hold planned on our own turn is not a pass: the same priority is asked again, the held card's holds gone
        // (the same list otherwise: holds come after every real option, so no real option's move id moves)
        for (int k = 0; holdReask && k < HoldOptions.MAX_REASK; k++) {
            holdReask = false;
            HoldOptions.REASKS.incrementAndGet();
            options = HoldOptions.reask(this, options);
            chosenMoveId = waitForChoice("spell", "Choose a spell or ability to play", options);
        }
        holdReask = false;
        if (chosenMoveId <= 0) {
            return null;
        }
        return spellChoiceFromMoveId(chosenMoveId);
    }

    private List<SpellAbility> spellChoiceFromMoveId(int chosenMoveId) {
        int idx = chosenMoveId - 1;
        if (idx >= 0 && idx < pendingSpells.size()) {
            // Stash the bundled target (if any) for chooseTargetsFor to auto-supply during the cast,
            // and the bundled payment plan (if any) for payManaCost.
            // Forge's action is not this option (forgeSpellUnmapped): stage nothing, so Forge's own mode and targets play
            final boolean asForge = forgeSpellUnmapped;
            forgeSpellUnmapped = false;
            pendingForcedTarget = asForge ? -1 : idx < pendingSpellTargets.size() ? pendingSpellTargets.get(idx) : -1;
            // the option stood for Forge's target through an interchangeable representative: play Forge's own
            if (idx == forgeRawIdx && forgeRawTarget >= 0 && pendingForcedTarget >= 0) {
                pendingForcedTarget = forgeRawTarget;
            }
            forgeRawIdx = -1;
            payment.pendingForcedPlan = idx < pendingSpellPlans.size() && !isForgeAiSession() ? pendingSpellPlans.get(idx) : null;
            pendingForcedMode = asForge ? null : idx < pendingSpellModes.size() ? pendingSpellModes.get(idx) : null;
            final SpellAbility picked = pendingSpells.get(idx);
            if (!asForge) {
                sweepBanAudit(picked);
            }
            // a fight option: the fighter for the first link, the victim for the fight's, staged in that order
            final Integer fighterKey = asForge ? null : pendingSpellFighters.get(idx);
            if (fighterKey != null && picked.getHostCard() != null) {
                stageCastTargets(picked.getHostCard().getId(), List.of(fighterKey, pendingForcedTarget));
                pendingForcedTarget = -1;
            }
            xDecision.clearStaged();
            // *** A SPELL LEGAL ONLY THROUGH AN UNTAP STEP PLAYS THE STEP FIRST (UntapRamp). *** The untap is what is
            // played now, aimed at its land; the spell is cast at this seat's next priority with the stack empty.
            final UntapRamp.Step ust = asForge || isForgeAiSession() ? null : UntapRamp.stepNow(getPlayer(), picked);
            if (AZ_TRACE_CAST && !picked.isSpell() && !picked.isManaAbility()) {
                System.out.println("  [pick-step] " + picked + " sa@" + System.identityHashCode(picked) + " step="
                        + (ust != null) + " steps held " + azUntapSteps.size() + " asForge=" + asForge
                        + LogTag.where(getGame()));
            }
            if (ust != null) {
                // *** THE STAGED PLAN IS THE SPELL'S, NOT THE STEP'S. *** The pending plan pays the NEXT payment, and the
                // step's first payment is floating its land: left staged, the spell's plan was consumed there, could not
                // execute (its land already tapping) and was abandoned. The spell is paid after the untap, planned then.
                final ManaPlans.Commitment spellPlan = payment.pendingForcedPlan;
                payment.pendingForcedPlan = null;
                final SpellAbility untap = UntapRamp.begin(this, ust, picked, pendingForcedTarget);
                if (untap != null) {
                    stageUntapTargets(ust);
                    pendingForcedMode = null;
                    return List.of(untap);
                }
                payment.pendingForcedPlan = spellPlan;
            }
            if (!asForge) {
                xDecision.stagePicked(picked, idx);
            }
            return List.of(picked);
        }
        return null;
    }

    private List<OptionalCostValue> chooseOptionalCostsOurs(SpellAbility sa, List<OptionalCostValue> options) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseOptionalCosts(sa, options);
            }
            if (options == null || options.isEmpty()) {
                return Collections.emptyList();
            }
            List<OptionalCostValue> chosen = new ArrayList<>();
            List<OptionalCostValue> remaining = new ArrayList<>(options);
            String host = sa.getHostCard() == null ? "spell" : sa.getHostCard().getName();
            while (!remaining.isEmpty()) {
                List<ExternalDecisionOption> moveOptions = new ArrayList<>();
                moveOptions.add(ExternalDecisionOption.pass("done"));
                for (int i = 0; i < remaining.size(); i++) {
                    OptionalCostValue cost = remaining.get(i);
                    moveOptions.add(new ExternalDecisionOption(
                            i + 1,
                            String.valueOf(cost),
                            "optional_cost",
                            -1,
                            host,
                            false
                    ));
                }
                int moveId = waitForChoice(
                        "optional_cost",
                        "Pay optional cost for " + host + "?",
                        moveOptions
                );
                if (moveId <= 0) {
                    break;
                }
                int idx = moveId - 1;
                if (idx < 0 || idx >= remaining.size()) {
                    continue;
                }
                chosen.add(remaining.remove(idx));
            }
            // "done" with nothing chosen pays no optional cost: our seat's answer, never handed to Forge's AI
            return chosen;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    @Override
    public List<AbilitySub> chooseModeForAbility(SpellAbility sa, List<AbilitySub> options, int min, int max, boolean allowRepeat) {
        if (useForgeAiDelegate()) {
            return super.chooseModeForAbility(sa, options, min, max, allowRepeat);
        }
        if (options == null || options.isEmpty()) {
            return Collections.emptyList();
        }
        // The mode the chosen spell candidate bundled (buildSpellOptions): no decision here, the candidate made it.
        AbilitySub forced = pendingForcedMode;
        pendingForcedMode = null;
        if (forced != null && isForgeAiSession() && sa.getChosenList() != null
                && !sa.getChosenList().contains(forced)) {
            forced = null;                       // Forge's own mode stands; answered below from its chosen list
        }
        if (forced != null) {
            AbilitySub hit = null;
            for (AbilitySub o : options) {
                if (o == forced) {
                    hit = o;
                    break;
                }
            }
            if (hit == null) {
                for (AbilitySub o : options) {
                    if (java.util.Objects.equals(o.getDescription(), forced.getDescription())) {
                        hit = o;
                        break;
                    }
                }
            }
            if (hit != null) {
                CHARM_MODE_STAGED.incrementAndGet();
                if (!targetMode(hit)) {
                    CHARM_MODE_LOST.incrementAndGet();      // the stack refuses it untargeted; the fail guard holds it
                }
                final List<AbilitySub> one = new ArrayList<>(List.of(hit));
                sa.setChosenList(one);
                return one;
            }
            CHARM_MODE_LOST.incrementAndGet();
        }
        List<AbilitySub> chosen = new ArrayList<>();
        // a mode that would resolve to nothing is not asked about (doingModes)
        List<AbilitySub> remaining = new ArrayList<>(doingModes(sa, options));
        pendingModeSa = sa;
        pendingModeChosen = chosen;
        String host = sa.getHostCard() == null ? "ability" : sa.getHostCard().getName();
        while (chosen.size() < max) {
            List<ExternalDecisionOption> moveOptions = new ArrayList<>();
            if (chosen.size() >= min) {
                moveOptions.add(ExternalDecisionOption.pass("done"));
            }
            for (int i = 0; i < remaining.size(); i++) {
                AbilitySub mode = remaining.get(i);
                String desc = mode.getStackDescription();
                if (desc == null || desc.isBlank()) {
                    desc = String.valueOf(mode);
                }
                final ExternalDecisionOption mo = new ExternalDecisionOption(i + 1, desc, "mode", -1, host, false);
                mo.contextAbility = mode;
                moveOptions.add(mo);
            }
            String prompt = "Choose mode for " + host + " (" + chosen.size() + "/" + min + "-" + max + ")";
            int moveId = waitForChoice("mode", prompt, moveOptions);
            if (moveId <= 0) {
                if (chosen.size() >= min) {
                    break;
                }
                return super.chooseModeForAbility(sa, options, min, max, allowRepeat);
            }
            int idx = moveId - 1;
            if (idx < 0 || idx >= remaining.size()) {
                continue;
            }
            AbilitySub picked = remaining.get(idx);
            // *** A MODE'S TARGETS ARE CHOSEN HERE OR NOWHERE. *** The cast set targets before the mode existed,
            // and CharmEffect.chainAbilities copies the chosen mode WITH the targets already on it and chooses
            // none itself, so an untargeted mode reaches the stack, which refuses it.
            targetMode(picked);
            chosen.add(picked);
            if (!allowRepeat) {
                remaining.remove(idx);
            }
        }
        pendingModeSa = null;
        pendingModeChosen = null;
        if (chosen.size() < min) {
            return super.chooseModeForAbility(sa, options, min, max, allowRepeat);
        }
        sa.setChosenList(chosen);
        return chosen;
    }

    /** The charm whose mode decision is open, and the modes chosen so far: a recorded Forge seat answers it with
     *  the modes Forge's AI fixed while choosing the spell (getChosenList). */
    private volatile SpellAbility pendingModeSa = null;

    /** The ability whose mode is being asked (chooseModeForAbility), for the mode search (TargetSearch.pickMode). */
    SpellAbility modeContextNow() {
        return pendingModeSa;
    }
    private volatile List<AbilitySub> pendingModeChosen = null;


    private static List<GameEntity> currentTargets(SpellAbility sa) {
        final List<GameEntity> out = new ArrayList<>();
        try {
            if (sa.getTargets() != null) {
                for (GameObject go : sa.getTargets()) {
                    if (go instanceof GameEntity ge) {
                        out.add(ge);
                    }
                }
            }
        } catch (Throwable ignored) {
            Failures.fail("ExternalController.currentTargets", ignored);
            // an unreadable target list is an empty one
        }
        return out;
    }

    /**
     * Choose every target of one ability chain through our own target decisions: a bundled target (pendingForcedTarget)
     * is consumed by the first targeted link. False when a link could not be targeted (its old targets, if any, are
     * restored).
     */
    private boolean targetChain(SpellAbility head) {
        boolean ok = true;
        for (SpellAbility link = head; link != null; link = link.getSubAbility()) {
            if (!link.usesTargeting()) {
                continue;
            }
            if (link.isDividedAsYouChoose()) {
                // a divided allocation stays with Forge's own code (chooseTargetsFor hands it over)
                if (currentTargets(link).isEmpty()) {
                    link.setActivatingPlayer(getPlayer());
                    ok = chooseTargetsFor(link) && ok;
                }
                continue;
            }
            link.setActivatingPlayer(getPlayer());
            final List<GameEntity> before = currentTargets(link);
            link.resetTargets();
            final boolean r = chooseTargetsFor(link);
            if (AZ_TRACE_CAST && damageChainLink(link) != null) {
                System.out.println("  [chain-targets] " + link.getHostCard() + " link '" + link.getParam("NumDmg")
                        + "' -> " + currentTargets(link) + " ok=" + r + LogTag.where(getGame()));
            }
            if (!r) {
                link.resetTargets();
                for (GameEntity ge : before) {
                    link.getTargets().add(ge);
                }
                ok = ok && !before.isEmpty();
            }
        }
        return ok;
    }

    private boolean targetMode(AbilitySub mode) {
        try {
            return targetChain(mode);
        } catch (Throwable t) {
            Failures.fail("ExternalController.targetMode", t);
            return false;
        }
    }

    /** Does this ability or any sub-ability in its chain choose targets? */
    private static boolean chainUsesTargeting(SpellAbility sa) {
        for (SpellAbility cur = sa; cur != null; cur = cur.getSubAbility()) {
            if (cur.usesTargeting()) {
                return true;
            }
        }
        return false;
    }

    @Override
    public boolean playChosenSpellAbility(SpellAbility sa) {
        if (useForgeAiDelegate()) {
            final boolean okD = super.playChosenSpellAbility(sa);
            if (!okD && AZ_TRACE_CAST) {
                System.out.println("  [cast-failed] DELEGATE super returned false: " + sa
                        + " host=" + (sa == null ? "?" : sa.getHostCard()));
            }
            return okD;
        }
        boolean xFixedByTarget = false;
        if (sa != null && !sa.isLandAbility()) {
            sa.setActivatingPlayer(getPlayer());
            // *** DO NOT RE-TARGET AN ABILITY THAT IS ALREADY LEGALLY TARGETED. ***
            // setupTargets() re-runs target SELECTION, which on this path resolves through the
            // net's enumeration (pendingForcedTarget, a one-shot set by buildSpellOptions).
            // When the chooser was Forge's own AI -- every seat of the draft harness, which
            // decides through ForgeAiDecider rather than the forgeAiDelegate flag -- the
            // ability arrives with its targets ALREADY set by chooseSpellAbilityToPlay and
            // nothing has staged a forced target, so setupTargets() returned false and this
            // method refused the cast without ever calling super.
            //
            // *** THAT SILENTLY DISABLED COUNTERSPELLS. *** Every refused cast was a
            // counterspell (Cancel, Essence Scatter, Flashfreeze), each
            // fully legal with stack=1, cands=1, minTgts=1. Because the refusal changes no
            // game state, the AI re-proposed the same ability forever -- which is the priority
            // loop that made many games hit the timeout. The cost was not only speed:
            // Forge's AI could not cast a targeted counterspell AT ALL here, so every game
            // involving one was decided differently than the engine intended.
            // ONLY for an ability FORGE'S AI chose and targeted. On the NET path the target
            // arrives through the one-shot pendingForcedTarget, consumed INSIDE setupTargets;
            // skipping it there would drop the net's chosen target (an "up to one target"
            // spell is already "valid" with zero) and leave the staged target to leak into a
            // later targeting -- the executed action would differ from the recorded one.
            final boolean aiTargeted = sa == forgeAiTargeted && sa.isTargetNumberValid();
            forgeAiTargeted = null;
            // *** ANY LINK OF THE CHAIN, NOT JUST THE TOP. *** Harm's Way's spell is ChooseSource (no target)
            // with the target on its SubAbility; checking only sa.usesTargeting() skipped setupTargets, the
            // sub-ability was never targeted, MagicStack.add refused it ("Couldn't add to stack, failed to
            // target" with empty targets), nothing changed, and the net could re-pick it -- our pilot could
            // never cast Harm's Way. setupTargets walks the whole chain itself.
            // *** X BEFORE TARGETS WHEN THE TARGET FIXES X (XTargets). *** The target's legality reads X, so the X the
            // option was built for is written first; the target is then legal, and nothing below re-decides X.
            if (!aiTargeted) {
                xFixedByTarget = xDecision.fixedByTarget(sa);
            }
            if (chainUsesTargeting(sa) && !aiTargeted && !sa.setupTargets()) {
                if (AZ_TRACE_CAST) {
                    System.out.println("  [cast-failed] setupTargets()==false: " + sa
                            + " host=" + sa.getHostCard()
                            + " tgtsAlready=" + (sa.getTargets() == null
                                    ? "null" : String.valueOf(sa.getTargets().size())));
                }
                return false;
            }
        }
        if (!xDecision.decideAtCast(sa, xFixedByTarget)) {
            return false;        // the X >= 1 rule refused it
        }
        final boolean skipBefore = sa != null && sa.isSkip();
        if (sa != null && skipBefore) {
            // Forge never clears the mark, so a second failure of the same ability would be indistinguishable from
            // the first; cleared here, the mark after the call says whether THIS play failed.
            sa.setSkip(false);
        }
        final String poolBefore = AZ_TRACE_CAST ? poolText(player) + " sources:" + sourcesText(player) : null;
        if (AZ_TRACE_CAST && sa != null && XDecision.hasXCost(sa)) {
            System.out.println("  [xtrace] cast " + sa.getHostCard() + " X=" + sa.getXManaCostPaid() + " sa@"
                    + System.identityHashCode(sa));
        }
        // *** A CHOSEN CAST IS RE-PLANNED WHEN IT EXECUTES. *** A cast decided earlier (an ambush, a bound plan) can
        // reach here after the board moved -- combat took the life a Mana Confluence needed -- and Forge's payer, handed
        // a cost no plan pays, pays what it can and fails, the life already spent. Dropped here instead.
        if (sa != null && !sa.isLandAbility() && isLiveGameController() && !useForgeAiDelegate()
                && ManaPlans.hasPlan(sa, player) == Boolean.FALSE) {
            EXEC_NO_PLAN.incrementAndGet();
            Failures.fail("play.execNoPlan", "a chosen cast no plan pays when it executes: dropped");
            if (AZ_TRACE_CAST || EXEC_NO_PLAN.get() <= 30) {
                System.out.println("  [exec-noplan] dropped: " + sa + " host=" + sa.getHostCard() + LogTag.where(getGame()));
            }
            return false;
        }
        final boolean ok = super.playChosenSpellAbility(sa);
        if (sa != null && (!ok || sa.isSkip()) && isLiveGameController()) {
            PLAYS_FAILED.incrementAndGet();
            Failures.fail("play.failed", "an offered play its payment refused");
        }
        // Forge's AI controller returns true even when the play failed; the failure shows only as the skip mark.
        if ((!ok || sa != null && sa.isSkip()) && AZ_TRACE_CAST) {
            System.out.println("  [cast-failed] super returned false: " + sa
                    + " host=" + (sa == null ? "?" : sa.getHostCard()));
            if (CAST_FAIL_DUMPS.incrementAndGet() <= 20 && sa != null) {
                // What the option list believed against what payment found: the pool, every untapped mana source,
                // a fresh payability check, and Forge's skip mark.
                final String src = sourcesText(player);
                System.out.println("  [cast-failed] turn " + getGame().getPhaseHandler().getTurn() + " "
                        + getGame().getPhaseHandler().getPhase() + " skipBefore=" + skipBefore + " poolBefore=" + poolBefore
                        + " plan=" + payment.lastPlanNote + " pool=" + poolText(player) + " | sources:" + src + " | canPay now=" + LegalMoves.canPayCostSafely(sa, player)
                        + " skip=" + sa.isSkip()
                        + " cost=" + sa.getPayCosts() + " adjusted=" + adjustedText(sa));
            }
        }
        return ok;
    }

    /** The ability Forge's AI last chose and targeted for this seat; cleared once played. */
    private SpellAbility forgeAiTargeted;

    /**
     * Plays whose payment failed (Forge's skip mark or a false return). An option is offered only when it can be played,
     * so this MUST be 0: a failure is a legality or payability bug to fix, never something to withhold and retry.
     */
    static final java.util.concurrent.atomic.AtomicLong PLAYS_FAILED = new java.util.concurrent.atomic.AtomicLong();
    /** Strive spells whose next target was not offered because the raised cost could not be paid. */
    static final java.util.concurrent.atomic.AtomicLong STRIVE_TARGETS_WITHHELD = new java.util.concurrent.atomic.AtomicLong();

    private static final AtomicInteger CAST_FAIL_DUMPS = new AtomicInteger();

    static String adjustedText(SpellAbility sa) {
        try {
            return String.valueOf(forge.game.cost.CostAdjustment.adjust(sa.getPayCosts(), sa, false));
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.adjustedText", e);
            return "threw " + e;
        }
    }

    private static String poolText(Player p) {
        final forge.game.mana.ManaPool pool = p.getManaPool();
        final StringBuilder sb = new StringBuilder(String.valueOf(pool.totalMana())).append('{');
        for (forge.game.mana.Mana m : pool) {
            sb.append(m.toString()).append(m.getManaAbility() != null && m.getManaAbility().getSourceCard() != null
                    ? "@" + m.getManaAbility().getSourceCard().getName() : "")
                    .append(m.isRestricted() ? "(restricted)" : "").append(' ');
        }
        return sb.append('}').toString();
    }

    private static String sourcesText(Player p) {
        final StringBuilder src = new StringBuilder();
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.getManaAbilities().isEmpty()) {
                src.append(' ').append(c.getName()).append('#').append(c.getId())
                        .append(c.isTapped() ? "(T)" : "").append(c.isSick() ? "(sick)" : "");
            }
        }
        return src.toString();
    }

    /** -Daz.tracecast=1: say WHY a chosen ability was not actually played. */
    static final boolean AZ_TRACE_CAST = AzFlags.on("tracecast");

    public static boolean traceCast() {
        return AZ_TRACE_CAST;
    }

    /*
     * A divided-damage spell is offered as one candidate PER LEGAL TARGET, single target only, and
     * the whole amount is allocated to it.
     *
     * <p>POLICY, not a speed flag. Fireball got one candidate line with its target hidden and was
     * almost never cast; Volcanic Geyser, same decks and same cost shape but not divided, got a
     * line per target and behaved correctly. Restricting to one target is the user's call ("treat
     * Fireball as Blaze") and it is also what makes the fix safe: the
     * divided allocation has exactly one answer, so no sub-decision goes unanswered.
     */

    @Override
    public boolean chooseTargetsFor(SpellAbility sa) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseTargetsFor(sa);
            }
            // A divided effect's split is the judge's (DivisionSolver), with a bundled target in every split.
            if (sa != null && sa.isDividedAsYouChoose() && costSolverAgent() != null) {
                final Boolean r = DivisionSolver.choose(this, costSolverAgent(), sa, pendingForcedTarget);
                if (r != null) {
                    pendingForcedTarget = -1;
                    return r;
                }
            }
            // A divided spell still goes to Forge's AI UNLESS we bundled a target for it: with exactly
            // one target the "divide as you choose" sub-decision has a single answer (all of it), so
            // there is nothing left for the AI to own. Without this the bundled target would never be
            // consumed and the second guard would undo the first.
            if (sa != null && sa.isDividedAsYouChoose()
                    && pendingForcedTarget < 0) {
                return super.chooseTargetsFor(sa);
            }
            if (sa == null) {
                return false;
            }
            TargetRestrictions tr = sa.getTargetRestrictions();
            if (tr == null && !sa.usesTargeting()) {
                return true;
            }
            sa.setActivatingPlayer(getPlayer());
            // the combat solver valued this attack with its trigger aimed so (CombatSolver.optionTrig): that target
            if (stagedTriggerTarget(sa, tr)) {
                return true;
            }
            // Bundled target: this spell option already encoded which target to hit (see buildSpellOptions),
            // so auto-supply it instead of surfacing a separate target sub-decision. One-shot: consumed here.
            int forced = pendingForcedTarget;
            pendingForcedTarget = -1;
            // a damage chain's bundled target is its biggest link's: held past the links before it, applied at it
            final SpellAbility chainLink = sa.getHostCard() == null ? null : damageChainLink(sa);
            if (chainLink != null) {
                final int hostId = sa.getHostCard().getId();
                if (forced >= 0 && chainLink != sa) {
                    chainLinkTarget = new int[]{hostId, forced};
                    forced = -1;
                    CHAIN_LINK_HELD.incrementAndGet();
                } else if (chainLink == sa && forced < 0 && chainLinkTarget != null && chainLinkTarget[0] == hostId) {
                    forced = chainLinkTarget[1];
                    chainLinkTarget = null;
                    CHAIN_LINK_APPLIED.incrementAndGet();
                }
                if (AZ_TRACE_CAST) {
                    System.out.println("  [chain-link] " + sa.getHostCard() + " link '" + sa.getParam("NumDmg") + "' asks;"
                            + " biggest link here " + (chainLink == sa) + ", forced " + forced + ", held "
                            + (chainLinkTarget == null ? "none" : String.valueOf(chainLinkTarget[1])) + LogTag.where(getGame()));
                }
            }
            // *** min==0 MAKES isTargetNumberValid() TRUE WITH NO TARGETS. *** Fireball is TargetMin$ 0,
            // so gating the bundled target on !isTargetNumberValid() skipped it and the spell resolved
            // aimed at nothing -- the very state this exists to remove. We bundle exactly one target,
            // so the condition is simply "we chose one and have not applied it yet".
            if (forced >= 0 && tr != null && sa.getTargets().size() == 0) {
                for (GameEntity c : ExternalDecisionSupport.filterTargetCandidates(sa, tr)) {
                    if (targetKey(c) == forced) {
                        sa.getTargets().add(azOnStack(sa, tr, c));
                        // *** A DIVIDED SPELL NEEDS ITS ALLOCATION, NOT JUST ITS TARGET. *** Adding the
                        // target leaves getStillToDivide() > 0 and the cast incomplete -- an unanswered
                        // sub-decision, which is how this hangs a game. One target means one answer:
                        // all of it. Do this BEFORE isTargetNumberValid(), which accounts for the
                        // division.
                        if (sa.isDividedAsYouChoose()) {
                            sa.addDividedAllocation(c, sa.getStillToDivide());
                        }
                        break;
                    }
                }
                if (sa.isTargetNumberValid() && (sa.isDividedAsYouChoose() || singleTargetDivided(sa)
                        || sa.getTargets().size() >= sa.getMaxTargets())) {
                    return true;
                }
                // "Up to N": the bundled target is the first; the loop below offers the rest with "done". Or the
                // bundled target is no longer legal (shouldn't happen) and the loop chooses afresh.
            }
            int guard = 0;
            // to the MAXIMUM, not the minimum: "up to three target creatures" is a choice of how many, offered with
            // "done" once the minimum is met; stopping at a valid count chose for the player
            while ((!sa.isTargetNumberValid() || sa.getTargets().size() < sa.getMaxTargets()) && guard++ < 16
                    && !(singleTargetDivided(sa) && !sa.getTargets().isEmpty())) {
                if (tr == null) {
                    return true;
                }
                List<GameEntity> candidates = withoutHeldTarget(sa, ExternalDecisionSupport.filterTargetCandidates(sa, tr));
                candidates = targetRules(this, sa, candidates, TargetSearch.searches(this, sa));
                // *** A TARGET ALREADY CHOSEN IS NOT OFFERED AGAIN. *** One targeting instance
                // names each object once; adding a chosen one again is a no-op, and the net, which does not see what
                // it already chose, picked the same one at every round until the guard ran out, so "up to two" was
                // always one.
                if (!sa.getTargets().isEmpty() && !candidates.isEmpty()) {
                    final List<GameEntity> fresh = new ArrayList<>(candidates);
                    fresh.removeIf(c -> sa.getTargets().contains(c));
                    if (fresh.isEmpty()) {
                        if (sa.isMinTargetChosen()) {
                            break;
                        }
                        return false;
                    }
                    candidates = fresh;
                }
                // the pre-combat line valued this cast with these extra targets (CombatTricks.Sel.extraTargets): those
                if (stagedCastHost >= 0 && sa.getHostCard() != null && sa.getHostCard().getId() == stagedCastHost) {
                    if (stagedCastTargets.isEmpty()) {
                        stagedCastHost = -1;
                        if (sa.isMinTargetChosen()) {
                            break;                         // the line's targets are all chosen: done
                        }
                    } else {
                        final GameEntity t = RolloutController.entityOf(getGame(), stagedCastTargets.remove(0));
                        if (AZ_TRACE_CAST) {
                            System.out.println("  [staged-cast-target] " + sa.getHostCard() + " link '" + sa.getParam("NumDmg")
                                    + "' -> " + t + LogTag.where(getGame()));
                        }
                        if (t != null && candidates.contains(t)) {
                            sa.getTargets().add(t);
                            STAGED_CAST_TARGETS.incrementAndGet();
                            continue;
                        }
                        stagedCastHost = -1;               // no longer legal: decided as any other target
                        STAGED_CAST_MISSED.incrementAndGet();
                    }
                }
                if (candidates.isEmpty()) {
                    // *** A SPELL ON THE STACK IS A TARGET TOO. *** Forge's candidate list holds cards and players
                    // only, so a counterspell found none and every cast of one was abandoned at targeting: the
                    // policy picked Dissolve, the cast failed, and the opponent's spell resolved.
                    final SpellAbility onStack = azStackTarget(sa, tr);
                    if (onStack == null) {
                        // *** "UP TO N" WITH NOTHING LEFT TO CHOOSE IS DONE, NOT FAILED. *** (Fiery Annihilation: "exile
                        // up to one target Equipment attached to that creature" -- with none attached, that link has no
                        // candidate.) Its minimum is met, so the targeting is complete; failing here abandoned the whole
                        // cast, and the policy picked it again at the same priority, turn after turn.
                        if (sa.isTargetNumberValid()) {
                            UPTO_EMPTY_DONE.incrementAndGet();
                            break;
                        }
                        return false;
                    }
                    sa.getTargets().add(onStack);
                    continue;
                }
                // *** STRIVE: EVERY TARGET PAST THE FIRST RAISES THE SPELL'S COST. *** Legality priced the spell before
                // any target was on it, so offering every candidate up to the maximum let the policy aim it at more
                // creatures than it could pay for, and the payment then failed with its mana spent. Forge's own AI
                // re-checks the cost after each strive target; so does this. The raise depends only on how many targets
                // there are, so one tentative target answers for every candidate.
                if (!sa.getTargets().isEmpty() && sa.isSpell() && sa.getHostCard() != null
                        && sa.getHostCard().hasKeyword(forge.game.keyword.Keyword.STRIVE)) {
                    final GameEntity probe = candidates.get(0);
                    sa.getTargets().add(probe);
                    final boolean affordable;
                    try {
                        affordable = LegalMoves.canPayCostSafely(sa, getPlayer());
                    } finally {
                        sa.getTargets().remove(probe);
                    }
                    if (!affordable) {
                        STRIVE_TARGETS_WITHHELD.incrementAndGet();
                        if (sa.isMinTargetChosen()) {
                            break;
                        }
                        return false;
                    }
                }
                List<ExternalDecisionOption> moveOptions = new ArrayList<>();
                if (sa.isMinTargetChosen()) {
                    moveOptions.add(ExternalDecisionOption.pass("done"));
                }
                for (int i = 0; i < candidates.size(); i++) {
                    moveOptions.add(ExternalDecisionSupport.entityOption(i + 1, candidates.get(i), "target", getPlayer()));
                }
                String host = sa.getHostCard() == null ? "spell" : sa.getHostCard().getName();
                String prompt = "Choose target for " + host
                        + " (" + sa.getTargets().size() + "/" + sa.getMinTargets() + "-" + sa.getMaxTargets() + ")";
                // the ability being aimed and the candidates by option, for the one-ply target search (TargetSearch)
                targetingSa = sa;
                targetingCands = candidates;
                int moveId;
                try {
                    moveId = waitForChoice("target", prompt, moveOptions);
                } finally {
                    targetingSa = null;
                    targetingCands = null;
                }
                if (moveId <= 0) {
                    if (sa.isMinTargetChosen()) {
                        break;
                    }
                    return false;
                }
                int idx = moveId - 1;
                if (idx < 0 || idx >= candidates.size()) {
                    continue;
                }
                sa.getTargets().add(azOnStack(sa, tr, candidates.get(idx)));
            }
            return sa.isTargetNumberValid();
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /** Opening sevens the land rule mulliganed (see azMulliganKeepHand). */
    static final boolean LAND_RULE = Pilot.flag("landrule");
    static final java.util.concurrent.atomic.AtomicLong MULL_LAND_RULE = new java.util.concurrent.atomic.AtomicLong();

    /**
     * The spell or ability on the stack this spell targets: the TOPMOST one an opponent controls that it may legally
     * target, or null. The topmost, because a counterspell is cast in response to the spell just put there, and with
     * one spell on the stack -- nearly always -- there is no choice at all. Never our own: a counterspell aimed at our
     * own spell is not what the policy chose when it chose to counter.
     */
    static SpellAbility azStackTarget(SpellAbility sa, TargetRestrictions tr) {
        if (tr.getZone() == null || !tr.getZone().contains(ZoneType.Stack) || sa.getHostCard() == null) {
            return null;
        }
        final Player me = sa.getActivatingPlayer();
        for (forge.game.spellability.SpellAbilityStackInstance si : sa.getHostCard().getGame().getStack()) {
            final SpellAbility t = si.getSpellAbility();
            if (t == null || t == sa || t.getActivatingPlayer() == null || t.getActivatingPlayer().equals(me)) {
                continue;
            }
            if (sa.getTargets().contains(t)) {
                continue;
            }
            if (sa.canTargetSpellAbility(t)) {
                return t;
            }
        }
        return null;
    }

    /**
     * *** A SPELL ON THE STACK IS TARGETED AS THE SPELL, NOT AS ITS CARD. *** Forge's candidate list for a spell that may
     * target the stack holds the CARDS there (Disdainful Stroke's "spell with mana value 4 or greater" matches the Stoke
     * the Flames card in the stack zone). Aimed at the card, a counterspell resolves countering nothing and the spell it
     * was cast at resolves anyway; aimed at the card's spell on the stack, it counters it, which is what Forge's own AI
     * does. Anything else is returned as it is.
     */
    static forge.game.GameObject azOnStack(SpellAbility sa, TargetRestrictions tr, GameEntity c) {
        if (!(c instanceof Card card) || tr == null || tr.getZone() == null
                || !tr.getZone().contains(ZoneType.Stack) || !card.isInZone(ZoneType.Stack)) {
            return c;
        }
        for (forge.game.spellability.SpellAbilityStackInstance si : card.getGame().getStack()) {
            final SpellAbility t = si.getSpellAbility();
            if (t != null && t != sa && t.getHostCard() != null && t.getHostCard().equals(card) && !sa.getTargets().contains(t)
                    && sa.canTargetSpellAbility(t)) {
                STACK_CARD_RETARGETED.incrementAndGet();
                return t;
            }
        }
        return c;
    }

    static final java.util.concurrent.atomic.AtomicLong STACK_CARD_RETARGETED = new java.util.concurrent.atomic.AtomicLong();

    /** Forge's section headers in a choice list ("--PERMANENTS:--"): placeholder cards, never a choice. */
    static boolean azIsDivider(Object o) {
        return o instanceof Card && ((Card) o).getName() != null && ((Card) o).getName().startsWith("--");
    }

    /**
     * *** A REQUIRED SINGLE CHOICE RETURNS A REAL OPTION. *** ChooseSourceEffect asks again until the answer is a real
     * source, and Forge's AI answers null when it sees nothing worth choosing (Pay No Heed with nothing attacking):
     * the game thread then spins forever. When the answer is null or a section header and a real option exists, the
     * first real option is taken instead.
     */
    static <T extends GameEntity> T azRealChoice(FCollectionView<T> options, T picked, boolean isOptional) {
        if (options == null || (picked != null && !azIsDivider(picked)) || (picked == null && isOptional)) {
            return picked;
        }
        for (T o : options) {
            if (o != null && !azIsDivider(o)) {
                return o;
            }
        }
        return picked;
    }

    private <T extends GameEntity> T chooseSingleEntityForEffectOurs(
            FCollectionView<T> options,
            DelayedReveal reveal,
            SpellAbility sa,
            String title,
            boolean isOptional,
            Player dividePayingPlayer,
            Map<String, Object> params
    ) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return azRealChoice(options, super.chooseSingleEntityForEffect(
                        options, reveal, sa, title, isOptional, dividePayingPlayer, params), isOptional);
            }
            if (options == null || options.isEmpty()) {
                return null;
            }
            // the net chooses among real options only: a section header is not one
            boolean anyDivider = false;
            for (T o : options) {
                anyDivider |= azIsDivider(o);
            }
            if (anyDivider) {
                final forge.util.collect.FCollection<T> real = new forge.util.collect.FCollection<>();
                for (T o : options) {
                    if (!azIsDivider(o)) {
                        real.add(o);
                    }
                }
                if (!real.isEmpty()) {
                    options = real;
                }
            }
            // *** A PLAYER CHOSEN FOR A CURSE IS AN OPPONENT. *** Stuffy Doll's "choose a player" (Forge's script: AILogic
            // Curse) chosen as us burns us; the policy rated the two players the same and the tie went to us
            if (sa != null && sa.getApi() == forge.game.ability.ApiType.ChoosePlayer && getPlayer() != null) {
                final boolean curse = "Curse".equals(sa.getParam("AILogic"));
                final forge.util.collect.FCollection<T> keep = new forge.util.collect.FCollection<>();
                for (T o : options) {
                    if (!(o instanceof Player pl) || curse != pl.equals(getPlayer())) {
                        keep.add(o);
                    }
                }
                if (curse && !keep.isEmpty()) {
                    options = keep;
                }
            }
            List<T> chosen = chooseFromEntities(
                    options,
                    1,
                    1,
                    title == null ? "Choose target" : title,
                    isOptional,
                    "target"
            );
            return chosen.isEmpty() ? null : chosen.get(0);
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private <T extends GameEntity> List<T> chooseEntitiesForEffectOurs(
            FCollectionView<T> options,
            int min,
            int max,
            DelayedReveal reveal,
            SpellAbility sa,
            String title,
            Player dividePayingPlayer,
            Map<String, Object> params
    ) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseEntitiesForEffect(
                        options, min, max, reveal, sa, title, dividePayingPlayer, params);
            }
            if (options == null || options.isEmpty()) {
                return Collections.emptyList();
            }
            // Forge's Dig asks HERE (with a delayed reveal), not through chooseCardsForEffect
            if (sa != null && sa.getApi() == forge.game.ability.ApiType.Dig) {
                final CardCollection cards = new CardCollection();
                for (T o : options) {
                    if (!(o instanceof Card)) {
                        cards.clear();
                        break;
                    }
                    cards.add((Card) o);
                }
                final List<Card> dug = cards.isEmpty() ? null : digBySolver(cards, sa, min, max);
                if (dug != null) {
                    @SuppressWarnings("unchecked")
                    final List<T> out = (List<T>) (List<?>) new ArrayList<>(dug);
                    return out;
                }
            }
            return chooseFromEntities(
                    options,
                    min,
                    max,
                    title == null ? "Choose targets" : title,
                    min == 0,
                    "target"
            );
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private CardCollectionView chooseCardsForEffectOurs(
            CardCollectionView options,
            SpellAbility sa,
            String title,
            int min,
            int max,
            boolean reveal,
            Map<String, Object> params
    ) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseCardsForEffect(options, sa, title, min, max, reveal, params);
            }
            if (options == null || options.isEmpty()) {
                return new CardCollection();
            }
            // an opponent's two piles we separate (Sphinx of Uthuun): the split whose better pile is worst for them
            if (sa != null && sa.getApi() == forge.game.ability.ApiType.TwoPiles && sa.getActivatingPlayer() != null
                    && !getPlayer().equals(sa.getActivatingPlayer()) && solverAgent() != null) {
                final Player chooser = sa.getActivatingPlayer();
                final List<Card> pile1 = HandSolver.separatePiles(solverAgent(), getGame(), chooser, seatOf(chooser),
                        new ArrayList<>(options));
                if (pile1 != null) {
                    return new CardCollection(pile1);
                }
            }
            // our own two piles an opponent chooses between, the chosen pile into our hand (Curator of Destinies, Steam
            // Augury). Only when the chosen pile goes to Hand whole: the split is valued as our hand plus each pile, which
            // says nothing of a pile returned to the battlefield (Death or Glory) or one we pick a card from (Truth or Tale)
            if (sa != null && sa.getApi() == forge.game.ability.ApiType.TwoPiles
                    && getPlayer().equals(sa.getActivatingPlayer())
                    && "Opponent".equals(sa.getParamOrDefault("Chooser", "You")) && chosenPileToHand(sa)
                    && solverAgent() != null) {
                final List<Card> down = splitOurPiles(sa, title, new ArrayList<>(options));
                if (down != null) {
                    return new CardCollection(down);
                }
            }
            final List<Card> dug = digBySolver(options, sa, min, max);
            if (dug != null) {
                return new CardCollection(dug);
            }
            List<Card> remaining = new ArrayList<>();
            for (Card card : options) {
                remaining.add(card);
            }
            CardCollection chosen = new CardCollection();
            Set<Integer> pickedIds = new HashSet<>();
            while (chosen.size() < max && !remaining.isEmpty()) {
                List<ExternalDecisionOption> moveOptions = new ArrayList<>();
                if (chosen.size() >= min) {
                    moveOptions.add(ExternalDecisionOption.pass("done"));
                }
                for (int i = 0; i < remaining.size(); i++) {
                    moveOptions.add(ExternalDecisionSupport.cardOption(i + 1, remaining.get(i), "card", getPlayer()));
                }
                String prompt = (title == null ? "Choose cards" : title) + " (" + chosen.size() + "/" + min + "-" + max + ")";
                final CardChoice prevChoice = cardChoice;
                final CardChoice cc = resolutionChoice("cards", remaining, min, max);
                if (cc != null) {
                    cc.chosen().addAll(chosen);
                }
                cardChoice = cc;
                final int moveId;
                try {
                    moveId = waitForChoice("cards", prompt, moveOptions);
                } finally {
                    cardChoice = prevChoice;
                }
                if (moveId <= 0) {
                    if (chosen.size() >= min) {
                        break;
                    }
                    return new CardCollection();
                }
                int idx = moveId - 1;
                if (idx < 0 || idx >= remaining.size()) {
                    continue;
                }
                Card picked = remaining.get(idx);
                chosen.add(picked);
                pickedIds.add(picked.getId());
                remaining.removeIf(c -> pickedIds.contains(c.getId()));
            }
            return chosen.size() >= min ? chosen : new CardCollection();
        } finally {
            choiceContext = ctxPrev;
        }
    }

    @Override
    public CardCollection chooseCardsToDiscardFrom(Player player, SpellAbility sa, CardCollection cards, int min, int max) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            // *** THE MISSING GUARD -- the other overrides have it and these did not. ***
            // Forge's AI asks this while DECIDING WHAT TO CAST, not only when a discard happens: it
            // prices a discard cost, and it asks which of the opponent's cards it would strip. Without
            // the guard every such hypothetical was recorded as a real decision: almost none of the
            // recorded discard groups reduced anyone's hand; they sat at an early main phase with an
            // untouched hand, full life, and owned_by_decider=False -- the AI reasoning about the
            // OPPONENT's cards.
            // While Forge is deciding, be a plain super call: answer it, record nothing.
            if (useForgeAiDelegate()) {
                return new CardCollection(super.chooseCardsToDiscardFrom(player, sa, cards, min, max));
            }
            final List<Card> viaSolver = discardBySolver(player, cards, min, max);
            if (viaSolver != null) {
                return new CardCollection(viaSolver);
            }
            if (forgeSeatSub() && !delegatingCardChoice) {
                return forgeAnswered(() -> {
                            delegatingCardChoice = true;
                            try {
                                return new CardCollection(super.chooseCardsToDiscardFrom(player, sa,
                                        new CardCollection(cards), min, max));
                            } finally {
                                delegatingCardChoice = false;
                            }
                        },
                        () -> new CardCollection(chooseCardsFromCollection(cards, min, max, "Choose cards to discard",
                                "discard")));
            }
            return new CardCollection(chooseCardsFromCollection(cards, min, max, "Choose cards to discard", "discard"));
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /**
     * HandSolver's discard (cmd "solverdiscard"): the value net's best post-discard state, or null
     * for the ordinary path. Only this seat's OWN hand -- an effect that makes us choose from an
     * opponent's hand is not a hand the encoder can see.
     */
    private List<Card> discardBySolver(Player who, Iterable<Card> cards, int min, int max) {
        if (!HandSolver.wantsDiscard(seatIndex()) || !isLiveGameController()
                || who != getPlayer() || isForgeAiSession()) {        // a Forge-AI seat discards as Forge
            return null;
        }
        final NetAgent agent = solverAgent();
        if (agent == null) {
            return null;
        }
        final CardCollectionView inHand = getPlayer().getCardsIn(forge.game.zone.ZoneType.Hand);
        final List<Card> opts = new java.util.ArrayList<>();
        for (Card c : cards) {
            if (!inHand.contains(c)) {
                return null;
            }
            opts.add(c);
        }
        return HandSolver.chooseDiscard(agent, getGame(), getPlayer(), seatIndex(), opts, min, max);
    }

    @Override
    public CardCollection chooseCardsToDiscardToMaximumHandSize(int numDiscard) {
        CardCollection hand = new CardCollection(getPlayer().getCardsIn(forge.game.zone.ZoneType.Hand));
        // *** THE ARGUMENT IS HOW MANY TO DISCARD, NOT THE HAND SIZE TO KEEP. *** PhaseHandler's cleanup passes
        // hand size minus maximum. Read as a hand size, an eight-card hand at cleanup discarded seven.
        int toDiscard = Math.min(numDiscard, hand.size());
        if (toDiscard <= 0) {
            return new CardCollection();
        }
        // Same guard as chooseCardsToDiscardFrom above, for the same reason. The real cleanup
        // discard is NOT lost by this: it happens outside any delegation, so the flag is false and
        // the recording path below still runs. Verified in the corpus: every recorded cleanup group
        // is real, each one shrinking the hand.
        if (useForgeAiDelegate()) {
            return new CardCollection(super.chooseCardsToDiscardToMaximumHandSize(numDiscard));
        }
        final List<Card> viaSolver = discardBySolver(getPlayer(), hand, toDiscard, toDiscard);
        if (viaSolver != null) {
            return new CardCollection(viaSolver);
        }
        if (forgeSeatSub() && !delegatingCardChoice) {
            final int nd = toDiscard;
            return forgeAnswered(() -> {
                        delegatingCardChoice = true;
                        try {
                            return new CardCollection(super.chooseCardsToDiscardToMaximumHandSize(numDiscard));
                        } finally {
                            delegatingCardChoice = false;
                        }
                    },
                    () -> new CardCollection(chooseCardsFromCollection(hand, nd, nd, "Discard to hand size", "discard")));
        }
        return new CardCollection(chooseCardsFromCollection(hand, toDiscard, toDiscard, "Discard to hand size", "discard"));
    }

    private byte chooseColorOurs(String title, SpellAbility sa, ColorSet colors) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseColor(title, sa, colors);
            }
            final byte staged = takeStagedColour(sa);
            if (staged != 0 && colors != null && colors.hasAnyColor(staged)) {
                return staged;                             // the colour the search that planned this cast valued
            }
            if (colors == null || colors.isColorless()) {
                return 0;
            }
            // ColorSet is Iterable<MagicColor.Color> as of Forge 2.0.14 (it used to yield the raw byte
            // masks this method returns), so map back through getColormask().
            List<Byte> colorList = new ArrayList<>();
            for (forge.card.MagicColor.Color color : colors) {
                colorList.add(color.getColorMask());
            }
            if (colorList.isEmpty()) {
                return 0;
            }
            List<ExternalDecisionOption> moveOptions = new ArrayList<>();
            for (int i = 0; i < colorList.size(); i++) {
                byte color = colorList.get(i);
                // The mask is NOT an entity id: as one it named whichever card happened to have that id.
                final ExternalDecisionOption co = new ExternalDecisionOption(i + 1, colorName(color), "color", -1, "", false);
                co.colorMask = color;
                moveOptions.add(co);
            }
            int moveId = waitForChoice("color", title == null ? "Choose a color" : title, moveOptions);
            if (moveId <= 0) {
                return colorList.get(0);
            }
            int idx = moveId - 1;
            return idx >= 0 && idx < colorList.size() ? colorList.get(idx) : colorList.get(0);
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /**
     * Forge 2.0.14 moved this from List&lt;String&gt; to ColorSet on both ends. The external move
     * ids stay positional over the ORDERED colour list so a recorded line replays identically.
     */
    private ColorSet chooseColorsOurs(String title, SpellAbility sa, int min, int max, ColorSet options) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseColors(title, sa, min, max, options);
            }
            final byte staged = min <= 1 && max >= 1 ? takeStagedColour(sa) : 0;
            if (staged != 0 && options != null && options.hasAnyColor(staged)) {
                return ColorSet.fromMask(staged);          // the colour the search that planned this cast valued
            }
            if (options == null || options.isColorless()) {
                return ColorSet.C;   // the colorless member; ColorSet is an enum in Forge 2.0.14
            }
            List<forge.card.MagicColor.Color> remaining = new ArrayList<>(options.getOrderedColors());
            List<forge.card.MagicColor.Color> chosen = new ArrayList<>();
            while (chosen.size() < max && !remaining.isEmpty()) {
                List<ExternalDecisionOption> moveOptions = new ArrayList<>();
                if (chosen.size() >= min) {
                    moveOptions.add(ExternalDecisionOption.pass("done"));
                }
                for (int i = 0; i < remaining.size(); i++) {
                    final ExternalDecisionOption co = new ExternalDecisionOption(
                            i + 1, remaining.get(i).getName(), "color", -1, "", false);
                    co.colorMask = remaining.get(i).getColorMask();
                    moveOptions.add(co);
                }
                int moveId = waitForChoice("colors", title == null ? "Choose colors" : title, moveOptions);
                if (moveId <= 0) {
                    if (chosen.size() >= min) {
                        break;
                    }
                    return super.chooseColors(title, sa, min, max, options);
                }
                int idx = moveId - 1;
                if (idx < 0 || idx >= remaining.size()) {
                    continue;
                }
                chosen.add(remaining.remove(idx));
            }
            return chosen.size() >= min
                    ? ColorSet.fromEnums(chosen)
                    : super.chooseColors(title, sa, min, max, options);
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private String chooseSomeTypeOurs(String kind, SpellAbility sa, java.util.Collection<String> validTypes, boolean isOptional) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseSomeType(kind, sa, validTypes, isOptional);
            }
            if (validTypes == null || validTypes.isEmpty()) {
                return null;
            }
            List<String> types = new ArrayList<>(validTypes);
            if ("Creature".equalsIgnoreCase(kind)) {
                // the types of our creatures in play, among which the judge picks on copies (TargetSearch.pickType);
                // with none in play, our deck's most common type, which nothing on the board can tell apart
                final List<String> inPlay = creatureTypesInPlay(types);
                if (inPlay.isEmpty()) {
                    final String common = forge.ai.ComputerUtilCard.getMostProminentType(getPlayer().getAllCards(), types);
                    if (common != null && types.contains(common)) {
                        TYPE_BY_DECK.incrementAndGet();
                        if (TargetSearch.LINES.incrementAndGet() <= 40) {
                            System.out.printf("TYPESEARCH turn %d: %s -> %s (no creature of ours in play: our deck's"
                                    + " most common)%n", getGame().getPhaseHandler().getTurn(),
                                    sa == null || sa.getHostCard() == null ? "?" : sa.getHostCard().getName(), common);
                        }
                        return common;
                    }
                    types = ownCreatureTypes(types);
                } else {
                    types = inPlay;
                }
            } else if ("Creature".equalsIgnoreCase(kind)) {
                types = ownCreatureTypes(types);
            }
            List<ExternalDecisionOption> moveOptions = new ArrayList<>();
            if (isOptional) {
                moveOptions.add(ExternalDecisionOption.pass("skip"));
            }
            for (int i = 0; i < types.size(); i++) {
                moveOptions.add(new ExternalDecisionOption(i + 1, types.get(i), "type", -1, "", false));
            }
            int moveId = waitForChoice("type", kind == null ? "Choose type" : kind, moveOptions);
            if (moveId <= 0) {
                return isOptional ? null : types.get(0);
            }
            int idx = moveId - 1;
            return idx >= 0 && idx < types.size() ? types.get(idx) : types.get(0);
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /**
     * The valid creature types our own cards carry, in Forge's order; all of them when none do. Forge offers every
     * creature type in the game, and each is a candidate the net scores: a choice among hundreds of names that no
     * card we play has pads its whole training batch to that width and buries the few types that matter.
     * HAZARD: a card that wants the OPPONENT's type (Engineered Plague, tribal hosers) is offered only ours. No card
     * in the sets played asks that; a set that does (Onslaught, Lorwyn) needs the opponent's visible types added.
     */
    /** Creature types chosen as our deck's most common, with no creature of ours in play. */
    static final java.util.concurrent.atomic.AtomicLong TYPE_BY_DECK = new java.util.concurrent.atomic.AtomicLong();

    /** The valid creature types our creatures on the battlefield carry, in Forge's order; empty when none do. */
    private List<String> creatureTypesInPlay(List<String> valid) {
        final java.util.Set<String> ours = new java.util.HashSet<>();
        for (forge.game.card.Card c : getPlayer().getCreaturesInPlay()) {
            ours.addAll(c.getType().getCreatureTypes());
        }
        final List<String> kept = new ArrayList<>();
        for (String t : valid) {
            if (ours.contains(t)) {
                kept.add(t);
            }
        }
        return kept;
    }

    private List<String> ownCreatureTypes(List<String> valid) {
        java.util.Set<String> ours = new java.util.HashSet<>();
        for (forge.game.card.Card c : getPlayer().getAllCards()) {
            if (c.isCreature()) {
                ours.addAll(c.getType().getCreatureTypes());
            }
        }
        List<String> kept = new ArrayList<>();
        for (String t : valid) {
            if (ours.contains(t)) {
                kept.add(t);
            }
        }
        return kept.isEmpty() ? valid : kept;
    }

    private SpellAbility chooseSingleSpellForEffectOurs(
            List<SpellAbility> options,
            SpellAbility sa,
            String title,
            Map<String, Object> params
    ) {
        if (useForgeAiDelegate()) {
            return super.chooseSingleSpellForEffect(options, sa, title, params);
        }
        if (options == null || options.isEmpty()) {
            return null;
        }
        // a generic choice an effect asks while it resolves: each answer named by its own text (the host and cost alone
        // made Liliana of the Dark Realms' +X/+X and -X/-X the same option), and the choice held for the search
        final boolean generic = sa != null && sa.getApi() == forge.game.ability.ApiType.GenericChoice;
        List<ExternalDecisionOption> moveOptions = new ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            SpellAbility opt = options.get(i);
            final String own = opt.getDescription();
            final ExternalDecisionOption so = new ExternalDecisionOption(
                    i + 1,
                    ExternalDecisionSupport.describeSpell(opt) + (generic && own != null && !own.isEmpty() ? ": " + own : ""),
                    "spell_choice",
                    opt.getHostCard() == null ? -1 : opt.getHostCard().getId(),
                    opt.getHostCard() == null ? "" : opt.getHostCard().getName(),
                    false
            );
            so.contextAbility = opt;
            moveOptions.add(so);
        }
        final SpellAbility askPrev = spellChoiceSa;
        final List<SpellAbility> answersPrev = spellChoiceAnswers;
        spellChoiceSa = generic ? sa : null;
        spellChoiceAnswers = generic ? List.copyOf(options) : null;
        final int moveId;
        try {
            moveId = waitForChoice("spell_choice", title == null ? "Choose spell" : title, moveOptions);
        } finally {
            spellChoiceSa = askPrev;
            spellChoiceAnswers = answersPrev;
        }
        if (moveId <= 0) {
            return null;
        }
        int idx = moveId - 1;
        return idx >= 0 && idx < options.size() ? options.get(idx) : null;
    }

    /** While our answer to a generic choice is asked (chooseSingleSpellForEffect): the effect asking, and its answers in
     *  option order (option moveId i+1 is answer i); null otherwise. TargetSearch.pickSpellChoice reads them. */
    private SpellAbility spellChoiceSa;
    private List<SpellAbility> spellChoiceAnswers;

    SpellAbility spellChoiceNow() {
        return spellChoiceSa;
    }

    List<SpellAbility> spellChoiceAnswersNow() {
        return spellChoiceAnswers;
    }

    private boolean confirmActionOurs(
            SpellAbility sa,
            PlayerActionConfirmMode mode,
            String question,
            List<String> options,
            Card card,
            Map<String, Object> params
    ) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.confirmAction(sa, mode, question, options, card, params);
            }
            // the card asking: the ability's host (a tribute's creature, a "may" effect's source), else the card Forge names
            final Card source = hostOf(sa) != null ? hostOf(sa) : card;
            int moveId = waitForChoice("confirm", question == null ? "Confirm?" : question, yesNoFrom(source));
            return moveId > 0;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /**
     * An announced X is Forge's, ALLOW-LISTED and counted. On our cast path X is the option's (XDecision.xOf, staged at
     * the pick) or decided at the cast (XDecision.decide), so this announcement is reached only by Forge's own paths; a
     * count here is a choice Forge made on our seat.
     */
    @Override
    public Integer announceRequirements(SpellAbility sa, int min, int max, String announce) {
        if (useForgeAiDelegate()) {
            return super.announceRequirements(sa, min, max, announce);
        }
        forgeChose("announceRequirements");
        return super.announceRequirements(sa, min, max, announce);
    }

    @Override
    public int chooseNumber(SpellAbility sa, String title, int min, int max) {
        return chooseNumberRange(sa, title, min, max);
    }

    @Override
    public int chooseNumber(SpellAbility sa, String title, int min, int max, Map<String, Object> params) {
        return chooseNumberRange(sa, title, min, max);
    }

    /** A number from a LIST of values, not a range: the net's number decision over exactly those values. */
    @Override
    public int chooseNumber(SpellAbility sa, String title, List<Integer> values, Player relatedPlayer) {
        if (!netSeat() || values == null || values.size() <= 1) {
            return super.chooseNumber(sa, title, values, relatedPlayer);
        }
        final List<ExternalDecisionOption> moveOptions = new ArrayList<>();
        for (int i = 0; i < values.size(); i++) {
            moveOptions.add(new ExternalDecisionOption(i + 1, String.valueOf(values.get(i)), "number", values.get(i), "",
                    false));
        }
        final int moveId = waitForChoice("number", title == null ? "Choose a number" : title, moveOptions);
        return moveId <= 0 || moveId > values.size() ? values.get(0) : values.get(moveId - 1);
    }

    private boolean chooseBinaryOurs(SpellAbility sa, String title, PlayerController.BinaryChoiceType kind, Boolean defaultChoice) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseBinary(sa, title, kind, defaultChoice);
            }
            List<ExternalDecisionOption> moveOptions = List.of(
                    ExternalDecisionOption.pass("no"),
                    new ExternalDecisionOption(1, "yes", "binary", -1, "", false)
            );
            int moveId = waitForChoice("binary", title == null ? "Choose yes or no" : title, moveOptions);
            if (moveId < 0) {
                return defaultChoice != null && defaultChoice;
            }
            return moveId > 0;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    // ---------------------------------------------------------------------------------------
    // Decisions that used to fall through to Forge's own AI heuristic.
    //
    // PlayerController has 106 abstract decision points; this controller overrides ~45, and
    // everything else was silently answered by PlayerControllerAi. Most of the remainder cannot
    // occur in the current pool (dice, contraptions, sprockets, planechase, ante), but these can,
    // and each is a real choice rather than a forced one. Every override follows the same shape:
    // build options, ask, and fall back to super on an unusable answer.
    // ---------------------------------------------------------------------------------------

    /**
     * Forge's own loop (PlayerControllerAi.orderAndPlaySimultaneousSa) with one difference: a trigger's targets are
     * chosen through our target decisions (prepareTrigger). Order and copies stay Forge's.
     */
    @Override
    public void orderAndPlaySimultaneousSa(List<SpellAbility> activePlayerSAs) {
        if (useForgeAiDelegate()) {
            super.orderAndPlaySimultaneousSa(activePlayerSAs);
            return;
        }
        for (final SpellAbility sa : orderSimultaneousSa(activePlayerSAs)) {
            if (sa.isTrigger() && !sa.isCopied()) {
                if (prepareTrigger(sa.getHostCard(), sa, true)) {
                    forge.ai.ComputerUtil.playStack(sa, getPlayer(), getGame());
                }
            } else {
                super.orderAndPlaySimultaneousSa(new ArrayList<>(List.of(sa)));
            }
        }
    }

    @Override
    public boolean playTrigger(Card host, forge.game.trigger.WrappedAbility wrapperAbility, boolean isMandatory) {
        if (useForgeAiDelegate()) {
            return super.playTrigger(host, wrapperAbility, isMandatory);
        }
        if (prepareTrigger(host, wrapperAbility, isMandatory)) {
            return forge.ai.ComputerUtil.playNoStack(wrapperAbility.getActivatingPlayer(), wrapperAbility, getGame(),
                    true);
        }
        return false;
    }

    /**
     * PlayerControllerAi.prepareSingleSa (private there), except that a targeted trigger's targets are OURS: the net
     * seat decides them, and a recorded Forge seat's choice (Forge's AI sets them first) is replayed as rows. A
     * trigger that cannot be targeted is removed, as the rules remove it.
     */
    private boolean prepareTrigger(Card host, SpellAbility sa, boolean isMandatory) {
        if (sa.getApi() == forge.game.ability.ApiType.Charm) {
            // the modes, and their targets, through chooseModeForAbility
            if (!forge.game.ability.effects.CharmEffect.makeChoices(sa)) {
                return false;
            }
            if (!sa.hasParam("Random")) {
                return true;
            }
            sa = sa.getSubAbility();
        }
        if (sa.hasParam("TargetingPlayer")) {
            final Player targetingPlayer = forge.game.ability.AbilityUtils.getDefinedPlayers(host,
                    sa.getParam("TargetingPlayer"), sa).get(0);
            sa.setTargetingPlayer(targetingPlayer);
            return targetingPlayer.getController().chooseTargetsFor(sa);
        }
        if (!chainUsesTargeting(sa) || isForgeAiSession()) {
            return getAi().doTrigger(sa, isMandatory);
        }
        pendingForcedTarget = -1;              // a spell's bundled target is never a trigger's
        TRIGGER_TARGETS_OURS.incrementAndGet();
        return targetChain(sa);
    }

    /** The targets {@code sa}'s chain holds, every one of them self-harm for the link that aims it; false with none. */
    private boolean everyTargetSelfHarm(SpellAbility sa) {
        boolean any = false;
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getTargets() == null) {
                continue;
            }
            for (GameEntity t : x.getTargets().getTargetEntities()) {
                final int rule = selfHarmRule(x, t);
                if (rule == 0 || (rule != 2 && heldByOpponent(t, getPlayer()))) {
                    return false;                  // a held creature of ours is the search's target, not self-harm
                }
                any = true;
            }
        }
        return any;
    }

    /** The combat solver's answers to this attack's optional paid triggers, by card id (CombatSolver.optionPays). */
    private java.util.Map<Integer, Boolean> stagedAttackTriggers = null;
    static final java.util.concurrent.atomic.AtomicLong STAGED_ATTACK_TRIGGERS = new java.util.concurrent.atomic.AtomicLong();

    static final java.util.concurrent.atomic.AtomicLong BLOCK_FALLBACK_DUMPS = new java.util.concurrent.atomic.AtomicLong();

    /** A pre-combat line's X for its multi-target cast (XDecision.stageLineX). */
    void stageLineX(int hostId, int x) {
        xDecision.stageLineX(hostId, x);
    }

    static final java.util.concurrent.atomic.AtomicLong STAGED_ATTACK_SACRIFICES = new java.util.concurrent.atomic.AtomicLong();

    /**
     * *** THE FODDER THE SEARCH VALUED IS THE FODDER THE LIVE COST TAKES. *** The declared option's sacrifices to its
     * attack triggers (CombatSolver.optionSac: attacker id to fodder id) staged for the trigger's payment
     * (CostSolver.STAGED, consumed when CostSolver pays that part); the answer to pay is staged with the trigger answers.
     */
    void stageAttackSacrifices(java.util.Map<Integer, Integer> sac) {
        if (sac == null || sac.isEmpty() || getGame() == null) {
            return;
        }
        for (java.util.Map.Entry<Integer, Integer> e : sac.entrySet()) {
            final Card a = getGame().findById(e.getKey());
            final Card f = getGame().findById(e.getValue());
            final CombatSolver.SacTrigger st = a == null ? null : CombatSolver.attackTriggerSac(a);
            if (st == null || f == null) {
                continue;
            }
            CostSolver.STAGED.get().put(CostSolver.stageKey(st.sa(), st.part()),
                    new forge.game.card.CardCollection(List.of(f)));
            STAGED_ATTACK_SACRIFICES.incrementAndGet();
        }
    }

    void stageAttackTriggers(java.util.Map<Integer, Boolean> answers, java.util.Map<Integer, Integer> xs) {
        stagedAttackTriggers = answers == null || answers.isEmpty() ? null : new java.util.HashMap<>(answers);
        stagedAttackTriggerX = xs == null || xs.isEmpty() ? null : new java.util.HashMap<>(xs);
    }

    /** The X the combat solver pays each paid X attack trigger at, by card id (CombatSolver.triggerUses). */
    private java.util.Map<Integer, Integer> stagedAttackTriggerX = null;

    /** {@link #stagedAttackTriggerX} for this combat's attackers whose triggers have not resolved yet. */
    java.util.Map<Integer, Integer> unresolvedAttackTriggerX() {
        if (stagedAttackTriggerX == null || getGame() == null || getGame().getCombat() == null) {
            return null;
        }
        final java.util.Map<Integer, Integer> out = new java.util.HashMap<>();
        for (Card a : getGame().getCombat().getAttackers()) {
            final Integer x = stagedAttackTriggerX.get(a.getId());
            if (x != null) {
                out.put(a.getId(), x);
            }
        }
        return out.isEmpty() ? null : out;
    }

    /** The pre-combat line's cast: its extra targets in order (target keys), for the cast of {@code stagedCastHost}. */
    private int stagedCastHost = -1;
    private List<Integer> stagedCastTargets = new ArrayList<>();
    /** "Up to N" targeting links that ended with their minimum met and no candidate left (chooseTargetsFor). */
    static final java.util.concurrent.atomic.AtomicLong UPTO_EMPTY_DONE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STAGED_CAST_TARGETS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STAGED_CAST_MISSED = new java.util.concurrent.atomic.AtomicLong();

    void stageCastTargets(int hostId, List<Integer> keys) {
        stagedCastHost = keys == null ? -1 : hostId;
        stagedCastTargets = keys == null ? new ArrayList<>() : new ArrayList<>(keys);
    }

    /** The untap step's lands as the untap's targets: one land as its bundled target, several (Nissa, Worldwaker's +1)
     *  staged in order on its host, "up to N" then done once they are all chosen. */
    private void stageUntapTargets(UntapRamp.Step st) {
        if (st.lands().size() == 1) {
            pendingForcedTarget = targetKey(st.lands().get(0));
            return;
        }
        pendingForcedTarget = -1;
        final List<Integer> keys = new ArrayList<>();
        for (Card l : st.lands()) {
            keys.add(targetKey(l));
        }
        stageCastTargets(st.untapper().getId(), keys);
    }

    /** The declared attack's trigger targets, by attacker id, a player as -(seat + 1) (CombatSolver.triggerTargets). */
    private java.util.Map<Integer, Integer> stagedTriggerTargets = null;
    static final java.util.concurrent.atomic.AtomicLong STAGED_TRIGGER_TARGETS = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STAGED_TRIGGER_MISSED = new java.util.concurrent.atomic.AtomicLong();

    void stageAttackTriggerTargets(java.util.Map<Integer, Integer> aims) {
        stagedTriggerTargets = aims == null || aims.isEmpty() ? null : new java.util.HashMap<>(aims);
    }

    /**
     * The staged target of this attack trigger, when it still is one: aimed and true. Used once. A target no longer
     * legal (it left, it gained protection) is not forced: the decision is made as any other.
     */
    private boolean stagedTriggerTarget(SpellAbility sa, TargetRestrictions tr) {
        if (stagedTriggerTargets == null || sa == null || tr == null || sa.getHostCard() == null
                || !sa.getTargets().isEmpty() || sa.getTrigger() == null
                || (sa.getTrigger().getMode() != forge.game.trigger.TriggerType.Attacks
                && sa.getTrigger().getMode() != forge.game.trigger.TriggerType.AttackersDeclared)) {
            return false;
        }
        final Integer want = stagedTriggerTargets.remove(sa.getHostCard().getId());
        if (want == null) {
            return false;
        }
        final GameEntity t = RolloutController.entityOf(getGame(), want);
        if (t == null || !ExternalDecisionSupport.filterTargetCandidates(sa, tr).contains(t)) {
            STAGED_TRIGGER_MISSED.incrementAndGet();
            return false;
        }
        RolloutController.aimAt(sa, t);
        STAGED_TRIGGER_TARGETS.incrementAndGet();
        return sa.isTargetNumberValid();
    }

    /**
     * *** THE TARGET RULES, FOR EVERY TARGET WE CHOOSE. *** The self-harm filter (a target that hurts only us, kept
     * when nothing else is legal: a mandatory trigger must aim somewhere) and lands last ({@link TargetSearch#landsLast}),
     * for the policy's target decisions, the one-ply target search and the combat solver's attack-trigger options alike.
     * The self-harm filter ran only on the targets bundled into spell options once, so a trigger's or an ability's
     * target never passed it: our Blood Artist drained itself.
     */
    static List<GameEntity> targetRules(ExternalController ctl, SpellAbility sa, List<GameEntity> candidates) {
        return targetRules(ctl, sa, candidates, false);
    }

    /**
     * {@link #targetRules}, for a decision a search makes ({@code searched}): a creature of ours an opposing Aura holds
     * ({@link #heldByOpponent}) passes the self-harm filter, whatever the ability does to it, because the search resolves
     * each target on a copy and the board there says whether freeing it was worth it. The policy's own target decisions
     * keep the filter.
     */
    static List<GameEntity> targetRules(ExternalController ctl, SpellAbility sa, List<GameEntity> candidates,
                                        boolean searched) {
        if (candidates.size() > 1) {
            // (rules 11 and 12 read the damage amount; a trigger's "that much" is live once it is on the stack)
            final List<GameEntity> sane = new ArrayList<>();
            final Player me = ctl.getPlayer();
            for (GameEntity t : candidates) {
                final int rule = ctl.selfHarmRule(sa, t);
                if (rule == 0 || (searched && rule != 2 && heldByOpponent(t, me))) {
                    sane.add(t);
                }
            }
            if (!sane.isEmpty() && sane.size() < candidates.size()) {
                SELF_HARM_DROPPED.addAndGet(candidates.size() - sane.size());
                candidates = sane;
            }
        }
        return TargetSearch.landsLast(candidates);         // a land only when nothing else can be aimed at
    }

    /**
     * *** A CREATURE OF OURS UNDER AN OPPOSING AURA IS A SEARCH'S TARGET LIKE ANY OTHER. *** Pacifism, Ice Cage,
     * Claustrophobia: bouncing the creature (Aether Adept), tapping it or aiming anything at it can be what frees it -- the
     * Aura goes to the graveyard, an Ice Cage breaks on being targeted -- which the rules that keep harm off our own side
     * cannot see. So the search prunes let it through and the search's own valuation decides; the policy's vetoes stay.
     * Read from what is attached, never a card name. NOT for rule 2 (destroying or exiling our own permanent): that frees
     * nothing, the creature is gone either way, so an optional trigger aimed only there (Stingerfling Spider at our
     * webbed flier) is declined like any other self-harm.
     */
    static boolean heldByOpponent(GameEntity t, Player me) {
        if (!(t instanceof Card c) || me == null || !c.isCreature() || !me.equals(c.getController())
                || !c.isInZone(ZoneType.Battlefield)) {
            return false;
        }
        for (Card a : c.getAttachedCards()) {
            if (a.isAura() && a.getController() != null && me.isOpponentOf(a.getController())) {
                return true;
            }
        }
        return false;
    }

    /**
     * The staged answers of this combat's attackers whose paid attack trigger has not resolved yet (confirmTrigger
     * removes an answer as it uses it), by card id, or null. A decision taken between the declaration and the trigger's
     * resolution -- the trigger waiting to go on the stack, or on it -- is valued with the
     * trigger answered as it will be: the roll's copies answer it so (CombatRollout), and the trick planner keeps a yes's
     * mana out of the tricks (CombatSolver.triggerPaysNow). Alesha's yes spent the two lands a planned Lightning Strike
     * was assigned. Only attackers of the current combat, so an answer never outlives its combat.
     */
    java.util.Map<Integer, Boolean> unresolvedAttackTriggerAnswers() {
        if (stagedAttackTriggers == null || getGame() == null || getGame().getCombat() == null) {
            return null;
        }
        final java.util.Map<Integer, Boolean> out = new java.util.HashMap<>();
        for (Card a : getGame().getCombat().getAttackers()) {
            final Boolean b = stagedAttackTriggers.get(a.getId());
            if (b != null) {
                out.put(a.getId(), b);
            }
        }
        return out.isEmpty() ? null : out;
    }

    /** Yes/no on an OPTIONAL trigger ("you may ..."). Forge's AI had been deciding these for us. */
    @Override
    public boolean confirmTrigger(forge.game.trigger.WrappedAbility wrapper) {
        if (useForgeAiDelegate()) {
            return super.confirmTrigger(wrapper);
        }
        // *** AN OPTIONAL TRIGGER WHOSE EVERY TARGET IS SELF-HARM IS DECLINED. *** The target filter keeps self-harm
        // targets when nothing else is legal, because a mandatory trigger must aim somewhere; an optional one need not
        // happen at all. Fiend Hunter with no creature of theirs to exile took our own creature, and with their Oblivion
        // Ring and our Leonin Relic-Warder the exiles then returned each other without end.
        if (wrapper != null && everyTargetSelfHarm(wrapper.getWrappedAbility())) {
            SELF_HARM_DECLINED.incrementAndGet();
            return false;
        }
        // the combat solver valued this attack with the trigger paid or declined (CombatSolver.optionPays): that answer
        final Boolean staged = RolloutController.stagedAttackTrigger(stagedAttackTriggers, wrapper);
        if (staged != null) {
            stagedAttackTriggers.remove(wrapper.getHostCard().getId());
            STAGED_ATTACK_TRIGGERS.incrementAndGet();
            if (staged) {
                RolloutController.applyStagedX(stagedAttackTriggerX, wrapper);
            }
            return staged;
        }
        String desc = wrapper == null ? "trigger" : String.valueOf(wrapper);
        // Stash BEFORE asking -- computeForgeAiMoveId runs while this call is parked in
        // waitForChoice, so a wrapper set afterwards would arrive too late to be used.
        pendingTriggerWrapper = wrapper;
        int moveId = waitForChoice("confirm_trigger", "Use optional trigger? " + desc,
                yesNoFrom(wrapper == null ? null : wrapper.getHostCard()));
        return moveId > 0;
    }

    /** Unless costs: not offered (no way to pay), paid on a yes, and a yes whose payment then failed. */
    static final java.util.concurrent.atomic.AtomicLong UNLESS_UNPAYABLE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNLESS_PAID = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNLESS_PAY_FAILED = new java.util.concurrent.atomic.AtomicLong();
    /** An unless-cost's mana: paid by the judge's plan, or left to Forge's AI because no plan covered it. */
    static final java.util.concurrent.atomic.AtomicLong UNLESS_MANA_PLANNED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong UNLESS_NO_PLAN = new java.util.concurrent.atomic.AtomicLong();
    /**
     * The unless-cost being paid on our seat right now, or null: payManaCost plans its mana part as this cost (not as
     * the demanding ability's own cast), and keeps back the life its own PayLife parts take.
     */
    forge.game.cost.Cost unlessPaying = null;

    /**
     * The host cards of the casts and activations a solver or rule picked for this seat (NetAgent's decision record:
     * its {@code solver} label), each with the turn it was picked on. A target tax Forge then asks on one of them was
     * priced by the search that chose it, so it is paid as planned, not asked of the policy.
     */
    final Map<Integer, Integer> solverCastTurn = new java.util.concurrent.ConcurrentHashMap<>();
    static final java.util.concurrent.atomic.AtomicLong TAX_PAID_FOR_SOLVER = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TAX_UNPAYABLE_FOR_SOLVER = new java.util.concurrent.atomic.AtomicLong();
    int unlessLifeKept = 0;

    /** "Unless you pay ..." -- declining is a real option, and often the right one. */
    private boolean payCostToPreventEffectOurs(forge.game.cost.Cost cost, SpellAbility sa, boolean alreadyPaid,
                                          FCollectionView<Player> allPayers) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers);
            }
            // *** "YES" PAYS, AND IS ONLY OFFERED WHEN IT CAN. *** The caller (AbilityUtils' unless-cost handling) takes
            // true as PAID and expects this controller to have paid, as Forge's AI and human controllers do. Returning
            // the yes alone made every unless cost free: Mana Leak, Daze and Force Spike answered for nothing, and two
            // seats copying Chain Lightning back and forth for an {R}{R} neither could pay until one died on turn one.
            if (!ComputerUtilCost.canPayCost(cost, sa, getPlayer(), true)) {
                UNLESS_UNPAYABLE.incrementAndGet();
                if (taxOnSolverCast(sa)) {
                    TAX_UNPAYABLE_FOR_SOLVER.incrementAndGet();
                }
                return false;
            }
            // *** A TAX THE SEARCH PRICED IS PAID. *** Ward (or Frost Titan's) on a spell a solver or rule cast: the search
            // that chose the cast paid the tax in its plan (CombatTricks.Tpl#tax), so declining would throw the card
            // away for a choice the search never made
            if (taxOnSolverCast(sa)) {
                TAX_PAID_FOR_SOLVER.incrementAndGet();
                final boolean paid = payWithOurSolvers(cost, sa);
                (paid ? UNLESS_PAID : UNLESS_PAY_FAILED).incrementAndGet();
                return paid;
            }
            // a SWITCHED unless cost is paid to make the effect happen (Chain Lightning's {R}{R} copies it), not to stop it
            final boolean switched = sa != null && sa.hasParam("UnlessSwitched");
            // the yes names the asking card (its script reaches the net through the option's card slot), puts the card
            // at stake in its second slot as a target is, and carries what paying costs and does (UnlessFeatures)
            final Card stake = UnlessFeatures.stake(sa);
            final ExternalDecisionOption yes = new ExternalDecisionOption(1, "yes", "binary", -1,
                    stake == null ? -1 : stake.getId(), sa == null || sa.getHostCard() == null ? "" : sa.getHostCard().getName(),
                    false, false, true, false, stake != null && getPlayer().equals(stake.getController()));
            yes.unlessFeat = UnlessFeatures.of(cost, sa, getPlayer());
            int moveId = waitForChoice("confirm_pay", "Pay " + cost + (switched ? " for " : " to prevent ")
                    + describeSa(sa) + "?", List.of(ExternalDecisionOption.pass("no"), yes));
            if (moveId <= 0) {
                return false;
            }
            final boolean paid = payWithOurSolvers(cost, sa);
            (paid ? UNLESS_PAID : UNLESS_PAY_FAILED).incrementAndGet();
            return paid;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /** Is {@code sa} a target tax (CombatTricks.taxedSpell) on a spell or ability of ours a solver or rule picked this turn? */
    private boolean taxOnSolverCast(SpellAbility sa) {
        final SpellAbility taxed = CombatTricks.taxedSpell(sa);
        if (taxed == null || taxed.getHostCard() == null || !getPlayer().equals(taxed.getActivatingPlayer())) {
            return false;
        }
        final Integer turn = solverCastTurn.get(taxed.getHostCard().getId());
        return turn != null && turn == getGame().getPhaseHandler().getTurn();
    }

    /**
     * *** A COST AN EFFECT ASKS OF US (an unless-cost, a combat tax) IS PAID AS EVERY OTHER COST ON OUR SEAT IS. *** Its
     * card choices (which creature dies to Mogis, which card is discarded) are the judge's (CostSolver, counted when one
     * is left to Forge), its mana the judge's plan for the cost asked (payManaCost, with unlessPaying set). payMana
     * false, Forge's own default here, so the mana part is still paid through this controller's payManaCost.
     */
    private boolean payWithOurSolvers(forge.game.cost.Cost cost, SpellAbility sa) {
        final forge.game.cost.Cost costWas = unlessPaying;
        final int lifeWas = unlessLifeKept;
        unlessPaying = cost;
        unlessLifeKept = 0;
        for (forge.game.cost.CostPart part : cost.getCostParts()) {
            if (part instanceof forge.game.cost.CostPayLife pl) {
                unlessLifeKept += pl.getAbilityAmount(sa);
            }
        }
        try {
            return new CostPayment(cost, sa).payComputerCosts(CostSolver.forPayment(getPlayer(), sa, true, false));
        } finally {
            unlessPaying = costWas;
            unlessLifeKept = lifeWas;
        }
    }

    private boolean confirmPaymentOurs(forge.game.cost.CostPart costPart, String prompt, SpellAbility sa) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.confirmPayment(costPart, prompt, sa);
            }
            int moveId = waitForChoice("confirm_pay", prompt == null ? "Pay " + costPart + "?" : prompt,
                                           yesNo());
            return moveId > 0;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private boolean confirmReplacementEffectOurs(forge.game.replacement.ReplacementEffect re, SpellAbility sa,
                                            forge.game.GameEntity affected, String question) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.confirmReplacementEffect(re, sa, affected, question);
            }
            int moveId = waitForChoice("confirm_replacement",
                                           question == null ? String.valueOf(re) : question,
                                           yesNoFrom(re != null && re.getHostCard() != null ? re.getHostCard() : hostOf(sa)));
            return moveId > 0;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    /**
     * "Look at the top N of OUR library, put exactly K into OUR hand" (Dig), decided by the value net over every
     * K-subset (HandSolver.chooseDig), or null for the policy's card-by-card picks. Only a Dig whose
     * destination is our hand and whose cards are all still in our library: anything else needs overlay fields the
     * encoder does not have.
     */
    private List<Card> digBySolver(CardCollectionView options, SpellAbility sa, int min, int max) {
        if (!HandSolver.wantsDiscard(seatIndex()) || !isLiveGameController() || isForgeAiSession()
                || sa == null || sa.getApi() != forge.game.ability.ApiType.Dig || min != max || max < 1) {
            return null;
        }
        final String dest = sa.getParam("DestinationZone");
        if (dest != null && !"Hand".equals(dest)) {
            return null;
        }
        final CardCollectionView lib = getPlayer().getCardsIn(ZoneType.Library);
        for (Card c : options) {
            if (!lib.contains(c)) {
                return null;
            }
        }
        final NetAgent agent = solverAgent();
        return agent == null ? null
                : HandSolver.chooseDig(agent, getGame(), getPlayer(), seatIndex(), new java.util.ArrayList<>(options), max);
    }

    /** Which card comes back / goes where -- Gravedigger and every tutor in the pool. */
    private Card chooseSingleCardForZoneChangeOurs(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
                                              CardCollection fetchList, forge.game.player.DelayedReveal delayedReveal,
                                              String selectPrompt, boolean isOptional, Player decider) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList,
                                                           delayedReveal, selectPrompt, isOptional, decider);
            }
            if (delayedReveal != null) {
                reveal(delayedReveal);          // same courtesy super does; keeps hidden info consistent
            }
            // the X decision priced this search with the card it fetches (XExpand's library lines): that card
            final Card xChoice = xDecision.takeXChoice(fetchList, sa);
            if (xChoice != null) {
                return xChoice;
            }
            Card picked = pickOneCard(fetchList, "zone_change",
                                      selectPrompt == null ? "Choose a card" : selectPrompt, isOptional);
            if (picked == NO_PICK) {
                return super.chooseSingleCardForZoneChange(destination, origin, sa, fetchList, null,
                                                           selectPrompt, isOptional, decider);
            }
            return picked;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private List<Card> chooseCardsForZoneChangeOurs(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
                                               CardCollection fetchList, int min, int max,
                                               forge.game.player.DelayedReveal delayedReveal,
                                               String selectPrompt, Player decider) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            if (useForgeAiDelegate()) {
                return super.chooseCardsForZoneChange(destination, origin, sa, fetchList, min, max,
                                                      delayedReveal, selectPrompt, decider);
            }
            if (delayedReveal != null) {
                reveal(delayedReveal);
            }
            List<Card> chosen = chooseCardsFromCollection(fetchList, min, max,
                    selectPrompt == null ? "Choose cards" : selectPrompt, "zone_change");
            if (chosen.isEmpty() && min > 0) {
                return super.chooseCardsForZoneChange(destination, origin, sa, fetchList, min, max, null,
                                                      selectPrompt, decider);
            }
            return chosen;
        } finally {
            choiceContext = ctxPrev;
        }
    }

    // ============================================================ EVERY CHOICE ON OUR SEAT IS ROUTED OR ALLOW-LISTED
    //
    // *** THIS CLASS IS FORGE'S AI CONTROLLER, SO ANY CHOICE IT DOES NOT DECLARE IS SILENTLY FORGE'S. *** Every abstract
    // PlayerController method is declared below or elsewhere in this class: routed to the net or our solvers, or
    // ALLOW-LISTED to Forge's AI and counted per method (FORGE_CHOSE, in the readout), or passed through when it is no
    // choice at all (a reveal, a notification, an input wait). UNROUTED, the startup guard, prints any method that is
    // none of these, so a Forge upgrade or a new mechanic cannot hand a choice back to Forge without a line saying so.

    /** Our net seat: not a Forge-piloted seat, not a simulation copy (useForgeAiDelegate's test, without its counter). */
    private boolean netSeat() {
        return !isSimulating() && !(forgeAiDelegate && isForgeAiSession()) && !forgeSeatSub();
    }

    /** {@link #netSeat}, for the solvers that act only for our net seat (Bloodthirst: a Forge-piloted seat's answers are
     *  replayed through our decision path, and an override there would replace Forge's own choice). */
    boolean isNetSeat() {
        return netSeat();
    }

    /** Allow-listed choices Forge's AI made on our net seat, per method. */
    static final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.atomic.AtomicLong> FORGE_CHOSE =
            new java.util.concurrent.ConcurrentHashMap<>();

    private void forgeChose(String method) {
        if (netSeat()) {
            FORGE_CHOSE.computeIfAbsent(method, k -> new java.util.concurrent.atomic.AtomicLong()).incrementAndGet();
        }
    }

    /** The abstract PlayerController methods this class does not declare: answered by Forge's AI, uncounted. */
    static final List<String> UNROUTED;

    static {
        final java.util.Set<String> declared = new java.util.HashSet<>();
        for (java.lang.reflect.Method m : ExternalController.class.getDeclaredMethods()) {
            declared.add(m.getName() + java.util.Arrays.toString(m.getParameterTypes()));
        }
        final List<String> missing = new ArrayList<>();
        for (java.lang.reflect.Method m : forge.game.player.PlayerController.class.getDeclaredMethods()) {
            if (java.lang.reflect.Modifier.isAbstract(m.getModifiers())
                    && !declared.contains(m.getName() + java.util.Arrays.toString(m.getParameterTypes()))) {
                missing.add(m.getName());
            }
        }
        UNROUTED = List.copyOf(missing);
        if (!UNROUTED.isEmpty()) {
            System.out.println("*** UNROUTED CHOICES: Forge's AI answers these on our seat, uncounted -- route or "
                    + "allow-list each in ExternalController: " + UNROUTED);
        }
    }

    static final java.util.concurrent.atomic.AtomicLong STARTED_ON_PLAY = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAST_FROM_EFFECT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAST_FROM_EFFECT_VETOED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAST_FROM_EFFECT_UNTARGETED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong NEW_TARGETS_CHOSEN = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong NEW_TARGETS_KEPT = new java.util.concurrent.atomic.AtomicLong();

    static String routingReadout() {
        return String.format("ROUTED CHOICES: started on the play %,d; casts offered by an effect %,d (fizzle-vetoed %,d, "
                        + "no target %,d); copies retargeted by the net %,d, kept %,d", STARTED_ON_PLAY.get(),
                CAST_FROM_EFFECT.get(), CAST_FROM_EFFECT_VETOED.get(), CAST_FROM_EFFECT_UNTARGETED.get(),
                NEW_TARGETS_CHOSEN.get(), NEW_TARGETS_KEPT.get())
                + String.format("; tied floating mana chosen by the planner's allocation %,d (candidates differing in "
                        + "colour or kind %,d)", POOL_PICKED.get(), POOL_PICKED_DISTINCT.get())
                + " | FORGE CHOSE (allow-listed): " + (FORGE_CHOSE.isEmpty() ? "none" : new java.util.TreeMap<>(FORGE_CHOSE))
                + (UNROUTED.isEmpty() ? "" : " | UNROUTED: " + UNROUTED);
    }

    // ---- routed

    /** Who starts: always us, on the play (user rule: never choose the draw). */
    @Override
    public Player chooseStartingPlayer(boolean isFirstGame) {
        if (!netSeat()) {
            return super.chooseStartingPlayer(isFirstGame);
        }
        STARTED_ON_PLAY.incrementAndGet();
        return getPlayer();
    }

    /** The net's colour decision, colourless one more option (mask 0). */
    @Override
    public byte chooseColorAllowColorless(String message, Card c, ColorSet colors) {
        if (!netSeat()) {
            return super.chooseColorAllowColorless(message, c, colors);
        }
        final List<Byte> masks = new ArrayList<>();
        if (colors != null) {
            for (forge.card.MagicColor.Color color : colors) {
                masks.add(color.getColorMask());
            }
        }
        masks.add((byte) 0);
        final List<ExternalDecisionOption> moveOptions = new ArrayList<>();
        for (int i = 0; i < masks.size(); i++) {
            final byte m = masks.get(i);
            final ExternalDecisionOption co = new ExternalDecisionOption(i + 1, m == 0 ? "colorless" : colorName(m),
                    "color", -1, "", false);
            co.colorMask = m;
            moveOptions.add(co);
        }
        final int moveId = waitForChoice("color", message == null ? "Choose a color" : message, moveOptions);
        return moveId <= 0 || moveId > masks.size() ? masks.get(0) : masks.get(moveId - 1);
    }

    /** Opening-hand actions: every free one is taken (a Leyline); a costed one stays Forge's, counted. */
    @Override
    public List<SpellAbility> chooseSaToActivateFromOpeningHand(List<SpellAbility> usableFromOpeningHand) {
        if (!netSeat()) {
            return super.chooseSaToActivateFromOpeningHand(usableFromOpeningHand);
        }
        final List<SpellAbility> out = new ArrayList<>();
        final List<SpellAbility> costed = new ArrayList<>();
        for (SpellAbility sa : usableFromOpeningHand) {
            (freeCost(sa.getPayCosts()) ? out : costed).add(sa);
        }
        if (!costed.isEmpty()) {
            forgeChose("chooseSaToActivateFromOpeningHand(costed)");
            out.addAll(super.chooseSaToActivateFromOpeningHand(costed));
        }
        return out;
    }

    private static boolean freeCost(forge.game.cost.Cost c) {
        if (c == null) {
            return true;
        }
        for (forge.game.cost.CostPart p : c.getCostParts()) {
            if (!(p instanceof CostPartMana)) {
                return false;
            }
        }
        return c.getTotalMana() == null || c.getTotalMana().getCMC() == 0;
    }

    /**
     * An effect offers a cast right now ("you may cast it", cascade): yes unless the fizzle veto judges the cast to change
     * nothing that matters; the targets are the net's (chooseTargetsFor), the costs ours (playStack pays through
     * CostSolver). A mandatory cast is made whatever the veto says. A permission for later (Gonti) is not this: it is an
     * ordinary option of the spell decision.
     */
    @Override
    public boolean playSaFromPlayEffect(SpellAbility tgtSA) {
        if (!netSeat()) {
            return super.playSaFromPlayEffect(tgtSA);
        }
        final boolean mandatory = tgtSA.getPayCosts() != null && tgtSA.getPayCosts().isMandatory();
        final NetAgent agent = costSolverAgent();
        if (!mandatory && agent != null && agent.vetoesCastFromEffect(this, tgtSA)) {
            CAST_FROM_EFFECT_VETOED.incrementAndGet();
            return false;
        }
        if (tgtSA.usesTargeting() && !chooseTargetsFor(tgtSA) && !mandatory) {
            CAST_FROM_EFFECT_UNTARGETED.incrementAndGet();
            return false;
        }
        CAST_FROM_EFFECT.incrementAndGet();
        forge.ai.ComputerUtil.playStack(tgtSA, getPlayer(), getGame());
        return true;
    }

    /** Which of a spell's targets an effect changes (a redirect): the net picks among them (Forge took the first). */
    @Override
    public org.apache.commons.lang3.tuple.Pair<forge.game.spellability.SpellAbilityStackInstance, forge.game.GameObject>
            chooseTarget(SpellAbility saSpellskite, List<org.apache.commons.lang3.tuple.Pair<
                    forge.game.spellability.SpellAbilityStackInstance, forge.game.GameObject>> allTargets) {
        if (!netSeat() || allTargets.size() <= 1) {
            return super.chooseTarget(saSpellskite, allTargets);
        }
        final forge.util.collect.FCollection<GameEntity> opts = new forge.util.collect.FCollection<>();
        for (org.apache.commons.lang3.tuple.Pair<forge.game.spellability.SpellAbilityStackInstance,
                forge.game.GameObject> p : allTargets) {
            if (!(p.getRight() instanceof GameEntity e)) {
                forgeChose("chooseTarget(spell among the targets)");
                return super.chooseTarget(saSpellskite, allTargets);
            }
            opts.add(e);
        }
        final GameEntity pick = chooseSingleEntityForEffect(opts, null, saSpellskite, "Choose a target", false, null,
                null);
        for (org.apache.commons.lang3.tuple.Pair<forge.game.spellability.SpellAbilityStackInstance,
                forge.game.GameObject> p : allTargets) {
            if (p.getRight() == pick) {
                return p;
            }
        }
        return super.chooseTarget(saSpellskite, allTargets);
    }

    /**
     * New targets for a copy: the net chooses them as it targets any cast (chooseTargetsFor); a choice the effect's
     * filter refuses, or no choice at all, keeps the copy's targets (null, Forge's only answer).
     */
    @Override
    public forge.game.spellability.TargetChoices chooseNewTargetsFor(SpellAbility ability,
                                                                     java.util.function.Predicate<forge.game.GameObject> filter,
                                                                     boolean optional) {
        if (!netSeat() || !ability.usesTargeting()) {
            return super.chooseNewTargetsFor(ability, filter, optional);
        }
        final forge.game.spellability.TargetChoices old = ability.getTargets() == null ? null : ability.getTargets().clone();
        ability.resetTargets();
        boolean ok = chooseTargetsFor(ability);
        if (ok && filter != null && ability.getTargets() != null) {
            for (GameEntity e : ability.getTargets().getTargetEntities()) {
                ok &= filter.test(e);
            }
            for (SpellAbility s : ability.getTargets().getTargetSpells()) {
                ok &= filter.test(s);
            }
        }
        if (!ok) {
            ability.setTargets(old);
            NEW_TARGETS_KEPT.incrementAndGet();
            return null;
        }
        NEW_TARGETS_CHOSEN.incrementAndGet();
        return ability.getTargets();
    }

    /** Forge's generic cost chooser, asked by any cost Forge pays through the controller: ours (CostSolver). */
    @Override
    public forge.game.cost.CostDecisionMakerBase getCostDecisionMaker(Player payer, SpellAbility ability, boolean effect,
                                                                      String prompt) {
        if (!netSeat()) {
            return super.getCostDecisionMaker(payer, ability, effect, prompt);
        }
        return CostSolver.forPayment(payer, ability, effect, false);
    }

    /** Which cards pay a card-taking cost: the judge's pick (CostSolver); a part it does not model stays Forge's. */
    @Override
    public CardCollectionView chooseCardsForCost(CardCollectionView validCards, SpellAbility sa,
                                                 forge.game.cost.CostPartWithList cost, int amount, boolean isOptional,
                                                 String prompt) {
        if (!netSeat()) {
            return super.chooseCardsForCost(validCards, sa, cost, amount, isOptional, prompt);
        }
        final CardCollectionView pick = CostSolver.judgeForCost(getPlayer(), sa, validCards, amount, cost);
        if (pick != null) {
            return pick;
        }
        forgeChose("chooseCardsForCost(" + cost.getClass().getSimpleName() + ")");
        return super.chooseCardsForCost(validCards, sa, cost, amount, isOptional, prompt);
    }

    /** "Discard N unless you discard a [type]": the judge ranks the single cards of the type against the N-card sets. */
    @Override
    public CardCollectionView chooseCardsToDiscardUnlessType(int num, CardCollectionView hand, String[] uTypes,
                                                             SpellAbility sa) {
        if (!netSeat()) {
            return super.chooseCardsToDiscardUnlessType(num, hand, uTypes, sa);
        }
        final CardCollectionView pick = CostSolver.judgeDiscardUnlessType(getPlayer(), sa, hand, num, uTypes);
        if (pick != null) {
            return pick;
        }
        forgeChose("chooseCardsToDiscardUnlessType");
        return super.chooseCardsToDiscardUnlessType(num, hand, uTypes, sa);
    }

    /** An attack or block tax: paid when it can be, as every other cost on our seat (payWithOurSolvers). */
    @Override
    public boolean payCombatCost(Card c, forge.game.cost.Cost cost, SpellAbility sa, String prompt) {
        ManaPlans.enterPayment();
        try {
            return payCombatCostPaying(c, cost, sa, prompt);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payCombatCost}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payCombatCostPaying(Card c, forge.game.cost.Cost cost, SpellAbility sa, String prompt) {
        if (!netSeat()) {
            return super.payCombatCost(c, cost, sa, prompt);
        }
        if (!ComputerUtilCost.canPayCost(cost, sa, getPlayer(), true)) {
            return false;
        }
        return payWithOurSolvers(cost, sa);
    }

    // ---- allow-listed to Forge's AI, counted (rare, outside FRF, or not ours to decide yet)

    @Override
    public forge.game.card.CounterType chooseCounterType(List<forge.game.card.CounterType> options, SpellAbility sa,
                                                         String prompt, Map<String, Object> params) {
        forgeChose("chooseCounterType(" + (sa == null || sa.getHostCard() == null ? "?" : sa.getHostCard().getName()) + ")");
        return super.chooseCounterType(options, sa, prompt, params);
    }

    @Override
    public String chooseCardName(SpellAbility sa, java.util.function.Predicate<forge.card.ICardFace> cpp, String valid,
                                 String message) {
        if (useForgeAiDelegate()) {
            return super.chooseCardName(sa, cpp, valid, message);
        }
        if (!isSimulating() && !forgeSeatSub()) {
            final String n = TargetSearch.pinName(this, solverAgent(), sa, cpp);
            if (n != null) {
                return n;
            }
        }
        forgeChose("chooseCardName");
        return super.chooseCardName(sa, cpp, valid, message);
    }

    @Override
    public String chooseCardName(SpellAbility sa, List<forge.card.ICardFace> faces, String message) {
        if (useForgeAiDelegate()) {
            return super.chooseCardName(sa, faces, message);
        }
        if (!isSimulating() && !forgeSeatSub() && faces != null) {
            final java.util.Set<String> offered = new java.util.HashSet<>();
            faces.forEach(f -> offered.add(f.getName()));
            final String n = TargetSearch.pinName(this, solverAgent(), sa, f -> offered.contains(f.getName()));
            if (n != null) {
                return n;
            }
        }
        forgeChose("chooseCardName");
        return super.chooseCardName(sa, faces, message);
    }

    @Override
    public CardCollectionView orderMoveToZoneList(CardCollectionView cards, ZoneType destinationZone, SpellAbility source) {
        forgeChose("orderMoveToZoneList");
        return super.orderMoveToZoneList(cards, destinationZone, source);
    }

    @Override
    public List<forge.game.cost.CostPart> orderCosts(List<forge.game.cost.CostPart> costs) {
        forgeChose("orderCosts");
        return super.orderCosts(costs);
    }

    @Override
    public forge.card.ICardFace chooseSingleCardFace(SpellAbility sa, String message,
                                                     java.util.function.Predicate<forge.card.ICardFace> cpp, String name) {
        forgeChose("chooseSingleCardFace");
        return super.chooseSingleCardFace(sa, message, cpp, name);
    }

    @Override
    public forge.card.ICardFace chooseSingleCardFace(SpellAbility sa, List<forge.card.ICardFace> faces, String message) {
        forgeChose("chooseSingleCardFace");
        return super.chooseSingleCardFace(sa, faces, message);
    }

    @Override
    public forge.game.card.CardState chooseSingleCardState(SpellAbility sa, List<forge.game.card.CardState> states,
                                                           String message, Map<String, Object> params) {
        forgeChose("chooseSingleCardState");
        return super.chooseSingleCardState(sa, states, message, params);
    }

    @Override
    public forge.game.card.CardCollection chooseCardsForEffectMultiple(Map<String, forge.game.card.CardCollection> validMap,
                                                                       SpellAbility sa, String title, boolean isOptional) {
        forgeChose("chooseCardsForEffectMultiple");
        return super.chooseCardsForEffectMultiple(validMap, sa, title, isOptional);
    }

    @Override
    public forge.game.staticability.StaticAbility chooseSingleStaticAbility(
            List<forge.game.staticability.StaticAbility> stAbs) {
        forgeChose("chooseSingleStaticAbility");
        return super.chooseSingleStaticAbility(stAbs);
    }

    @Override
    public boolean confirmStaticApplication(Card hostCard, forge.game.player.PlayerActionConfirmMode mode, String message,
                                            String logic) {
        forgeChose("confirmStaticApplication");
        return super.confirmStaticApplication(hostCard, mode, message, logic);
    }

    @Override
    public SpellAbility getAbilityToPlay(Card hostCard, List<SpellAbility> abilities, forge.util.ITriggerEvent triggerEvent) {
        forgeChose("getAbilityToPlay");
        return super.getAbilityToPlay(hostCard, abilities, triggerEvent);
    }

    /** Counted by the ability's API and whether Forge's AI may set its targets here (AiController.doTrigger does). */
    @Override
    public void playSpellAbilityNoStack(SpellAbility effectSA, boolean canSetupTargets) {
        forgeChose("playSpellAbilityNoStack(" + (effectSA == null || effectSA.getApi() == null ? "?" : effectSA.getApi())
                + (canSetupTargets && effectSA != null && effectSA.usesTargeting() ? ", Forge targets" : "") + ")");
        super.playSpellAbilityNoStack(effectSA, canSetupTargets);
    }

    // payment choices with no solver of ours yet: allow-listed and counted until there is one
    @Override
    public int chooseNumberForKeywordCost(SpellAbility sa, forge.game.cost.Cost cost,
                                          forge.game.keyword.KeywordInterface keyword, String prompt, int max) {
        forgeChose("chooseNumberForKeywordCost");
        return super.chooseNumberForKeywordCost(sa, cost, keyword, prompt, max);
    }

    @Override
    public int chooseNumberForCostReduction(SpellAbility sa, int min, int max) {
        forgeChose("chooseNumberForCostReduction");
        return super.chooseNumberForCostReduction(sa, min, max);
    }

    /**
     * Which of several TIED floating mana pays a shard (CostPayment.getMana asks only when distinct mana tie): the
     * planner's allocation (ManaPlans.Demand). Floating colour pays its own colour's pips and its surplus goes to generic,
     * counted in plain mana only -- unrestricted, not snow, not triggering when spent (ManaPlans.poolCounts). So the pick
     * is plain mana first, then the colour with the most plain floating surplus over the cost's other unpaid coloured
     * pips. Asked outside a pool payment (no shard known, ManaPool.AZ_PAYING_SHARD), Forge chooses, counted.
     */
    @Override
    public forge.game.mana.Mana chooseManaFromPool(List<forge.game.mana.Mana> manaChoices) {
        if (!netSeat()) {
            return super.chooseManaFromPool(manaChoices);
        }
        final forge.card.mana.ManaCostShard shard = forge.game.mana.ManaPool.AZ_PAYING_SHARD.get();
        final forge.game.mana.ManaCostBeingPaid cost = forge.game.mana.ManaPool.AZ_PAYING_COST.get();
        if (shard == null || cost == null || manaChoices.isEmpty()) {
            forgeChose("chooseManaFromPool(no shard)");
            return super.chooseManaFromPool(manaChoices);
        }
        // the cost's other unpaid single-colour pips, per colour (this shard's own place excluded once)
        final int[] need = new int[5];
        boolean self = false;
        for (forge.card.mana.ManaCostShard s : cost.getUnpaidShards()) {
            if (!self && s == shard) {
                self = true;
                continue;
            }
            if (s.isMonoColor() && !s.isGeneric()) {
                for (int c = 0; c < 5; c++) {
                    if (s.isColor(forge.card.MagicColor.WUBRG[c])) {
                        need[c]++;
                    }
                }
            }
        }
        final int[] plainPool = new int[5];
        for (forge.game.mana.Mana m : getPlayer().getManaPool()) {
            if (!m.isRestricted() && !m.isSnow() && !m.triggersWhenSpent()) {
                final int c = wubrgIndex(m.getColor());
                if (c >= 0) {
                    plainPool[c]++;
                }
            }
        }
        forge.game.mana.Mana best = null;
        long bestKey = Long.MIN_VALUE;
        final java.util.Set<String> kinds = new java.util.HashSet<>();
        for (forge.game.mana.Mana m : manaChoices) {
            final boolean plain = !m.isRestricted() && !m.isSnow() && !m.triggersWhenSpent();
            final int c = wubrgIndex(m.getColor());
            kinds.add(plain + "/" + c);
            final long surplus = c < 0 ? 1_000 : plainPool[c] - need[c];       // colourless pays no pip
            final long key = (plain ? 1_000_000L : 0L) + surplus;
            if (key > bestKey) {                                                  // ties: Forge's order
                best = m;
                bestKey = key;
            }
        }
        POOL_PICKED.incrementAndGet();
        if (kinds.size() > 1) {
            POOL_PICKED_DISTINCT.incrementAndGet();
        }
        return best;
    }

    /** Tied floating-mana choices answered by the planner's allocation, and those whose candidates differed in kind. */
    static final java.util.concurrent.atomic.AtomicLong POOL_PICKED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong POOL_PICKED_DISTINCT = new java.util.concurrent.atomic.AtomicLong();

    private static int wubrgIndex(byte colour) {
        for (int c = 0; c < 5; c++) {
            if (colour == forge.card.MagicColor.WUBRG[c]) {
                return c;
            }
        }
        return -1;
    }

    @Override
    public Map<Byte, Integer> specifyManaCombo(SpellAbility sa, ColorSet colorSet, int manaAmount, boolean different) {
        forgeChose("specifyManaCombo");
        return super.specifyManaCombo(sa, colorSet, manaAmount, different);
    }

    @Override
    public boolean applyManaToCost(forge.game.mana.ManaCostBeingPaid toPay, SpellAbility saPaidFor, String prompt,
                                   forge.game.mana.ManaConversionMatrix matrix, boolean effect) {
        forgeChose("applyManaToCost");
        return super.applyManaToCost(toPay, saPaidFor, prompt, matrix, effect);
    }

    @Override
    public Map<GameEntity, Integer> divideShield(Card effectSource, Map<GameEntity, Integer> affected, int shieldAmount) {
        forgeChose("divideShield");
        return super.divideShield(effectSource, affected, shieldAmount);
    }

    // mechanics outside FRF Standard
    @Override
    public List<Integer> chooseDiceToReroll(List<Integer> rolls) {
        forgeChose("chooseDiceToReroll");
        return super.chooseDiceToReroll(rolls);
    }

    @Override
    public Integer chooseRollToIgnore(List<Integer> rolls) {
        forgeChose("chooseRollToIgnore");
        return super.chooseRollToIgnore(rolls);
    }

    @Override
    public Integer chooseRollToModify(List<Integer> rolls) {
        forgeChose("chooseRollToModify");
        return super.chooseRollToModify(rolls);
    }

    @Override
    public forge.game.ability.effects.RollDiceEffect.DieRollResult chooseRollToSwap(
            List<forge.game.ability.effects.RollDiceEffect.DieRollResult> rolls) {
        forgeChose("chooseRollToSwap");
        return super.chooseRollToSwap(rolls);
    }

    @Override
    public String chooseRollSwapValue(List<String> swapChoices, Integer currentResult, int power, int toughness) {
        forgeChose("chooseRollSwapValue");
        return super.chooseRollSwapValue(swapChoices, currentResult, power, toughness);
    }

    @Override
    public forge.game.PlanarDice choosePDRollToIgnore(List<forge.game.PlanarDice> rolls) {
        forgeChose("choosePDRollToIgnore");
        return super.choosePDRollToIgnore(rolls);
    }

    @Override
    public boolean payCostDuringRoll(forge.game.cost.Cost cost, SpellAbility sa) {
        forgeChose("payCostDuringRoll");
        return super.payCostDuringRoll(cost, sa);
    }

    @Override
    public int chooseSprocket(Card assignee, List<Integer> sprockets) {
        forgeChose("chooseSprocket");
        return super.chooseSprocket(assignee, sprockets);
    }

    @Override
    public List<Card> chooseContraptionsToCrank(List<Card> contraptions) {
        forgeChose("chooseContraptionsToCrank");
        return super.chooseContraptionsToCrank(contraptions);
    }

    @Override
    public String chooseSector(Card assignee, String ai, List<String> sectors) {
        forgeChose("chooseSector");
        return super.chooseSector(assignee, ai, sectors);
    }

    @Override
    public boolean chooseFlipResult(SpellAbility sa, Player flipper, boolean call) {
        forgeChose("chooseFlipResult");
        return super.chooseFlipResult(sa, flipper, call);
    }

    @Override
    public Object vote(SpellAbility sa, String prompt, List<Object> options,
                       com.google.common.collect.ListMultimap<Object, Player> votes, Player forPlayer, boolean optional) {
        forgeChose("vote");
        return super.vote(sa, prompt, options, votes, forPlayer, optional);
    }

    @Override
    public boolean confirmBidAction(SpellAbility sa, forge.game.player.PlayerActionConfirmMode bidlife, String string,
                                    int bid, Player winner) {
        forgeChose("confirmBidAction");
        return super.confirmBidAction(sa, bidlife, string, bid, winner);
    }

    @Override
    public boolean helpPayForAssistSpell(forge.game.mana.ManaCostBeingPaid cost, SpellAbility sa, int max,
                                         int requested) {
        forgeChose("helpPayForAssistSpell");
        return super.helpPayForAssistSpell(cost, sa, max, requested);
    }

    @Override
    public Player choosePlayerToAssistPayment(forge.util.collect.FCollectionView<Player> optionList, SpellAbility sa,
                                              String title, int max) {
        forgeChose("choosePlayerToAssistPayment");
        return super.choosePlayerToAssistPayment(optionList, sa, title, max);
    }

    @Override
    public List<Card> chooseCardsForSplice(SpellAbility sa, List<Card> cards) {
        forgeChose("chooseCardsForSplice");
        return super.chooseCardsForSplice(sa, cards);
    }

    @Override
    public List<forge.item.PaperCard> chooseCardsYouWonToAddToDeck(List<forge.item.PaperCard> losses) {
        forgeChose("chooseCardsYouWonToAddToDeck");
        return super.chooseCardsYouWonToAddToDeck(losses);
    }

    @Override
    public boolean chooseCardsPile(SpellAbility sa, CardCollectionView pile1, CardCollectionView pile2, String faceUp) {
        if (!useForgeAiDelegate() && !isForgeAiSession() && sa != null && sa.getApi() == forge.game.ability.ApiType.TwoPiles
                && sa.getActivatingPlayer() != null && !getPlayer().equals(sa.getActivatingPlayer()) && chosenPileToHand(sa)) {
            // their piles, the one we choose into THEIR hand (an opponent's Curator, Steam Augury): the pile worse for
            // them. Not with a face-down pile, whose cards this seat cannot see: that choice stays Forge's, as before
            final NetAgent agent = solverAgent();
            if (agent != null && !sa.hasParam("FaceDown")) {
                final Player them = sa.getActivatingPlayer();
                final List<Card> p1 = new ArrayList<>(pile1);
                final List<Card> p2 = new ArrayList<>(pile2);
                final DecisionRecord rec = liveRecord();
                final String before = rec == null ? null : stateNow();
                final List<String> outer = rec == null ? null : DecisionRecord.Notes.begin();
                Boolean first = null;
                List<String> notes = null;
                try {
                    first = HandSolver.choosePileForThem(agent, getGame(), them, seatOf(them), p1, p2);
                } finally {
                    if (rec != null) {
                        notes = DecisionRecord.Notes.end(outer);
                    }
                }
                if (rec != null) {
                    try {
                        rec.decided(getGame(), "piles", "Choose the pile they put into their hand", List.of(
                                "pile 1 " + p1.stream().map(Card::getName).toList(),
                                "pile 2 " + p2.stream().map(Card::getName).toList()),
                                first == null ? "(left to Forge)" : first ? "pile 1" : "pile 2", notes, before);
                    } catch (RuntimeException e) {
                        Failures.fail("DecisionRecord.decided", e);
                    }
                }
                if (first != null) {
                    return first;
                }
            }
        } else if (!useForgeAiDelegate() && !isForgeAiSession() && sa != null
                && sa.getApi() == forge.game.ability.ApiType.TwoPiles) {
            final NetAgent agent = solverAgent();
            final Boolean first = agent == null ? null : HandSolver.choosePile(agent, getGame(), getPlayer(), seatIndex(),
                    new ArrayList<>(pile1), new ArrayList<>(pile2));
            if (first != null) {
                return first;
            }
        }
        forgeChose("chooseCardsPile");
        return super.chooseCardsPile(sa, pile1, pile2, faceUp);
    }

    @Override
    public forge.game.zone.PlayerZone chooseStartingHand(List<forge.game.zone.PlayerZone> zones) {
        forgeChose("chooseStartingHand");
        return super.chooseStartingHand(zones);
    }

    // ---- no choice: reveals, notifications, input waits

    @Override
    public void reveal(CardCollectionView cards, ZoneType zone, Player owner, String messagePrefix, boolean addSuffix) {
        super.reveal(cards, zone, owner, messagePrefix, addSuffix);
    }

    @Override
    public void reveal(List<forge.game.card.CardView> cards, ZoneType zone, forge.game.player.PlayerView owner,
                       String messagePrefix, boolean addSuffix) {
        super.reveal(cards, zone, owner, messagePrefix, addSuffix);
    }

    @Override
    public void revealAISkipCards(String message, Map<Player, Map<forge.deck.DeckSection,
            List<? extends forge.item.PaperCard>>> deckCards) {
        super.revealAISkipCards(message, deckCards);
    }

    @Override
    public void revealAnte(String message, com.google.common.collect.Multimap<Player, forge.item.PaperCard> removedAnteCards) {
        super.revealAnte(message, removedAnteCards);
    }

    @Override
    public void revealUnsupported(Map<Player, List<forge.item.PaperCard>> unsupported) {
        super.revealUnsupported(unsupported);
    }

    @Override
    public void notifyOfValue(SpellAbility saSource, forge.game.GameObject realtedTarget, String value) {
        super.notifyOfValue(saSource, realtedTarget, value);
    }

    @Override
    public void autoPassCancel() {
        super.autoPassCancel();
    }

    @Override
    public void awaitNextInput() {
        super.awaitNextInput();
    }

    @Override
    public void cancelAwaitNextInput() {
        super.cancelAwaitNextInput();
    }

    /** Edict effects: which of MY permanents dies is a real choice, not a forced one. */
    @Override
    public CardCollectionView choosePermanentsToSacrifice(SpellAbility sa, int min, int max,
                                                          CardCollectionView valid, String message) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            return choosePermanents(sa, min, max, valid, message, "sacrifice");
        } finally {
            choiceContext = ctxPrev;
        }
    }

    @Override
    public CardCollectionView choosePermanentsToDestroy(SpellAbility sa, int min, int max,
                                                        CardCollectionView valid, String message) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            return choosePermanents(sa, min, max, valid, message, "destroy");
        } finally {
            choiceContext = ctxPrev;
        }
    }

    private CardCollectionView choosePermanents(SpellAbility sa, int min, int max, CardCollectionView valid,
                                                String message, String kind) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> "sacrifice".equals(kind)
                            ? super.choosePermanentsToSacrifice(sa, min, max, new CardCollection(valid), message)
                            : super.choosePermanentsToDestroy(sa, min, max, new CardCollection(valid), message),
                    () -> choosePermanentsOurs(sa, min, max, valid, message, kind));
        }
        return choosePermanentsOurs(sa, min, max, valid, message, kind);
    }

    /**
     * A choice of cards being asked of us while an effect resolves (a sacrifice, Roaring Primadox's bounce, a tutor's
     * card, Clone's copy, Duress's card from their hand), for {@link TargetSearch#pickChoice}: the effect, the bounds,
     * the candidates still offered and the cards already chosen.
     */
    record CardChoice(SpellAbility sa, int min, int max, List<Card> cands, List<Card> chosen) {}

    /** Set while the policy is asked such a choice ({@link #resolutionChoice}); null otherwise. */
    CardChoice cardChoice;

    /** The decision types whose card choices the resolution search takes; reveal and dig have their own, and so does
     *  a discard from our own hand (HandSolver) -- a discard the search takes is from THEIR hand. */
    private static final Set<String> SEARCHED_CHOICES = Set.of("permanents", "zone_change", "cards", "discard");

    /**
     * The search's context for a card choice about to be asked, or null: an effect resolving ({@link #choiceContext})
     * and a decision type the search takes.
     */
    private CardChoice resolutionChoice(String type, Iterable<Card> cands, int min, int max) {
        if (!SEARCHED_CHOICES.contains(type) || choiceContext == null || getPlayer() == null) {
            return null;
        }
        final List<Card> list = new ArrayList<>();
        for (Card c : cands) {
            if ("discard".equals(type) && getPlayer().equals(c.getOwner())) {
                return null;                                // our own discard: HandSolver's, or the policy's
            }
            list.add(c);
        }
        // whosever cards they are: the choice is ours (a library search of theirs, the source Harm's Way redirects);
        // the search forces a card on the copy, and one not on the copy fails that option
        return new CardChoice(choiceContext, min, max, list, new ArrayList<>());
    }

    /** A target chain's targets as TargetSearch planned them at its first link, answered link by link
     *  (TargetSearch.chainAnswer); null when none is in play. */
    TargetSearch.ChainPlan chainPlan;
    /** A reveal-then-split library search's plan (TargetSearch.planChain), answered at its chain's later moves. */
    TargetSearch.LibraryPlan libraryPlan;

    private CardCollectionView choosePermanentsOurs(SpellAbility sa, int min, int max, CardCollectionView valid,
                                                    String message, String kind) {
        if (useForgeAiDelegate()) {
            return "sacrifice".equals(kind)
                    ? super.choosePermanentsToSacrifice(sa, min, max, valid, message)
                    : super.choosePermanentsToDestroy(sa, min, max, valid, message);
        }
        final List<Card> chosen = chooseCardsFromCollection(valid, min, max,
                (message == null ? "Choose permanents" : message) + " (" + kind + ")", "permanents");
        if (chosen.isEmpty() && min > 0) {
            return "sacrifice".equals(kind)
                    ? super.choosePermanentsToSacrifice(sa, min, max, valid, message)
                    : super.choosePermanentsToDestroy(sa, min, max, valid, message);
        }
        return new CardCollection(chosen);
    }

    private CardCollectionView chooseCardsToRevealFromHandOurs(int min, int max, CardCollectionView valid) {
        if (useForgeAiDelegate()) {
            return super.chooseCardsToRevealFromHand(min, max, valid);
        }
        List<Card> chosen = chooseCardsFromCollection(valid, min, max, "Reveal cards from hand", "reveal");
        if (chosen.isEmpty() && min > 0) {
            return super.chooseCardsToRevealFromHand(min, max, valid);
        }
        return new CardCollection(chosen);
    }

    /**
     * Forge's own sideboarding step (Match.prepareAllZones, before every game of a match after the first): the main
     * deck this seat presents is the one its session planned (GameSession.continueMatch; SelfPlay's -Daz.sideboarder),
     * null keeping the deck it has. A Forge seat sideboards as Forge does. In a match FORGE hosts (its own app), our
     * seat boards with ForgeHost's agent instead -- never PlayerControllerAi's sideboarding, which would re-board our
     * deck by Forge's heuristics.
     */
    @Override
    public List<forge.item.PaperCard> sideboard(forge.deck.Deck deck, forge.game.GameType gameType, String message) {
        if (useForgeAiDelegate()) {
            return super.sideboard(deck, gameType, message);
        }
        if (ForgeHost.ON) {
            return ForgeHost.sideboard(getPlayer(), deck);
        }
        final GameSession s = lobbyPlayer == null ? null : lobbyPlayer.getSession();
        final List<forge.item.PaperCard> plan = s == null ? null : s.plannedMain(seatIndex());
        return plan == null ? null : new ArrayList<>(plan);
    }

    // chooseStartingPlayer is deliberately NOT overridden. It fires BEFORE hands are dealt, so the
    // agent would be choosing from a state with no hand, no board and no opponent information --
    // there is nothing for the net to condition on, and play-vs-draw is a deck/matchup property
    // rather than a state one. Routing it also moved every game's FIRST decision from mulligan to
    // starting_player, which broke tools/test_library_order (it determinizes at the first decision,
    // where the opponent's hand is still empty and therefore cannot be re-randomized). Forge's
    // heuristic and our greedy drivers both answer "play first" regardless, so there was no
    // behaviour to gain.

    /** Two replacement effects both apply; which one is applied first can matter a lot. */
    private forge.game.replacement.ReplacementEffect chooseSingleReplacementEffectOurs(
            List<forge.game.replacement.ReplacementEffect> possibleReplacers) {
        if (useForgeAiDelegate()) {
            return super.chooseSingleReplacementEffect(possibleReplacers);
        }
        if (possibleReplacers == null || possibleReplacers.size() <= 1) {
            return super.chooseSingleReplacementEffect(possibleReplacers);
        }
        List<ExternalDecisionOption> options = new ArrayList<>();
        for (int i = 0; i < possibleReplacers.size(); i++) {
            options.add(new ExternalDecisionOption(i + 1, String.valueOf(possibleReplacers.get(i)),
                                                   "replacement", -1, "", false));
        }
        int moveId = waitForChoice("replacement", "Choose a replacement effect", options);
        if (moveId <= 0 || moveId > possibleReplacers.size()) {
            return super.chooseSingleReplacementEffect(possibleReplacers);
        }
        return possibleReplacers.get(moveId - 1);
    }


    // ---------------------------------------------------------------------------------------------------------
    // *** A FORGE SEAT IS FORGE, IN EVERY CHOICE. ***
    // A choice made while something resolves (a fetch, a "may", a sacrifice, a number, a colour) is raised through the
    // same decision path the net answers, and on a Forge seat that path had no answer for most of them: it took the
    // first option. So the "Forge" opponent fetched the first land and chose every charm's first mode. Here Forge's
    // own AI answers, and its answer is what is played; our own path answers only when Forge's throws.
    // ---------------------------------------------------------------------------------------------------------

    static final java.util.concurrent.atomic.AtomicLong FORGE_SUB_ANSWERED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORGE_SUB_FAILED = new java.util.concurrent.atomic.AtomicLong();

    private boolean forgeSeatSub() {
        return !forgeAiDelegate && !isSimulating() && isForgeAiSession() && isLiveGameController();
    }

    /** -Daz.trace=unmappedlog=<tsv>: one line per Forge choice our option list could not express, flushed per line. */
    static final String UNMAPPED_LOG = AzFlags.tracePath("unmappedlog");
    private static java.io.PrintWriter unmappedOut;
    private static int unmappedLines;

    /** The corpus game this seat is playing (games.tsv corpus_game: its seed and decks), for diagnostics. */
    private String gameTag() {
        final InProcessDecider d = inProcessDecider != null ? inProcessDecider : threadDecider();
        return d instanceof NetAgent na ? "g" + na.gameId() : "g?";
    }

    private void unmappedLine(String reason, String type, String prompt, String answer,
                              List<ExternalDecisionOption> options) {
        if (!UNMAPPED_LOG.isEmpty()) {
            unmappedWrite(gameTag() + " " + reason, type, prompt, answer, options);
        }
    }

    static synchronized void unmappedWrite(String reason, String type, String prompt, String answer,
                                           List<ExternalDecisionOption> options) {
        if (UNMAPPED_LOG.isEmpty() || unmappedLines >= 20000) {
            return;
        }
        try {
            if (unmappedOut == null) {
                unmappedOut = new java.io.PrintWriter(new java.io.FileWriter(UNMAPPED_LOG, true));
                unmappedOut.println("reason\ttype\tprompt\tforge_answer\toptions\tcallers");
            }
            final StringBuilder opts = new StringBuilder();
            if (options != null) {
                for (ExternalDecisionOption o : options) {
                    opts.append(opts.length() == 0 ? "" : " ; ").append(o.moveId).append('=').append(o.description)
                            .append(o.isPass ? "(pass)" : "").append("#").append(o.entityId);
                }
            }
            final StringBuilder callers = new StringBuilder();
            int k = 0;
            for (StackTraceElement e : new Throwable().getStackTrace()) {
                final String m = e.getMethodName();
                if (e.getClassName().startsWith("forge.azbridge.ExternalController") && !m.startsWith("lambda")
                        && !m.equals("unmappedLine") && !m.equals("forgeAnswered") && !m.equals("waitForChoice")
                        && !m.equals("computeForgeAiMoveId") && k++ < 5) {
                    callers.append(callers.length() == 0 ? "" : "<").append(m);
                }
            }
            unmappedOut.println(String.join("\t", reason, String.valueOf(type), oneLine(prompt), oneLine(answer),
                    oneLine(opts.toString()), callers.toString()));
            unmappedOut.flush();
            unmappedLines++;
        } catch (java.io.IOException e) {
            Failures.fail("ExternalController.unmappedWrite", e);
            // diagnostics never break a game
        }
    }

    private static String oneLine(String s) {
        return s == null ? "" : s.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ');
    }

    private static String describeAnswer(Object ans) {
        if (ans instanceof Iterable<?> it) {
            final StringBuilder sb = new StringBuilder("[");
            for (Object o : it) {
                sb.append(sb.length() == 1 ? "" : ", ").append(describeAnswer(o));
            }
            return sb.append(']').toString();
        }
        if (ans instanceof Card c) {
            final forge.game.zone.Zone z = c.getZone();
            final Card live = c.getGame() == null ? null : c.getGame().getCardState(c);
            return c.getName() + "#" + c.getId() + "@" + (z == null ? "nozone" : z.getZoneType())
                    + (live == null ? "" : live == c ? "" : "[stale; live@" + (live.getZone() == null ? "nozone"
                    : live.getZone().getZoneType()) + "]") + (c.isCreature() ? "" : "[not creature]")
                    + (c.getGame() == null ? "" : " t" + c.getGame().getPhaseHandler().getTurn() + " "
                    + c.getGame().getPhaseHandler().getPhase() + " stack=" + c.getGame().getStack().size());
        }
        if (ans instanceof Player pl) {
            return "player " + pl.getName() + "#" + pl.getId();
        }
        if (ans instanceof org.apache.commons.lang3.tuple.Pair<?, ?> pr) {
            return "top=" + describeAnswer(pr.getLeft()) + " bottom=" + describeAnswer(pr.getRight());
        }
        return String.valueOf(ans);
    }

    private <T> T forgeAnswered(java.util.concurrent.Callable<T> forge, java.util.function.Supplier<T> ours) {
        final T ans;
        try {
            ans = runWithForgeAi(forge);
        } catch (Throwable t) {
            Failures.fail("ExternalController.forgeAnswered.forgeThrew", t);
            FORGE_SUB_FAILED.incrementAndGet();
            return ours.get();
        }
        FORGE_SUB_ANSWERED.incrementAndGet();
        return ans;
    }


    @Override
    @SuppressWarnings("unchecked")
    public <T extends GameEntity> T chooseSingleEntityForEffect(FCollectionView<T> options, DelayedReveal reveal,
                                                                SpellAbility sa, String title, boolean isOptional,
                                                                Player dividePayingPlayer, Map<String, Object> params) {
        final Card xChoice = useForgeAiDelegate() ? null : xDecision.takeXChoice(options, sa);
        if (xChoice != null) {
            return (T) xChoice;
        }
        final T plannedSrc = useForgeAiDelegate() ? null : takeStagedSource(options, sa);
        if (plannedSrc != null) {
            return plannedSrc;
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> azRealChoice(options, super.chooseSingleEntityForEffect(
                            new forge.util.collect.FCollection<T>(options), reveal, sa, title, isOptional, dividePayingPlayer, params), isOptional),
                    () -> chooseSingleEntityForEffectOurs(options, null, sa, title, isOptional, dividePayingPlayer,
                            params));
        }
        return chooseSingleEntityForEffectOurs(options, reveal, sa, title, isOptional, dividePayingPlayer, params);
    }

    @Override
    public <T extends GameEntity> List<T> chooseEntitiesForEffect(FCollectionView<T> options, int min, int max,
                                                                  DelayedReveal reveal, SpellAbility sa, String title,
                                                                  Player dividePayingPlayer, Map<String, Object> params) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseEntitiesForEffect(new forge.util.collect.FCollection<T>(options), min, max, reveal, sa, title,
                            dividePayingPlayer, params),
                    () -> chooseEntitiesForEffectOurs(options, min, max, null, sa, title, dividePayingPlayer, params));
        }
        return chooseEntitiesForEffectOurs(options, min, max, reveal, sa, title, dividePayingPlayer, params);
    }

    @Override
    public CardCollectionView chooseCardsForEffect(CardCollectionView options, SpellAbility sa, String title, int min,
                                                   int max, boolean reveal, Map<String, Object> params) {
        final Card xChoice = useForgeAiDelegate() || max < 1 ? null : xDecision.takeXChoice(options, sa);
        if (xChoice != null) {
            return new CardCollection(xChoice);
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseCardsForEffect(new CardCollection(options), sa, title, min, max, reveal, params),
                    () -> chooseCardsForEffectOurs(options, sa, title, min, max, reveal, params));
        }
        return chooseCardsForEffectOurs(options, sa, title, min, max, reveal, params);
    }

    @Override
    public byte chooseColor(String title, SpellAbility sa, ColorSet colors) {
        final Byte staged = PaymentExecutor.STAGED_COLOR.get();
        if (staged != null && staged != 0 && colors != null && colors.hasAnyColor(staged)) {
            // a planned mana activation's colour (floatPlan); a bundle stages its colours and each unit of its combo
            // asks with one of them allowed
            return (byte) (staged & colors.getColor());
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseColor(title, sa, colors),
                    () -> chooseColorOurs(title, sa, colors));
        }
        return chooseColorOurs(title, sa, colors);
    }

    @Override
    public ColorSet chooseColors(String title, SpellAbility sa, int min, int max, ColorSet options) {
        // A planned mana activation's colour (floatPlan) here too: Nykthos's ChooseColor asks through chooseColors, so
        // a stage read only by chooseColor left the colour to the choice below, and the plan's white came out green.
        final Byte staged = PaymentExecutor.STAGED_COLOR.get();
        if (staged != null && staged != 0 && min <= 1 && max >= 1 && options != null && options.hasAnyColor(staged)) {
            return ColorSet.fromMask(staged);
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseColors(title, sa, min, max, options),
                    () -> chooseColorsOurs(title, sa, min, max, options));
        }
        return chooseColorsOurs(title, sa, min, max, options);
    }

    @Override
    public String chooseSomeType(String kind, SpellAbility sa, java.util.Collection<String> validTypes,
                                 boolean isOptional) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseSomeType(kind, sa, validTypes, isOptional),
                    () -> chooseSomeTypeOurs(kind, sa, validTypes, isOptional));
        }
        return chooseSomeTypeOurs(kind, sa, validTypes, isOptional);
    }

    @Override
    public SpellAbility chooseSingleSpellForEffect(List<SpellAbility> options, SpellAbility sa, String title,
                                                   Map<String, Object> params) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseSingleSpellForEffect(new ArrayList<>(options), sa, title, params),
                    () -> chooseSingleSpellForEffectOurs(options, sa, title, params));
        }
        return chooseSingleSpellForEffectOurs(options, sa, title, params);
    }

    @Override
    public boolean confirmAction(SpellAbility sa, PlayerActionConfirmMode mode, String question, List<String> options,
                                 Card card, Map<String, Object> params) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.confirmAction(sa, mode, question, options, card, params),
                    () -> confirmActionOurs(sa, mode, question, options, card, params));
        }
        return confirmActionOurs(sa, mode, question, options, card, params);
    }

    @Override
    public boolean chooseBinary(SpellAbility sa, String title, PlayerController.BinaryChoiceType kind,
                                Boolean defaultChoice) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseBinary(sa, title, kind, defaultChoice),
                    () -> chooseBinaryOurs(sa, title, kind, defaultChoice));
        }
        return chooseBinaryOurs(sa, title, kind, defaultChoice);
    }

    @Override
    public boolean payCostToPreventEffect(forge.game.cost.Cost cost, SpellAbility sa, boolean alreadyPaid,
                                          FCollectionView<Player> allPayers) {
        ManaPlans.enterPayment();
        try {
            return payCostToPreventEffectPaying(cost, sa, alreadyPaid, allPayers);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payCostToPreventEffect}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payCostToPreventEffectPaying(forge.game.cost.Cost cost, SpellAbility sa, boolean alreadyPaid,
                                          FCollectionView<Player> allPayers) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.payCostToPreventEffect(cost, sa, alreadyPaid, allPayers),
                    () -> payCostToPreventEffectOurs(cost, sa, alreadyPaid, allPayers));
        }
        return payCostToPreventEffectOurs(cost, sa, alreadyPaid, allPayers);
    }

    @Override
    public boolean confirmPayment(forge.game.cost.CostPart costPart, String prompt, SpellAbility sa) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.confirmPayment(costPart, prompt, sa),
                    () -> confirmPaymentOurs(costPart, prompt, sa));
        }
        return confirmPaymentOurs(costPart, prompt, sa);
    }

    @Override
    public boolean confirmReplacementEffect(forge.game.replacement.ReplacementEffect re, SpellAbility sa,
                                            forge.game.GameEntity affected, String question) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.confirmReplacementEffect(re, sa, affected, question),
                    () -> confirmReplacementEffectOurs(re, sa, affected, question));
        }
        return confirmReplacementEffectOurs(re, sa, affected, question);
    }

    @Override
    public Card chooseSingleCardForZoneChange(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
                                              CardCollection fetchList, forge.game.player.DelayedReveal delayedReveal,
                                              String selectPrompt, boolean optionalAsked, Player decider) {
        final boolean isOptional = optionalAsked && (useForgeAiDelegate()
                || committedMin(sa, lastGenericChoice, 0, fetchList.size()) == 0);
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseSingleCardForZoneChange(destination, origin, sa, new CardCollection(fetchList),
                            delayedReveal, selectPrompt, isOptional, decider),
                    () -> chooseSingleCardForZoneChangeOurs(destination, origin, sa, fetchList, null, selectPrompt,
                            isOptional, decider));
        }
        return chooseSingleCardForZoneChangeOurs(destination, origin, sa, fetchList, delayedReveal, selectPrompt,
                isOptional, decider);
    }

    /**
     * *** AN OPTION CHOSEN TO PUT A CARD PUTS ONE. *** The options this seat picked in its last generic choice
     * ({@link #chooseSpellAbilitiesForEffect}): a zone change resolved under one of them, with a card to move, is not
     * optional ({@link #committedMin}). Eureka's script offers "choose a permanent to put onto the battlefield" and then an
     * OPTIONAL pick; choosing the option and then no card puts nothing yet does not count as declining, so its repeat
     * ("until no one puts a card") never ends -- a game stuck there until the cap.
     */
    private List<SpellAbility> lastGenericChoice = List.of();

    /** The cards a zone change resolved under a chosen generic option must take: at least one when any can move. */
    static int committedMin(SpellAbility sa, List<SpellAbility> chosen, int min, int available) {
        if (min > 0 || available == 0 || chosen.isEmpty()) {
            return min;
        }
        for (SpellAbility p = sa; p != null; p = p.getParent()) {
            for (SpellAbility c : chosen) {
                if (p == c) {
                    return 1;
                }
            }
        }
        return min;
    }

    /**
     * *** NO "PUT A CARD" WITH NOTHING TO PUT. *** The generic options whose move from the hand would find no card there
     * (a ChangeZone from Hand whose ChangeType matches nothing in {@code p}'s hand), dropped while another option
     * remains: with no permanent in hand, Eureka's chooser must pass. Forge counts "put" with an empty hand as passing
     * only by a hand count that reads every remembered player, so a player with nothing to put who picks "put" never
     * passes and the repeat never ends. Together with {@link #committedMin} (a chosen put takes a card), every round
     * either moves a card or passes.
     */
    static List<SpellAbility> withoutEmptyPuts(List<SpellAbility> options, Player p) {
        final List<SpellAbility> keep = new ArrayList<>();
        for (SpellAbility o : options) {
            if (!emptyPut(o, p)) {
                keep.add(o);
            }
        }
        return keep.isEmpty() ? options : keep;
    }

    private static boolean emptyPut(SpellAbility o, Player p) {
        for (SpellAbility x = o; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.ChangeZone && x.hasParam("Origin") && x.hasParam("ChangeType")
                    && ZoneType.listValueOf(x.getParam("Origin")).contains(ZoneType.Hand)
                    && forge.game.ability.AbilityUtils.filterListByType(p.getCardsIn(ZoneType.Hand),
                            x.getParam("ChangeType"), x).isEmpty()) {
                return true;
            }
        }
        return false;
    }

    @Override
    public List<SpellAbility> chooseSpellAbilitiesForEffect(List<SpellAbility> spells, SpellAbility sa, String title,
                                                            int num, Map<String, Object> params) {
        // a Forge-piloted seat answers through the same Forge code (super) on Forge's options; only the record is ours
        final List<SpellAbility> chosen = super.chooseSpellAbilitiesForEffect(
                useForgeAiDelegate() ? spells : withoutEmptyPuts(spells, getPlayer()), sa, title, num, params);
        lastGenericChoice = chosen == null ? List.of() : List.copyOf(chosen);
        return chosen;
    }

    @Override
    public List<Card> chooseCardsForZoneChange(ZoneType destination, List<ZoneType> origin, SpellAbility sa,
                                               CardCollection fetchList, int minAsked, int max,
                                               forge.game.player.DelayedReveal delayedReveal,
                                               String selectPrompt, Player decider) {
        final int min = useForgeAiDelegate() ? minAsked
                : committedMin(sa, lastGenericChoice, minAsked, fetchList.size());
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseCardsForZoneChange(destination, origin, sa, new CardCollection(fetchList), min, max,
                            delayedReveal, selectPrompt, decider),
                    () -> chooseCardsForZoneChangeOurs(destination, origin, sa, fetchList, min, max, null, selectPrompt,
                            decider));
        }
        return chooseCardsForZoneChangeOurs(destination, origin, sa, fetchList, min, max, delayedReveal, selectPrompt,
                decider);
    }

    @Override
    public CardCollectionView chooseCardsToRevealFromHand(int min, int max, CardCollectionView valid) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseCardsToRevealFromHand(min, max, new CardCollection(valid)),
                    () -> chooseCardsToRevealFromHandOurs(min, max, valid));
        }
        return chooseCardsToRevealFromHandOurs(min, max, valid);
    }

    @Override
    public forge.game.replacement.ReplacementEffect chooseSingleReplacementEffect(
            List<forge.game.replacement.ReplacementEffect> possibleReplacers) {
        if (forgeSeatSub() && possibleReplacers != null && possibleReplacers.size() > 1) {
            return forgeAnswered(() -> super.chooseSingleReplacementEffect(new ArrayList<>(possibleReplacers)),
                    () -> chooseSingleReplacementEffectOurs(possibleReplacers));
        }
        return chooseSingleReplacementEffectOurs(possibleReplacers);
    }

    @Override
    public List<OptionalCostValue> chooseOptionalCosts(SpellAbility sa, List<OptionalCostValue> options) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseOptionalCosts(sa, new ArrayList<>(options)),
                    () -> chooseOptionalCostsOurs(sa, options));
        }
        return chooseOptionalCostsOurs(sa, options);
    }

    /** What an effect makes us discard (Thoughtseize, Mind Rot) -- Forge's engine calls THIS overload, so without it
     *  the net's pick from a revealed hand, and its own discards to an effect, were Forge's AI's. */
    @Override
    public CardCollection chooseCardsToDiscardFrom(Player p, SpellAbility sa, CardCollection validCards, int min,
                                                   int max, CardCollectionView visibleToChooser) {
        if (useForgeAiDelegate() || delegatingCardChoice) {
            return super.chooseCardsToDiscardFrom(p, sa, validCards, min, max, visibleToChooser);
        }
        return chooseCardsToDiscardFrom(p, sa, validCards, min, max);
    }

    /** Delve: which graveyard cards pay generic mana -- how many, and which. */
    @Override
    public CardCollectionView chooseCardsToDelve(int genericAmount, CardCollection grave) {
        // Not a seat's decision, so it sits ahead of the delegate guard: our planner reading a cost before delve, for
        // either seat, Forge's included.
        if (ManaPlans.PLANNING.get()) {
            return new CardCollection();
        }
        if (useForgeAiDelegate() || isForgeAiSession()) {
            return capturedDelve(super.chooseCardsToDelve(genericAmount, grave));
        }
        if (!payment.inLivePayment() || grave == null || grave.isEmpty() || genericAmount <= 0) {
            return capturedDelve(super.chooseCardsToDelve(genericAmount, grave));
        }
        final CardCollection staged = payment.takeStagedDelve(genericAmount, grave);
        if (staged != null) {
            return staged;
        }
        Failures.fail("pay.delveNoPlan", "a live delve payment with no judged plan staged: Forge's AI delves");
        return super.chooseCardsToDelve(genericAmount, grave);   // no judged plan: Forge's AI
    }

    /** {@code r}, recorded for a Forge payment being labelled (PAYMENT_CAPTURE); recording only, the answer is r. */
    private static CardCollectionView capturedDelve(CardCollectionView r) {
        final Object[] cap = PAYMENT_CAPTURE.get();
        if (cap != null && r != null) {
            cap[1] = r.size();
        }
        return r;
    }

    /** {@code r}, recorded for a Forge payment being labelled (PAYMENT_CAPTURE); recording only, the answer is r. */
    private static Map<Card, forge.card.mana.ManaCostShard> capturedConvoke(Map<Card, forge.card.mana.ManaCostShard> r) {
        final Object[] cap = PAYMENT_CAPTURE.get();
        if (cap != null && r != null) {
            cap[0] = new ArrayList<>(r.keySet());
        }
        return r;
    }

    /** Convoke / improvise: which untapped permanents pay; the shard each pays is Forge's own assignment for that set. */
    @Override
    public Map<Card, forge.card.mana.ManaCostShard> chooseCardsForConvokeOrImprovise(SpellAbility sa,
            forge.card.mana.ManaCost manaCost, CardCollectionView untappedCards, boolean artifacts, boolean creatures,
            Integer maxReduction) {
        // Not a seat's decision, so it sits ahead of the delegate guard: our planner reading a cost before convoke, for
        // either seat, Forge's included.
        if (ManaPlans.PLANNING.get()) {
            return new HashMap<>();
        }
        if (useForgeAiDelegate() || isForgeAiSession()) {
            return capturedConvoke(super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts,
                    creatures, maxReduction));
        }
        if (!payment.inLivePayment() || untappedCards == null || untappedCards.isEmpty()) {
            Map<Card, forge.card.mana.ManaCostShard> r = super.chooseCardsForConvokeOrImprovise(sa, manaCost,
                    untappedCards, artifacts, creatures, maxReduction);
            // our seat outside a live payment (a lookahead copy's cast is paid by Forge's cost payment): Forge's
            // answer taps nothing before combat, so a convoke cast our legality offers would fail on the copy
            r = RolloutController.convokeWhenShort(sa, manaCost, untappedCards, artifacts, creatures, maxReduction, r);
            if (AZ_TRACE_CAST) {
                System.out.println("  [convoke] ExternalController live=" + payment.inLivePayment()
                        + " cost=" + manaCost + " untapped=" + (untappedCards == null ? 0 : untappedCards.size())
                        + " answer=" + (r == null ? "null" : r.size()));
            }
            return capturedConvoke(r);
        }
        final Map<Card, forge.card.mana.ManaCostShard> staged = payment.takeStagedConvoke(manaCost, untappedCards,
                artifacts, creatures);
        if (staged != null) {
            return staged;
        }
        Failures.fail("pay.convokeNoPlan", "a live convoke/improvise payment with no judged plan staged: Forge's AI taps");
        if (CONVOKE_NO_PLAN_PRINTED.incrementAndGet() <= 30) {
            System.out.println("  [convoke-noplan] " + sa + " host=" + (sa == null ? null : sa.getHostCard()) + " cost "
                    + manaCost + " untapped " + untappedCards + " live payment " + payment.inLivePayment()
                    + LogTag.where(getGame()));
        }
        return super.chooseCardsForConvokeOrImprovise(sa, manaCost, untappedCards, artifacts, creatures,
                maxReduction);                    // no judged plan: Forge's AI
    }



    /** While labelling a Forge seat's payment: {convoked cards, delved count} its dry run chose. */
    static final ThreadLocal<Object[]> PAYMENT_CAPTURE = new ThreadLocal<>();
    static final java.util.concurrent.atomic.AtomicLong FORGE_PLAN_MAPPED = new java.util.concurrent.atomic.AtomicLong();
    private String lastForgePayment = "";
    /** The spell decision just answered maps Forge's action onto no legal option (see moveIdForSpellAbility). */
    private boolean forgeSpellUnmapped = false;
    static final java.util.concurrent.atomic.AtomicLong FORGE_SPELL_NOT_LEGAL = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORGE_PLAN_DOMINATED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FORGE_PLAN_UNMAPPED = new java.util.concurrent.atomic.AtomicLong();

    /** What the payment Forge's AI would make for {@code sa} now leaves (ManaPlans.paymentResidual). */
    private ManaPlans.Residual forgePaymentResidual(SpellAbility sa) {
        final Player me = getPlayer();
        final List<ManaPlans.Source> payable = ManaPlans.payableSources(me);
        final Object[] cap = {null, 0};
        PAYMENT_CAPTURE.set(cap);
        try {
            final List<SpellAbility> payment = runWithForgeAi(() -> forge.ai.ComputerUtilMana.getManaAbilitiesToPayCost(
                    forge.ai.ComputerUtilMana.calculateManaCost(sa.getPayCosts(), sa, me, true, 0, false), sa, me,
                    false));
            @SuppressWarnings("unchecked")
            final List<Card> conv = (List<Card>) cap[0];
            if (!UNMAPPED_LOG.isEmpty() && payment != null) {
                final StringBuilder sb = new StringBuilder();
                for (SpellAbility m : payment) {
                    sb.append(sb.length() == 0 ? "" : " ; ").append(m.getHostCard() == null ? "?" : m.getHostCard().getName())
                            .append(": ").append(m);
                }
                lastForgePayment = sb + " | convoke " + conv + " | delve " + cap[1];
            }
            return ManaPlans.paymentResidual(payable, sa, me, payment, conv, (Integer) cap[1]);
        } catch (Throwable t) {
            Failures.fail("ExternalController.forgePaymentResidual", t);
            return null;
        } finally {
            PAYMENT_CAPTURE.remove();
        }
    }

    /** Of the candidates bundling {@code i}'s spell, target and mode with different payments, the one Forge pays. */
    private int pickForgePlan(SpellAbility sa, int i) {
        final ManaPlans.Commitment p0 = i < pendingSpellPlans.size() ? pendingSpellPlans.get(i) : null;
        if (p0 == null) {
            return i;
        }
        final ManaPlans.Residual forgeRes = forgePaymentResidual(sa);
        final String[] sig = forgeRes == null ? null : new String[]{forgeRes.signature(), forgeRes.noLife()};
        if (sig == null) {
            FORGE_PLAN_UNMAPPED.incrementAndGet();
            unmappedLine("payment-unreadable", "spell", ExternalDecisionSupport.describeSpell(sa), "", null);
            return i;
        }
        int resid = -1;
        for (int j = 0; j < pendingSpells.size(); j++) {
            final ManaPlans.Commitment pj = j < pendingSpellPlans.size() ? pendingSpellPlans.get(j) : null;
            if (pj == null || pendingSpells.get(j) != pendingSpells.get(i)
                    || !java.util.Objects.equals(pendingSpellTargets.get(j), pendingSpellTargets.get(i))
                    || (j < pendingSpellModes.size() ? pendingSpellModes.get(j) : null)
                       != (i < pendingSpellModes.size() ? pendingSpellModes.get(i) : null)) {
                continue;
            }
            if (pj.signature.equals(sig[0])) {
                FORGE_PLAN_MAPPED.incrementAndGet();
                return j;
            }
            if (resid < 0 && pj.residualSignature.equals(sig[1])) {
                resid = j;
            }
        }
        if (resid >= 0) {
            FORGE_PLAN_MAPPED.incrementAndGet();
            return resid;
        }
        // Forge paid wastefully (a payment no non-dominated plan equals): the row's payment is the closest plan
        // that dominates it -- the same play without the waste. The game itself plays Forge's own payment.
        int dom = -1;
        int domGap = Integer.MAX_VALUE;
        for (int j = 0; j < pendingSpells.size(); j++) {
            final ManaPlans.Commitment pj = j < pendingSpellPlans.size() ? pendingSpellPlans.get(j) : null;
            if (pj == null || pendingSpells.get(j) != pendingSpells.get(i)
                    || !java.util.Objects.equals(pendingSpellTargets.get(j), pendingSpellTargets.get(i))
                    || (j < pendingSpellModes.size() ? pendingSpellModes.get(j) : null)
                       != (i < pendingSpellModes.size() ? pendingSpellModes.get(i) : null)) {
                continue;
            }
            final int gap = pj.res.covers(forgeRes);
            if (gap >= 0 && gap < domGap) {
                dom = j;
                domGap = gap;
            }
        }
        if (dom >= 0) {
            FORGE_PLAN_DOMINATED.incrementAndGet();
            return dom;
        }
        FORGE_PLAN_UNMAPPED.incrementAndGet();
        final StringBuilder plans = new StringBuilder();
        for (int j = 0; j < pendingSpells.size(); j++) {
            final ManaPlans.Commitment pj = j < pendingSpellPlans.size() ? pendingSpellPlans.get(j) : null;
            if (pj != null && pendingSpells.get(j) == pendingSpells.get(i)) {
                plans.append(plans.length() == 0 ? "" : " ; ").append(pj.signature);
            }
        }
        unmappedLine("payment-no-plan", "spell", ExternalDecisionSupport.describeSpell(sa), sig[0] + " || forge: "
                + lastForgePayment + " || sources: " + ManaPlans.describeSources(ManaPlans.payableSources(getPlayer())),
                null);
        unmappedLine("payment-plans", "spell", ExternalDecisionSupport.describeSpell(sa), plans.toString(), null);
        return i;
    }

    /** The judge for our seat's solver choices (costs, divisions), or null on a Forge seat or a copy. */
    NetAgent costSolverAgent() {
        if (forgeAiDelegate || isSimulating() || isForgeAiSession() || !isLiveGameController()) {
            return null;
        }
        return solverAgent();
    }

    /** The order simultaneous triggers go on the stack (the first put there resolves last): the policy's. */
    @Override
    public List<SpellAbility> orderSimultaneousSa(List<SpellAbility> activePlayerSAs) {
        if (useForgeAiDelegate() || activePlayerSAs == null || activePlayerSAs.size() < 2) {
            return super.orderSimultaneousSa(activePlayerSAs);
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.orderSimultaneousSa(new ArrayList<>(activePlayerSAs)),
                    () -> orderSimultaneousSaOurs(activePlayerSAs));
        }
        return orderSimultaneousSaOurs(activePlayerSAs);
    }

    private List<SpellAbility> orderSimultaneousSaOurs(List<SpellAbility> sas) {
        final List<SpellAbility> remaining = new ArrayList<>(sas);
        final List<SpellAbility> out = new ArrayList<>(sas.size());
        while (remaining.size() > 1) {
            final List<ExternalDecisionOption> options = new ArrayList<>();
            for (int i = 0; i < remaining.size(); i++) {
                final SpellAbility x = remaining.get(i);
                final ExternalDecisionOption so = new ExternalDecisionOption(i + 1,
                        ExternalDecisionSupport.describeSpell(x), "spell_choice",
                        x.getHostCard() == null ? -1 : x.getHostCard().getId(),
                        x.getHostCard() == null ? "" : x.getHostCard().getName(), false);
                so.contextAbility = x;
                options.add(so);
            }
            final int moveId = waitForChoice("spell_choice",
                    "Put on the stack next (it resolves after those put there later)", options);
            final int idx = moveId >= 1 && moveId <= remaining.size() ? moveId - 1 : 0;
            out.add(remaining.remove(idx));
        }
        out.addAll(remaining);
        return out;
    }

    /**
     * {host card id, colour mask, turn}: the colour a search valued a cast of ours with -- the combat search's trick plan
     * (NetAgent.trickPick), a pre-combat branch (PreCombat.pick) -- answered when that card's resolution asks for a
     * colour (a protection colour, "choose a color"), on the turn it was planned; one-shot.
     */
    private int[] plannedColour;

    /**
     * {host card id, source card id, turn}: the source the combat search's trick plan valued a redirect with
     * (CombatTricks.REDIRECT: Harm's Way's "a source of your choice"), answered when that card's resolution asks for a
     * source, on the turn it was planned; one-shot. *** THE PLAN'S SOURCE, NOT THE POLICY'S. *** Left to the policy, the
     * choice fell on a land, and the cast the plan valued for the source's damage redirected nothing.
     */
    private int[] plannedSource;

    void stageSource(int hostId, Card source) {
        final Game g = getGame();
        plannedSource = source == null || g == null ? null
                : new int[]{hostId, source.getId(), g.getPhaseHandler().getTurn()};
    }

    /** The staged source among {@code options} for {@code sa}'s card this turn, consumed; null when none is staged. */
    private <T extends GameEntity> T takeStagedSource(Iterable<T> options, SpellAbility sa) {
        final int[] s = plannedSource;
        final Game g = getGame();
        if (s == null || g == null || s[2] != g.getPhaseHandler().getTurn()) {
            plannedSource = null;
            return null;
        }
        if (sa == null || sa.getHostCard() == null || sa.getHostCard().getId() != s[0]) {
            return null;
        }
        for (T o : options) {
            if (o instanceof Card c && c.getId() == s[1]) {
                plannedSource = null;
                STAGED_SOURCE_ANSWERED.incrementAndGet();
                return o;
            }
        }
        return null;
    }

    /** Redirect sources answered from the trick plan ({@link #stageSource}). */
    static final java.util.concurrent.atomic.AtomicLong STAGED_SOURCE_ANSWERED = new java.util.concurrent.atomic.AtomicLong();

    void stageColour(int hostId, byte colour) {
        final Game g = getGame();
        plannedColour = colour == 0 || g == null ? null
                : new int[]{hostId, colour, g.getPhaseHandler().getTurn()};
    }

    /** The staged colour for {@code sa}'s card this turn, consumed; 0 when none is staged for it. */
    private byte takeStagedColour(SpellAbility sa) {
        final int[] s = plannedColour;
        final Game g = getGame();
        if (s == null || g == null || s[2] != g.getPhaseHandler().getTurn()) {
            plannedColour = null;
            return 0;
        }
        if (sa == null || sa.getHostCard() == null || sa.getHostCard().getId() != s[0]) {
            return 0;
        }
        plannedColour = null;
        return (byte) s[1];
    }

    /** The effect a colour or named choice is asked for while it resolves (TargetSearch.pickColor), or null. */
    SpellAbility choiceContextNow() {
        return choiceContext;
    }

    /** Set while chooseProtectionType builds its options, so they carry the protection colour columns. */
    private static final ThreadLocal<Boolean> PROTECT_CHOICE = ThreadLocal.withInitial(() -> false);

    /** Protection from what (Gods Willing, Feat of Resistance): the policy's, as a colour choice. */
    @Override
    public String chooseProtectionType(SpellAbility sa, List<String> choices) {
        if (useForgeAiDelegate() || choices == null || choices.size() < 2) {
            return super.chooseProtectionType(sa, choices);
        }
        // the colour the search that planned this cast valued it with (a combat trick, a pre-combat branch)
        final byte staged = takeStagedColour(sa);
        if (staged != 0) {
            for (String c : choices) {
                try {
                    if (forge.card.MagicColor.fromName(c) == staged) {
                        return c;
                    }
                } catch (RuntimeException e) {
                    Failures.expected("ExternalController.chooseProtectionType.notAColour", e);
                }
            }
            Failures.fail("ExternalController.plannedColour", "the planned protection colour is not offered");
        }
        PROTECT_CHOICE.set(true);
        try {
            if (forgeSeatSub()) {
                return forgeAnswered(() -> super.chooseProtectionType(sa, new ArrayList<>(choices)),
                        () -> namedChoice(sa, choices, "color", "Protection from"));
            }
            return namedChoice(sa, choices, "color", "Protection from");
        } finally {
            PROTECT_CHOICE.set(false);
        }
    }

    /** Which keyword a pump grants (Butcher of the Horde): the policy's. */
    @Override
    public String chooseKeywordForPump(List<String> options, SpellAbility sa, String prompt, Card tgtCard) {
        if (useForgeAiDelegate() || options == null || options.size() < 2) {
            return super.chooseKeywordForPump(options, sa, prompt, tgtCard);
        }
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseKeywordForPump(new ArrayList<>(options), sa, prompt, tgtCard),
                    () -> namedChoice(sa, options, "type", prompt == null ? "Choose a keyword" : prompt));
        }
        return namedChoice(sa, options, "type", prompt == null ? "Choose a keyword" : prompt);
    }

    /** One of a list of named choices, as a {@code type} decision; a colour name carries its colour mask. */
    private String namedChoice(SpellAbility sa, List<String> names, String type, String prompt) {
        final SpellAbility ctxPrev = choiceContext;
        choiceContext = sa;
        try {
            final List<ExternalDecisionOption> options = new ArrayList<>();
            for (int i = 0; i < names.size(); i++) {
                final ExternalDecisionOption o = new ExternalDecisionOption(i + 1, names.get(i), type, -1, "", false);
                try {
                    o.colorMask = forge.card.MagicColor.fromName(names.get(i));
                } catch (RuntimeException ignored) {
                    // expected: a named choice is offered by its name; a name that is not a colour carries no colour mask
                    Failures.expected("ExternalController.namedChoice.notAColour", ignored);
                    // not a colour
                }
                o.contextAbility = sa;
                o.protectChoice = PROTECT_CHOICE.get();
                options.add(o);
            }
            final int moveId = waitForChoice(type, prompt, options);
            return names.get(moveId >= 1 && moveId <= names.size() ? moveId - 1 : 0);
        } finally {
            choiceContext = ctxPrev;
        }
    }

    // Delve and convoke are our decisions, not Forge's AI's. They ride existing decision types (delve a zone change out
    // of the graveyard, convoke a choice of cards) because the decision-type one-hot is positional and part of the
    // encoder layout.

    /** Sentinel: "the agent declined / could not answer", so the caller falls back to super. */
    private static final Card NO_PICK = null;

    private List<ExternalDecisionOption> yesNo() {
        return List.of(ExternalDecisionOption.pass("no"),
                       new ExternalDecisionOption(1, "yes", "binary", -1, "", false));
    }

    /**
     * -Daz.confirmsource: an optional trigger's, a confirm's and a replacement's "yes" names the card that asks, as an
     * unless-cost's does (payCostToPreventEffectOurs): its name reaches the net through the option's card slot.
     *
     * <p>*** WITHOUT IT EVERY SUCH QUESTION IS THE SAME CANDIDATE. *** A bare "yes" carries no card, so the net cannot
     * tell a tribute from a "may draw" or a self-harming "may" trigger, and one answer is learned for all of them. Off by
     * default: a net trained without the card on these candidates reads them out of distribution when it appears, so
     * the flag goes on with the pilot's next training, never under a frozen pilot mid-run.
     */
    static final boolean CONFIRM_SOURCE = Pilot.flag("confirmsource");

    private List<ExternalDecisionOption> yesNoFrom(Card source) {
        if (!CONFIRM_SOURCE || source == null) {
            return yesNo();
        }
        return List.of(ExternalDecisionOption.pass("no"),
                       new ExternalDecisionOption(1, "yes", "binary", -1, source.getName(), false));
    }

    private static Card hostOf(SpellAbility sa) {
        return sa == null ? null : sa.getHostCard();
    }

    private static String describeSa(SpellAbility sa) {
        if (sa == null) {
            return "effect";
        }
        Card host = sa.getHostCard();
        return host == null ? String.valueOf(sa) : host.getName();
    }

    /** One card out of a collection, or NO_PICK when the agent passes / the list is unusable. */
    private Card pickOneCard(CardCollectionView cards, String type, String prompt, boolean optional) {
        if (cards == null || cards.isEmpty()) {
            return NO_PICK;
        }
        List<Card> list = new ArrayList<>();
        for (Card c : cards) {
            list.add(c);
        }
        List<ExternalDecisionOption> options = new ArrayList<>();
        if (optional) {
            options.add(ExternalDecisionOption.pass("none"));
        }
        for (int i = 0; i < list.size(); i++) {
            options.add(ExternalDecisionSupport.cardOption(i + 1, list.get(i), type, getPlayer()));
        }
        final CardChoice prevChoice = cardChoice;
        cardChoice = resolutionChoice(type, list, optional ? 0 : 1, 1);
        final int moveId;
        try {
            moveId = waitForChoice(type, prompt, options);
        } finally {
            cardChoice = prevChoice;
        }
        if (moveId <= 0 || moveId > list.size()) {
            return NO_PICK;
        }
        return list.get(moveId - 1);
    }

    @Override
    public List<Card> exertAttackers(List<Card> attackers) {
        return Collections.emptyList();
    }

    @Override
    public List<Card> enlistAttackers(List<Card> attackers) {
        return Collections.emptyList();
    }

    @Override
    public CardCollection orderBlockers(Card attacker, CardCollection blockers) {
        return blockers;
    }

    @Override
    public CardCollection orderBlocker(Card attacker, Card blocker, CardCollection blockers) {
        return blockers;
    }

    @Override
    public CardCollection orderAttackers(Card defender, CardCollection attackers) {
        return attackers;
    }

    private <T extends GameEntity> List<T> chooseFromEntities(
            FCollectionView<T> options,
            int min,
            int max,
            String title,
            boolean canPassEarly,
            String decisionTypeName
    ) {
        if (options == null || options.isEmpty()) {
            return Collections.emptyList();
        }
        List<GameEntity> remaining = new ArrayList<>();
        for (T item : options) {
            // *** FORGE'S GUI SECTION DIVIDERS ARE NOT CHOICES. *** ChooseSourceEffect lists fake cards named
            // "--Stack--", "--Battlefield--", ... between the zones, and RE-ASKS while the answer is null or a divider.
            // Offered to the net as ordinary entities, a divider pick looped forever: Harm's Way made tens of
            // thousands of decisions on turn 1 until the timeout. No real card name starts "--".
            if (item instanceof Card && ((Card) item).getName() != null && ((Card) item).getName().startsWith("--")) {
                continue;
            }
            remaining.add(item);
        }
        if (remaining.isEmpty()) {
            return Collections.emptyList();
        }
        List<T> chosen = new ArrayList<>();
        Set<Integer> pickedIds = new HashSet<>();
        // a choice among CARDS while an effect resolves (ChooseCard, Clone's copy, Harm's Way's source, a card to play)
        // is searched like every other resolution choice (TargetSearch.pickChoice, through the card choice); a choice
        // among players or other entities stays the policy's
        boolean cardsChoice = choiceContext != null;
        for (GameEntity e : remaining) {
            cardsChoice &= e instanceof Card;
        }
        while (chosen.size() < max && !remaining.isEmpty()) {
            List<ExternalDecisionOption> moveOptions = new ArrayList<>();
            if (canPassEarly && chosen.size() >= min) {
                moveOptions.add(ExternalDecisionOption.pass("done"));
            }
            for (int i = 0; i < remaining.size(); i++) {
                moveOptions.add(ExternalDecisionSupport.entityOption(i + 1, remaining.get(i), decisionTypeName, getPlayer()));
            }
            String prompt = (title == null ? "Choose target" : title) + " (" + chosen.size() + "/" + min + "-" + max + ")";
            final CardChoice prevChoice = cardChoice;
            if (cardsChoice) {
                final List<Card> cs = new ArrayList<>();
                remaining.forEach(e -> cs.add((Card) e));
                final CardChoice cc = resolutionChoice("cards", cs, canPassEarly ? min : Math.max(min, 1), max);
                cardChoice = cc == null ? null : new CardChoice(cc.sa(), cc.min(), cc.max(), cc.cands(),
                        new ArrayList<>(chosen.stream().map(x -> (Card) x).toList()));
            }
            int moveId;
            try {
                moveId = waitForChoice(decisionTypeName, prompt, moveOptions);
            } finally {
                cardChoice = prevChoice;
            }
            if (moveId <= 0) {
                if (chosen.size() >= min) {
                    break;
                }
                return Collections.emptyList();
            }
            int idx = moveId - 1;
            if (idx < 0 || idx >= remaining.size()) {
                continue;
            }
            @SuppressWarnings("unchecked")
            T picked = (T) remaining.get(idx);
            chosen.add(picked);
            pickedIds.add(picked.getId());
            remaining.removeIf(ge -> pickedIds.contains(ge.getId()));
        }
        return chosen.size() >= min ? chosen : Collections.emptyList();
    }

    /**
     * Combat damage assignment. Not a decision: given the blocker ORDER (which we already choose,
     * in orderBlockers) there is at most ONE non-dominated assignment, so this computes it rather
     * than enumerating candidates.
     *
     * <p>Why only one: you may not assign to blocker i+1 until blocker i has lethal, so the set of
     * blockers that die is forced to be a prefix of the order. Assigning MORE than lethal to a
     * blocker kills the same creature and delivers strictly less to the defender -- "trample over
     * for less" is dominated and must never be offered. So: exactly lethal down the order, then
     * everything left tramples through.
     *
     * <p>Lethal comes from Forge's own {@link Card#getLethalDamage()} (CR 702.2c: toughness minus
     * marked damage minus damage already assigned this combat, and 0 if a deathtouch source already
     * assigned to it), reduced to 1 when the ATTACKER has deathtouch. Indestructible deliberately
     * needs no special case -- the rules definition of lethal is unchanged by it.
     *
     * <p>Accepted loss: the rare case where you would rather NOT damage the defender (an opponent
     * trigger that rewards being damaged, or a self-damage loss condition). Those assignments are
     * pruned. Forge-AI seats keep Forge's own heuristic so the baseline opponent is unchanged.
     */
    @Override
    public Map<Card, Integer> assignCombatDamage(Card attacker, CardCollectionView blockers,
                                                 CardCollectionView remaining, int damageDealt,
                                                 GameEntity defender, boolean overrideOrder) {
        if (isForgeAiSession()) {
            return super.assignCombatDamage(attacker, blockers, remaining, damageDealt, defender, overrideOrder);
        }
        // several blockers: no damage assignment order -- the value head picks which of them die (CombatSolver.chooseDamage)
        if (blockers != null && blockers.size() > 1 && CombatSolver.wants(seatIndex())) {
            try {
                final NetAgent agent = solverAgent();
                final forge.game.combat.Combat combat = getGame().getPhaseHandler().getCombat();
                if (agent != null && combat != null) {
                    final Map<Card, Integer> m = new CombatSolver(this, agent, player).chooseDamage(combat, attacker,
                            new java.util.ArrayList<>(blockers), damageDealt, defender);
                    if (m != null) {
                        return m;
                    }
                }
            } catch (RuntimeException e) {
                Failures.fail("ExternalController.assignCombatDamage", e);
                // fall back to the plain division
            }
        }
        return assignLethalDownOrder(attacker, blockers, damageDealt, defender);
    }

    /**
     * Our damage assignment (see {@link #assignCombatDamage}), shared with {@link RolloutController} so a combat
     * rolled forward on a game copy assigns damage exactly as the live seat would. One implementation, by design.
     */
    static Map<Card, Integer> assignLethalDownOrder(Card attacker, CardCollectionView blockers, int damageDealt,
                                                    GameEntity defender) {
        Map<Card, Integer> out = new java.util.LinkedHashMap<>();
        if (blockers == null || damageDealt <= 0) {
            return out;
        }
        boolean deathtouch = attacker != null && attacker.hasKeyword(forge.game.keyword.Keyword.DEATHTOUCH);
        boolean trample = attacker != null && attacker.hasKeyword(forge.game.keyword.Keyword.TRAMPLE);
        int left = damageDealt;
        Card last = null;
        java.util.List<Card> order = new java.util.ArrayList<>();
        for (Card b : blockers) {
            order.add(b);
        }
        if (attacker != null && order.size() > 1) {
            // the default kill, the one the search predicts a band with where it makes no choice (DamageSplit), on the
            // blockers in id order as the search lists them
            order.sort(java.util.Comparator.comparingInt(Card::getId));
            final int[] need = DamageSplit.need(attacker, order);
            final boolean[] immune = DamageSplit.immune(attacker, order, need);
            final int[] ord = DamageSplit.order(order, need, immune, damageDealt);
            final java.util.List<Card> re = new java.util.ArrayList<>();
            for (int i : ord) {
                re.add(order.get(i));
            }
            order = re;
        }
        for (Card b : order) {
            if (left <= 0) {
                break;
            }
            int lethal = Math.max(0, b.getLethalDamage());
            if (deathtouch && lethal > 0) {
                lethal = 1;   // any nonzero damage from a deathtouch source is lethal
            }
            // the damage is divided freely (no assignment order under the rules our games run): none to a blocker that
            // would prevent all of it (protection from the attacker's colour, Fog Bank) -- it goes to the next one
            if (attacker != null && forge.ai.ComputerUtilCombat.predictDamageTo(b, Math.max(1, lethal), attacker, true) <= 0) {
                continue;
            }
            int give = Math.min(lethal, left);
            if (give > 0) {
                out.put(b, give);
                left -= give;
            }
            last = b;
            if (give < lethal) {
                break;        // could not finish this blocker; nothing may be assigned past it
            }
        }
        if (left > 0) {
            // Only reachable when every blocker already has lethal.
            if (trample && defender != null) {
                out.put(null, left);        // null key = the defender (see Combat.assignCombatDamage)
            } else if (last != null) {
                out.merge(last, left, Integer::sum);
            }
        }
        return out;
    }

    @Override
    public boolean isAI() {
        // External agents are not Forge AI — returning true breaks priority pass semantics.
        return false;
    }

    /** Diagnostic for task #15: auto-resolve single-option windows AND log each one. */
    private static final boolean AUTO_FORCED = AzFlags.on("autoforced");

    boolean onlyPassAvailable() {
        if (pendingOptions.isEmpty()) {
            return false;
        }
        for (ExternalDecisionOption opt : pendingOptions) {
            if (!opt.isPass) {
                return false;
            }
        }
        return true;
    }

    int autoPickMoveId() {
        if (pendingOptions.isEmpty()) {
            return 0;
        }
        if ("mulligan".equals(decisionType) || "mulligan_scry".equals(decisionType)) {
            for (ExternalDecisionOption opt : pendingOptions) {
                if (!opt.isPass && opt.moveId > 0) {
                    return opt.moveId;
                }
            }
        }
        if ("discard".equals(decisionType)) {
            for (ExternalDecisionOption opt : pendingOptions) {
                if (!opt.isPass) {
                    return opt.moveId;
                }
            }
        }
        for (ExternalDecisionOption opt : pendingOptions) {
            if (!opt.isPass) {
                return opt.moveId;
            }
        }
        return 0;
    }

    /**
     * Let Forge's real AI make a card selection for a forge_ai seat.
     *
     * *** WITHOUT THIS FORGE DOES NOT CHOOSE. *** computeForgeAiMoveId only special-cases
     * "spell" and "mulligan"; everything else falls through to autoPickMoveId, which returns the
     * FIRST non-pass option: every discard and mulligan_bottom would take position 0, whatever
     * the option count.
     *
     * Returns null when this is not a live forge_ai seat, so the normal external path runs. The
     * isSimulating() guard matters: a search copy asks these questions constantly and its answers
     * are hypotheticals.
     */
    private List<Card> forgeAiCardChoice(CardCollectionView pool,
                                         java.util.concurrent.Callable<CardCollectionView> aiPick) {
        // Re-entrancy guard. super.chooseCardsToDiscardToMaximumHandSize delegates to
        // chooseCardsToDiscardFrom, which is OUR override, which would try to delegate again --
        // the inner call would then answer the outer one. While delegating, our overrides must
        // behave like plain super calls.
        if (delegatingCardChoice || isSimulating() || !isForgeAiSession() || pool == null) {
            return null;
        }
        try {
            delegatingCardChoice = true;
            CardCollectionView picked = runWithForgeAi(aiPick);
            if (picked == null || picked.isEmpty()) {
                return null;                 // fall back to the external path rather than invent one
            }
            List<Card> chosen = new ArrayList<>();
            for (Card c : picked) {
                chosen.add(c);
            }
            return chosen;
        } catch (Throwable t) {
            Failures.fail("ExternalController.forgeAiCardChoice", t);
            return null;
        } finally {
            delegatingCardChoice = false;
        }
    }

    private volatile boolean delegatingCardChoice = false;

    private List<Card> chooseCardsFromCollection(CardCollectionView cards, int min, int max, String title, String decisionTypeName) {
        if (cards == null || cards.isEmpty()) {
            return Collections.emptyList();
        }
        List<Card> remaining = new ArrayList<>();
        for (Card card : cards) {
            remaining.add(card);
        }
        List<Card> chosen = new ArrayList<>();
        Set<Integer> pickedIds = new HashSet<>();
        final CardChoice prevChoice = cardChoice;
        final CardChoice pc = resolutionChoice(decisionTypeName, remaining, min, max);
        cardChoice = pc;
        try {
        while (chosen.size() < max && !remaining.isEmpty()) {
            // one option per interchangeable set of the cards left, re-collapsed at every pick (collapseChoices); the
            // resolution search reads its candidates by option position, so it gets the same list
            final List<Card> offered = collapseChoices(remaining);
            if (pc != null) {
                pc.cands().clear();
                pc.cands().addAll(offered);
                pc.chosen().clear();
                pc.chosen().addAll(chosen);
            }
            List<ExternalDecisionOption> moveOptions = new ArrayList<>();
            if (chosen.size() >= min) {
                moveOptions.add(ExternalDecisionOption.pass("done"));
            }
            for (int i = 0; i < offered.size(); i++) {
                final ExternalDecisionOption co = ExternalDecisionSupport.cardOption(i + 1, offered.get(i),
                        decisionTypeName, getPlayer());
                // a card of THEIRS we choose for them to discard: how much of ours it answers, and our answers to it
                if ("discard".equals(decisionTypeName) && getPlayer() != null
                        && !getPlayer().equals(offered.get(i).getOwner())) {
                    co.threatFeat = AltAnswers.threat(getPlayer(), offered.get(i));
                }
                moveOptions.add(co);
            }
            String prompt = title + " (" + chosen.size() + "/" + min + "-" + max + ")";
            int moveId = waitForChoice(decisionTypeName, prompt, moveOptions);
            if (moveId <= 0) {
                if (chosen.size() >= min) {
                    break;
                }
                return Collections.emptyList();
            }
            int idx = moveId - 1;
            if (idx < 0 || idx >= offered.size()) {
                continue;
            }
            Card picked = offered.get(idx);
            chosen.add(picked);
            pickedIds.add(picked.getId());
            remaining.removeIf(c -> pickedIds.contains(c.getId()));
        }
        } finally {
            cardChoice = prevChoice;
        }
        return chosen.size() >= min ? chosen : Collections.emptyList();
    }

    private int chooseNumberRange(SpellAbility sa, String title, int min, int max) {
        if (forgeSeatSub()) {
            return forgeAnswered(() -> super.chooseNumber(sa, title, min, max),
                    () -> chooseNumberRangeOurs(sa, title, min, max));
        }
        return chooseNumberRangeOurs(sa, title, min, max);
    }

    private int chooseNumberRangeOurs(SpellAbility sa, String title, int min, int max) {
        if (useForgeAiDelegate()) {
            return super.chooseNumber(sa, title, min, max);
        }
        if (min >= max) {
            return min;
        }
        List<ExternalDecisionOption> moveOptions = new ArrayList<>();
        int cap = Math.min(max, min + 31);
        for (int value = min; value <= cap; value++) {
            moveOptions.add(new ExternalDecisionOption(value - min + 1, String.valueOf(value), "number", value, "", false));
        }
        int moveId = waitForChoice("number", title == null ? "Choose a number" : title, moveOptions);
        if (moveId <= 0) {
            return min;
        }
        return min + moveId - 1;
    }

    private static String colorName(byte color) {
        return switch (color) {
            case 1 -> "White";
            case 2 -> "Blue";
            case 3 -> "Black";
            case 4 -> "Red";
            case 5 -> "Green";
            default -> "Color " + color;
        };
    }


    private List<SpellAbility> enumerateLegal() {
        return LegalMoves.enumerateLegalFor(getGame(), getPlayer());
    }

    /** Casts chosen with a plan that no longer paid when they executed (dropped instead of handed to Forge's payer). */
    static final java.util.concurrent.atomic.AtomicLong EXEC_NO_PLAN = new java.util.concurrent.atomic.AtomicLong();

    private ExternalDecisionOption spellOption(int moveId, SpellAbility sa) {
        return spellOption(moveId, sa, -1, null);
    }

    private ExternalDecisionOption spellOption(int moveId, SpellAbility sa, int targetId,
                                               ManaPlans.Commitment plan) {
        return spellOption(moveId, sa, targetId, plan, null);
    }

    /**
     * The modes of a choose-ONE charm, each its own candidate, or null to leave the charm whole (the mode is then
     * its own decision during the cast). Only exactly one mode, chosen by its caster, with no repeat, entwine or
     * randomness: a choose-two charm's modes are not independent actions, and the rest are not ours to choose.
     */
    /** Activated abilities not offered because they would resolve to nothing ({@link #doesNothing}). */
    static final java.util.concurrent.atomic.AtomicLong NOTHING_ABILITY_DROPPED = new java.util.concurrent.atomic.AtomicLong();
    /** Modes not offered because they would resolve to nothing ({@link #doingModes}). */
    static final java.util.concurrent.atomic.AtomicLong NOTHING_MODE_DROPPED = new java.util.concurrent.atomic.AtomicLong();

    /** Does any link of {@code sa}'s chain meet its resolution conditions, as Forge checks them when it resolves? One
     *  none of whose links does resolves to nothing (a Cleanup link does nothing either way). */
    static boolean resolvesToSomething(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            if (x.getApi() == forge.game.ability.ApiType.Cleanup) {
                continue;
            }
            if (x.getActivatingPlayer() == null && sa.getActivatingPlayer() != null) {
                x.setActivatingPlayer(sa.getActivatingPlayer());
            }
            if (x.metConditions()) {
                return true;
            }
        }
        return false;
    }

    /** Does a link of {@code sa}'s chain carry a resolution condition (ConditionPresent, ConditionCheckSVar, ...)? */
    private static boolean hasResolutionCondition(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            for (String k : x.getMapParams().keySet()) {
                if (k.startsWith("Condition")) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * *** AN ABILITY THAT WOULD RESOLVE TO NOTHING IS NOT OFFERED. *** (Kellan, Planar Trailblazer's level-ups: "if he is
     * a Scout, he becomes a Detective", "if he is a Detective, he becomes a 3/2 double strike": Forge offers both whatever
     * he is, so the policy was asked to pay for a level he already had or could not take yet.) An activated ability whose
     * cost is mana alone and none of whose links meets its resolution condition now. Also one that rewrites its own host
     * (an Animate) under a condition on that host while our own activation of it is still on the stack: the first to
     * resolve changes what the condition reads, so the second resolves to nothing. A cost that taps, sacrifices or
     * discards does something whatever the effect does, so such an ability stays offered.
     */
    boolean doesNothing(SpellAbility sa) {
        try {
            if (sa == null || !sa.isActivatedAbility() || sa.isManaAbility() || sa.isLandAbility() || sa.isPwAbility()
                    || sa.getPayCosts() == null || !sa.getPayCosts().isOnlyManaCost() || !hasResolutionCondition(sa)) {
                return false;
            }
            if (sa.getActivatingPlayer() == null) {
                sa.setActivatingPlayer(getPlayer());
            }
            if (!resolvesToSomething(sa)) {
                return true;
            }
            final Card host = sa.getHostCard();
            if (host == null || sa.getApi() != forge.game.ability.ApiType.Animate
                    || !String.valueOf(sa.getParam("ConditionPresent")).startsWith("Card.Self")) {
                return false;
            }
            for (forge.game.spellability.SpellAbilityStackInstance si : getGame().getStack()) {
                final SpellAbility x = si.getSpellAbility();
                if (x != null && x.getHostCard() != null && x.getHostCard().getId() == host.getId()
                        && getPlayer().equals(x.getActivatingPlayer())
                        && java.util.Objects.equals(x.getDescription(), sa.getDescription())) {
                    return true;
                }
            }
            return false;
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.doesNothing", e);
            return false;
        }
    }

    /**
     * *** A MODE THAT WOULD RESOLVE TO NOTHING IS NOT OFFERED. *** (Sylvan Scavenging: "create a 3/3 Raccoon if you control
     * a creature with power 4 or greater" -- without one, that mode does nothing, and the policy took it.) {@code modes}
     * less those none of whose links meets its resolution condition now, read with {@code sa}'s activating player; all of
     * them when every one would do nothing (a choice must still be made).
     */
    static List<AbilitySub> doingModes(SpellAbility sa, List<AbilitySub> modes) {
        if (modes == null || modes.size() < 2) {
            return modes;
        }
        try {
            final List<AbilitySub> out = new ArrayList<>();
            for (AbilitySub m : modes) {
                if (m.getActivatingPlayer() == null && sa != null && sa.getActivatingPlayer() != null) {
                    m.setActivatingPlayer(sa.getActivatingPlayer());
                }
                if (!hasResolutionCondition(m) || resolvesToSomething(m)) {
                    out.add(m);
                }
            }
            if (out.isEmpty() || out.size() == modes.size()) {
                return modes;
            }
            NOTHING_MODE_DROPPED.addAndGet(modes.size() - out.size());
            return out;
        } catch (RuntimeException e) {
            Failures.fail("ExternalController.doingModes", e);
            return modes;
        }
    }

    static List<AbilitySub> expandableModes(SpellAbility sa) {
        try {
            if (sa == null || sa.getApi() != forge.game.ability.ApiType.Charm || sa.isCopied() || sa.isEntwine()
                    || sa.hasParam("CanRepeatModes") || sa.hasParam("Random") || sa.hasParam("Chooser")
                    || sa.hasParam("Optional")) {
                return null;
            }
            final Card src = sa.getHostCard();
            final int num = forge.game.ability.AbilityUtils.calculateAmount(src,
                    sa.getParamOrDefault("CharmNum", "1"), sa);
            final int min = sa.hasParam("MinCharmNum")
                    ? forge.game.ability.AbilityUtils.calculateAmount(src, sa.getParam("MinCharmNum"), sa) : num;
            if (num != 1 || min != 1) {
                return null;
            }
            final List<AbilitySub> modes = doingModes(sa, forge.game.ability.effects.CharmEffect.makePossibleOptions(sa));
            return modes == null || modes.isEmpty() ? null : modes;
        } catch (Throwable t) {
            Failures.fail("ExternalController.expandableModes", t);
            return null;
        }
    }

    private ExternalDecisionOption spellOption(int moveId, SpellAbility sa, int targetId,
                                               ManaPlans.Commitment plan, AbilitySub mode) {
        String cardName = sa.getHostCard() == null ? "" : sa.getHostCard().getName();
        String desc = ExternalDecisionSupport.describeSpell(sa);
        // The charm as it would resolve with this mode: a feature copy, never cast. The live cast attaches the mode
        // itself (CharmEffect.chainAbilities via chooseModeForAbility).
        SpellAbility featureSa = null;
        if (mode != null) {
            String md = mode.getStackDescription();
            if (md == null || md.isBlank()) {
                md = mode.getDescription();
            }
            desc = desc + " {mode: " + md + "}";
            try {
                featureSa = sa.copy(getPlayer());
                featureSa.setSubAbility(null);
                featureSa.appendSubAbility((AbilitySub) mode.copy(getPlayer()));
            } catch (Throwable t) {
                Failures.fail("ExternalController.spellOption.charmCopy", t);
                featureSa = null;
                CHARM_FEATURE_COPY_FAILED.incrementAndGet();
            }
        }
        final SpellAbility pairSa = featureSa != null ? featureSa : sa;
        final FightSearch.Ctx fightCtx = CandidateFeatures.FIGHT.get();
        if (fightCtx != null) {
            desc = desc + " {fighter: " + ExternalDecisionSupport.describeEntity(fightCtx.fighter()) + "}";
        }
        int secondaryId = -1;
        boolean targetIsPlayer = false;
        boolean targetOwned = true;
        if (targetId >= 0) {
            GameEntity t = findTargetEntity(targetId);
            if (t != null) {
                desc = desc + " -> " + ExternalDecisionSupport.describeEntity(t);
                secondaryId = targetId;
                Player decider = getPlayer();
                if (t instanceof Player p) {
                    targetIsPlayer = true;
                    targetOwned = p.equals(decider);
                } else if (t instanceof Card c) {
                    targetOwned = decider != null && decider.equals(c.getController());
                }
            }
        }
        if (plan != null && plan.acts()) {
            // Two candidates that differ ONLY by which lands pay are otherwise indistinguishable in
            // a log or a decision dump; name the sources so a divergence is readable.
            StringBuilder sb = new StringBuilder(desc).append(" [pay:");
            for (int i = 0; i < plan.names.length; i++) {
                sb.append(i == 0 ? " " : ", ").append(plan.names[i]);
            }
            desc = sb.append(']').toString();
        }
        // A TARGETED SPELL IS A PAIRING TOO. "Deal 3 damage to target creature" turns on the
        // damage amount and the target's remaining toughness, and neither was a feature anywhere:
        // the amount lived only inside the card's text embedding. See CandidateFeatures.
        float[] interact = null;
        float[] altFeat = null;
        float[] threatFeat = null;
        float[] protectFeat = null;
        // the most X the option can pay (XDecision.xBound), read by its amount features: Heat Ray at this target says
        // what it can deal and whether that kills, as Lightning Bolt's option does; no X is decided to build a feature
        final Integer ox = spellXBoundFor(moveId, sa);
        if (secondaryId >= 0) {
            GameEntity te = findTargetEntity(secondaryId);
            if (te instanceof Card tc) {
                // a damage chain pairs its target with the link that hits it (damageChainLink), not the first link
                final SpellAbility pairLink = damageChainLink(sa) != null ? damageChainLink(sa) : pairSa;
                interact = CandidateFeatures.withOptionX(pairSa, ox, () -> CandidateFeatures.spellPairing(pairLink, tc));
                altFeat = AltAnswers.of(getPlayer(), sa, tc);
                threatFeat = AltAnswers.threatOfTarget(getPlayer(), tc);
                protectFeat = Protect.forOwnTarget(getPlayer(), sa, tc);
            }
        }
        ExternalDecisionOption opt = new ExternalDecisionOption(
                moveId,
                desc,
                sa.isLandAbility() ? "land" : "spell",
                sa.getHostCard() == null ? -1 : sa.getHostCard().getId(),
                secondaryId,
                cardName,
                false,
                false, true,
                targetIsPlayer, targetOwned,
                plan == null ? "" : plan.signature,
                plan == null ? null : plan.residual,
                plan == null ? 0 : plan.sideEffectCount
        );
        // The ability the option would play, so CandidateFeatures can say WHAT the action does --
        // its ApiType, cost and source zone. Without it two abilities of one permanent aimed at the
        // same target are byte-identical to the net.
        opt.sourceAbility = sa;
        opt.featureAbility = featureSa;
        opt.x = ox;
        opt.interactFeat = interact;
        opt.altFeat = altFeat;
        opt.threatFeat = threatFeat;
        opt.protectFeat = protectFeat;
        if (sa.isLandAbility() && sa.getHostCard() != null) {
            opt.landFeat = ManaPlans.landUnlock(getPlayer(), sa.getHostCard());
        }
        return opt;
    }

    static final java.util.concurrent.atomic.AtomicLong CHARM_FEATURE_COPY_FAILED =
            new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHARM_MODE_STAGED = new java.util.concurrent.atomic.AtomicLong();
    /** Basic-land fetches (a spell or mode putting a basic land from the library into the hand) held back by the rule
     *  (landFetchEnables), and offered. */
    static final java.util.concurrent.atomic.AtomicLong LAND_FETCH_HELD = new java.util.concurrent.atomic.AtomicLong(),
            LAND_FETCH_OFFERED = new java.util.concurrent.atomic.AtomicLong();

    /** Does {@code sa} put a basic land from our library into our hand (Bushwhack's first mode)? */
    static boolean fetchesBasicToHand(SpellAbility sa) {
        return sa != null && sa.getApi() == forge.game.ability.ApiType.ChangeZone
                && "Library".equals(sa.getParam("Origin")) && "Hand".equals(sa.getParam("Destination"))
                && String.valueOf(sa.getParam("ChangeType")).contains("Land.Basic");
    }

    /**
     * *** A LAND FETCH IS A LAND DROP THAT ENABLES A SPELL, OR IT IS NOT OFFERED (the user's rule). *** Fetching a basic
     * spends the card and a mana for a land; the pilot cashed Bushwhack in for one most of the time, in 17-land decks that
     * rarely lack one. The fetch is offered only when (1) no land is in hand, so the basic is the next land drop, and (2)
     * one more land enables a spell in hand that our mana sources cannot cast now: by count (it costs one more than we
     * make) or by colour (it needs a colour no source of ours makes, and a basic of that colour is in the library).
     * Sources are every permanent of ours with a mana ability, tapped or not: the question is what the deck can cast,
     * not what is open this instant. Colour requirements count only shards one colour must pay (a hybrid or Phyrexian
     * shard can be paid otherwise); an X spell needs one more than its printed cost.
     */
    static boolean landFetchEnables(Player me) {
        if (me == null) {
            return false;
        }
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            if (c.isLand()) {
                return false;
            }
        }
        final int[] src = new int[6];                       // [total, W, U, B, R, G]
        for (Card c : me.getCardsIn(ZoneType.Battlefield)) {
            if (c.getManaAbilities().isEmpty()) {
                continue;
            }
            src[0]++;
            for (int k = 0; k < 5; k++) {
                final String col = "WUBRG".substring(k, k + 1);
                for (SpellAbility ma : c.getManaAbilities()) {
                    if (RaceFeatures.canProduce(ma, col, c)) {
                        src[k + 1]++;
                        break;
                    }
                }
            }
        }
        final boolean[] basicIn = new boolean[5];           // a basic of each colour still in the library
        for (Card c : me.getCardsIn(ZoneType.Library)) {
            if (c.isBasicLand()) {
                final String[] types = {"Plains", "Island", "Swamp", "Mountain", "Forest"};
                for (int k = 0; k < 5; k++) {
                    basicIn[k] |= c.getType().hasSubtype(types[k]);
                }
            }
        }
        for (Card c : me.getCardsIn(ZoneType.Hand)) {
            final ManaCost mc = c.getManaCost();
            if (mc == null || mc.isNoCost()) {
                continue;
            }
            int need = mc.getCMC();
            final int[] pips = new int[5];
            for (forge.card.mana.ManaCostShard sh : mc) {
                if (sh == null || "GENERIC".equals(sh.name())) {
                    continue;
                }
                if ("X".equals(sh.name()) || "COLORED_X".equals(sh.name())) {
                    need++;
                    continue;
                }
                final int k = java.util.Arrays.asList("WHITE", "BLUE", "BLACK", "RED", "GREEN").indexOf(sh.name());
                if (k >= 0) {                               // a plain coloured pip; hybrids, two-brids, Phyrexian pay otherwise
                    pips[k]++;
                }
            }
            if (castableWith(need, pips, src, -1)) {
                continue;                                   // castable now: not a spell a land enables
            }
            for (int x = 0; x < 5; x++) {
                if (basicIn[x] && castableWith(need, pips, src, x)) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Castable from {@code src} [total, W..G] plus one more basic of colour {@code extra} (-1: none)? */
    private static boolean castableWith(int need, int[] pips, int[] src, int extra) {
        if (src[0] + (extra >= 0 ? 1 : 0) < need) {
            return false;
        }
        for (int k = 0; k < 5; k++) {
            if (pips[k] > src[k + 1] + (k == extra ? 1 : 0)) {
                return false;
            }
        }
        return true;
    }

    /** Charm modes offered through the fight search (one option per victim a creature of ours eats). */
    static final java.util.concurrent.atomic.AtomicLong CHARM_FIGHT_MODES = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHARM_MODE_LOST = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CHARM_MODE_UNMAPPED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong TRIGGER_TARGETS_OURS = new java.util.concurrent.atomic.AtomicLong();


    /** A card this player controls, by id -- for resolving a bundled plan's source ids. */
    /** The target key and mana plan bundled into the spell option with this move id, as the live cast would apply
     *  them (-1 / null when the option bundles none). Valid while these options are the pending ones. */
    /** The fighter fight option {@code moveId} casts with (FightSearch), or -1. */
    int spellFighterFor(int moveId) {
        final Integer f = pendingSpellFighters.get(moveId - 1);
        return f == null ? -1 : f;
    }

    /**
     * An option's targets on a cast being built ({@code tsa}: the spell's first targeted link): its bundled target, or a
     * fight option's fighter on that link and its victim ({@code key}) on the next targeted link.
     */
    static boolean applyOptionTargets(SpellAbility tsa, int key, int fighterKey) {
        if (fighterKey < 0) {
            return applyBundledTarget(tsa, key);
        }
        if (!applyBundledTarget(tsa, fighterKey)) {
            return false;
        }
        for (SpellAbility x = tsa.getSubAbility(); x != null; x = x.getSubAbility()) {
            if (x.usesTargeting()) {
                x.setActivatingPlayer(tsa.getActivatingPlayer());
                return applyBundledTarget(x, key);
            }
        }
        return false;
    }

    /** The mode spell option {@code moveId} casts with (a modal spell's), or null. */
    AbilitySub spellModeFor(int moveId) {
        final List<AbilitySub> m = pendingSpellModes;
        return moveId >= 1 && moveId <= m.size() ? m.get(moveId - 1) : null;
    }

    int spellTargetFor(int moveId) {
        final List<Integer> t = pendingSpellTargets;
        return moveId >= 1 && moveId <= t.size() ? t.get(moveId - 1) : -1;
    }

    /**
     * The X spell option {@code moveId} plays (XDecision.xOf: decided once per decision), or null when it pays none or
     * is not the current spell decision's option for {@code sa}.
     */
    Integer spellXFor(int moveId, SpellAbility sa) {
        if (!isSpellOption(moveId, sa)) {
            return null;
        }
        final XExpand.Choice c = xDecision.xOf(moveId - 1);
        return c == null ? null : c.x();
    }

    /** The most X spell option {@code moveId} can pay, without deciding it (XDecision.xBound), or null as spellXFor. */
    Integer spellXBoundFor(int moveId, SpellAbility sa) {
        return isSpellOption(moveId, sa) ? xDecision.xBound(moveId - 1) : null;
    }

    /** Whether {@code moveId} is a spell option of the current decision and its ability is {@code sa}. */
    private boolean isSpellOption(int moveId, SpellAbility sa) {
        final List<SpellAbility> p = pendingSpells;
        return sa != null && moveId >= 1 && moveId <= p.size() && p.get(moveId - 1) == sa;
    }

    /** The entity a bundled target key names in the live game, or null (-1, or gone). */
    GameEntity bundledTargetEntity(int key) {
        return key < 0 ? null : findTargetEntity(key);
    }

    /** The pre-combat root's payment for option {@code moveId} (PreCombat.convokePlans: the convoke set its attack search
     *  chose), in place of the plan the option was offered with; the live cast pays it. */
    void replaceSpellPlan(int moveId, ManaPlans.Commitment plan) {
        final List<ManaPlans.Commitment> p = new ArrayList<>(pendingSpellPlans);
        if (moveId >= 1 && moveId <= p.size() && plan != null) {
            p.set(moveId - 1, plan);
            pendingSpellPlans = p;
        }
    }

    ManaPlans.Commitment spellPlanFor(int moveId) {
        final List<ManaPlans.Commitment> p = pendingSpellPlans;
        return moveId >= 1 && moveId <= p.size() ? p.get(moveId - 1) : null;
    }

    /**
     * *** A COPY'S ABILITY IS AIMED FROM SCRATCH, EVERY PART OF IT. *** A copied ability keeps the targets its source held,
     * and those are objects of the source game; resetTargets clears only the part it is called on. A probe that reset
     * only the root of Jace, Memory Adept's +1 resolved its mill at the LIVE player still held by the sub-ability, and
     * the live library lost its top card.
     */
    static void resetAllTargets(SpellAbility sa) {
        for (SpellAbility x = sa; x != null; x = x.getSubAbility()) {
            // *** clearTargets, AS FORGE'S OWN TARGETING DOES, NOT resetTargets. *** A divided spell's total (Flames
            // of the Firebrand's 3) is computed only by clearTargets; after resetTargets alone the copy's cast had
            // nothing still to divide, its bundled target was allocated 0, and the spell resolved for no damage --
            // so every copy (the fizzle veto's, the pre-combat search's) read it as changing nothing
            if (x.usesTargeting()) {
                x.clearTargets();
            } else {
                x.resetTargets();
            }
        }
    }

    /** The bundled target applied to {@code sa} exactly as {@link #chooseTargetsFor} applies it live, divided
     *  allocation included. False when that target is not among the ability's legal candidates. */
    static boolean applyBundledTarget(SpellAbility sa, int key) {
        final TargetRestrictions tr = sa.getTargetRestrictions();
        if (tr == null) {
            return false;
        }
        for (GameEntity c : ExternalDecisionSupport.filterTargetCandidates(sa, tr)) {
            if (targetKey(c) == key) {
                sa.getTargets().add(azOnStack(sa, tr, c));      // a spell on the stack as the spell, as live casting does
                if (sa.isDividedAsYouChoose()) {
                    sa.addDividedAllocation(c, sa.getStillToDivide());
                }
                return sa.isTargetNumberValid();
            }
        }
        return false;
    }

    private Card findBattlefieldCard(int cardId) {
        Player p = getPlayer();
        if (p == null) {
            return null;
        }
        for (Card c : p.getZone(ZoneType.Battlefield).getCards()) {
            if (c.getId() == cardId) {
                return c;
            }
        }
        return null;
    }

    /**
     * Our seat's payment: the chosen plan is carried out first ({@link PaymentExecutor#floatChosen}: its mana floated,
     * its choices applied to the cost, convoke and delve staged), then Forge pays what is left from the pool. A seat
     * Forge's AI plays pays Forge's way, whole: its cast executes after the delegate flag of the decision that chose it
     * is cleared, so the guard asks for the seat as well as the flag. A lookahead copy's payment never comes here:
     * every copy cast runs under RolloutController.runAsOurs, which pays by the judge's plan.
     */
    @Override
    public boolean payManaCost(ManaCost toPay, CostPartMana costPartMana, SpellAbility sa,
                               String prompt, ManaConversionMatrix matrix, boolean effect) {
        ManaPlans.enterPayment();
        try {
            return payManaCostPaying(toPay, costPartMana, sa, prompt, matrix, effect);
        } finally {
            ManaPlans.exitPayment();
        }
    }

    /** {@link #payManaCost}'s body, inside the payment mark (ManaPlans.inPayment). */
    private boolean payManaCostPaying(ManaCost toPay, CostPartMana costPartMana, SpellAbility sa,
                               String prompt, ManaConversionMatrix matrix, boolean effect) {
        if (useForgeAiDelegate() || isForgeAiSession()) {
            return super.payManaCost(toPay, costPartMana, sa, prompt, matrix, effect);
        }
        final ManaCost due = payment.floatChosen(toPay, sa, effect);
        final boolean wasLive = payment.enterLive();
        try {
            return super.payManaCost(due, costPartMana, sa, prompt, matrix, effect);
        } finally {
            payment.exitLive(wasLive);
        }
    }




    /** Locate a bundled-target entity (creature/player) by id in the current game, for descriptions. */
    /**
     * *** A PLAYER AND A CARD CAN SHARE AN ID. *** Forge numbers players and cards independently, so a bundled
     * target stored as a bare id was ambiguous: the lookup scanned player 0, player 0's permanents, then player 1,
     * and our own player id matched an opponent's creature first. The net was then shown "Lava Axe at Vampire
     * Aristocrat, 5 damage, kills it" while the cast resolved the same id against the spell's legal targets --
     * players only -- and hit our own face. Players therefore live in their own key range.
     */
    static final int PLAYER_TARGET_BASE = 1 << 28;

    static int targetKey(GameEntity t) {
        return t instanceof Player ? PLAYER_TARGET_BASE + t.getId() : t.getId();
    }

    GameEntity findTargetEntity(int key) {
        Game g = getGame();
        if (g == null) {
            return null;
        }
        if (key >= PLAYER_TARGET_BASE) {
            for (Player p : g.getPlayers()) {
                if (p.getId() == key - PLAYER_TARGET_BASE) {
                    return p;
                }
            }
            return null;
        }
        // each battlefield's id table, not a walk; a phased-out card is not in the battlefield's view
        for (Player p : g.getPlayers()) {
            final forge.game.zone.Zone bf = p.getZone(ZoneType.Battlefield);
            final Card c = ZoneCarriers.byId(bf, key, () -> ((forge.game.zone.PlayerZoneBattlefield) bf).getCards(false));
            if (c != null && !c.isPhasedOut()) {
                return c;
            }
        }
        // *** NOT ONLY THE BATTLEFIELD. *** A reanimation spell targets a graveyard card and a counterspell a card on
        // the stack; a battlefield-only scan returned null for both, so those options carried no target at all and
        // every target of one spell encoded identically.
        return g.findById(key);
    }
}
