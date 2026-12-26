package forge.azbridge;

import forge.game.Game;
import forge.game.ability.ApiType;
import forge.game.card.Card;
import forge.game.cost.CostPart;
import forge.game.cost.CostTap;
import forge.game.phase.PhaseHandler;
import forge.game.player.Player;
import forge.game.spellability.SpellAbility;
import forge.game.zone.ZoneType;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * *** AN UNTAP-A-LAND ABILITY IS MANA, AND COUNTS TOWARD WHAT IS CASTABLE. *** A permanent whose ability is "{T}: untap
 * target land" (Voyaging Satyr) makes one more activation of a land: Nykthos tapped for its devotion, untapped, tapped
 * again. Forge's payment never uses it -- it is not a mana ability, it uses the stack -- so a spell payable only that way
 * was never offered, and the policy, left to discover "untap first, cast after" one decision at a time, untapped lands
 * in its second main phase with nothing to cast.
 *
 * <p>Here the mana planner prices it as one more activation of the land, and a spell that becomes payable only that way
 * is LEGAL (LegalMoves.enumerateLegalUncached), offered with that plan (side effect "untap with ..."). Picking
 * it plays the steps in order: float the land's mana if it is untapped, activate the untap aimed at it (the stack: the
 * opponent may respond), and at this seat's next priority with the stack empty, cast the spell -- the floated mana and
 * the land again paying for it. The steps after the pick are rule picks ({@link #pick}), never the policy's, so a
 * rollout never deviates from a plan half played. A plan whose spell is no longer castable then is dropped.
 *
 * <p>Recognised by the ability's EFFECT and COST (untap, a land target, paid by tapping itself or with loyalty alone),
 * never by card name. An untapper of up to N lands (Nissa, Worldwaker's +1) is N more activations, its step every land
 * the plan taps again. One untapper per spell: two untappers chain the same way but are not planned.
 */
final class UntapRamp {
    private UntapRamp() {
    }

    static final java.util.concurrent.atomic.AtomicLong LEGAL = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STARTED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FLOATED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong START_FAILED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong CAST = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong DROPPED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong DROP_PHASE = new java.util.concurrent.atomic.AtomicLong();
    /** A replay's prefix where the rule's pick differed from the base's recorded action: must stay 0. */
    static final java.util.concurrent.atomic.AtomicLong PREFIX_DISAGREE = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong DROP_MISSING = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FAIL_UNTAPPER = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong FAIL_FLOAT = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STEP_SKIPPED = new java.util.concurrent.atomic.AtomicLong();
    static final java.util.concurrent.atomic.AtomicLong STEP_PLANNED = new java.util.concurrent.atomic.AtomicLong();
    /** Trace only: the host card id of each player's pending spell, so the (static) enumeration can report on it. */
    static final Map<Player, Integer> PENDING_HOST = new com.google.common.collect.MapMaker().weakKeys().makeMap();

    static void traceEnum(Player p, String what) {
        if (TRACE && p != null && PENDING_HOST.containsKey(p)) {
            trace(p.getGame(), "enum for " + p + ": " + what);
        }
    }

    static boolean tracedHost(Player p, SpellAbility sa) {
        final Integer h = TRACE && p != null ? PENDING_HOST.get(p) : null;
        return h != null && sa.getHostCard() != null && sa.getHostCard().getId() == h;
    }

    /** -Daz.untaptrace: one line per plan event, for finding why a plan did not end in its cast. */
    static final boolean TRACE = AzFlags.on("untaptrace");

    private static void trace(Game g, String what) {
        trace(g, null, what);
    }

    static void trace(Game g, ExternalController ctl, String what) {
        if (TRACE && g != null) {
            final NetAgent a = ctl == null ? null : ctl.costSolverAgent();
            System.out.println("UNTAPTRACE game " + g.getId() + " [" + (a == null ? "?" : a.replayTag()) + "] turn "
                    + g.getPhaseHandler().getTurn() + " " + g.getPhaseHandler().getPhase() + " stack "
                    + g.getStack().size() + ": " + what);
        }
    }

    static String report() {
        return String.format("PLAN LEGALITY: %,d spells legal by the mana planner where Forge's "
                + "check refused%n", PLAN_LEGAL_N.get())
                + String.format("UNTAP RAMP: %,d spells legal only through an untap step, %,d plans "
                + "started (%,d floated a land first, %,d could not start: %,d untapper unavailable, %,d float failed), "
                + "%,d cast after the untap, %,d dropped (%,d turn or phase moved on, %,d spell not offered), %,d replay "
                + "prefix disagreements (must be 0); %,d step plans skipped (a land like one already without a plan), %,d run;"
                + " %,d held steps dropped (their untapper or land gone)%n",
                LEGAL.get(), STARTED.get(), FLOATED.get(), START_FAILED.get(), FAIL_UNTAPPER.get(), FAIL_FLOAT.get(),
                CAST.get(), DROPPED.get(), DROP_PHASE.get(), DROP_MISSING.get(), PREFIX_DISAGREE.get(), STEP_SKIPPED.get(),
                STEP_PLANNED.get(), STALE_DROPPED.get());
    }

    /** The untapper, its ability, the lands it untaps (one for "{T}: untap target land"; up to its target maximum for
     *  Nissa, Worldwaker's +1), for each the colour it is floated for first (-1: it is tapped already, nothing to
     *  float), and the plan the spell is priced with. */
    record Step(Card untapper, SpellAbility untapSa, List<Card> lands, int[] floatColors, ManaPlans.Commitment plan) {
    }

    /** The spell to cast once the untap has resolved: its ability, its bundled target key, the turn and phase. */
    record Pending(SpellAbility sa, int hostId, int targetKey, int turn, forge.game.phase.PhaseType phase) {
    }

    /**
     * A spell Forge's payment check refuses is legal when the mana
     * planner pays it from the board as it is. Forge's check does not count every source the way the planner does --
     * Nykthos's devotion ability, above all -- so a spell payable only with it was never offered, and the step after an
     * untap (Nykthos untapped, tapped again for its devotion) found its spell missing. The plan rides with the option,
     * and payment executes it (ExternalController.payManaCost). Checked only when the player has a source Forge may
     * misjudge (more than one mana per activation, or a mana cost to activate): otherwise the two agree.
     */
    static final java.util.concurrent.atomic.AtomicLong PLAN_LEGAL_N = new java.util.concurrent.atomic.AtomicLong();
    /** The controller of the player whose enumeration owns {@code sa}'s entries, or null (not ours). */
    private static ExternalController ctlOf(Player p) {
        return p != null && p.getController() instanceof ExternalController c ? c : null;
    }

    /** The enumerating player is the one the ability was set to activate for; its host's controller otherwise. */
    private static ExternalController ctlOf(SpellAbility sa) {
        if (sa == null) {
            return null;
        }
        final Player p = sa.getActivatingPlayer() != null ? sa.getActivatingPlayer()
                : sa.getHostCard() == null ? null : sa.getHostCard().getController();
        return ctlOf(p);
    }

    static void unplan(SpellAbility sa) {
        final ExternalController c = ctlOf(sa);
        if (c != null) {
            c.azPlanned.remove(sa);
        }
    }

    /** The planner's plan for a spell legal only by it, or null. */
    static ManaPlans.Commitment plannedOf(SpellAbility sa) {
        final ExternalController c = ctlOf(sa);
        return c == null ? null : c.azPlanned.get(sa);
    }

    /** Does this player have a source Forge's payment check may undercount? */
    static boolean misjudgedSources(List<ManaPlans.Source> payable) {
        for (ManaPlans.Source s : payable) {
            if (s.amount > 1 || !s.bundles.isEmpty()) {
                return true;
            }
            for (int c : s.cost) {
                if (c > 0) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Legal by the planner from the board as it is: records and returns its plan, or null. */
    static ManaPlans.Commitment planLegal(Player p, SpellAbility sa, List<ManaPlans.Source> payable) {
        final ExternalController ctl = ctlOf(p);
        if (ctl != null) {
            ctl.azPlanned.remove(sa);
        }
        if (ctl == null || sa == null || sa.isLandAbility() || sa.isManaAbility()) {
            return null;
        }
        final List<ManaPlans.Commitment> plans = ManaPlans.plansFrom(payable, sa, p);
        if (plans == null || plans.isEmpty()) {
            return null;
        }
        ctl.azPlanned.put(sa, plans.get(0));
        PLAN_LEGAL_N.incrementAndGet();
        return plans.get(0);
    }

    /**
     * Spells legal only through a step, from the enumeration of the decision being built, held by the player's own
     * controller (ExternalController.azUntapSteps). *** BY IDENTITY. *** SpellAbility (and Player) equality is by id, and
     * a rollout replay replays its base game's seed, so its abilities carry the base game's ids: an equals-keyed map
     * handed a replay the BASE game's step (its untapper tapped, a different game's card), and a land play matched a
     * spell's step by id.
     */
    static Step stepOf(SpellAbility sa) {
        final ExternalController c = ctlOf(sa);
        return c == null ? null : c.azUntapSteps.get(sa);
    }

    /**
     * The step {@code sa} needs to be paid NOW, or null when no plan needs one. *** EVERY PATH THAT PLAYS AN OPTION ASKS
     * THIS, NOT stepOf. *** Castability counts an untap step as mana for spells and abilities alike, but the map entry
     * castability left can be gone by the time the option is played, and an ability is also played by paths that build
     * no option (auto-regeneration): Rakshasa Deathdealer's regenerate, payable only by untapping Temple of Malady with
     * Voyaging Satyr, was then paid without the untap, refused, and offered again. The step is a function of the board,
     * so it is rebuilt here when the planner says nothing pays {@code sa} without one; when something does, there is no
     * step, whatever an older question left in the map.
     */
    static Step stepNow(Player p, SpellAbility sa) {
        if (p == null || sa == null || sa.isManaAbility() || sa.isLandAbility()
                || ManaPlans.hasPlan(sa, p) != Boolean.FALSE) {
            return null;
        }
        final Step held = stepOf(sa);
        final List<SpellAbility> u = untappers(p);
        if (held != null) {
            if (playable(held, u)) {
                return held;
            }
            // *** A HELD STEP IS THE BOARD IT WAS BUILT ON. *** Kept after its Arbor Elf died, it was offered with the
            // spell, its plan tapping the Forest twice with nothing left to untap it
            forget(sa);
            STALE_DROPPED.incrementAndGet();
        }
        return u.isEmpty() ? null : step(p, sa, u);
    }

    static final java.util.concurrent.atomic.AtomicLong STALE_DROPPED = new java.util.concurrent.atomic.AtomicLong();

    /** Can {@code st} still be played: its land in play and one of {@code untappers} (activatable now) its untapper's,
     *  able to target that land? */
    private static boolean playable(Step st, List<SpellAbility> untappers) {
        for (Card land : st.lands()) {
            if (land == null || !land.isInPlay()) {
                return false;
            }
        }
        for (SpellAbility x : untappers) {
            if (x.getHostCard() != st.untapper()) {
                continue;
            }
            boolean all = true;
            for (Card land : st.lands()) {
                all &= x.canTarget(land);
            }
            if (all) {
                return true;
            }
        }
        return false;
    }

    static void forget(SpellAbility sa) {
        final ExternalController c = ctlOf(sa);
        if (c != null) {
            c.azUntapSteps.remove(sa);
        }
    }

    private static boolean tapsOnlyItself(SpellAbility sa) {
        if (sa.getPayCosts() == null || !sa.getPayCosts().hasTapCost()) {
            return false;
        }
        for (CostPart p : sa.getPayCosts().getCostParts()) {
            if (!(p instanceof CostTap)) {
                return false;
            }
        }
        return true;
    }

    /** This player's untap-a-land abilities that can be activated now. */
    static List<SpellAbility> untappers(Player p) {
        if (p == null || !ExternalController.livePlayer(p)) {
            return new ArrayList<>();        // a lookahead copy keeps Forge's legality: nothing there plays the step out
        }
        // the hosts are kept by the mana table; only they are read
        final List<SpellAbility> t = ManaTable.untappers(p);
        if (t != null) {
            return t;
        }
        final List<SpellAbility> out = new ArrayList<>();
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isTapped()) {
                untappersOf(c, p, out);
            }
        }
        return out;
    }

    /**
     * What makes an ability an untap-a-land step, from the ability alone: untap a land it targets, tapping only itself.
     * *** A LAND TYPE IS A LAND. *** Every valid-target entry must name lands: "Land" or a land subtype ("Forest": Arbor
     * Elf), with or without a qualifier after the dot. Reading only "Land" left "untap target Forest" priced as nothing.
     * Which lands a given untapper may take is still the ability's own legality (step: canTarget).
     */
    static boolean isUntapper(SpellAbility sa) {
        return untapsLands(sa) && tapsOnlyItself(sa);
    }

    /**
     * *** A RAMP STEP: AN UNTAPPER THE MANA PLANNER COUNTS. *** {@link #isUntapper}, or the same effect paid with loyalty
     * alone (Nissa, Worldwaker's +1: untap up to four target Forests), whose targets are priced as that many more land
     * activations. Kept apart from isUntapper, which the state encoder and the race features read as "this card is a mana
     * producer": a walker counted there would change what those inputs mean to nets trained without it.
     */
    static boolean isRampUntapper(SpellAbility sa) {
        return untapsLands(sa) && (tapsOnlyItself(sa) || loyaltyOnly(sa));
    }

    /** A loyalty ability whose only costs are loyalty counters. */
    private static boolean loyaltyOnly(SpellAbility sa) {
        if (!sa.isPwAbility() || sa.getPayCosts() == null) {
            return false;
        }
        for (CostPart p : sa.getPayCosts().getCostParts()) {
            if (!(p instanceof forge.game.cost.CostPutCounter) && !(p instanceof forge.game.cost.CostRemoveCounter)) {
                return false;
            }
        }
        return true;
    }

    /** Untap lands it targets, and nothing else. */
    private static boolean untapsLands(SpellAbility sa) {
        try {
            if (sa == null || sa.getApi() != ApiType.Untap || !sa.usesTargeting() || sa.getSubAbility() != null) {
                return false;
            }
            final String[] v = sa.getTargetRestrictions() == null ? null : sa.getTargetRestrictions().getValidTgts();
            if (v == null || v.length == 0) {
                return false;
            }
            for (String t : v) {
                final String head = t.split("[.+]", 2)[0];
                if (!head.equals("Land") && !forge.card.CardType.isALandType(head)) {
                    return false;
                }
            }
            return true;
        } catch (RuntimeException ignored) {
            Failures.fail("UntapRamp.isUntapper", ignored);
            return false;                    // an ability we cannot read is not an untapper
        }
    }

    /** Whether the card holds an untap-a-land ability paid by tapping itself (the state encoder's producer flag). */
    static boolean hasUntapper(Card c) {
        for (SpellAbility sa : c.getNonManaAbilities()) {
            if (isUntapper(sa)) {
                return true;
            }
        }
        return false;
    }

    /** Whether the card holds a ramp step's untapper ({@link #isRampUntapper}; the mana table keeps these cards). */
    static boolean hasRampUntapper(Card c) {
        for (SpellAbility sa : c.getNonManaAbilities()) {
            if (isRampUntapper(sa)) {
                return true;
            }
        }
        return false;
    }

    /** The card's ramp-step untappers that can be activated now, added to {@code out} in the card's order. */
    static void untappersOf(Card c, Player p, List<SpellAbility> out) {
        for (SpellAbility sa : c.getNonManaAbilities()) {
            if (!isRampUntapper(sa)) {
                continue;
            }
            try {
                sa.setActivatingPlayer(p);
                if (sa.canPlay()) {
                    out.add(sa);
                }
            } catch (RuntimeException ignored) {
                Failures.fail("UntapRamp.untappersOf", ignored);
                // an ability we cannot read is not an untapper
            }
        }
    }

    /**
     * The step that makes {@code sa} payable, or null. Called only for a spell Forge's own payment check refused: the
     * first land, in order of the most mana one activation makes and then battlefield order, whose one more activation
     * lets the planner pay it.
     */
    static Step step(Player p, SpellAbility sa, List<SpellAbility> untappers) {
        final ExternalController ctl = ctlOf(p);
        if (ctl == null || untappers.isEmpty() || sa == null || sa.isLandAbility() || sa.isManaAbility()) {
            return null;
        }
        // each untapper in battlefield order until one makes the spell payable: a Voyaging Satyr first in line no longer
        // hides the Nissa, Worldwaker whose four Forests pay for it
        for (SpellAbility u : untappers) {
            final Step st = stepWith(ctl, p, sa, u);
            if (st != null) {
                return st;
            }
        }
        return null;
    }

    /** How many lands untapper {@code u} untaps at most (its target maximum; 1 for "untap target land"). */
    private static int maxLands(SpellAbility u) {
        try {
            return u.getTargetRestrictions() == null ? 1
                    : Math.max(1, u.getTargetRestrictions().getMaxTargets(u.getHostCard(), u));
        } catch (RuntimeException e) {
            Failures.fail("UntapRamp.maxLands", e);
            return 1;
        }
    }

    /** {@link #step} with untapper {@code u}. */
    private static Step stepWith(ExternalController ctl, Player p, SpellAbility sa, SpellAbility u) {
        final List<ManaPlans.Source> payable = ManaPlans.payableSourcesAtRest(p);
        final List<Card> lands = new ArrayList<>();
        final Map<Card, ManaPlans.Source> src = new java.util.HashMap<>();
        for (Card c : p.getCardsIn(ZoneType.Battlefield)) {
            if (!c.isLand()) {
                continue;
            }
            final ManaPlans.Source s = ManaPlans.sourceOfCard(c, p);
            if (s != null && u.canTarget(c)) {
                lands.add(c);
                src.put(c, s);
            }
        }
        lands.sort((a, b) -> Integer.compare(src.get(b).amount, src.get(a).amount));   // stable: battlefield order
        final int max = maxLands(u);
        if (max > 1) {
            return stepMany(ctl, p, sa, u, payable, lands, max);
        }
        // *** AN IDENTICAL LAND IS THE SAME EXTRA ACTIVATION. *** The planner groups sources by key, so one more
        // activation of a land plans exactly as one more of any land with its key: a board of Forests ran the whole
        // enumeration once per Forest to learn the same "no plan". A key that found none is not planned again; one that
        // found a plan is, per land, since the land's own tapped state and place in the plan decide the step.
        final java.util.Set<String> noPlan = new java.util.HashSet<>();
        for (Card land : lands) {
            final ManaPlans.Source again = ManaPlans.sourceOfCard(land, p);
            again.sideEffect = "untap with " + u.getHostCard().getName();
            final String key = again.key();
            if (noPlan.contains(key)) {
                STEP_SKIPPED.incrementAndGet();
                continue;
            }
            final List<ManaPlans.Source> with = new ArrayList<>(payable);
            with.add(again);
            STEP_PLANNED.incrementAndGet();
            final List<ManaPlans.Commitment> plans = ManaPlans.plansFrom(with, sa, p);
            if (plans == null || plans.isEmpty()) {
                noPlan.add(key);
                continue;
            }
            final ManaPlans.Commitment plan = plans.get(0);
            int floatColor = -1;
            if (!land.isTapped()) {
                for (int i = 0; i < plan.cardIds.length; i++) {
                    if (plan.cardIds[i] == land.getId()) {
                        floatColor = plan.colors[i];
                        break;
                    }
                }
                if (floatColor < 0) {
                    continue;                  // an untapped land the plan taps once needs no untap
                }
                if (floatColor >= ManaPlans.BUNDLE) {
                    continue;                  // floatOne activates one colour; a bundle land is not floated here
                }
            }
            final Step st = new Step(u.getHostCard(), u, List.of(land), new int[]{floatColor}, plan);
            ctl.azUntapSteps.put(sa, st);
            LEGAL.incrementAndGet();
            return st;
        }
        return null;
    }

    /**
     * *** AN UNTAPPER OF N LANDS IS N MORE LAND ACTIVATIONS. *** (Nissa, Worldwaker's +1: up to four Forests.) The first
     * {@code max} lands it can target, in the order above, each get one more activation; the planner pays the spell from
     * the board with those, and the step's lands are the ones its plan taps again: a tapped land it taps at all, an
     * untapped land it taps twice (floated first, as one land's step floats it). A plan that needs a bundle land floated
     * is not stepped (floatOne makes one colour).
     */
    private static Step stepMany(ExternalController ctl, Player p, SpellAbility sa, SpellAbility u,
                                 List<ManaPlans.Source> payable, List<Card> lands, int max) {
        final List<Card> pick = lands.subList(0, Math.min(max, lands.size()));
        if (pick.isEmpty()) {
            return null;
        }
        final List<ManaPlans.Source> with = new ArrayList<>(payable);
        for (Card land : pick) {
            final ManaPlans.Source again = ManaPlans.sourceOfCard(land, p);
            again.sideEffect = "untap with " + u.getHostCard().getName();
            with.add(again);
        }
        STEP_PLANNED.incrementAndGet();
        final List<ManaPlans.Commitment> plans = ManaPlans.plansFrom(with, sa, p);
        if (plans == null || plans.isEmpty()) {
            return null;
        }
        final ManaPlans.Commitment plan = plans.get(0);
        final List<Card> stepLands = new ArrayList<>();
        final List<Integer> colors = new ArrayList<>();
        for (Card land : pick) {
            int uses = 0;
            int first = -1;
            for (int i = 0; i < plan.cardIds.length; i++) {
                if (plan.cardIds[i] == land.getId() && plan.hosts[i] < 0) {
                    if (uses++ == 0) {
                        first = plan.colors[i];
                    }
                }
            }
            if (land.isTapped() ? uses == 0 : uses < 2) {
                continue;                              // the plan does not tap it again: no untap needed
            }
            if (!land.isTapped() && first >= ManaPlans.BUNDLE) {
                return null;                           // floatOne activates one colour; a bundle land is not floated
            }
            stepLands.add(land);
            colors.add(land.isTapped() ? -1 : first);
        }
        if (stepLands.isEmpty()) {
            return null;
        }
        final int[] fc = new int[colors.size()];
        for (int i = 0; i < fc.length; i++) {
            fc[i] = colors.get(i);
        }
        final Step st = new Step(u.getHostCard(), u, stepLands, fc, plan);
        ctl.azUntapSteps.put(sa, st);
        LEGAL.incrementAndGet();
        return st;
    }

    /**
     * The policy picked a spell legal only through {@code st}: float the land if it is untapped, record the spell to
     * cast, and return the untap ability to play now (its target is staged by the caller). Null when the land cannot be
     * floated or the untapper is gone: the caller then plays the spell as picked, Forge's payment fails, and the fail
     * guard withholds it.
     */
    static SpellAbility begin(ExternalController ctl, Step st, SpellAbility spell, int targetKey) {
        final Game g = ctl.getGame();
        final Player me = ctl.getPlayer();
        if (g == null || me == null || st.untapper().isTapped() || !st.untapper().isInZone(ZoneType.Battlefield)) {
            START_FAILED.incrementAndGet();
            Failures.fail("UntapRamp.begin", "the untap step could not start: the spell is played as picked");
            FAIL_UNTAPPER.incrementAndGet();
            trace(g, ctl, "could not start " + spell + ": untapper " + st.untapper() + " unavailable (tapped "
                    + st.untapper().isTapped() + ", on battlefield " + st.untapper().isInZone(ZoneType.Battlefield) + ")");
            return null;
        }
        final List<Integer> floated = new ArrayList<>();
        for (int i = 0; i < st.lands().size(); i++) {
            final Card land = st.lands().get(i);
            final int fc = st.floatColors()[i];
            if (fc < 0 || land.isTapped()) {
                continue;
            }
            if (!PaymentExecutor.floatOne(g, me, land, fc)) {
                START_FAILED.incrementAndGet();
                Failures.fail("UntapRamp.begin", "the untap step could not start: the spell is played as picked");
                FAIL_FLOAT.incrementAndGet();
                trace(g, "could not start " + spell + ": float of " + land + " colour " + fc + " failed");
                return null;
            }
            FLOATED.incrementAndGet();
            floated.add(land.getId());
        }
        if (floated.isEmpty()) {
            ctl.payment.clearStepFloat();
        } else {
            // the plan's first activation of each floated land, made here
            ctl.payment.stageStepFloat(floated, spell.getHostCard() == null ? -1 : spell.getHostCard().getId());
        }
        trace(g, ctl, "start " + spell + " | untap " + st.lands() + " with " + st.untapper() + " | plan "
                + java.util.Arrays.toString(st.plan().names) + " | pool " + me.getManaPool().totalMana());
        final PhaseHandler ph = g.getPhaseHandler();
        PENDING_HOST.put(me, spell.getHostCard() == null ? -1 : spell.getHostCard().getId());
        ctl.untapPending = new Pending(spell, spell.getHostCard() == null ? -1 : spell.getHostCard().getId(), targetKey,
                ph.getTurn(), ph.getPhase());
        st.untapSa().setActivatingPlayer(me);
        STARTED.incrementAndGet();
        return st.untapSa();
    }

    /**
     * The rule pick of a seat with a plan under way, or -1: while its untap is on the stack, pass (let it resolve); with
     * the stack empty, cast the planned spell; anything else -- a new turn or phase, the spell no longer offered --
     * drops the plan.
     */
    static int pick(ExternalController ctl, Game g, List<ExternalDecisionOption> options) {
        final Pending pd = ctl.untapPending;
        if (pd == null) {
            return -1;
        }
        final PhaseHandler ph = g.getPhaseHandler();
        if (ph.getTurn() != pd.turn() || ph.getPhase() != pd.phase()) {
            ctl.untapPending = null;
            ctl.payment.clearStepFloat();
            PENDING_HOST.remove(ctl.getPlayer());
            DROPPED.incrementAndGet();
            DROP_PHASE.incrementAndGet();
            trace(g, ctl, "DROP (moved on) " + pd.sa());
            return -1;
        }
        if (!g.getStack().isEmpty()) {
            for (int i = 0; i < options.size(); i++) {
                if (options.get(i).isPass && options.get(i).holdWindow < 0) {
                    return i;
                }
            }
            return -1;
        }
        ctl.untapPending = null;
        PENDING_HOST.remove(ctl.getPlayer());
        for (int i = 0; i < options.size(); i++) {
            final ExternalDecisionOption o = options.get(i);
            if (o.isPass || o.holdWindow >= 0 || o.sourceAbility == null || o.sourceAbility.getHostCard() == null) {
                continue;
            }
            if (o.sourceAbility.getHostCard().getId() == pd.hostId() && o.sourceAbility.isSpell() == pd.sa().isSpell()
                    && (pd.targetKey() < 0 || o.secondaryEntityId == pd.targetKey())) {
                CAST.incrementAndGet();
                return i;
            }
        }
        ctl.payment.clearStepFloat();
        DROPPED.incrementAndGet();
        DROP_MISSING.incrementAndGet();
        if (TRACE) {
            final StringBuilder b = new StringBuilder();
            for (ExternalDecisionOption o : options) {
                b.append(" / ").append(o.description);
            }
            trace(g, "DROP (not offered) " + pd.sa() + " | pool " + ctl.getPlayer().getManaPool().totalMana()
                    + " | offered:" + b);
        }
        return -1;
    }
}
